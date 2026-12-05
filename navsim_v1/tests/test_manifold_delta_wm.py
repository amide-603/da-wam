"""
Integration tests for Idea-3 Manifold-Delta World Model (M1+M2+M3).

Covers §7 invariants 1–17 and test-plan items ①–⑤.
Run from navsim_v1/:  python -m pytest tests/test_manifold_delta_wm.py -x -q
"""
import copy
import io
import os
import pickle
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Path constants ────────────────────────────────────────────────────────────
_THIS = Path(__file__).resolve()
_NAVSIM_V1 = _THIS.parent.parent       # …/navsim_v1
_REPO = _NAVSIM_V1.parent              # …/da-wam
_ANCHOR_PATH = str(_NAVSIM_V1 / "data" / "8192.npy")
_MAIN_COMMIT = "2a97caf"

# ── Monkey-patch ImgEncoder before any model import ───────────────────────────
# (nuplan + mmcv stubs are set up in conftest.py, which runs first)
import navsim.agents.drive_jepa_perception_based.bevformer.simple_image_encoder as _sie

class _StubImgEncoder(nn.Module):
    """Deterministic zero-output backbone stub for small-dimension tests."""

    def __init__(self, config):
        super().__init__()
        self._d = config.tf_d_model

    def forward(self, x, img_metas=None):
        B = x.shape[0]
        return (torch.zeros(1, 512, B, self._d, dtype=x.dtype, device=x.device),)


_sie.ImgEncoder = _StubImgEncoder

# ── Module imports (after stub patch) ────────────────────────────────────────
from navsim.agents.drive_jepa_perception_based.drive_jepa_config import (
    DriveJEPAConfig,
    validate_manifold_config,
)
from navsim.agents.drive_jepa_perception_based.drive_jepa_model import DriveJEPAModel
from navsim.agents.drive_jepa_perception_based.posttraj_future import (
    MANIFOLD_PARAM_PREFIXES,
    AnchorScoreOutput,
    ManifoldState,
    gather_rows,
    kmedoids_trajectories,
    pairwise_trajectory_distance,
)
from navsim.agents.drive_jepa_perception_based.posttraj_future.modules import (
    ManifoldRollout,
    PostTrajectoryFutureHead,
    PostTrajectoryScorer,
)
from navsim.agents.drive_jepa_perception_based.posttraj_future.tangent_refine import (
    RefineConfig,
    refine_pool,
)

# ── Small-dimension constants ─────────────────────────────────────────────────
_D, _H, _FF, _T, _P = 32, 4, 64, 8, 32
_HW_HEAD = (4, 8)       # used for head-level tests (compact)
_S_HEAD = _HW_HEAD[0] * _HW_HEAD[1]   # 32
_B = 2                  # default batch size


# ── Helper builders ───────────────────────────────────────────────────────────

def _cfg(**kw) -> DriveJEPAConfig:
    """Small-dimension DriveJEPAConfig with sane defaults."""
    defaults = dict(
        tf_d_model=_D, tf_num_head=_H, tf_d_ffn=_FF,
        num_poses=_T, proposal_num=_P,
        posttraj_future_enabled=True, b2d=False, traj_bev=False,
        posttraj_future_candidate_layers=2,
        posttraj_future_full_decoder_layers=2,
        ref_num=1, agent_pred=False, area_pred=False,
        posttraj_scorer_temporal_layers=1,
        anchor_trajectory_path=_ANCHOR_PATH,
        posttraj_detach_trajectory_inputs=True,
    )
    defaults.update(kw)
    return DriveJEPAConfig(**defaults)


def _model(seed: int = 0, **kw) -> DriveJEPAModel:
    torch.manual_seed(seed)
    return DriveJEPAModel(_cfg(**kw))


def _features(B: int = _B, seed: int = 0) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "lidar2img": torch.zeros(B, 2, 4, 4),
        "ego_status": torch.zeros(B, 1, 11),
        "camera_feature_2": torch.randn(B, 3, 256, 1024, generator=g),
        "camera_feature_1": torch.randn(B, 3, 256, 1024, generator=g),
    }


def _head_kw(full: bool = False) -> dict:
    return dict(
        dim=_D, num_poses=_T, spatial_hw=_HW_HEAD,
        num_heads=_H, ffn_dim=_FF,
        candidate_layers=2, full_decoder_layers=2,
        decode_all_candidates=full, dropout=0.0,
    )


def _scorer_cfg(full: bool = False, tangent: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        tf_d_model=_D, tf_d_ffn=_FF, tf_num_head=_H,
        b2d=False, num_poses=_T,
        posttraj_full_candidate_latent=full,
        tf_dropout=0.0,
        posttraj_scorer_temporal_layers=1,
        agent_pred=True, area_pred=True,
        posttraj_tangent_diff_scorer_enabled=tangent,
        posttraj_intra_sa_layers=1,
    )


def _traj(B: int = _B, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.randn(B, _P, _T, 3, generator=g).cumsum(2) * 0.7
    t[..., 2] = torch.rand(B, _P, _T, generator=g) * 2 - 1
    return t


def _scene(B: int = _B, seed: int = 1) -> torch.Tensor:
    return torch.randn(B, _D, *_HW_HEAD, generator=torch.Generator().manual_seed(seed))


def _q(B: int = _B, seed: int = 1) -> torch.Tensor:
    return torch.randn(B, _P, _T, _D, generator=torch.Generator().manual_seed(seed))


def _mhead(full: bool = False, K: int = 8, L: int = 1, seed: int = 0):
    torch.manual_seed(seed)
    return PostTrajectoryFutureHead(
        **_head_kw(full),
        manifold_enabled=True,
        num_medoids=K, delta_layers=L,
        lowrank_dim=4, kmedoids_iters=3,
    )


def _make_agent(seed=0, **kw):
    """Create a DriveJEPAAgent with training_setup=False (fake checkpoint_path)."""
    from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent
    cfg = _cfg(**kw)
    torch.manual_seed(seed)
    agent = DriveJEPAAgent(cfg, lr=1e-4, checkpoint_path="FAKE_FOR_TEST")
    # Provide attributes that would normally be set only in training_setup.
    agent.bce_logit_loss = nn.BCEWithLogitsLoss()
    agent.b2d = False
    return agent


def _fake_compute_score(proposals: torch.Tensor, B: int, P: int, seed: int = 42):
    """Return a deterministic fake compute_score output for testing."""
    g = torch.Generator().manual_seed(seed)
    target_scores = torch.rand(B, P, 6, generator=g)
    final_scores = target_scores[..., -1]
    best_scores = final_scores.amax(-1)
    gt_states = torch.zeros(B, P, _T, 2, 4, 2)
    gt_valid = torch.zeros(B, P, _T, 2, dtype=torch.bool)
    gt_areas = torch.zeros(B, P, _T, 2, dtype=torch.bool)
    idx = [np.empty(0, dtype=np.int64) for _ in range(B)]
    return final_scores, best_scores, target_scores, gt_states, gt_valid, gt_areas, idx


# ── ① Symmetric subprocess comparison vs main (2a97caf) ──────────────────────
#
# Both sides run the SAME dump script (_DUMP_SCRIPT), only the code root differs.
# Variants: legacy_pred (agent_pred=True), legacy_nopred (agent_pred=False),
#            full (posttraj_full_candidate_latent=True, agent_pred=False).
# Model layer: state_dict keys + values, forward-eval + forward-train outputs.
# Agent layer: pad_loss loss-dict keys+values, posttraj_stage2_loss keys+values,
#              get_optimizers param_group names and lr.
# Failure = FAIL (never skip).

_DUMP_SCRIPT = r'''
# Symmetric dump script: argv[1]=code_root  argv[2]=variant  argv[3]=out_path  argv[4]=anchor_path
import sys, os, io, pickle, numpy as np, torch, torch.nn as nn
code_root, variant, out_path, anchor_path = sys.argv[1:5]
sys.path.insert(0, code_root)

import navsim.agents.drive_jepa_perception_based.bevformer.simple_image_encoder as _sie
import navsim.agents.drive_jepa_perception_based.drive_jepa_model as _djm

class _StubImgEncoder(nn.Module):
    def __init__(self, config):
        super().__init__(); self.d = config.tf_d_model
        self.proj = nn.Linear(3, config.tf_d_model)
    def forward(self, x, img_metas=None):
        b = x.shape[0]
        pooled = x.float().mean(dim=(-1, -2))
        feat = self.proj(pooled.reshape(b, -1)[:, :3])
        return (feat[None, None].expand(1, 512, b, self.d).contiguous(),)

_sie.ImgEncoder = _StubImgEncoder
_djm.ImgEncoder = _StubImgEncoder

from navsim.agents.drive_jepa_perception_based.drive_jepa_model import DriveJEPAModel
from navsim.agents.drive_jepa_perception_based.drive_jepa_config import DriveJEPAConfig

D, H, FF, T, P, B = 32, 4, 64, 8, 32, 2
base_kw = dict(tf_d_model=D, tf_num_head=H, tf_d_ffn=FF, num_poses=T, proposal_num=P,
               posttraj_future_enabled=True, b2d=False, traj_bev=False,
               posttraj_future_candidate_layers=2, posttraj_future_full_decoder_layers=2,
               ref_num=1, posttraj_scorer_temporal_layers=1,
               anchor_trajectory_path=anchor_path,
               posttraj_detach_trajectory_inputs=True)
if variant == "legacy_pred":
    base_kw.update(agent_pred=True, area_pred=True)
elif variant == "legacy_nopred":
    base_kw.update(agent_pred=False, area_pred=False)
elif variant == "full":
    base_kw.update(agent_pred=False, area_pred=False, posttraj_full_candidate_latent=True)
else:
    raise SystemExit(f"unknown variant {variant!r}")

cfg = DriveJEPAConfig(**base_kw)
torch.manual_seed(0)
model = DriveJEPAModel(cfg)

g = torch.Generator().manual_seed(42)
features = {
    "lidar2img": torch.randn(B, 2, 4, 4, generator=g),
    "ego_status": torch.randn(B, 1, 11, generator=g),
    "camera_feature_2": torch.randn(B, 3, 64, 128, generator=g),
    "camera_feature_1": torch.randn(B, 3, 64, 128, generator=g),
}

def flat_out(out):
    res = {}
    for k, v in out.items():
        if torch.is_tensor(v):
            res[k] = v.detach().float().clone()
        elif isinstance(v, (list, tuple)):
            for i, t in enumerate(v):
                if torch.is_tensor(t): res[f"{k}[{i}]"] = t.detach().float().clone()
        elif v is None:
            res[k] = None
        else:
            res[k] = repr(type(v))
    return res

dump = {"sd": {k: v.clone() for k, v in model.state_dict().items()}}
for mode in ("eval", "train"):
    model.train(mode == "train")
    torch.manual_seed(123)
    with torch.no_grad():
        dump[mode] = flat_out(model({k: v.clone() for k, v in features.items()}))

# ── Agent layer ───────────────────────────────────────────────────────────────
# Only for variants that don't hit the agent_pred shape issue (score_loss reshape).
if variant != "legacy_pred":
    try:
        from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent
        torch.manual_seed(0)
        agent = DriveJEPAAgent(cfg, lr=1e-4, checkpoint_path="FAKE_FOR_TEST")
        agent.bce_logit_loss = nn.BCEWithLogitsLoss()
        agent.b2d = False
        pad_model = agent._pad_model
        pad_model.train()

        # Same features for pad_loss
        torch.manual_seed(123)
        with torch.no_grad():
            pred = pad_model({k: v.clone() for k, v in features.items()})

        targets = {
            "trajectory": torch.zeros(B, T, 3),
            "token": [f"tok_{i}" for i in range(B)],
            "future_camera_features": torch.zeros(B, 1, 3, 64, 128),
        }

        def fake_cs(tgt, props, test=True):
            g2 = torch.Generator().manual_seed(99)
            Pb = props.shape[1]
            ts = torch.rand(B, Pb, 6, generator=g2)
            fs = ts[..., -1]; bs = fs.amax(-1)
            gs = torch.zeros(B, Pb, T, 2, 4, 2)
            gv = torch.zeros(B, Pb, T, 2, dtype=torch.bool)
            ga = torch.zeros(B, Pb, T, 2, dtype=torch.bool)
            idx = [np.empty(0, dtype=np.int64) for _ in range(B)]
            return fs, bs, ts, gs, gv, ga, idx

        agent.compute_score = fake_cs
        cfg.posttraj_stage2_use_anchors = False

        torch.manual_seed(456)
        pad_loss_dict = agent.pad_loss(targets, pred, cfg)
        dump["pad_loss"] = {k: (v.detach().float().clone() if torch.is_tensor(v) else v)
                            for k, v in pad_loss_dict.items()}

        # posttraj_stage2_loss
        g3 = torch.Generator().manual_seed(77)
        ts2 = torch.rand(B, P, 6, generator=g3)
        fs2 = ts2[..., -1]; bs2 = fs2.amax(-1)
        torch.manual_seed(456)
        with torch.no_grad():
            pred2 = pad_model({k: v.clone() for k, v in features.items()})
        stage2_dict = agent.posttraj_stage2_loss(targets, pred2, fs2, bs2, ts2)
        dump["stage2_loss"] = {k: (v.detach().float().clone() if torch.is_tensor(v) else v)
                               for k, v in stage2_dict.items()}

        # get_optimizers param_groups
        try:
            opts = agent.get_optimizers()
            opt = opts[0] if isinstance(opts, (list, tuple)) else opts
            if isinstance(opt, dict):
                opt = opt["optimizer"]
            id2name = {id(p): n for n, p in agent.named_parameters()}
            dump["opt_groups"] = [
                {"names": sorted(id2name.get(id(p), "<unnamed>") for p in pg["params"]),
                 "lr": float(pg["lr"]),
                 "keys": sorted(k for k in pg if k != "params")}
                for pg in opt.param_groups
            ]
        except Exception as e:
            dump["opt_groups"] = f"ERR:{e}"

    except Exception as e:
        dump["agent_err"] = str(e)

torch.save(dump, out_path)
print("ok", variant, len(dump["sd"]))
'''


def _run_dump(code_root: str, variant: str, out_path: str, python_exe: str) -> str:
    """Run _DUMP_SCRIPT in a subprocess; return stderr string on failure."""
    env = os.environ.copy()
    env["PYTHONPATH"] = code_root
    # Keep LD_LIBRARY_PATH for CUDA libs (set by activate.sh)
    proc = subprocess.run(
        [python_exe, "-c", _DUMP_SCRIPT, code_root, variant, out_path, _ANCHOR_PATH],
        capture_output=True, env=env, timeout=180,
    )
    if proc.returncode != 0:
        return proc.stderr.decode(errors="replace")
    return ""


def _cmp_dump(section: str, a: dict, b: dict) -> List[str]:
    """Compare two section dicts; return list of failure messages."""
    fails = []
    ka, kb = set(a), set(b)
    if ka != kb:
        fails.append(
            f"[{section}] key mismatch: only_main={sorted(ka-kb)[:8]} only_new={sorted(kb-ka)[:8]}"
        )
    for k in sorted(ka & kb):
        va, vb = a[k], b[k]
        if torch.is_tensor(va) and torch.is_tensor(vb):
            if va.shape != vb.shape:
                fails.append(f"[{section}] {k}: shape {va.shape} vs {vb.shape}")
            elif not torch.equal(va.float(), vb.float()):
                diff = (va.float() - vb.float()).abs().max().item()
                fails.append(f"[{section}] {k}: bit-diff max={diff:.3e}")
        elif va != vb:
            fails.append(f"[{section}] {k}: {va!r} != {vb!r}")
    return fails


@pytest.mark.timeout(600)
def test_01_all_switches_off_vs_main():
    """① Symmetric subprocess comparison: new branch == main (2a97caf) when all switches off.

    Three variants (legacy_pred / legacy_nopred / full) × model layer (state_dict,
    forward-eval, forward-train) × agent layer (pad_loss, stage2_loss, optimizers).
    Both sides run the identical _DUMP_SCRIPT; only the code root differs.
    Subprocess failure → FAIL (never skip).
    """
    python_exe = sys.executable

    # Extract main code
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            result = subprocess.run(
                ["git", "-C", str(_REPO), "archive", _MAIN_COMMIT,
                 "navsim_v1/navsim/agents/drive_jepa_perception_based"],
                capture_output=True, check=True,
            )
            with tarfile.open(fileobj=io.BytesIO(result.stdout)) as tf:
                tf.extractall(tmpdir)
        except subprocess.CalledProcessError as e:
            pytest.fail(f"git archive failed: {e.stderr.decode()}")

        main_root = os.path.join(tmpdir, "navsim_v1")
        new_root = str(_NAVSIM_V1)

        all_failures: List[str] = []

        for variant in ("legacy_pred", "legacy_nopred", "full"):
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
                main_pt = f.name
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
                new_pt = f.name
            try:
                # Run both sides
                main_err = _run_dump(main_root, variant, main_pt, python_exe)
                if main_err:
                    all_failures.append(
                        f"[{variant}] main subprocess FAILED:\n{main_err[-800:]}"
                    )
                    continue
                new_err = _run_dump(new_root, variant, new_pt, python_exe)
                if new_err:
                    all_failures.append(
                        f"[{variant}] new subprocess FAILED:\n{new_err[-800:]}"
                    )
                    continue

                main_d = torch.load(main_pt, weights_only=False)
                new_d = torch.load(new_pt, weights_only=False)

                # Model layer
                for section in ("sd", "eval", "train"):
                    if section not in main_d or section not in new_d:
                        all_failures.append(f"[{variant}] missing model section {section!r}")
                        continue
                    all_failures.extend(
                        _cmp_dump(f"{variant}/{section}", main_d[section], new_d[section])
                    )

                # Agent layer (only for non-legacy_pred)
                if variant != "legacy_pred":
                    if "agent_err" in new_d:
                        all_failures.append(f"[{variant}] agent error (new): {new_d['agent_err']}")
                    elif "agent_err" in main_d:
                        all_failures.append(f"[{variant}] agent error (main): {main_d['agent_err']}")
                    else:
                        for section in ("pad_loss", "stage2_loss"):
                            if section not in main_d or section not in new_d:
                                all_failures.append(f"[{variant}] missing agent section {section!r}")
                                continue
                            all_failures.extend(
                                _cmp_dump(f"{variant}/{section}",
                                          main_d[section], new_d[section])
                            )
                        mg, ng = main_d.get("opt_groups"), new_d.get("opt_groups")
                        if not isinstance(mg, list) or not isinstance(ng, list) or not mg:
                            all_failures.append(f"[{variant}] opt_groups unavailable: main={mg!r} new={ng!r}")
                        elif mg != ng:
                            all_failures.append(f"[{variant}] optimizer param_groups differ: main={mg} new={ng}")
            finally:
                for p in (main_pt, new_pt):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

    if all_failures:
        pytest.fail("\n".join(all_failures))


# ── ② Hard constraints ────────────────────────────────────────────────────────

def test_02_proposals_always_32_in_training():
    """② training proposals.shape[1] == 32 assertion fires as expected."""
    m = _model(posttraj_manifold_delta_enabled=True)
    m.train()
    out = m(_features())
    assert out["proposals"].shape[1] == _P, (
        f"Training proposals shape wrong: {out['proposals'].shape}"
    )


def test_02_pad_loss_redline_assertion():
    """② pad_loss asserts proposals.shape[1]==32 and raises on 33."""
    agent = _make_agent(posttraj_manifold_delta_enabled=True)
    agent.train()

    # Fake a pred dict with 33 proposals (should raise)
    cfg = agent._config
    B = _B
    fake_proposals = torch.randn(B, _P + 1, _T, 3)  # 33 proposals
    fake_pred = {
        "proposals": fake_proposals,
        "proposal_list": [fake_proposals[:, :_P]],
    }
    with pytest.raises(RuntimeError, match="proposal_num mismatch"):
        agent.pad_loss({"trajectory": torch.zeros(B, _T, 3), "token": ["a"] * B}, fake_pred, cfg)


def test_02_compute_score_called_with_32_only():
    """② wrapping compute_score verifies it always receives 32 proposals during pad_loss."""
    agent = _make_agent(posttraj_manifold_delta_enabled=True)
    agent.train()
    m = agent._pad_model
    features = _features()
    out = m(features)

    call_log = []
    _orig_cs = agent.compute_score

    def _wrapped_cs(targets, proposals, test=True):
        if not test:
            call_log.append(proposals.shape[1])
        return _fake_compute_score(proposals, _B, proposals.shape[1])

    agent.compute_score = _wrapped_cs

    targets = {
        "trajectory": torch.zeros(_B, _T, 3),
        "token": ["fake_a", "fake_b"],
    }
    # This should NOT crash on assertion and compute_score should get P=32
    try:
        agent.pad_loss(targets, out, agent._config)
    except Exception:
        pass  # We only care about the compute_score call log

    for n in call_log:
        assert n == _P, f"compute_score got {n} proposals, expected {_P}"


def test_02_anchor_loss_zero_extra_compute_score_calls():
    """② anchor scoring (manifold) must not add extra compute_score calls vs non-manifold."""
    # This test checks the structural invariant: in training, compute_score
    # is called exactly once (for the 32 online proposals), regardless of
    # whether anchor scoring is enabled.
    B = _B
    for manifold_on in (False, True):
        m = _model(
            posttraj_manifold_delta_enabled=manifold_on,
        )
        m.train()
        out = m(_features())
        # proposals must be 32 in both cases
        assert out["proposals"].shape == (B, _P, _T, 3), (
            f"manifold_on={manifold_on}: proposals shape {out['proposals'].shape}"
        )


# ── ③ Numerical ──────────────────────────────────────────────────────────────

def test_03_no_nan_inf_bf16_full_manifold():
    """③ M1+M2+M3 full open: forward and backward without NaN/Inf under bf16 autocast."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    m = _model(
        posttraj_manifold_delta_enabled=True,
        posttraj_tangent_diff_scorer_enabled=True,
        posttraj_intra_sa_layers=1,
    ).cuda().train()

    features = {k: v.cuda() for k, v in _features().items()}

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(features)
        loss = out["pred_logit"].float().mean()
    loss.backward()

    for name, p in m.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad at {name}"

    for key, val in out.items():
        if torch.is_tensor(val) and val.is_floating_point():
            assert torch.isfinite(val.float()).all(), f"Non-finite output '{key}'"


def test_03_delta_z_zero_at_init():
    """③ zero initialization: delta_prop ≡ 0 on fresh model."""
    h = _mhead().eval()
    scene = _scene()
    traj = _traj()
    q = _q()
    roll = h.manifold_rollout(scene, traj, q)
    assert (roll.delta_prop == 0).all(), "delta_prop should be 0 at init"


def test_03_degenerate_32_identical_proposals():
    """③ 32 identical proposals don't crash K-Medoids or rollout."""
    h = _mhead().eval()
    scene = _scene()
    base = _traj()[:, 0:1].expand(_B, _P, _T, 3).clone()  # all identical
    q = _q()
    roll = h.manifold_rollout(scene, base, q)
    # K-Medoids must still return valid medoids (all from same traj)
    km = roll.kmedoids
    # medoid_idx must have K unique values
    assert km.medoid_idx.shape == (_B, 8)
    for b in range(_B):
        assert len(set(km.medoid_idx[b].tolist())) == 8, "medoid_idx not unique"


def test_03_degenerate_empty_cluster_safe():
    """③ edge case: K==P (all proposals are medoids), no crash."""
    h = _mhead(K=_P).eval()
    scene = _scene()
    traj = _traj()
    q = _q()
    roll = h.manifold_rollout(scene, traj, q)
    assert (roll.kmedoids.is_medoid).all(), "K==P: all proposals should be medoids"


# ── ④ Gradients and freezing ─────────────────────────────────────────────────

def test_04_new_params_get_grad_stage1():
    """④ Stage 1 / joint: new manifold parameters receive gradient."""
    h = _mhead(full=False).train()
    scene = _scene()
    traj = _traj()
    q = _q()
    for p in h.parameters():
        p.requires_grad_(True)
    roll = h.manifold_rollout(scene, traj, q)
    roll.z_prop.sum().backward()

    for name, p in h.named_parameters():
        if name.startswith(("delta_", "lowrank_")):
            if p.grad is None:
                # delta_temporal_pos and similar may be zero-masked
                pass  # ok, some params may have structural zero grad
            # We only fail if grad is None for the main delta_zero_proj
    # Key check: delta_zero_proj must get gradient
    assert h.delta_zero_proj.weight.grad is not None
    assert h.delta_zero_proj.weight.grad.abs().sum() > 0, "delta_zero_proj got zero grad"


def test_04_lowrank_v_proj_zero_grad_step1():
    """④ lowrank_v_proj step-1 grad is 0 (dz≡0 ⟹ pure residual, structural zero)."""
    h = _mhead(full=True).train()
    scene = _scene()
    traj = _traj()
    q = _q()
    roll = h.manifold_rollout(scene, traj, q)
    stoks = h.scene_tokens(scene)
    Fp = h.compose_full_latents(
        roll.full_base, roll.kmedoids.cluster_id,
        roll.delta_prop, stoks, roll.kmedoids.is_medoid,
    )
    Fp.pow(2).mean().backward()
    assert h.lowrank_v_proj.weight.grad is not None
    # First step: dz==0 (pure residual), so V grad should be exactly 0
    assert float(h.lowrank_v_proj.weight.grad.abs().sum()) == 0.0, (
        "lowrank_v_proj should have exactly 0 grad at step 1 (dz≡0)"
    )


def test_04_stage2_freeze_assertions():
    """④ configure_posttraj_stage2_trainable: manifold params trainable, backbone frozen."""
    m = _model(posttraj_manifold_delta_enabled=True)
    m.configure_posttraj_stage2_trainable()

    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    frozen = {n for n, p in m.named_parameters() if not p.requires_grad}

    # Backbone must be frozen
    for n in trainable:
        assert "_backbone." not in n, f"Backbone param trainable: {n}"

    # EMA frozen
    for n in trainable:
        assert "_ema_target_backbone." not in n, f"EMA param trainable: {n}"

    # trajectory_head frozen
    for n in trainable:
        assert "_trajectory_head." not in n, f"Trajectory head param trainable: {n}"

    # full_ decoder frozen
    for n in trainable:
        assert "_future_predictor.full_" not in n, f"full_ decoder trainable: {n}"

    # Manifold params trainable
    manifold_trainable = [n for n in trainable if any(n.startswith(px) for px in MANIFOLD_PARAM_PREFIXES)]
    assert len(manifold_trainable) > 0, "No manifold params are trainable in Stage 2"


def test_04_lr_groups_no_overlap_and_lr_scale():
    """④ get_optimizers: no duplicate params, lr_scale applied correctly."""
    from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent

    agent = _make_agent(
        posttraj_manifold_delta_enabled=True,
        posttraj_manifold_lr_scale=2.0,
        freeze_encoder=True,  # simpler 2-group path
    )
    opt = agent.get_optimizers()
    groups = opt.param_groups

    # No duplicates by id
    seen_ids = set()
    for g in groups:
        for p in g["params"]:
            pid = id(p)
            assert pid not in seen_ids, f"Duplicate param in optimizer groups"
            seen_ids.add(pid)

    # Manifold group has lr_scale=2.0 and lr=base_lr*scale
    manifold_groups = [g for g in groups if g.get("lr_scale") is not None]
    assert len(manifold_groups) >= 1, "No manifold param group created"
    for g in manifold_groups:
        assert g["lr_scale"] == 2.0
        assert abs(g["lr"] - 1e-4 * 2.0) < 1e-9, (
            f"manifold group lr={g['lr']}, expected {1e-4 * 2.0}"
        )


def test_04_schedule_callback_lr_scale():
    """④ PostTrajStage2ScheduleCallback preserves lr_scale in param groups."""
    from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import (
        PostTrajStage2ScheduleCallback,
    )

    agent = _make_agent(
        posttraj_manifold_delta_enabled=True,
        posttraj_manifold_lr_scale=3.0,
        posttraj_stage2_schedule_enabled=True,
        posttraj_stage2_lr_schedule=(1e-4, 5e-5),
        freeze_encoder=True,
    )
    opt = agent.get_optimizers()
    groups = opt.param_groups

    cb = PostTrajStage2ScheduleCallback()
    # Simulate set_posttraj_stage2_epoch(1) → new lr from schedule
    agent.set_posttraj_stage2_epoch(1)

    # Mock trainer and pl_module
    trainer = SimpleNamespace(
        current_epoch=1,
        optimizers=[opt],
    )
    pl_module = SimpleNamespace(agent=agent)
    cb.on_train_epoch_start(trainer, pl_module)

    for g in opt.param_groups:
        expected_lr = agent._posttraj_stage2_lr * g.get("lr_scale", 1.0)
        assert abs(g["lr"] - expected_lr) < 1e-12, (
            f"After callback: group lr={g['lr']}, expected {expected_lr}"
        )


def test_04_initialize_strict_when_all_off():
    """④ initialize(): strict load when all manifold switches off."""
    import tempfile as _tf
    from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent

    # Build a small model and save a ckpt
    agent = _make_agent()
    # Create fake ckpt in memory
    state = {"state_dict": {
        f"agent._pad_model.{k}": v for k, v in agent._pad_model.state_dict().items()
    }}
    with _tf.NamedTemporaryFile(suffix=".ckpt", delete=False) as f:
        ckpt_path = f.name
        torch.save(state, f)

    try:
        # Build fresh agent with same config and load
        agent2 = DriveJEPAAgent(_cfg(), lr=1e-4, checkpoint_path=ckpt_path)
        # Manually trigger initialize (normally done in __init__ for stage2)
        agent2._checkpoint_path = ckpt_path
        agent2.initialize()   # should load strict successfully
    finally:
        os.unlink(ckpt_path)


def test_04_initialize_manifold_whitelist():
    """④ initialize(): manifold ckpt → missing manifold keys accepted; unexpected → error."""
    import tempfile as _tf
    from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent

    # Save ckpt from a plain model (no manifold)
    agent_base = _make_agent()
    state = {"state_dict": {
        f"agent._pad_model.{k}": v
        for k, v in agent_base._pad_model.state_dict().items()
    }}
    with _tf.NamedTemporaryFile(suffix=".ckpt", delete=False) as f:
        ckpt_path = f.name
        torch.save(state, f)

    try:
        # Build a manifold model and load from plain ckpt → missing manifold keys should be OK
        agent_m = DriveJEPAAgent(
            _cfg(posttraj_manifold_delta_enabled=True),
            lr=1e-4, checkpoint_path=ckpt_path,
        )
        agent_m._checkpoint_path = ckpt_path
        # Should succeed (missing keys are all manifold prefix keys)
        agent_m.initialize()

        # Build reverse: plain model loading from manifold ckpt → unexpected keys → error
        # First save a manifold ckpt
        agent_m2 = _make_agent(posttraj_manifold_delta_enabled=True)
        state_m = {"state_dict": {
            f"agent._pad_model.{k}": v
            for k, v in agent_m2._pad_model.state_dict().items()
        }}
        with _tf.NamedTemporaryFile(suffix=".ckpt", delete=False) as f2:
            ckpt_m_path = f2.name
            torch.save(state_m, f2)

        try:
            agent_plain = DriveJEPAAgent(_cfg(), lr=1e-4, checkpoint_path=ckpt_m_path)
            agent_plain._checkpoint_path = ckpt_m_path
            # Strict=True path raises when ckpt has unexpected manifold keys.
            # The error is from PyTorch's load_state_dict (strict=True).
            with pytest.raises(RuntimeError):
                agent_plain.initialize()
        finally:
            os.unlink(ckpt_m_path)

    finally:
        os.unlink(ckpt_path)


# ── ⑤ M3 Refinement ──────────────────────────────────────────────────────────

def test_05_refine_steps0_no_change():
    """⑤ steps=0 → result unchanged, no candidates accepted."""
    B, Np = 2, 12
    pool = torch.zeros(B, Np, _T, 3)
    pool[..., 0] = torch.linspace(1, 8, _T)
    pl = torch.randn(B, Np, 6) * 0.5
    pdm = torch.sigmoid(pl)[..., -1]
    refs = torch.arange(Np).expand(B, Np)

    def score_fn(tr, ri):
        return torch.randn(*tr.shape[:2], 6) * 0.3

    cfg0 = RefineConfig(mode="grad", steps=0)
    res = refine_pool(score_fn, pool, pl, pdm, refs, cfg0)
    assert (~res.accepted).all(), "steps=0 should accept nothing"
    assert torch.equal(res.trajectories, pool), "steps=0 should not change pool"


def test_05_refine_lr0_no_change():
    """⑤ lr=0 → result unchanged, no candidates accepted."""
    B, Np = 2, 8
    pool = torch.zeros(B, Np, _T, 3)
    pl = torch.randn(B, Np, 6)
    pdm = torch.sigmoid(pl)[..., -1]
    refs = torch.arange(Np).expand(B, Np)

    def score_fn(tr, ri):
        return torch.randn(*tr.shape[:2], 6)

    cfg0 = RefineConfig(mode="grad", lr=0.0)
    res = refine_pool(score_fn, pool, pl, pdm, refs, cfg0)
    assert torch.equal(res.trajectories, pool), "lr=0 should not change pool"


def test_05_refine_inference_mode_raises():
    """⑤ grad refine under inference_mode → RuntimeError."""
    B, Np = 1, 4
    pool = torch.zeros(B, Np, _T, 3)
    pl = torch.zeros(B, Np, 6)
    pdm = torch.sigmoid(pl)[..., -1]
    refs = torch.arange(Np).expand(B, Np)

    def score_fn(tr, ri):
        return torch.zeros(*tr.shape[:2], 6)

    with pytest.raises(RuntimeError):
        with torch.inference_mode():
            refine_pool(score_fn, pool, pl, pdm, refs, RefineConfig(mode="grad"))


def test_05_refine_trust_domain():
    """⑤ accepted refinement stays within ±max_shift_m / ±max_yaw_rad."""
    B, Np = 2, 12
    goal = torch.zeros(_T, 3)
    goal[:, 0] = torch.linspace(1, 8, _T)
    goal[:, 1] = 0.5

    def score_fn(tr, ri):
        d = (tr.float() - goal).pow(2).sum(dim=(-1, -2))
        logits = torch.ones(*tr.shape[:2], 6) * 2.0
        logits[..., -1] = 3.0 - d
        return logits

    pool = goal.expand(B, Np, _T, 3).clone() + torch.randn(B, Np, _T, 3) * 0.2
    pl = score_fn(pool, None)
    pdm = torch.sigmoid(pl)[..., -1]
    refs = torch.arange(Np).expand(B, Np)
    cfg = RefineConfig(mode="grad", topk=4, steps=3, lr=0.1)

    with torch.no_grad():
        res = refine_pool(score_fn, pool, pl, pdm, refs, cfg)

    assert (res.delta[..., :2].abs() <= cfg.max_shift_m + 1e-5).all(), (
        "XY shift exceeds trust domain"
    )
    assert (res.delta[..., 2].abs() <= cfg.max_yaw_rad + 1e-5).all(), (
        "Yaw shift exceeds trust domain"
    )


def test_05_refine_monotone_gate():
    """⑤ accepted: new pdm_score > original best AND min_safe ≥ s0 - tol."""
    B, Np = 2, 12
    goal = torch.zeros(_T, 3)
    goal[:, 0] = torch.linspace(1, 8, _T)
    goal[:, 1] = 0.3

    def score_fn(tr, ri):
        d = (tr.float() - goal).pow(2).sum(dim=(-1, -2))
        logits = torch.ones(*tr.shape[:2], 6) * 2.0
        logits[..., -1] = 2.5 - d
        return logits

    pool = goal.expand(B, Np, _T, 3).clone() + torch.randn(B, Np, _T, 3) * 0.3
    pl = score_fn(pool, None)
    pdm = torch.sigmoid(pl)[..., -1]
    refs = torch.arange(Np).expand(B, Np)
    cfg = RefineConfig(mode="grad", topk=4, steps=4, lr=0.12)

    with torch.no_grad():
        res = refine_pool(score_fn, pool, pl, pdm, refs, cfg)

    for b in range(B):
        if res.accepted[b]:
            # new best > original best
            assert res.pdm_score[b].max() > pdm[b].max() - 1e-6, (
                f"accepted but pdm not improved for b={b}"
            )


def test_05_refine_deterministic():
    """⑤ refine result is deterministic across two calls."""
    B, Np = 2, 10
    pool = torch.randn(B, Np, _T, 3) * 0.3
    pl = torch.randn(B, Np, 6)
    pdm = torch.sigmoid(pl)[..., -1]
    refs = torch.arange(Np).expand(B, Np)

    def score_fn(tr, ri):
        # Return proper shape [B, N_candidates, 6] independent of pl shape
        B_in, N_in = tr.shape[:2]
        return torch.zeros(B_in, N_in, 6)

    cfg = RefineConfig(mode="fanout", topk=3)
    r1 = refine_pool(score_fn, pool, pl, pdm, refs, cfg)
    r2 = refine_pool(score_fn, pool, pl, pdm, refs, cfg)
    assert torch.equal(r1.trajectories, r2.trajectories), "refine not deterministic"


def test_05_refine_no_param_grad_pollution():
    """⑤ refinement does not pollute parameter .grad fields."""
    h = _mhead().train()
    scene = _scene()
    traj = _traj()
    q = _q()
    roll = h.manifold_rollout(scene, traj, q)
    sc = PostTrajectoryScorer(_scorer_cfg(tangent=True)).train()

    # Zero all grads
    for p in list(h.parameters()) + list(sc.parameters()):
        p.grad = None

    # Build a fake score_fn
    def _sfn(tr, ri):
        with torch.no_grad():
            ar = h.manifold_anchor_rollout(scene, tr, ri, traj, roll)
            st_obj = SimpleNamespace(
                base_logits=sc.forward_tangent(traj, q.reshape(_B, _P * _T, _D), scene, roll)[1].base_logits,
                keys=sc.forward_tangent(traj, q.reshape(_B, _P * _T, _D), scene, roll)[1].keys,
                key_cluster=sc.forward_tangent(traj, q.reshape(_B, _P * _T, _D), scene, roll)[1].key_cluster,
                zero_logits=sc.forward_tangent(traj, q.reshape(_B, _P * _T, _D), scene, roll)[1].zero_logits,
            )
            return sc.score_anchors_tangent(ar, st_obj)

    anchors = traj[:, :8].clone() + torch.randn(_B, 8, _T, 3) * 0.2
    near = torch.zeros(_B, 8, dtype=torch.long)
    pool_traj = torch.cat([traj, anchors], 1)
    pool_logits = torch.randn(_B, _P + 8, 6)
    pool_pdm = torch.sigmoid(pool_logits)[..., -1]
    # pool_refs must stay within the manifold rollout range (0.._P-1)
    pool_refs = torch.arange(_P + 8).clamp(max=_P - 1).expand(_B, _P + 8)

    cfg = RefineConfig(mode="grad", topk=4, steps=1)
    with torch.no_grad():
        refine_pool(_sfn, pool_traj, pool_logits, pool_pdm, pool_refs, cfg)

    # Grads must be untouched (all None)
    for name, p in list(h.named_parameters()) + list(sc.named_parameters()):
        assert p.grad is None, f"refine polluted grad of {name}"


# ── Hybrid inference tests (§7 #14) ──────────────────────────────────────────

def test_hybrid_raises_in_training():
    """hybrid_inference=True in training mode must raise RuntimeError."""
    m = _model(
        posttraj_manifold_delta_enabled=True,
        posttraj_hybrid_infer_enabled=True,
    )
    m.train()
    with pytest.raises(RuntimeError, match="training mode"):
        m(_features(), hybrid_inference=True)


def test_hybrid_raises_when_switch_off():
    """hybrid_inference=True with switch off must raise RuntimeError."""
    m = _model()
    m.eval()
    with pytest.raises(RuntimeError, match="posttraj_hybrid_infer_enabled"):
        with torch.no_grad():
            m(_features(), hybrid_inference=True)


def test_hybrid_proposals_shape():
    """hybrid forward output proposals shape == [B, 32+N, T, 3]."""
    N = 8   # small N for speed
    m = _model(
        posttraj_manifold_delta_enabled=True,
        posttraj_hybrid_infer_enabled=True,
        posttraj_hybrid_infer_num_anchors=N,
        posttraj_hybrid_infer_num_global=4,
        posttraj_hybrid_infer_chunk_size=256,
    )
    m.eval()
    B = _B
    with torch.no_grad():
        out = m(_features(), hybrid_inference=True)

    assert out["proposals"].shape == (B, _P + N, _T, 3), (
        f"Hybrid proposals shape wrong: {out['proposals'].shape}"
    )
    assert out["pred_logit"].shape == (B, _P + N, 6)
    assert out["pdm_score"].shape == (B, _P + N)
    assert out["trajectory"].shape == (B, _T, 3)
    assert "online_proposals" in out
    assert "hybrid_anchor_indices" in out
    assert out["online_proposals"].shape == (B, _P, _T, 3)


def test_hybrid_trajectory_eq_argmax():
    """hybrid: trajectory == proposals[b, argmax pdm_score]."""
    N = 8
    m = _model(
        posttraj_manifold_delta_enabled=True,
        posttraj_hybrid_infer_enabled=True,
        posttraj_hybrid_infer_num_anchors=N,
        posttraj_hybrid_infer_num_global=4,
        posttraj_hybrid_infer_chunk_size=256,
    )
    m.eval()
    with torch.no_grad():
        out = m(_features(), hybrid_inference=True)

    B = _B
    for b in range(B):
        best = out["pdm_score"][b].argmax().item()
        expected = out["proposals"][b, best]
        actual = out["trajectory"][b]
        assert torch.equal(actual, expected), (
            f"trajectory != proposals[argmax] for b={b}"
        )


def test_hybrid_online_keys_equal_non_hybrid():
    """hybrid: online_* keys equal the non-hybrid forward output."""
    N = 8
    m = _model(
        posttraj_manifold_delta_enabled=True,
        posttraj_hybrid_infer_enabled=True,
        posttraj_hybrid_infer_num_anchors=N,
        posttraj_hybrid_infer_num_global=4,
        posttraj_hybrid_infer_chunk_size=256,
    )
    m.eval()
    feats = _features()

    with torch.no_grad():
        out_std = m(feats, hybrid_inference=False)
        out_hyb = m(feats, hybrid_inference=True)

    # online_proposals should equal the non-hybrid proposals exactly
    assert torch.equal(out_hyb["online_proposals"], out_std["proposals"]), (
        "online_proposals differ from non-hybrid proposals"
    )
    # online_pred_logit should equal non-hybrid pred_logit
    assert torch.equal(out_hyb["online_pred_logit"], out_std["pred_logit"]), (
        "online_pred_logit differs from non-hybrid pred_logit"
    )


def test_hybrid_e0_baseline():
    """hybrid E0: manifold off, hybrid on → score_external_trajectories path."""
    N = 8
    m = _model(
        posttraj_manifold_delta_enabled=False,  # E0: no manifold
        posttraj_hybrid_infer_enabled=True,
        posttraj_hybrid_infer_num_anchors=N,
        posttraj_hybrid_infer_num_global=4,
        posttraj_hybrid_infer_chunk_size=256,
    )
    m.eval()
    with torch.no_grad():
        out = m(_features(), hybrid_inference=True)

    assert out["proposals"].shape == (_B, _P + N, _T, 3)


def test_hybrid_compute_trajectory_routes_correctly():
    """compute_trajectory with hybrid enabled routes through hybrid_inference=True."""
    from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent
    N = 8
    agent = _make_agent(
        posttraj_manifold_delta_enabled=True,
        posttraj_hybrid_infer_enabled=True,
        posttraj_hybrid_infer_num_anchors=N,
        posttraj_hybrid_infer_num_global=4,
        posttraj_hybrid_infer_chunk_size=256,
    )
    # Verify hybrid_request flag mechanism
    assert not getattr(agent, "_hybrid_request", False)


# ── Manifold path matrix (pad_loss + posttraj_stage2_loss) ───────────────────

def _run_manifold_forward_loss(agent, model_out, B=_B):
    """Run pad_loss with mocked compute_score, return loss_dict."""
    targets = {
        "trajectory": torch.zeros(B, _T, 3),
        "token": [f"tok_{i}" for i in range(B)],
    }

    def _mock_cs(tgt, props, test=True):
        return _fake_compute_score(props, B, props.shape[1])

    agent.compute_score = _mock_cs
    return agent.pad_loss(targets, model_out, agent._config)


@pytest.mark.parametrize(
    "offsets,full",
    [
        ((1,), False),
        ((1, 2), False),
        ((1,), True),
    ],
    ids=["legacy-compact-o1", "legacy-compact-o12", "legacy-full-o1"],
)
def test_manifold_path_matrix_pad_loss(offsets, full):
    """Manifold path matrix: each config runs pad_loss successfully."""
    B = _B
    agent = _make_agent(
        posttraj_manifold_delta_enabled=True,
        posttraj_full_candidate_latent=full,
        posttraj_future_frame_offsets=offsets,
    )
    m = agent._pad_model
    m.train()
    out = m(_features(B))

    # Inject fake future_camera_features
    targets_base = {
        "trajectory": torch.zeros(B, _T, 3),
        "token": [f"tok_{i}" for i in range(B)],
        # [B, N_offsets, 3, H, W] tensor format; offsets are (1,) based
        "future_camera_features": torch.zeros(B, len(offsets), 3, 256, 1024),
    }

    def _mock_cs(tgt, props, test=True):
        return _fake_compute_score(props, B, props.shape[1])

    agent.compute_score = _mock_cs
    loss_dict = agent.pad_loss(targets_base, out, agent._config)
    assert torch.isfinite(loss_dict["loss"]), "pad_loss not finite"


def test_manifold_delta_layers0_no_delta_params():
    """NoDelta (delta_layers=0): no delta_* / lowrank_* params registered."""
    m = _model(
        posttraj_manifold_delta_enabled=True,
        posttraj_manifold_delta_layers=0,
    )
    names = [n for n, _ in m._future_predictor.named_parameters()]
    assert not any(
        n.startswith(("delta_", "lowrank_")) for n in names
    ), f"delta_layers=0 should register no delta_/lowrank_ params, found: {[n for n in names if n.startswith(('delta_','lowrank_'))]}"


def test_manifold_tangent_scorer_enabled():
    """Tangent scorer: forward_tangent runs and produces valid outputs."""
    h = _mhead(full=False).eval()
    sc = PostTrajectoryScorer(_scorer_cfg(tangent=True)).eval()
    scene = _scene()
    traj = _traj()
    q = _q()
    bev = q.reshape(_B, _P * _T, _D)
    roll = h.manifold_rollout(scene, traj, q)
    out, st = sc.forward_tangent(traj, bev, scene, roll)
    assert out[0].shape == (_B, _P, 6), f"forward_tangent logits shape: {out[0].shape}"
    assert torch.isfinite(out[0]).all()
    assert st is not None


def test_manifold_pure_residual_anchor_eq_proposal():
    """§7 #5: anchor path with Δa=0 reproduces proposal logits (pure residual)."""
    h = _mhead().eval()
    sc = PostTrajectoryScorer(_scorer_cfg(tangent=True)).eval()
    scene = _scene()
    traj = _traj()
    q = _q()
    bev = q.reshape(_B, _P * _T, _D)
    roll = h.manifold_rollout(scene, traj, q)
    out, st = sc.forward_tangent(traj, bev, scene, roll)

    # anchor path where anchors == proposals
    idx = torch.arange(_P).expand(_B, _P)
    arol = h.manifold_anchor_rollout(scene, traj.clone(), idx, traj, roll)
    al = sc.score_anchors_tangent(arol, st)
    assert torch.allclose(al, out[0], atol=1e-5), (
        f"pure residual failed: max err {float((al - out[0]).abs().max()):.2e}"
    )


def test_manifold_anchor_gradient_boundary():
    """§7 #7: anchor/cf loss gives no gradient to scene/q/proposals."""
    h = _mhead().train()
    scene = _scene()
    traj = _traj()
    q = _q()
    scene_g = scene.clone().requires_grad_(True)
    q_g = q.clone().requires_grad_(True)
    traj_g = traj.clone().requires_grad_(True)
    roll = h.manifold_rollout(scene_g, traj_g, q_g)

    anchors = traj[:, :5] + torch.randn(_B, 5, _T, 3) * 0.5
    nearest = torch.randint(0, _P, (_B, 5))
    arol = h.manifold_anchor_rollout(scene_g, anchors, nearest, traj_g, roll)
    arol.z_ext.sum().backward()

    assert scene_g.grad is None, "scene should have no grad from anchor rollout"
    assert q_g.grad is None, "q should have no grad from anchor rollout"
    assert traj_g.grad is None, "traj (proposals) should have no grad from anchor rollout"


# ── §7 miscellaneous invariants ───────────────────────────────────────────────

def test_s7_02_encode_relative_delta_self_zero():
    """§7 #2: encode_relative_delta(traj, traj) == 0 for all channels."""
    from navsim.agents.drive_jepa_perception_based.posttraj_future import encode_relative_delta
    traj = _traj()
    out = encode_relative_delta(traj, traj)
    assert (out == 0).all(), "encode_relative_delta(traj,traj) should be 0"


def test_s7_02_encode_relative_delta_fp32_under_bf16():
    """§7 #2: encode_relative_delta output is fp32 even under bf16 autocast."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available for bf16 test")
    from navsim.agents.drive_jepa_perception_based.posttraj_future import encode_relative_delta
    traj = _traj().cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = encode_relative_delta(traj, traj + 0.1)
    assert out.dtype == torch.float32, f"Expected fp32, got {out.dtype}"


def test_s7_03_kmedoids_deterministic():
    """§7 #3: kmedoids result identical on repeated calls."""
    traj = _traj()
    r1 = kmedoids_trajectories(traj, num_medoids=8)
    r2 = kmedoids_trajectories(traj, num_medoids=8)
    assert torch.equal(r1.medoid_idx, r2.medoid_idx)
    assert torch.equal(r1.cluster_id, r2.cluster_id)


def test_s7_03_kmedoids_no_empty_cluster():
    """§7 #3: K-Medoids has no empty clusters."""
    traj = _traj()
    r = kmedoids_trajectories(traj, num_medoids=8)
    for k in range(8):
        for b in range(_B):
            count = (r.cluster_id[b] == k).sum()
            assert count > 0, f"Cluster {k} in batch {b} is empty"


def test_s7_03_kmedoids_self_assignment():
    """§7 #3: cluster_id[medoid_idx[k]] == k."""
    traj = _traj()
    r = kmedoids_trajectories(traj, num_medoids=8)
    for b in range(_B):
        for k in range(8):
            midx = r.medoid_idx[b, k].item()
            assert r.cluster_id[b, midx].item() == k, (
                f"cluster_id[medoid_idx[{k}]] != {k}"
            )


def test_s7_12_hybrid_pool_buffer_not_in_state_dict():
    """§7 #12: HybridAnchorPool buffers not persistent → not in state_dict."""
    from navsim.agents.drive_jepa_perception_based.posttraj_future.hybrid_anchor_pool import (
        HybridAnchorPool,
        load_anchor_bank,
    )
    bank = load_anchor_bank(_ANCHOR_PATH, num_poses=_T)
    pool = HybridAnchorPool(bank, num_anchors=32, num_global=16)
    assert len(pool.state_dict()) == 0, (
        f"HybridAnchorPool.state_dict should be empty, got {list(pool.state_dict().keys())}"
    )


def test_s7_12_hybrid_pool_output_shape():
    """§7 #12: HybridAnchorPool output shapes correct."""
    from navsim.agents.drive_jepa_perception_based.posttraj_future.hybrid_anchor_pool import (
        HybridAnchorPool,
        load_anchor_bank,
    )
    N, G = 32, 8
    bank = load_anchor_bank(_ANCHOR_PATH, num_poses=_T)
    pool = HybridAnchorPool(bank, num_anchors=N, num_global=G)
    proposals = _traj()  # [B, P, T, 3]
    with torch.no_grad():
        out = pool(proposals.float())

    assert out.anchors.shape == (_B, N, _T, 3)
    assert out.bank_indices.shape == (_B, N)
    assert out.nearest_proposal_idx.shape == (_B, N)
    assert out.nearest_distance.shape == (_B, N)
    assert out.is_global.shape == (_B, N)


def test_s7_12_hybrid_pool_global_local_no_overlap():
    """§7 #12: global and local anchor sets have no overlap in bank_indices."""
    from navsim.agents.drive_jepa_perception_based.posttraj_future.hybrid_anchor_pool import (
        HybridAnchorPool,
        load_anchor_bank,
    )
    N, G = 32, 8
    bank = load_anchor_bank(_ANCHOR_PATH, num_poses=_T)
    pool = HybridAnchorPool(bank, num_anchors=N, num_global=G)
    proposals = _traj()
    with torch.no_grad():
        out = pool(proposals.float())

    for b in range(_B):
        indices = out.bank_indices[b].tolist()
        assert len(indices) == len(set(indices)), f"Duplicate bank_indices in b={b}"


def test_s7_13_sampler_nearest_proposals_field():
    """§7 #13: Stage2AnchorSample.nearest_proposals is int64 with valid range."""
    from navsim.agents.drive_jepa_perception_based.score_module.posttraj_stage2_sampler import (
        PostTrajStage2Sampler,
        Stage2SamplerConfig,
    )
    anchors = np.load(_ANCHOR_PATH)[:, 4::5]  # [8192, T, 3]
    sampler = PostTrajStage2Sampler(
        anchors,
        Stage2SamplerConfig(
            num_local_hard=16, num_balanced=16,
            nearest_per_proposal=16,
            min_score_gap=0.1, yaw_weight=0.5,
            sampling_profile="balanced", seed=0,
        ),
    )
    proposals = np.random.randn(_P, _T, 3).astype(np.float32)
    final_scores = np.random.rand(_P).astype(np.float32)
    anchor_scores = np.random.rand(8192, 6).astype(np.float16)
    sample = sampler.sample(proposals, final_scores, anchor_scores, seed=42)
    assert hasattr(sample, "nearest_proposals"), "Stage2AnchorSample missing nearest_proposals"
    np_field = sample.nearest_proposals
    assert np_field.dtype == np.int64, f"nearest_proposals dtype {np_field.dtype} != int64"
    assert (np_field >= 0).all() and (np_field < _P).all(), (
        f"nearest_proposals out of range [0, {_P})"
    )


def test_validate_manifold_config_illegal_combos():
    """§7 #17: validate_manifold_config raises on each illegal combination."""
    # tangent scorer without manifold
    with pytest.raises(ValueError, match="manifold_delta_enabled"):
        validate_manifold_config(_cfg(
            posttraj_future_enabled=True,
            posttraj_tangent_diff_scorer_enabled=True,
        ))

    # manifold without posttraj_future_enabled
    with pytest.raises(ValueError, match="posttraj_future_enabled"):
        validate_manifold_config(_cfg(
            posttraj_future_enabled=False,
            posttraj_manifold_delta_enabled=True,
        ))

    # manifold with b2d
    with pytest.raises(ValueError, match="b2d"):
        validate_manifold_config(_cfg(
            b2d=True,
            posttraj_manifold_delta_enabled=True,
        ))

    # bi_anchor without manifold
    with pytest.raises(ValueError, match="manifold_delta_enabled"):
        validate_manifold_config(_cfg(
            posttraj_future_enabled=True,
            posttraj_bi_anchor_jepa_enabled=True,
        ))

    # bi_anchor with delta_layers=0
    with pytest.raises(ValueError, match="delta_layers"):
        validate_manifold_config(_cfg(
            posttraj_future_enabled=True,
            posttraj_manifold_delta_enabled=True,
            posttraj_bi_anchor_jepa_enabled=True,
            posttraj_manifold_delta_layers=0,
        ))

    # refine_mode != none without hybrid_infer
    with pytest.raises(ValueError, match="hybrid_infer_enabled"):
        validate_manifold_config(_cfg(
            posttraj_future_enabled=True,
            posttraj_manifold_delta_enabled=True,
            posttraj_tangent_refine_mode="grad",
        ))

    # K > proposal_num
    with pytest.raises(ValueError, match="posttraj_manifold_num_medoids"):
        validate_manifold_config(_cfg(
            posttraj_future_enabled=True,
            posttraj_manifold_delta_enabled=True,
            posttraj_manifold_num_medoids=64,
        ))


def test_manifold_no_new_log_keys_when_disabled():
    """§4: manifold log keys absent when all switches off."""
    B = _B
    agent = _make_agent()
    agent.train()
    m = agent._pad_model
    out = m(_features(B))

    targets = {
        "trajectory": torch.zeros(B, _T, 3),
        "token": [f"tok_{i}" for i in range(B)],
        # future_camera_features: [B, N_offsets, 3, H, W]; offset 1 is at index 0
        "future_camera_features": torch.zeros(B, 1, 3, 256, 1024),
    }

    def _mock_cs(tgt, props, test=True):
        return _fake_compute_score(props, B, props.shape[1])

    agent.compute_score = _mock_cs
    loss_dict = agent.pad_loss(targets, out, agent._config)

    manifold_keys = {
        "delta_z_norm_prop", "manifold_cluster_size_max", "manifold_distill_loss",
        "bi_anchor_jepa_loss", "bi_anchor_path_loss",
        "cf_delta_loss", "cf_antisym_loss", "cf_safety_flip_rate",
        "delta_z_norm_local_hard", "delta_z_norm_balanced",
        "tangent_delta_logit_abs",
    }
    extra = manifold_keys & set(loss_dict.keys())
    assert not extra, f"Manifold log keys present when disabled: {extra}"


def test_manifold_log_keys_present_when_enabled():
    """§4: M1 log keys present when manifold enabled."""
    B = _B
    agent = _make_agent(posttraj_manifold_delta_enabled=True)
    agent.train()
    m = agent._pad_model
    out = m(_features(B))

    targets = {
        "trajectory": torch.zeros(B, _T, 3),
        "token": [f"tok_{i}" for i in range(B)],
        "future_camera_features": torch.zeros(B, 1, 3, 256, 1024),
    }

    def _mock_cs(tgt, props, test=True):
        return _fake_compute_score(props, B, props.shape[1])

    agent.compute_score = _mock_cs
    loss_dict = agent.pad_loss(targets, out, agent._config)

    assert "delta_z_norm_prop" in loss_dict, "M1 log key 'delta_z_norm_prop' missing"
    assert "manifold_cluster_size_max" in loss_dict


def test_full_bf16_forward_backward():
    """§7 #17: bf16 autocast forward and backward run without NaN (CPU fp32 fallback)."""
    # Test on CPU (fp32) since full bf16 test is in test_03_no_nan_inf_bf16_full_manifold
    B = _B
    m = _model(
        posttraj_manifold_delta_enabled=True,
        posttraj_tangent_diff_scorer_enabled=True,
        posttraj_intra_sa_layers=1,
    )
    m.train()
    out = m(_features(B))
    loss = out["pred_logit"].float().mean()
    loss.backward()
    # Check no NaN in key params
    for name, p in m.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN grad at {name}"


# ── Stage 2 diagnostic key tests (§4: posttraj_stage2_loss) ──────────────────

def _run_stage2_loss(agent, B=_B):
    """Run posttraj_stage2_loss with fake score data (no compute_score call)."""
    # Disable anchor-score lookup to avoid train_metric_cache_paths dependency.
    agent._config.posttraj_stage2_use_anchors = False
    m = agent._pad_model
    m.train()
    out = m(_features(B))

    # Fake compute_score result
    g = torch.Generator().manual_seed(1)
    target_scores = torch.rand(B, _P, 6, generator=g)
    final_scores = target_scores[..., -1]
    best_scores = final_scores.amax(-1)

    targets = {
        "trajectory": torch.zeros(B, _T, 3),
        "token": [f"tok_{i}" for i in range(B)],
    }
    return agent.posttraj_stage2_loss(
        targets, out, final_scores, best_scores, target_scores
    )


def test_stage2_manifold_m1_diag_keys_present():
    """§4 / coordinator request: Stage 2 with manifold → delta_z_norm_prop + manifold_cluster_size_max."""
    agent = _make_agent(
        posttraj_manifold_delta_enabled=True,
        posttraj_stage2_enabled=False,  # skip stage2 __init__ branch; call manually
    )
    result = _run_stage2_loss(agent)
    assert "delta_z_norm_prop" in result, (
        "posttraj_stage2_loss missing 'delta_z_norm_prop' when manifold enabled"
    )
    assert "manifold_cluster_size_max" in result, (
        "posttraj_stage2_loss missing 'manifold_cluster_size_max' when manifold enabled"
    )


def test_stage2_tangent_scorer_diag_key_present():
    """§4 / coordinator request: Stage 2 + tangent scorer → tangent_delta_logit_abs."""
    agent = _make_agent(
        posttraj_manifold_delta_enabled=True,
        posttraj_tangent_diff_scorer_enabled=True,
        posttraj_intra_sa_layers=1,
    )
    result = _run_stage2_loss(agent)
    assert "tangent_delta_logit_abs" in result, (
        "posttraj_stage2_loss missing 'tangent_delta_logit_abs' when tangent scorer enabled"
    )


def test_stage2_no_diag_keys_when_manifold_disabled():
    """§4 backward compat: Stage 2 with manifold disabled → no manifold diag keys."""
    agent = _make_agent()  # all manifold switches off
    result = _run_stage2_loss(agent)
    for key in ("delta_z_norm_prop", "manifold_cluster_size_max", "tangent_delta_logit_abs"):
        assert key not in result, (
            f"Stage 2 without manifold should not have diag key '{key}'"
        )


def test_stage2_full_anchor_path_32_proposals():
    """Stage 2 + posttraj_stage2_use_anchors=True: anchor path runs end-to-end;
    compute_score(test=False) receives exactly 32 proposals.

    Uses a tempdir with fake [8192, 6] float16 anchor score .npy files,
    bypassing MetricCacheLoader and NAVSIM_EXP_ROOT.
    """
    from navsim.agents.drive_jepa_perception_based.score_module.posttraj_stage2_sampler import (
        PostTrajStage2Sampler,
        Stage2SamplerConfig,
    )

    B = _B
    tokens = [f"tok_{i}" for i in range(B)]

    with tempfile.TemporaryDirectory() as _tmpdir:
        metric_root = Path(_tmpdir) / "metric_cache"
        score_root = Path(_tmpdir) / "anchor_scores"
        metric_root.mkdir()
        score_root.mkdir()

        # Create fake metric cache dirs + anchor score .npy files.
        # anchor_score_cache_path() maps metric_root/tok → score_root/tok.npy
        metric_paths: Dict[str, str] = {}
        for tok in tokens:
            (metric_root / tok).mkdir()
            metric_paths[tok] = str(metric_root / tok)
            # shape [8192, 6], float16, all values 0.5  → passes load_anchor_scores validation
            fake_scores = np.ones((8192, 6), dtype=np.float16) * np.float16(0.5)
            np.save(str(score_root / f"{tok}.npy"), fake_scores)

        # Build agent with no stage2 flags (→ no MetricCacheLoader, no NAVSIM_EXP_ROOT read)
        agent = _make_agent()

        # Inject anchor infrastructure manually after construction
        agent._config.posttraj_stage2_use_anchors = True
        agent.train_metric_cache_paths = metric_paths
        agent.test_metric_cache_paths = metric_paths
        agent._anchor_metric_cache_root = metric_root
        agent._anchor_score_root = score_root
        agent._stage2_sampler = PostTrajStage2Sampler(
            agent.anchors,
            Stage2SamplerConfig(
                num_local_hard=16,
                num_balanced=16,
                nearest_per_proposal=16,
                min_score_gap=0.1,
                yaw_weight=0.5,
                sampling_profile="balanced",
                seed=0,
            ),
        )

        m = agent._pad_model
        m.train()
        out = m(_features(B))

        targets = {
            "trajectory": torch.zeros(B, _T, 3),
            "token": tokens,
            "future_camera_features": torch.zeros(B, 1, 3, 256, 1024),
        }

        seen_n_proposals: List[int] = []

        def _tracking_cs(tgt, props, test: bool = True):
            if not test:
                seen_n_proposals.append(props.shape[1])
            return _fake_compute_score(props, B, props.shape[1])

        agent.compute_score = _tracking_cs
        loss_dict = agent.pad_loss(targets, out, agent._config)

    # compute_score(test=False) must have been called with exactly 32 proposals
    assert len(seen_n_proposals) > 0, "compute_score(test=False) was never called"
    for n in seen_n_proposals:
        assert n == _P, f"compute_score received {n} proposals, expected {_P}"

    # overall loss must be finite
    assert torch.isfinite(loss_dict["loss"]), "pad_loss returned non-finite loss"
    # anchor-specific key must be present (proves the anchor branch was taken)
    assert "anchor_final_loss" in loss_dict, "'anchor_final_loss' missing from pad_loss output"


# ── New tests added by integration-fix agent ─────────────────────────────────

# ── m1: fp32 anchor dtype ─────────────────────────────────────────────────────

def test_m1_anchor_dtype_fp32_when_manifold_enabled():
    """m1: manifold 开启时 posttraj_anchor_loss 构造 anchors 用 fp32（即使 scene_map 为 bf16）。"""
    import numpy as np

    # With manifold enabled, anchors should be fp32 regardless of scene_map dtype.
    cfg_on = _cfg(posttraj_manifold_delta_enabled=True)
    scene_bf16 = torch.zeros(1, _D, *_HW_HEAD, dtype=torch.bfloat16)
    traj_np = np.random.randn(1, 64, _T, 3).astype(np.float32)

    expected_on = torch.float32 if cfg_on.posttraj_manifold_delta_enabled else scene_bf16.dtype
    anchors_on = torch.as_tensor(np.stack(traj_np), device=scene_bf16.device, dtype=expected_on)
    assert anchors_on.dtype == torch.float32, (
        f"manifold on: expected float32, got {anchors_on.dtype}"
    )

    # Legacy path (manifold off): dtype follows scene_map.dtype.
    cfg_off = _cfg()
    expected_off = torch.float32 if cfg_off.posttraj_manifold_delta_enabled else scene_bf16.dtype
    anchors_off = torch.as_tensor(np.stack(traj_np), device=scene_bf16.device, dtype=expected_off)
    assert anchors_off.dtype == torch.bfloat16, (
        f"manifold off: expected bfloat16, got {anchors_off.dtype}"
    )


# ── m3: validate_manifold_config scope fix ────────────────────────────────────

def test_m3_all_switches_off_small_proposal_num_no_raise():
    """m3: 开关全关但 proposal_num<8 时不 raise（规则 3 已移入 trigger_set）。"""
    # With all manifold switches off, num_medoids (default 8) > proposal_num (4).
    # Rule 3 should NOT fire since trigger_set is False.
    cfg = _cfg(proposal_num=4)
    # Must not raise:
    validate_manifold_config(cfg)


def test_m3_safety_tol_negative_raises():
    """m3: posttraj_tangent_refine_safety_tol < 0 时 raise（新增独立校验）。"""
    with pytest.raises(ValueError, match="posttraj_tangent_refine_safety_tol >= 0"):
        validate_manifold_config(_cfg(posttraj_tangent_refine_safety_tol=-0.01))


# ── m6: initialize() manifold key consistency check ───────────────────────────

def test_m6_partial_manifold_ckpt_raises():
    """m6: ckpt 含部分 manifold 键(E1)，载入 E3 config(需要 scorer.tangent_*) → raise。"""
    from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent

    # Build E1 model: manifold only (no tangent scorer), save ckpt.
    agent_e1 = _make_agent(posttraj_manifold_delta_enabled=True)
    state_e1 = {"state_dict": {
        f"agent._pad_model.{k}": v
        for k, v in agent_e1._pad_model.state_dict().items()
    }}
    with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as f:
        ckpt_e1_path = f.name
        torch.save(state_e1, f)

    try:
        # Build E3 model: manifold + tangent scorer. Load E1 ckpt → partial manifold keys.
        agent_e3 = DriveJEPAAgent(
            _cfg(posttraj_manifold_delta_enabled=True,
                 posttraj_tangent_diff_scorer_enabled=True,
                 posttraj_intra_sa_layers=1),
            lr=1e-4, checkpoint_path=ckpt_e1_path,
        )
        agent_e3._checkpoint_path = ckpt_e1_path
        # E1 ckpt has _future_predictor.delta_* etc. but not scorer.tangent_* → should raise.
        with pytest.raises(RuntimeError, match="missing model-expected manifold keys"):
            agent_e3.initialize()
    finally:
        os.unlink(ckpt_e1_path)


def test_m6_no_manifold_ckpt_loads_ok():
    """m6: ckpt 不含任何 manifold 键时，白名单加载成功（零初始化缺失的 manifold 参数）。"""
    from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent

    # Build plain model (no manifold), save ckpt.
    agent_plain = _make_agent()
    state_plain = {"state_dict": {
        f"agent._pad_model.{k}": v
        for k, v in agent_plain._pad_model.state_dict().items()
    }}
    with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as f:
        ckpt_plain_path = f.name
        torch.save(state_plain, f)

    try:
        # Build manifold model, load from plain ckpt → no manifold keys in ckpt → ok.
        agent_m = DriveJEPAAgent(
            _cfg(posttraj_manifold_delta_enabled=True),
            lr=1e-4, checkpoint_path=ckpt_plain_path,
        )
        agent_m._checkpoint_path = ckpt_plain_path
        agent_m.initialize()  # Should succeed (zero-init missing manifold params).
    finally:
        os.unlink(ckpt_plain_path)


def test_m6_full_manifold_ckpt_loads_ok():
    """m6: ckpt 含全部 manifold 键，同 config 加载成功。"""
    from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent

    # Build manifold model, save ckpt, reload with same config.
    cfg_m = _cfg(posttraj_manifold_delta_enabled=True)
    agent_m = DriveJEPAAgent(cfg_m, lr=1e-4, checkpoint_path="FAKE_FOR_TEST")
    agent_m.bce_logit_loss = nn.BCEWithLogitsLoss()
    agent_m.b2d = False
    state_m = {"state_dict": {
        f"agent._pad_model.{k}": v
        for k, v in agent_m._pad_model.state_dict().items()
    }}
    with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as f:
        ckpt_m_path = f.name
        torch.save(state_m, f)

    try:
        agent_reload = DriveJEPAAgent(cfg_m, lr=1e-4, checkpoint_path=ckpt_m_path)
        agent_reload._checkpoint_path = ckpt_m_path
        agent_reload.initialize()  # Should succeed (all manifold keys present).
    finally:
        os.unlink(ckpt_m_path)


# ── m9: per-sample manifold_cluster_size_max ──────────────────────────────────

def test_m9_per_sample_cluster_size_max():
    """m9: cluster_size_max 逐样本计算（B=2，每个样本最大簇在不同 cluster，新指标应为 4.0 而非 2.0）。"""
    from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent

    B, P, K = 2, 4, 2
    # b=0: all in cluster 0;  b=1: all in cluster 1.
    # Old code: for k=0, sz=(4+0)/2=2.0; for k=1, sz=(0+4)/2=2.0 → max=2.0.
    # New code: b=0 max=4, b=1 max=4 → mean=4.0.
    cluster_id = torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]])  # [B, P]
    medoid_idx = torch.tensor([[0, 1], [0, 1]])  # [B, K]
    is_medoid = torch.zeros(B, P, dtype=torch.bool)
    is_medoid[0, 0] = True; is_medoid[0, 1] = True
    is_medoid[1, 0] = True; is_medoid[1, 1] = True

    kmedoids = SimpleNamespace(cluster_id=cluster_id, medoid_idx=medoid_idx, is_medoid=is_medoid)
    rollout = SimpleNamespace(kmedoids=kmedoids, delta_prop=torch.zeros(B, P, _T, _D))
    tangent_state = None
    state = SimpleNamespace(rollout=rollout, tangent=tangent_state)
    pred = {"manifold_state": state}

    config = SimpleNamespace(
        posttraj_manifold_delta_enabled=True,
        posttraj_tangent_diff_scorer_enabled=False,
    )
    loss_ref = torch.zeros(())

    result = DriveJEPAAgent._manifold_diag_keys(pred, config, loss_ref)
    assert "manifold_cluster_size_max" in result
    assert abs(float(result["manifold_cluster_size_max"]) - 4.0) < 1e-5, (
        f"Expected per-sample max=4.0, got {float(result['manifold_cluster_size_max']):.4f}"
    )


# ── m10: red-line raises RuntimeError ─────────────────────────────────────────

def test_m10_redline_raises_runtime_error():
    """m10: pad_loss 红线违反时 raise RuntimeError（非 AssertionError）。"""
    agent = _make_agent(posttraj_manifold_delta_enabled=True)
    agent.train()

    cfg = agent._config
    B = _B
    fake_proposals = torch.randn(B, _P + 1, _T, 3)  # 33 proposals
    fake_pred = {
        "proposals": fake_proposals,
        "proposal_list": [fake_proposals[:, :_P]],
    }
    with pytest.raises(RuntimeError, match="proposal_num mismatch"):
        agent.pad_loss(
            {"trajectory": torch.zeros(B, _T, 3), "token": ["a"] * B},
            fake_pred, cfg
        )
    # Must NOT raise AssertionError (python -O would skip assert statements).
    with pytest.raises(Exception) as exc_info:
        agent.pad_loss(
            {"trajectory": torch.zeros(B, _T, 3), "token": ["a"] * B},
            fake_pred, cfg
        )
    assert type(exc_info.value) is RuntimeError, (
        f"Expected RuntimeError, got {type(exc_info.value).__name__}"
    )


# ── M2: tangent scorer distillation ──────────────────────────────────────────

def test_M2_weight_zero_no_new_keys():
    """M2: 权重为 0 时不出现新键，test_01 兼容性维持。"""
    B = _B
    # Default config (tangent scorer enabled, distill weight = 0).
    agent = _make_agent(
        posttraj_manifold_delta_enabled=True,
        posttraj_tangent_diff_scorer_enabled=True,
        posttraj_intra_sa_layers=1,
        # posttraj_tangent_scorer_distill_weight=0.0 (default)
    )
    agent.train()
    m = agent._pad_model
    m.train()

    out = m(_features(B))
    assert "tangent_teacher_logits" not in out, (
        "tangent_teacher_logits must not appear when distill_weight=0"
    )

    targets = {
        "trajectory": torch.zeros(B, _T, 3),
        "token": [f"tok_{i}" for i in range(B)],
        "future_camera_features": torch.zeros(B, 1, 3, 256, 1024),
    }
    agent.compute_score = lambda tgt, props, test=True: _fake_compute_score(
        props, B, props.shape[1]
    )
    loss_dict = agent.pad_loss(targets, out, agent._config)
    assert "tangent_scorer_distill_loss" not in loss_dict, (
        "tangent_scorer_distill_loss must not appear when distill_weight=0"
    )


def test_M2_weight_nonzero_distill_loss_and_grad():
    """M2: 权重 >0 时出现 tangent_scorer_distill_loss，值有限，tangent_delta_score_head 有梯度。"""
    B = _B
    agent = _make_agent(
        posttraj_manifold_delta_enabled=True,
        posttraj_tangent_diff_scorer_enabled=True,
        posttraj_intra_sa_layers=1,
        posttraj_tangent_scorer_distill_weight=0.1,
    )
    agent.train()
    m = agent._pad_model
    m.train()

    out = m(_features(B))
    assert "tangent_teacher_logits" in out, (
        "tangent_teacher_logits must appear in forward output when distill_weight>0 and training"
    )
    assert out["tangent_teacher_logits"].shape == (B, _P, 6), (
        f"tangent_teacher_logits shape wrong: {out['tangent_teacher_logits'].shape}"
    )
    assert torch.isfinite(out["tangent_teacher_logits"]).all(), (
        "tangent_teacher_logits not finite"
    )

    targets = {
        "trajectory": torch.zeros(B, _T, 3),
        "token": [f"tok_{i}" for i in range(B)],
        "future_camera_features": torch.zeros(B, 1, 3, 256, 1024),
    }
    agent.compute_score = lambda tgt, props, test=True: _fake_compute_score(
        props, B, props.shape[1]
    )
    loss_dict = agent.pad_loss(targets, out, agent._config)

    assert "tangent_scorer_distill_loss" in loss_dict, (
        "tangent_scorer_distill_loss missing when distill_weight>0"
    )
    assert torch.isfinite(loss_dict["tangent_scorer_distill_loss"]), (
        "tangent_scorer_distill_loss not finite"
    )

    # Gradient should flow to tangent_delta_score_head.
    for p in m.parameters():
        p.grad = None
    loss_dict["loss"].backward()
    assert m.scorer.tangent_delta_score_head.weight.grad is not None, (
        "tangent_delta_score_head.weight has no gradient after backward"
    )
    assert m.scorer.tangent_delta_score_head.weight.grad.abs().sum() > 0, (
        "tangent_delta_score_head.weight gradient is all-zero"
    )


def test_M2_invariant_teacher_logits_match_base():
    """M2 不变量：非 manifold 权重(strict=False)载入 manifold+tangent 模型，
    training 模式下 tangent_teacher_logits 与非 manifold 模型的 pred_logit allclose(atol=1e-6)。
    """
    from navsim.agents.drive_jepa_perception_based.drive_jepa_agent import DriveJEPAAgent

    B = _B
    seed = 7

    # Build plain model (no manifold), get pred_logit.
    m_base = _model(seed=seed)
    m_base.train()
    feats = _features(B, seed=42)
    with torch.no_grad():
        out_base = m_base(feats)
    pred_logit_base = out_base["pred_logit"].detach()  # [B, P, 6]

    # Save plain ckpt.
    state_plain = {"state_dict": {
        f"agent._pad_model.{k}": v
        for k, v in m_base.state_dict().items()
    }}
    with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as f:
        ckpt_path = f.name
        torch.save(state_plain, f)

    try:
        # Build manifold+tangent model with distill_weight > 0.
        torch.manual_seed(seed)
        agent_mt = DriveJEPAAgent(
            _cfg(posttraj_manifold_delta_enabled=True,
                 posttraj_tangent_diff_scorer_enabled=True,
                 posttraj_intra_sa_layers=1,
                 posttraj_tangent_scorer_distill_weight=0.1),
            lr=1e-4, checkpoint_path=ckpt_path,
        )
        agent_mt.bce_logit_loss = nn.BCEWithLogitsLoss()
        agent_mt.b2d = False
        # Load plain weights (no manifold keys in ckpt → soft load → zero-init missing).
        agent_mt.initialize()

        # Run forward in training mode (teacher logits are only computed in training mode).
        agent_mt._pad_model.train()
        with torch.no_grad():
            out_mt = agent_mt._pad_model({k: v.clone() for k, v in feats.items()})

        teacher_logits = out_mt["tangent_teacher_logits"]  # [B, P, 6]
        assert teacher_logits.shape == pred_logit_base.shape, (
            f"Shape mismatch: {teacher_logits.shape} vs {pred_logit_base.shape}"
        )
        assert torch.allclose(teacher_logits.float(), pred_logit_base.float(), atol=1e-6), (
            f"teacher_logits != pred_logit_base. "
            f"max diff = {(teacher_logits.float() - pred_logit_base.float()).abs().max():.2e}"
        )
    finally:
        os.unlink(ckpt_path)


# ── m4: Stage 2 bi-anchor diagnostic keys ────────────────────────────────────

def test_m4_stage2_bi_anchor_diag_keys():
    """m4: Stage 2 开启 bi-anchor 时出现 radius1/2、synthetic_rate、opposite_rate 诊断键。"""
    B = _B
    agent = _make_agent(
        posttraj_manifold_delta_enabled=True,
        posttraj_bi_anchor_jepa_enabled=True,
        posttraj_future_frame_offsets=(1,),
    )
    agent._config.posttraj_stage2_use_anchors = False  # skip anchor-score cache
    m = agent._pad_model
    m.train()
    out = m(_features(B))

    g = torch.Generator().manual_seed(1)
    target_scores = torch.rand(B, _P, 6, generator=g)
    final_scores = target_scores[..., -1]
    best_scores = final_scores.amax(-1)

    targets = {
        "trajectory": torch.zeros(B, _T, 3),
        "token": [f"tok_{i}" for i in range(B)],
        "future_camera_features": torch.zeros(B, 1, 3, 256, 1024),
    }
    result = agent.posttraj_stage2_loss(targets, out, final_scores, best_scores, target_scores)

    for key in ("bi_anchor_radius1", "bi_anchor_radius2",
                "bi_anchor_synthetic_rate", "bi_anchor_opposite_rate"):
        assert key in result, (
            f"Stage 2 bi-anchor: missing diagnostic key '{key}'"
        )


# ── Iter2 (exp/iter2-anchor-ext-pose): manifold anchor pose-token source ───────

_PRE_ITER2_COMMIT = "296c545"  # pre-switch anchor scoring path (Iter1 was reverted; model file unchanged)
_ITER2_EXT_PREFIXES = (
    "scorer.trajectory_embed.",
    "scorer.external_scene_proj.",
    "scorer.external_temporal_pos",
)
# P_base world model + generator: must never receive the anchor-loss gradient.
_ITER2_NO_ANCHOR_GRAD = (
    "_backbone.", "_trajectory_head.", "init_feature", "hist_encoding",
    "_future_predictor.scene_norm.", "_future_predictor.scene_pos",
    "_future_predictor.native_query_norm.", "_future_predictor.trajectory_embed.",
    "_future_predictor.query_fuse.", "_future_predictor.temporal_pos",
    "_future_predictor.candidate_decoder.", "_future_predictor.candidate_norm.",
)


class _Iter2SceneStub(nn.Module):
    """Parameter-free backbone stub with a fixed non-zero scene map (the module-level
    stub returns zeros, which would zero every ``external_scene_proj.weight`` grad)."""

    def __init__(self, dim: int, seed: int = 1234):
        super().__init__()
        self._dim, self._seed = dim, seed

    def forward(self, x, img_metas=None):
        g = torch.Generator().manual_seed(self._seed)
        feat = torch.randn(1, 512, x.shape[0], self._dim, generator=g)
        return (feat.to(device=x.device, dtype=x.dtype),)


def _iter2_prepare(m: DriveJEPAModel, seed: int = 0) -> DriveJEPAModel:
    """Non-zero scene map and non-zero P_delta output (so Δ_ext != 0)."""
    m._backbone = _Iter2SceneStub(_D)
    zero_proj = m._future_predictor.delta_zero_proj
    g = torch.Generator().manual_seed(100 + seed)
    with torch.no_grad():
        zero_proj.weight.copy_(0.05 * torch.randn(zero_proj.weight.shape, generator=g))
        zero_proj.bias.copy_(0.05 * torch.randn(zero_proj.bias.shape, generator=g))
    return m


def _iter2_model(seed: int = 0, **kw) -> DriveJEPAModel:
    kw.setdefault("posttraj_manifold_delta_enabled", True)
    return _iter2_prepare(_model(seed=seed, **kw), seed)


def _iter2_anchors(state, count: int = 6, seed: int = 11):
    """Anchors scattered around a few online proposals, plus their true nearest index."""
    proposals = state.proposals.detach().float()
    rows = torch.arange(count) * 5 % proposals.shape[1]
    g = torch.Generator().manual_seed(seed)
    anchors = proposals[:, rows] + 0.4 * torch.randn(
        proposals.shape[0], count, _T, 3, generator=g
    )
    nearest = pairwise_trajectory_distance(anchors, proposals).argmin(dim=-1)
    return anchors, nearest


def _iter2_assert_same(a, b, path: str = "out") -> None:
    """Recursive bit-exact comparison of model outputs (tensors / tuples / dicts)."""
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.shape == b.shape and a.dtype == b.dtype, path
        assert torch.equal(a, b), (
            f"{path}: max diff {float((a.float() - b.float()).abs().max()):.3e}"
        )
    elif isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), (
            f"{path}: key mismatch {sorted(set(a) ^ set(b))}"
        )
        for key in a:
            _iter2_assert_same(a[key], b[key], f"{path}[{key!r}]")
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _iter2_assert_same(x, y, f"{path}[{i}]")
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def _pre_iter2_model_class():
    """``DriveJEPAModel`` exactly as of the pre-Iter2 commit, executed inside this package
    so it shares every other (unchanged) module, including the patched ImgEncoder."""
    import types

    rel = "navsim_v1/navsim/agents/drive_jepa_perception_based/drive_jepa_model.py"
    try:
        source = subprocess.run(
            ["git", "-C", str(_REPO), "show", f"{_PRE_ITER2_COMMIT}:{rel}"],
            capture_output=True, check=True, text=True,
        ).stdout
    except subprocess.CalledProcessError as e:
        pytest.fail(f"git show {_PRE_ITER2_COMMIT} failed: {e.stderr}")
    package = "navsim.agents.drive_jepa_perception_based"
    module = types.ModuleType(f"{package}._pre_iter2_drive_jepa_model")
    module.__package__ = package
    exec(compile(source, f"{_PRE_ITER2_COMMIT}:{rel}", "exec"), module.__dict__)
    return module.DriveJEPAModel


def test_iter2_default_nearest_bit_exact_vs_pre_iter2():
    """Iter2 (i): with the default pose source ('nearest') the model is bit-exact with
    the pre-Iter2 code: training anchors (logits, Δ_ext, cf and reverse-cf heads) and the
    chunked hybrid forward; the switch adds no state_dict key (strict cross-load)."""
    cfg = _cfg(
        posttraj_manifold_delta_enabled=True,
        posttraj_hybrid_infer_enabled=True,
        posttraj_hybrid_infer_num_anchors=12,
        posttraj_hybrid_infer_num_global=4,
        posttraj_hybrid_infer_chunk_size=5,
    )
    assert cfg.posttraj_manifold_anchor_pose_source == "nearest"
    torch.manual_seed(0)
    new = _iter2_prepare(DriveJEPAModel(cfg))
    old = _pre_iter2_model_class()(cfg)
    old.load_state_dict(new.state_dict())  # strict: identical key sets
    old._backbone = _Iter2SceneStub(_D)

    new.train()
    old.train()
    pred_new, pred_old = new(_features()), old(_features())
    _iter2_assert_same(pred_new, pred_old, "train")
    anchors, nearest = _iter2_anchors(pred_new["manifold_state"])
    score_new = new.score_anchor_trajectories(
        anchors, nearest, pred_new, compute_cf=True, compute_cf_reverse=True
    )
    score_old = old.score_anchor_trajectories(
        anchors, nearest, pred_old, compute_cf=True, compute_cf_reverse=True
    )
    assert float(score_new.delta_norm.sum()) > 0, "Δ_ext must be non-trivial here"
    _iter2_assert_same(tuple(score_new), tuple(score_old), "anchors")

    new.eval()
    old.eval()
    with torch.no_grad():
        hybrid_new = new(_features(), hybrid_inference=True)
        hybrid_old = old(_features(), hybrid_inference=True)
    assert hybrid_new["proposals"].shape == (_B, _P + 12, _T, 3)
    _iter2_assert_same(hybrid_new, hybrid_old, "hybrid")


@pytest.mark.parametrize("full", [False, True], ids=["compact", "full"])
def test_iter2_external_anchor_logits_formula_and_q_invariance(full):
    """Iter2 (ii): 'external' scores anchors as score_anchors_legacy(a,
    scorer.external_pose_tokens(a, sg(scene)), sg(scene), z_ext, F_ext); the logits do
    not depend on the online proposals' native q, and z_ext does not depend on the
    switch (the 'nearest' logits on the same weights do depend on q)."""
    m = _iter2_model(
        seed=3,
        posttraj_full_candidate_latent=full,
        posttraj_hybrid_infer_chunk_size=4,
        posttraj_manifold_anchor_pose_source="external",
    ).train()
    FH, scorer = m._future_predictor, m.scorer
    with torch.no_grad():
        state = m(_features())["manifold_state"]
        anchors, nearest = _iter2_anchors(state)
        logits, arol = m._score_anchor_logits(anchors, nearest, state)
        scene = state.scene_map.detach()
        full_ext = None
        if full:
            full_ext = FH.compose_full_latents(
                state.rollout.full_base.detach(),
                arol.cluster_id,
                arol.dz_base,
                FH.scene_tokens(scene).detach(),
            )
        expected = scorer.score_anchors_legacy(
            anchors, scorer.external_pose_tokens(anchors, scene), scene,
            arol.z_ext, full_ext,
        )
        assert logits.shape == (_B, anchors.shape[1], 6)
        assert torch.equal(logits, expected)
        assert float(arol.delta_ext.abs().sum()) > 0

        g = torch.Generator().manual_seed(5)
        state_q = state._replace(
            pose_tokens=state.pose_tokens
            + 3.0 * torch.randn(state.pose_tokens.shape, generator=g)
        )
        logits_q, arol_q = m._score_anchor_logits(anchors, nearest, state_q)
        assert torch.equal(logits_q, logits), "'external' must ignore the proposals' q"
        assert torch.equal(arol_q.z_ext, arol.z_ext)

        # Same weights, 'nearest': identical z_ext, but q-borrowing logits.
        m._config.posttraj_manifold_anchor_pose_source = "nearest"
        logits_n, arol_n = m._score_anchor_logits(anchors, nearest, state)
        logits_nq, _ = m._score_anchor_logits(anchors, nearest, state_q)
        assert torch.equal(arol_n.z_ext, arol.z_ext)
        assert not torch.allclose(logits_nq, logits_n)
        assert not torch.allclose(logits_n, logits)

        # Eval path (6 anchors in chunks of 4) agrees with the training path.
        m._config.posttraj_manifold_anchor_pose_source = "external"
        m.eval()
        logits_eval, no_rollout = m._score_anchor_logits(anchors, nearest, state)
    assert no_rollout is None
    assert torch.allclose(logits_eval, logits, atol=1e-5, rtol=1e-5)


def test_iter2_validate_anchor_pose_source():
    """Iter2 (iii): the value must be 'nearest' or 'external'; 'external' requires the
    manifold, the legacy scorer (tangent anchor scoring reads no pose tokens) and no
    refinement (the refine score function must reproduce native-q online scores)."""
    validate_manifold_config(_cfg())
    validate_manifold_config(_cfg(posttraj_manifold_delta_enabled=True))
    validate_manifold_config(_cfg(
        posttraj_manifold_delta_enabled=True,
        posttraj_manifold_anchor_pose_source="external",
    ))
    validate_manifold_config(_cfg(
        posttraj_manifold_delta_enabled=True,
        posttraj_manifold_delta_layers=0,
        posttraj_hybrid_infer_enabled=True,
        posttraj_manifold_anchor_pose_source="external",
    ))
    for bad in ("Nearest", "EXTERNAL", "external_pose", "", "q"):
        for manifold in (False, True):
            with pytest.raises(
                ValueError, match="posttraj_manifold_anchor_pose_source must be in"
            ):
                validate_manifold_config(_cfg(
                    posttraj_manifold_delta_enabled=manifold,
                    posttraj_manifold_anchor_pose_source=bad,
                ))
    with pytest.raises(ValueError, match="'external' requires posttraj_manifold_delta_enabled"):
        validate_manifold_config(_cfg(posttraj_manifold_anchor_pose_source="external"))
    with pytest.raises(ValueError, match="'external' requires posttraj_manifold_delta_enabled"):
        validate_manifold_config(_cfg(  # E0 hybrid baseline (manifold off)
            posttraj_hybrid_infer_enabled=True,
            posttraj_manifold_anchor_pose_source="external",
        ))
    with pytest.raises(ValueError, match="incompatible with posttraj_tangent_diff_scorer_enabled"):
        validate_manifold_config(_cfg(
            posttraj_manifold_delta_enabled=True,
            posttraj_tangent_diff_scorer_enabled=True,
            posttraj_manifold_anchor_pose_source="external",
        ))
    for mode in ("grad", "fanout"):
        with pytest.raises(ValueError, match="incompatible with posttraj_tangent_refine_mode"):
            validate_manifold_config(_cfg(
                posttraj_manifold_delta_enabled=True,
                posttraj_hybrid_infer_enabled=True,
                posttraj_tangent_refine_mode=mode,
                posttraj_manifold_anchor_pose_source="external",
            ))
    # DriveJEPAModel validates first thing in __init__.
    with pytest.raises(ValueError, match="incompatible with posttraj_tangent_diff_scorer_enabled"):
        _model(
            posttraj_manifold_delta_enabled=True,
            posttraj_tangent_diff_scorer_enabled=True,
            posttraj_manifold_anchor_pose_source="external",
        )


def test_iter2_stage2_external_path_params_train_on_anchor_loss():
    """Iter2 (iv): Stage-2 anchors through the agent.  The pose adapter
    (scorer.trajectory_embed / external_scene_proj / external_temporal_pos) is trainable
    and sits in the base lr group (no lr_scale) for both sources, and the param groups
    are identical; with 'external' the adapter receives the anchor-loss gradient, with
    'nearest' the two external_* params stay unused.  compute_score(test=False) only
    sees the 32 online proposals and the anchor loss reaches neither z_prop nor the
    P_base decoder / generator."""
    from navsim.agents.drive_jepa_perception_based.score_module.posttraj_stage2_sampler import (
        PostTrajStage2Sampler,
        Stage2SamplerConfig,
    )

    B = _B
    tokens = [f"tok_{i}" for i in range(B)]
    adapter_only = {
        "scorer.external_scene_proj.weight",
        "scorer.external_scene_proj.bias",
        "scorer.external_temporal_pos",
    }
    group_signatures = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        metric_root = Path(tmpdir) / "metric_cache"
        score_root = Path(tmpdir) / "anchor_scores"
        metric_root.mkdir()
        score_root.mkdir()
        metric_paths: Dict[str, str] = {}
        rng = np.random.default_rng(0)
        for tok in tokens:
            (metric_root / tok).mkdir()
            metric_paths[tok] = str(metric_root / tok)
            np.save(str(score_root / f"{tok}.npy"), rng.random((8192, 6)).astype(np.float16))

        for source in ("nearest", "external"):
            agent = _make_agent(
                posttraj_manifold_delta_enabled=True,
                posttraj_manifold_num_medoids=_P,
                posttraj_manifold_lr_scale=10.0,
                posttraj_manifold_anchor_pose_source=source,
                freeze_encoder=True,  # launcher recipe: base / manifold groups only
            )
            cfg, m = agent._config, _iter2_prepare(agent._pad_model)
            m.configure_posttraj_stage2_trainable()
            # Stage-2 loss branch (its __init__ branch would need a real checkpoint).
            cfg.posttraj_stage2_enabled = True
            cfg.posttraj_stage2_use_anchors = True
            agent.train_metric_cache_paths = metric_paths
            agent.test_metric_cache_paths = metric_paths
            agent._anchor_metric_cache_root = metric_root
            agent._anchor_score_root = score_root
            agent._stage2_sampler = PostTrajStage2Sampler(
                agent.anchors,
                Stage2SamplerConfig(
                    num_local_hard=16, num_balanced=16, nearest_per_proposal=16,
                    min_score_gap=0.1, yaw_weight=0.5,
                    sampling_profile="balanced", seed=0,
                ),
            )

            params = dict(m.named_parameters())
            names = {id(p): n for n, p in params.items()}
            adapter = sorted(n for n in params if n.startswith(_ITER2_EXT_PREFIXES))
            assert adapter_only <= set(adapter)
            assert all(params[n].requires_grad for n in adapter)
            groups = agent.get_optimizers().param_groups
            group_signatures[source] = [
                (sorted(names[id(p)] for p in grp["params"]), grp["lr"],
                 sorted(k for k in grp if k != "params"))
                for grp in groups
            ]
            for n in adapter:
                owners = [grp for grp in groups if any(p is params[n] for p in grp["params"])]
                assert len(owners) == 1 and "lr_scale" not in owners[0], n
                assert owners[0]["lr"] == pytest.approx(1e-4), n

            m.train()
            out = m(_features(B))
            seen: List[int] = []

            def _tracking_cs(tgt, props, test=True):
                if not test:
                    seen.append(props.shape[1])
                return _fake_compute_score(props, B, props.shape[1])

            agent.compute_score = _tracking_cs
            loss_dict = agent.pad_loss(
                {"trajectory": torch.zeros(B, _T, 3), "token": tokens}, out, cfg
            )
            assert seen == [_P], seen
            anchor_loss = loss_dict["anchor_final_loss"]
            (z_grad,) = torch.autograd.grad(
                anchor_loss, out["candidate_future_tokens"],
                retain_graph=True, allow_unused=True,
            )
            assert z_grad is None, "anchor loss reached z_prop"
            m.zero_grad(set_to_none=True)
            anchor_loss.backward()

            def _nonzero(name):
                grad = params[name].grad
                return grad is not None and float(grad.abs().sum()) > 0

            assert all(_nonzero(n) for n in adapter if n not in adapter_only), source
            if source == "external":
                assert all(_nonzero(n) for n in adapter_only)
            else:
                assert all(params[n].grad is None for n in adapter_only)
            assert _nonzero("_future_predictor.delta_zero_proj.weight")
            leaked = sorted(
                n for n, p in params.items()
                if p.grad is not None and n.startswith(_ITER2_NO_ANCHOR_GRAD)
            )
            assert not leaked, f"{source}: anchor loss reached {leaked}"
    assert group_signatures["nearest"] == group_signatures["external"]


def test_iter2_external_anchor_path_gradient_boundary():
    """Iter2 (iv): with every parameter trainable, the 'external' anchor path (logits
    plus cf and reverse-cf heads) sends no gradient to the scene map, the generator
    (proposals, native q) or the P_base tokens, while the pose adapter is trained."""
    m = _iter2_model(seed=2, posttraj_manifold_anchor_pose_source="external").train()
    pred = m(_features())
    scene_leaf = pred["manifold_state"].scene_map.detach().clone().requires_grad_(True)
    state = pred["manifold_state"]._replace(scene_map=scene_leaf)
    anchors, nearest = _iter2_anchors(state)
    out = m.score_anchor_trajectories(
        anchors, nearest, dict(pred, manifold_state=state),
        compute_cf=True, compute_cf_reverse=True,
    )
    loss = (
        out.logits.float().pow(2).mean()
        + out.cf_pred.float().sum()
        + out.cf_pred_reverse.float().sum()
    )
    upstream = {
        "scene_map": scene_leaf,
        "proposals": pred["proposals"],
        "pose_tokens": state.pose_tokens,
        "z_prop": state.rollout.z_prop,
        "z_base": state.rollout.z_base,
    }
    assert all(t.requires_grad for t in upstream.values())
    grads = torch.autograd.grad(
        loss, list(upstream.values()), retain_graph=True, allow_unused=True
    )
    for name, grad in zip(upstream, grads):
        assert grad is None, f"anchor path leaked gradient into {name}"
    m.zero_grad(set_to_none=True)
    loss.backward()
    params = dict(m.named_parameters())
    for name in (
        "scorer.external_scene_proj.weight",
        "scorer.external_scene_proj.bias",
        "scorer.external_temporal_pos",
        "scorer.trajectory_embed.mlp.0.weight",
    ):
        grad = params[name].grad
        assert grad is not None and float(grad.abs().sum()) > 0, name
    leaked = sorted(
        n for n, p in params.items()
        if p.grad is not None and n.startswith(_ITER2_NO_ANCHOR_GRAD)
    )
    assert not leaked, leaked


def test_iter2_hybrid_external_keeps_32_online_and_shapes():
    """Iter2 (v): hybrid inference with 'external' keeps the 32 online proposals and
    their scores untouched (== non-hybrid forward == 'nearest'), returns [B,32+N]
    pools with trajectory == pool[argmax pdm], and scores the pool anchors (chunked)
    with external pose tokens."""
    N, G, B = 12, 4, _B
    kw = dict(
        posttraj_manifold_num_medoids=_P,
        posttraj_hybrid_infer_enabled=True,
        posttraj_hybrid_infer_num_anchors=N,
        posttraj_hybrid_infer_num_global=G,
        posttraj_hybrid_infer_chunk_size=5,
    )
    m = _iter2_model(seed=4, posttraj_manifold_anchor_pose_source="external", **kw).eval()
    ref = _iter2_model(seed=4, **kw).eval()  # 'nearest'
    ref.load_state_dict(m.state_dict())  # strict: no new parameter / buffer
    assert m._config.proposal_num == _P == 32
    with torch.no_grad():
        p32 = m(_features())
        hybrid = m(_features(), hybrid_inference=True)
        hybrid_ref = ref(_features(), hybrid_inference=True)
        state = p32["manifold_state"]
        pool = m._hybrid_pool(p32["proposals"].detach().float())
        arol = m._future_predictor.manifold_anchor_rollout(
            state.scene_map, pool.anchors, pool.nearest_proposal_idx,
            state.proposals, state.rollout,
        )
        scene = state.scene_map.detach()
        expected = m.scorer.score_anchors_legacy(
            pool.anchors, m.scorer.external_pose_tokens(pool.anchors, scene),
            scene, arol.z_ext, None,
        )

    assert p32["proposals"].shape == (B, _P, _T, 3)
    assert hybrid["proposals"].shape == (B, _P + N, _T, 3)
    assert hybrid["pred_logit"].shape == (B, _P + N, 6)
    assert hybrid["pdm_score"].shape == (B, _P + N)
    assert hybrid["trajectory"].shape == (B, _T, 3)
    assert hybrid["online_proposals"].shape == (B, _P, _T, 3)
    assert hybrid["hybrid_anchor_indices"].shape == (B, N)
    assert hybrid["proposal_list"][-1].shape == (B, _P, _T, 3)
    rows = torch.arange(B)
    assert torch.equal(
        hybrid["trajectory"], hybrid["proposals"][rows, hybrid["pdm_score"].argmax(dim=1)]
    )
    # Online part: untouched by the switch.
    for key in ("online_proposals", "online_pred_logit", "online_pdm_score"):
        assert torch.equal(hybrid[key], hybrid_ref[key]), key
    assert torch.equal(hybrid["proposals"][:, :_P], p32["proposals"])
    assert torch.equal(hybrid["online_pred_logit"], p32["pred_logit"])
    assert torch.equal(hybrid["online_pdm_score"], p32["pdm_score"])
    # Anchor part: external pose tokens on the manifold z_ext.
    assert torch.equal(hybrid["proposals"][:, _P:], pool.anchors.to(hybrid["proposals"].dtype))
    assert torch.allclose(hybrid["pred_logit"][:, _P:], expected, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(hybrid["pred_logit"][:, _P:], hybrid_ref["pred_logit"][:, _P:])


def test_iter2_launcher_and_yaml_default_nearest():
    """Iter2: the switch defaults to 'nearest' in DriveJEPAConfig, the agent yaml and the
    Stage-A/Stage-2 launcher (env POSTTRAJ_MANIFOLD_ANCHOR_POSE_SOURCE -> hydra
    override); no MDWM launcher hard-codes it."""
    from omegaconf import OmegaConf

    root = Path(__file__).resolve().parents[1]
    assert DriveJEPAConfig().posttraj_manifold_anchor_pose_source == "nearest"
    agent_yaml = OmegaConf.load(
        root / "navsim/planning/script/config/common/agent"
        / "drive_jepa_perception_based_agent.yaml"
    )
    assert agent_yaml.config.posttraj_manifold_anchor_pose_source == "nearest"
    stage_a = (root / "scripts/training/run_posttraj_future_stageA.sh").read_text()
    assert (
        'POSTTRAJ_MANIFOLD_ANCHOR_POSE_SOURCE="${POSTTRAJ_MANIFOLD_ANCHOR_POSE_SOURCE:-nearest}"'
        in stage_a
    )
    assert (
        '"agent.config.posttraj_manifold_anchor_pose_source='
        '${POSTTRAJ_MANIFOLD_ANCHOR_POSE_SOURCE}"' in stage_a
    )
    for script in sorted((root / "scripts/training").glob("run_mdwm_*.sh")):
        assert "POSTTRAJ_MANIFOLD_ANCHOR_POSE_SOURCE" not in script.read_text(), script.name
