# DESIGN — Idea 3：双态提案-锚点流形增量世界模型（M1+M2+M3）接口契约

> 状态：契约 v1（只设计，不含代码）。下游实现必须严格使用本文的名字、形状、dtype、梯度边界；如需偏离，先回报协调者。
> 简写：`DJ = navsim_v1/navsim/agents/drive_jepa_perception_based`，`PF = DJ/posttraj_future`，`FH = model._future_predictor`。

## 0. 符号与全局约定

- B=batch；P=`proposal_num`=32；T=`num_poses`=8；D=`tf_d_model`=256；S=512（16×32 scene token）；K=`posttraj_manifold_num_medoids`；A=训练锚点数（sampler 输出，128/224）；N=`posttraj_hybrid_infer_num_anchors`（224/992）；G=`posttraj_hybrid_infer_num_global`；r=`posttraj_manifold_lowrank_dim`。
- 轨迹 `[...,T,3]=(x,y,yaw)`（ego 系，t=1..T，当前位姿为原点）。打分列 `[NOC,DAC,EP,TTC,comfort,final]`；`SAFE_COLS=(0,1,3)`。
- **统一轨迹距离** `d(p,a)=mean_t‖xy_p−xy_a‖₂ + w·mean_t|wrap(yaw_p−yaw_a)|`，`w=config.posttraj_stage2_yaw_weight`(0.5)。训练 sampler（numpy 现有实现）、K-Medoids、混合池、精修参考全部使用此定义；torch 版唯一实现为 `manifold_geometry.pairwise_trajectory_distance`。
- **FP32 区**：`with torch.autocast(device_type=x.device.type, enabled=False)` + `.float()`。cdist/atan2/`encode_relative_delta`/K-Medoids/池距离/选锚全部在 FP32 区，输出 fp32；网络层在外部 autocast（训练 bf16）下运行。
- **确定性**：`argmin/argmax` 取首个；集合选择需要排序时用 `torch.sort(..., stable=True)`；禁止用 `torch.topk` 决定集合成员（并列时不稳定）。
- Python 3.9 兼容（训练环境）：禁用运行期 `X|Y` 注解与 `match`；多返回值一律用 `typing.NamedTuple`。
- **纯残差原则（本设计新增的硬不变量）**：所有切空间算子 X∈{P_delta, ΔF, delta_logits, cf} 都实现为 `X(input) − X(基点输入)`，零切向量处恒为 0；medoid 行另外硬置 0（位级精确）。由此保证：(i) medoid 自身增量为 0；(ii) 与参考提案重合的锚点精确复现该提案的 latent 与分数；(iii) 精修在 Δa=0 时复现池内分数，接收门控公平（同一打分函数比较）；(iv) 零初始化时所有增量为 0。
- **零初始化约定**：`delta_zero_proj`、`tangent_delta_score_head` 的权重和偏置置 0；`lowrank_u_proj`、`lowrank_v_proj` 都用默认初始化。初始时 ΔF=0 由 dz≡0 加纯残差保证；若把 V 置 0，会与 `delta_zero_proj` 形成双零死锁，见 §8.1（实现阶段修正）。

## 1. 配置项总表（`DriveJEPAConfig`，haiku-config 负责）

| 字段 | 类型 | 默认 | 含义 | 使用位置 |
|---|---|---|---|---|
| `posttraj_manifold_delta_enabled` | bool | False | M1 总开关：K-Medoids + P_base(仅 K) + P_delta | model/FH/agent |
| `posttraj_manifold_num_medoids` | int | 8 | K，取值 1≤K≤P | FH |
| `posttraj_manifold_delta_layers` | int | 1 | P_delta 层数；**0=E1-NoDelta**：不注册 `delta_*`/`lowrank_*`，所有增量≡0 | FH |
| `posttraj_manifold_lowrank_dim` | int | 8 | r（仅 full-candidate 模式注册 `lowrank_*`） | FH |
| `posttraj_manifold_kmedoids_iters` | int | 3 | K-Medoids 固定迭代次数（≥0） | geometry |
| `posttraj_manifold_lr_scale` | float | 1.0 | `MANIFOLD_PARAM_PREFIXES` 参数组的 lr 倍数 | agent optim/callback |
| `posttraj_manifold_distill_weight` | float | 0.0 | 可选（新增）：z_prop 对 sg(P_base 全量 32 条) 的 LN-L1 蒸馏 | agent |
| `posttraj_manifold_anchor_pose_source` | str | 'nearest' | Iter2：legacy scorer 路径上 manifold 锚点（训练锚点与混合池锚点）的 pose token 来源，'nearest' 借最近在线提案的 native q（原行为），'external' 改用 `scorer.external_pose_tokens(锚点, sg(scene))`（见 §8.15） | model |
| `posttraj_bi_anchor_jepa_enabled` | bool | False | M2-A 开关 | agent/multihorizon |
| `posttraj_bi_anchor_jepa_weight` | float | 0.1 | `loss_jepa_bi` 权重（Stage 1/2 均生效） | agent |
| `posttraj_bi_anchor_path_weight` | float | 0.05 | `L_path` 权重 | agent |
| `posttraj_bi_anchor_r1_min`, `posttraj_bi_anchor_r1_max` | float | 0.2, 1.0 | a1 半径带（m，纯 XY：mean_t‖xy‖₂） | multihorizon |
| `posttraj_bi_anchor_r2_min`, `posttraj_bi_anchor_r2_max` | float | 1.0, 2.5 | a2 半径带 | multihorizon |
| `posttraj_cf_delta_align_weight` | float | 0.0 | M2-B cf 对齐权重（实验值 0.25） | agent |
| `posttraj_cf_delta_safety_flip_weight` | float | 3.0 | NOC/DAC/TTC 发生安全翻转的配对权重 | manifold_losses |
| `posttraj_cf_antisym_weight` | float | 0.0 | 反向探针权重；>0 才运行反向 P_delta | agent/model |
| `posttraj_tangent_diff_scorer_enabled` | bool | False | M3-A 开关（要求 manifold 开启） | scorer/model |
| `posttraj_intra_sa_layers` | int | 1 | IntraClusterSA 层数（≥1） | scorer |
| `posttraj_hybrid_infer_enabled` | bool | False | 构建 `_hybrid_pool` 并允许显式混合推理入口 | model/agent |
| `posttraj_hybrid_infer_num_anchors` | int | 224 | N（可设 992） | pool |
| `posttraj_hybrid_infer_num_global` | int | 96 | G（992 时用 256）；N_local=N−G | pool |
| `posttraj_hybrid_infer_chunk_size` | int | 256 | 推理期锚点分块打分（锚点间相互独立，分块结果精确等价） | model |
| `posttraj_tangent_refine_mode` | str | "none" | "none" / "grad" / "fanout" | model/refine |
| `posttraj_tangent_refine_topk` | int | 4 | M | refine |
| `posttraj_tangent_refine_steps` | int | 2 | 梯度步数；fanout 幅值也用它 | refine |
| `posttraj_tangent_refine_lr` | float | 0.08 | 每步位移（m，经 RMS 归一化） | refine |
| `posttraj_tangent_refine_max_shift_m` | float | 0.6 | XY 信任域 ±（逐坐标盒约束） | refine |
| `posttraj_tangent_refine_max_yaw_rad` | float | 0.15 | yaw 信任域 ±（新增） | refine |
| `posttraj_tangent_refine_tr_weight` | float | 0.5 | λ_tr | refine |
| `posttraj_tangent_refine_jerk_weight` | float | 0.2 | λ_jerk | refine |
| `posttraj_tangent_refine_safety_weight` | float | 2.0 | λ_safe | refine |
| `posttraj_tangent_refine_safety_tol` | float | 0.01 | 接收门控的安全容差（新增） | refine |
| `posttraj_tangent_refine_min_gain` | float | 0.0 | 接收门控的最小增益：要求 `σ(ℓ_5) > best + min_gain`（审查 m7 新增；0 时与旧门控一致） | refine |
| `posttraj_tangent_scorer_distill_weight` | float | 0.0 | M3 冷启动缓解（审查 MAJOR-2 新增）：在线提案 tangent logits 对 sg(legacy 打分器 logits) 的 BCE 蒸馏；要求 tangent scorer 开启、`full_candidate_latent` 关闭 | model/agent |

复用的现有字段：`posttraj_stage2_yaw_weight`（w）、`posttraj_safety_threshold`（0.95，用于翻转判定和精修安全项）、`anchor_trajectory_path`、`posttraj_future_frame_offsets`、`posttraj_full_candidate_latent`。

**`validate_manifold_config(config) -> None`**（写在 drive_jepa_config.py，由 `DriveJEPAModel.__init__` 首行调用，违规时抛 `ValueError`）：
1. 触发集合为：`manifold_delta_enabled`、`tangent_diff_scorer_enabled`、`hybrid_infer_enabled`、`bi_anchor_jepa_enabled`、`cf_delta_align_weight>0`、`cf_antisym_weight>0`、`manifold_distill_weight>0`、`refine_mode!="none"`。其中任一成立时，要求 `posttraj_future_enabled` 为 True 且 `b2d` 为 False。默认值非零的权重本身不算触发条件。
2. `tangent_diff_scorer`、`bi_anchor`、`cf_*>0`、`distill>0` 均要求 `manifold_delta_enabled`；`bi_anchor`、`cf_*>0`、`distill>0` 另外要求 `delta_layers≥1`。
3. 取值范围：1≤K≤`proposal_num`；`delta_layers≥0`；`lowrank_dim≥1`；`kmedoids_iters≥0`；`lr_scale>0`；`intra_sa_layers≥1`；`0≤r1_min<r1_max≤r2_min<r2_max`；`safety_flip_weight≥1`。
4. 混合推理：N≥1，0≤G≤N，`chunk_size≥1`。精修：`mode∈{none,grad,fanout}`；`mode!=none` 时要求 `hybrid_infer_enabled` 和 `manifold_delta_enabled` 都开启；topk、steps≥1；lr、max_shift、max_yaw>0；各权重≥0。
5. `posttraj_full_candidate_latent` 且 offsets≠(1,) 时，仅在 `manifold_delta_enabled` 下放行（即解除 model.py L35-42 限制）；否则保留原报错。

## 2. 新类 / 函数精确签名

### 2.1 `PF/manifold_geometry.py`（新，core）
```python
TANGENT_DIM = 8
TANGENT_FEATURE_SCALES = (1.0, 1.0, 0.1, 0.01, 0.5, 0.5, 0.05, 1.0)  # normalize: asinh(x / s)
def gather_rows(x: Tensor, index: LongTensor) -> Tensor   # x [B,R,...], index [B,N] -> [B,N,...]
def wrap_angle(angle: Tensor) -> Tensor                    # atan2(sin, cos)
def pairwise_trajectory_distance(a: Tensor, b: Tensor, yaw_weight: float = 0.5) -> Tensor
    # a [B,N,T,3]；b [B,M,T,3] 或 [M,T,3]（在 B 上广播）-> [B,N,M] fp32。FP32 区；与 sampler 的 numpy 版误差 <1e-5
def encode_relative_delta(traj: Tensor, ref_traj: Tensor, normalize: bool = True) -> Tensor
    # [...,T,3] x [...,T,3] -> [...,T,8] fp32，FP32 区，对 traj 与 ref 均可微
class KMedoidsResult(NamedTuple):
    medoid_idx: Tensor   # [B,K] int64，同一行内互不相同
    cluster_id: Tensor   # [B,P] int64，取值 [0,K)；cluster_id.gather(1, medoid_idx) == arange(K)
    is_medoid: Tensor    # [B,P] bool
    medoid_of: Tensor    # [B,P] int64 = medoid_idx.gather(1, cluster_id)
@torch.no_grad()
def kmedoids_trajectories(trajectories: Tensor, num_medoids: int, num_iters: int = 3,
                          yaw_weight: float = 0.5) -> KMedoidsResult      # FP32 区
```
- `encode_relative_delta` 定义：`Δp_t=p_t−p_ref,t`（ego 系），`R_t=R(−ψ_ref,t)`。各通道：`[dx_loc,dy_loc]=R_t·Δp_t`；`dψ_t=wrap(ψ_t−ψ_ref,t)`，取 `sin dψ`、`cos dψ−1`；`[vx,vy]=R_t·(Δp_t−Δp_{t−1})`；`ω_t=wrap(dψ_t−dψ_{t−1})`，约定 `Δp_0=0`、`dψ_0=0`；`dist=safe_norm(Δp_t)`，实现为 `torch.where(sq>0, sq.clamp_min(1e-12).sqrt(), 0)`，零位移处严格为 0 且梯度有限。`normalize=True` 时对每个通道做 `asinh(x/s)`（零仍映射到零，可压缩十几米的 balanced 锚点）。
- K-Medoids 算法：用距离矩阵 `[B,P,P]`。初始化：第 1 个中心取 `argmin_i Σ_j D_ij`；其余按 FPS 选 `argmax_i min_m D_im`，已选索引屏蔽为 −inf，因此即使提案完全重复，medoid 也互异。迭代 `num_iters` 次，每次：①分配 `cluster=argmin_k D[i,medoid_k]`；②强制 medoid 自归属（scatter）；③簇内更新 `medoid_k=argmin_{i∈k} Σ_{j∈k} D_ij`（非成员置 +inf）。最后再做一次分配并强制自归属。保证：无空簇、medoid 互异、结果确定、退化输入不崩溃；K==P 时所有提案都是 medoid。

### 2.2 `PF/modules.py`：常量、状态元组、`PostTrajectoryFutureHead` 扩展（core）
```python
MANIFOLD_PARAM_PREFIXES = ("_future_predictor.delta_", "_future_predictor.tangent_",
                           "_future_predictor.lowrank_", "scorer.tangent_")   # 相对 _pad_model
class ManifoldRollout(NamedTuple):
    kmedoids: KMedoidsResult
    z_base: Tensor            # [B,K,T,D]  P_base(medoids)
    z_prop: Tensor            # [B,P,T,D]  = gather_rows(z_base, cluster_id) + delta_prop
    delta_prop: Tensor        # [B,P,T,D]  medoid 行 ≡ 0
    tangent_prop: Tensor      # [B,P,T,8] fp32，相对本簇 medoid 轨迹（medoid 行 ≡ 0）
    full_base: Optional[Tensor]  # [B,K,D,16,32]，仅 decode_all_candidates 时有值
class AnchorRollout(NamedTuple):
    z_ext: Tensor             # [B,A,T,D] = sg(z_prop)[k(j)] + delta_ext
    delta_ext: Tensor         # [B,A,T,D] 相对最近提案的增量（cf 头输入）
    tangent_ext: Tensor       # [B,A,T,8] 相对最近提案
    cluster_id: Tensor        # [B,A] = gather(cluster_id, nearest)
    dz_base: Tensor           # [B,A,T,D] = z_ext − sg(z_base)[cluster]（M3 与 ΔF 的输入）
    tangent_base: Tensor      # [B,A,T,8] 相对所属簇 medoid 轨迹（M3 φ 的输入）
class TangentScoreState(NamedTuple):
    base_logits: Tensor       # [B,K,6]
    keys: Tensor              # [B,P,D] 在线提案的候选特征 c_p
    key_cluster: Tensor       # [B,P]
    zero_logits: Tensor       # [B,K,6] H(c_0 | 簇 k)：纯残差基线
class ManifoldState(NamedTuple):
    proposals: Tensor; pose_tokens: Tensor; scene_map: Tensor   # [B,P,T,3]=prop_in / [B,P,T,D] / [B,D,16,32]（不额外 detach）
    rollout: ManifoldRollout; tangent: Optional[TangentScoreState]
class AnchorScoreOutput(NamedTuple):
    logits: Tensor                    # [B,A,6]
    delta_ext: Tensor                 # [B,A,T,D]（NoDelta 时为零）
    delta_norm: Tensor                # [B,A] fp32，已 detach：mean_t ‖delta_ext‖₂
    cf_pred: Optional[Tensor]         # [B,A,6] fp32 ∈(−1,1)
    cf_pred_reverse: Optional[Tensor] # [B,A,6]
```
`PostTrajectoryFutureHead.__init__` 新增关键字参数（默认全部关闭，不注册任何新模块）：`manifold_enabled=False, num_medoids=8, delta_layers=1, lowrank_dim=8, kmedoids_iters=3, yaw_weight=0.5`。
- 当 `manifold_enabled and delta_layers≥1` 时注册：`delta_tangent_embed`（Linear(8,D)-GELU-Linear(D,D)）、`delta_ref_norm`（LN）、`delta_dq_proj`（Linear(D,D,bias=False)）、`delta_temporal_pos`（Param `[1,1,T,D]`，trunc_normal 0.02）、`delta_blocks`（ModuleList[`TangentDeltaBlock`]×L）、`delta_out_norm`（LN）、`delta_zero_proj`（Linear(D,D)，零初始化）、`delta_cf_head`（仓库 `MLP(D,D,6)`）。
- 若同时 `decode_all_candidates=True`，再注册：`lowrank_in_norm`（LN，eps=1.0）、`lowrank_u_proj`（Linear(D,D·r)）、`lowrank_v_proj`（Linear(D,r·S)，默认初始化）、`lowrank_gate`（Linear(D,1)，零初始化，初始门控值 0.5）。
- `TangentDeltaBlock(dim, num_heads, ffn_dim=2*dim, dropout)`，属性：`sa_norm, self_attn(nn.MultiheadAttention, batch_first), ca_norm, ca_q, ca_kv, ca_out, ffn_norm, ffn`。`forward(h [B,N,T,D], scene_tokens [B,S,D]) -> [B,N,T,D]`，Pre-Norm 三段残差：时序 SA（`[B·N,T,D]`）、场景交叉注意力、FFN。交叉注意力的 K=V=`ca_kv(scene_tokens)`（共享投影 KV），每次调用只算一次；把 query 折叠成 `[B,H,N·T,dh]` 后与 `[B,H,S,dh]` 做 `F.scaled_dot_product_attention`，**不得按候选复制 512 token 记忆**。
- `Φ(T,z_ref,dq) = delta_zero_proj(delta_out_norm(blocks(delta_ref_norm(z_ref)+delta_tangent_embed(T)+delta_dq_proj(dq)+delta_temporal_pos, scene)))`。
```python
def scene_tokens(self, scene_map: Tensor) -> Tensor        # [B,S,D]，即 _scene_tokens 的公开别名
def tangent_delta(self, traj, ref_traj, ref_z, ref_index, scene_tokens, dq=None) -> Tuple[Tensor, Tensor]
    # traj [B,N,T,3]，ref_traj [B,R,T,3]，ref_z [B,R,T,D]，ref_index [B,N] int64，dq [B,N,T,D] 或 None(=0)
    # 返回 (delta [B,N,T,D], tangent [B,N,T,8] fp32)；delta = Φ(T,z_ref,dq) − gather_rows(Φ(0,ref_z,0), ref_index)
    # Φ(0) 只在 R 个参考上计算。delta_layers==0 时返回全零 delta（tangent 照常计算）
def manifold_rollout(self, scene_map, trajectories, native_pose_tokens, scene_tokens=None) -> ManifoldRollout
def manifold_anchor_rollout(self, scene_map, anchors, nearest_proposal_idx, proposals,
                            rollout: ManifoldRollout) -> AnchorRollout
def compose_full_latents(self, full_base, cluster_id, dz, scene_tokens, zero_mask=None) -> Tensor  # [B,N,D,16,32]
def transport_to_target(self, scene_map, base_traj, base_pose_tokens, target_traj) -> Tensor        # [B,M,T,D]
def cf_delta(self, delta: Tensor) -> Tensor   # [B,A,T,D] -> tanh(h(δ.amax(-2)) − h(0)) [B,A,6] fp32
def decode_all_latents(self, scene_map, candidate_tokens, horizon_offset: int = 1) -> Tensor        # 扩展
```
- `manifold_rollout` 流程：①对 `traj.detach()` 做 K-Medoids；②`z_base = predict_candidate_tokens(scene_map, gather(traj,med), gather(q,med))`，即原 2 层 `candidate_decoder`，只跑 K 次；③`dq = native_query_norm(q) − gather_rows(native_query_norm(q), medoid_of)`；④`delta = tangent_delta(traj, med_traj, z_base, cluster_id, st, dq)`，medoid 行 `masked_fill` 为 0；⑤`z_prop = z_base[cluster] + delta`；⑥若 `decode_all_candidates`，则 `full_base = decode_all_latents(scene_map, z_base)`。
- `manifold_anchor_rollout` 是**梯度边界**：函数内部对 scene_map、proposals、z_prop、z_base 全部 detach，并对 `_scene_tokens(sg(scene))` 的结果再 detach（审查 m2：否则锚点损失会训练 `scene_norm`/`scene_pos`）；**不 detach anchors**（精修要求对 anchors 求梯度）。参考值 = 最近提案的 `z_prop`，dq=None。`tangent_base` 相对所属簇的 medoid 轨迹计算。锚点永远不是 medoid，因此不做行屏蔽。
- `compose_full_latents` 计算：`h=lowrank_in_norm(dz.amax(-2))`、`h0=lowrank_in_norm(0)`；`U=u(h).view(..,D,r)`、`V=v(h).view(..,r,S)`，`U0/V0` 同理由 h0 得到；门控 `g=σ(lowrank_gate(scene_tokens))` 形状 `[B,S]`；`ΔF=g·(U@V−U0@V0)`；结果 `F=gather_rows(full_base,cluster)+ΔF`。`zero_mask` 为 True 的行严格等于 F_base。pooled dz 恰为 0 的行用 straight-through 置零（值为 0，保留梯度），`cf_delta` 同理，从而保证位级精确且不切断零初始化路径的梯度。delta_layers==0 时 ΔF≡0。
- `transport_to_target`（M2-A）计算 `z_b=predict_candidate_tokens(scene_map, base_traj, base_q)`，再加 `tangent_delta(target 展开为 [B,M,T,3], base_traj, z_b, arange(M), st, None)`。函数内不做任何 detach。
- `decode_all_latents(horizon_offset)`：offset==1 时与原实现逐算子相同；offset>1 时给 spatial query 加上与 `decode_full_latent` 完全相同的固定正弦编码（抽成共享 helper，两处逐位一致）。

### 2.3 `PF/modules.py`：`PostTrajectoryScorer` 扩展（core）
- 当 `config.posttraj_tangent_diff_scorer_enabled` 时注册：`tangent_phi`（仓库 `MLP(T·8,D,D)`，输入展平的 tangent_base）、`tangent_dz_norm`（LN，eps=1.0；审查 MAJOR-1：dz≈1e-2 时默认 eps 的增益约 300 倍，会让 M3 梯度淹没 M2）、`tangent_in_proj`（Linear(2D,D)）、`tangent_intra_sa`（ModuleList[`IntraClusterSALayer`]×`posttraj_intra_sa_layers`）、`tangent_out_norm`（LN）、`tangent_delta_score_head`（Linear(D,6)，零初始化）。
- `IntraClusterSALayer(dim, num_heads, ffn_dim=2*dim)`，属性：`q_norm, kv_norm, attn(nn.MultiheadAttention), ffn_norm, ffn`。`forward(x [B,N,D], keys [B,P,D], allowed [B,N,P] bool，True 表示可见) -> [B,N,D]`。注意 `nn.MultiheadAttention` 的 bool mask 语义是 True=禁止，需传 `~allowed` 并按 head 展开为 `[B·H,N,P]`。`safe_valid` 防护：没有可见 key 的行解除 key0 的屏蔽，并把该行更新量置 0，避免 NaN。
- 候选特征 `c = tangent_in_proj(cat[tangent_dz_norm(dz.amax(-2)), tangent_phi(tangent_base.flatten(-2))])`；基点特征 `c_0` 由 dz=0、tangent=0 代入同式得到（为常向量）。`H(c|k)=tangent_delta_score_head(tangent_out_norm(SA(c; 在线提案中簇 k 的 keys)))`。
- `delta_logits_i = H(c_i|k_i) − zero_logits[k_i]`，medoid 行硬置 0。**key 只取 32 条在线提案**（按簇掩码），因此在线提案的分数与采样到哪些锚点无关，锚点之间也互不影响，可以分块计算。
```python
def _score_features(self, ..., candidate_full_latents=None, fold_scene_attention: bool = False)
    # False：原路径逐位不变；True：scene_attention(query [B,N,D], scene [B,S,D])，不复制记忆
def forward_tangent(self, proposals, bev_feature, scene_map, rollout: ManifoldRollout
                    ) -> Tuple[tuple, TangentScoreState]     # 第一项与 forward 的 7 元组同格式
def tangent_candidate_features(self, dz: Tensor, tangent_base: Tensor) -> Tensor          # [B,N,D]
def tangent_delta_logits(self, queries, query_cluster, keys, key_cluster, zero_logits,
                         zero_mask=None) -> Tensor                                         # [B,N,6]
def score_anchors_tangent(self, anchor_rollout: AnchorRollout, state: TangentScoreState) -> Tensor  # [B,A,6]
def score_anchors_legacy(self, anchors, ref_pose_tokens, scene_map, z_ext, full_latents=None) -> Tensor  # [B,A,6]，折叠版
```
- `forward_tangent` 计算：`base_logits=pred_score(_score_features(gather(prop,med), gather(q,med), scene_map, z_base, full_base))`，形状 `[B,K,6]`，走原未折叠路径。在线提案 `pred_logit=gather_rows(base_logits,cluster)+delta_logits`（dz=delta_prop，tangent_base=tangent_prop）。`pred_agents_states`/`pred_area_logit` 的逻辑与 `forward` 相同。
- `score_anchors_tangent` 在函数内对 base_logits、keys 做 detach，计算 `gather_rows(base_logits, cluster_ext) + delta_logits(dz_base, tangent_base)`。零基线 `zero_logits` **不再直接 detach**，而是在 grad 开启时由 detach 后的 keys 现场重算（审查 BLOCKER-1：直接 detach 会让 tangent head 拿不到基线项 `−∂H(c_0|k)`，与正确梯度的余弦仅 0.385）；no_grad 下数值相同，直接复用 `state.zero_logits`。
- 原 `external_pose_tokens()`/`score_external()` 不做修改，只在 manifold 关闭时使用（包括旧锚点路径和 E0 混合基线）。

### 2.4 `PF/multihorizon.py` 与 `PF/manifold_losses.py`（core）
```python
def encode_multihorizon_targets(model, pred, future_cameras, offsets) -> List[Tensor]
    # no_grad，帧链式顺序与原 multihorizon_loss 完全一致，每个 offset 输出 [B,D,16,32]
def multihorizon_loss(model, pred, proposals, target_trajectory, future_cameras, offsets,
                      normalize=True, encoded_targets: Optional[List[Tensor]] = None)  # 返回原 4 元组
    # encoded_targets 为 None 时与 main 逐位一致。full 模式且 offsets≠(1,) 时仅在 manifold 下允许：
    # offset 1 用 pred["candidate_full_latents"][matched]（低秩合成）；h>1 用
    # decode_all_latents(scene, gather(z_prop,matched)[:,None], h)
class BiAnchorPair(NamedTuple):
    traj: Tensor; q_index: Tensor; is_synthetic: Tensor; radius: Tensor; opposite: Tensor
    # 形状依次为 [B,2,T,3] / [B,2] int64 / [B,2] bool / [B,2] / [B] bool
@torch.no_grad()
def select_bi_anchor_pair(proposals, target_trajectory, r1=(0.2, 1.0), r2=(1.0, 2.5),
                          yaw_weight=0.5) -> BiAnchorPair
class BiAnchorLossOutput(NamedTuple):
    jepa_loss: Tensor; path_loss: Tensor; horizon_losses: List[Tensor]
    radius: Tensor; synthetic_rate: Tensor; opposite_rate: Tensor    # radius 形状 [2]，均 detach
def bi_anchor_multihorizon_loss(model, pred, target_trajectory, encoded_targets, offsets, *,
                                r1, r2, normalize=True) -> BiAnchorLossOutput
```
- **选锚规则**（FP32 区，确定性）：
  1. 记 `d_p=mean_t‖xy_p−xy*‖`；`lat_p=mean_t[−sinψ*_t(x_p−x*_t)+cosψ*_t(y_p−y*_t)]`；`side=sign(lat)`，0 视为 +1。
  2. 配对得分 `S_ij=10·[side_i≠side_j] − |d_i−c1| − |d_j−c2|`，其中 c 为带中点；有效条件为 i∈带1、j∈带2、i≠j；取首个 argmax。
  3. 只有一侧带非空时：另一锚点在相反一侧合成。两带都空时：a1 合成在左侧、a2 合成在右侧。
  4. 合成锚点（局部法向兜底平移）：`a=a*+side·c·n*_t`，`n*=(−sinψ*,cosψ*)`，yaw 取 ψ*。`q_index` 的取法：真实锚点取其自身的提案索引；合成锚点取按统一距离 d 最近的提案（借用其 native q）。
- **损失**：用 `ẑ=FH.transport_to_target(scene_map, pair.traj, gather(q,pair.q_index), a*)`；对每个 offset h 解码：compact 模式把两个分支折叠进 batch 后调用 `decode_full_latent(...,h)`，full 模式调用 `decode_all_latents(scene,ẑ,h)`。`jepa_loss` 为两个分支、各 offset 的 LN-L1 均值（与原损失同样做归一化）。`path_loss=0.5(mean|ẑ1−sg(ẑ2)|+mean|ẑ2−sg(ẑ1)|)`。
```python
class CFDeltaLossOutput(NamedTuple):
    loss: Tensor; antisym_loss: Tensor; flip_rate: Tensor; pair_count: Tensor
def cf_delta_alignment_loss(cf_pred, target_scores, anchor_targets, nearest_proposals, is_local_hard, *,
                            safety_threshold=0.95, safety_flip_weight=3.0, beta=0.1,
                            cf_pred_reverse=None) -> CFDeltaLossOutput
def manifold_distill_loss(z_prop, teacher_tokens, is_medoid) -> Tensor   # 非 medoid 行上的 LN-L1，teacher 已 detach
```
- cf 损失细节：`Δs_gt=anchor_targets − target_scores[b[:,None], nearest]`；只统计 `is_local_hard` 的配对。配对权重 `w=flip_w` 当任一 SAFE_COL 跨过 threshold 时发生翻转，否则为 1。损失为 `Σ w·mean_c SmoothL1_β(cf,Δs_gt) / Σ w`；`antisym_loss` 用同样形式，目标为 `−Δs_gt`。没有 local-hard 配对时返回 `cf_pred.sum()*0`，保留计算图。全程 fp32。

### 2.5 `PF/tangent_refine.py`（新，core）
```python
class RefineConfig(NamedTuple):
    mode: str; topk: int; steps: int; lr: float; max_shift_m: float; max_yaw_rad: float
    tr_weight: float; jerk_weight: float; safety_weight: float; safety_threshold: float; safety_tol: float
    min_gain: float = 0.0
    @classmethod
    def from_model_config(cls, config) -> "RefineConfig"
class RefineResult(NamedTuple):
    trajectories: Tensor; logits: Tensor; pdm_score: Tensor            # 池：[B,Np,T,3] / [B,Np,6] / [B,Np]
    accepted: Tensor; slot: Tensor; gain: Tensor; delta: Tensor        # [B] bool / [B] int64(-1) / [B] / [B,T,3]
ScoreFn = Callable[[Tensor, Tensor], Tensor]   # (traj [B,M,T,3] fp32, ref_idx [B,M] int64) -> logits [B,M,6]
def refine_objective(logits, delta, cfg) -> Tensor   # [...,6],[...,T,3] -> [...]
def fanout_offsets(ref_traj: Tensor, amplitude: float) -> Tensor   # [B,M,T,3] -> [B,M,8,T,3]
def refine_pool(score_fn: ScoreFn, pool_traj, pool_logits, pool_pdm, pool_ref_idx, cfg) -> RefineResult
```
- **目标函数**：`J = ℓ_5 − λ_safe·Σ_{c∈SAFE_COLS} ReLU(thr−σ(ℓ_c)) − λ_tr·‖Δ‖² − λ_jerk·‖D²Δ‖²`。其中 `D²` 是在 `cat[0,Δ]`（9 点）上沿时间取二阶差分，`‖·‖²` 对所有元素求和。
- **grad 模式**：
  1. 取初排 Top-M（`sort(pool_pdm, descending, stable)`），初始化 `Δ=0`。
  2. 每步在 `torch.enable_grad()` 下令 `Δ.requires_grad_()`，计算 `g=autograd.grad(J.sum(),Δ)[0]`。
  3. 按候选做 RMS 归一化：xy 分量 `+= lr·g_xy/(rms+1e-6)`；yaw 分量 `+= lr·(max_yaw/max_shift)·g_yaw/(rms+1e-6)`。
  4. 盒投影：xy 限制在 ±max_shift，yaw 限制在 ±max_yaw；然后 `detach`。
  5. 若检测到 `torch.is_inference_mode_enabled()`，直接 raise（grad 模式只兼容外层 `no_grad`）。
- **fanout 模式**：无梯度，每个候选 8 个方向，(lon,lat) 取 `(±1,0)`、`(0,±1)`、`(±1,±1)/√2`，在该候选各位姿的航向局部系内展开。时间剖面 `w_t=3u²−2u³`（u=t/T）；幅值 `A=min(max_shift_m, steps·lr)`；Δyaw=0。每个候选先保留能通过下述门控的方向，再在其中按 J 取最优；若没有方向能通过，就取 J 最优者，随后由门控拒绝。（实现阶段修正：若直接按 J 取最优，safety barrier 可能选中牺牲 final 的方向，从而错过可接收的方向。）
- **单调安全接收门控**（两种模式共用）：先算 `best=max(pool_pdm)`，以及原最优候选的 `min_c σ(ℓ_c)`（记为 s0）。精修候选只有同时满足 `σ(ℓ_5)>best+min_gain` 和 `minσ_safe ≥ s0−tol` 才有资格（min_gain 默认 0）；在有资格的候选中取 σ(ℓ_5) 最大者。被接收时，把轨迹、logits、pdm **写回该候选原来的池内槽位**。由于新分数大于原池最大值，`trajectory==pool[argmax pdm]` 的不变量自动成立。

### 2.6 `PF/hybrid_anchor_pool.py`（新，sonnet-pool）
```python
def load_anchor_bank(path: str, num_poses: int = 8) -> np.ndarray      # np.load(path)[:, 4::5] -> [8192,T,3] float32，校验形状
def greedy_fps_indices(anchors: np.ndarray, count: int, yaw_weight: float = 0.5) -> np.ndarray  # [count] int64
class HybridPoolOutput(NamedTuple):
    anchors: Tensor; bank_indices: Tensor; nearest_proposal_idx: Tensor; nearest_distance: Tensor; is_global: Tensor
    # [B,N,T,3] fp32 / [B,N] int64 / [B,N] int64 ∈[0,P) / [B,N] fp32 / [B,N] bool
class HybridAnchorPool(nn.Module):
    def __init__(self, anchors: np.ndarray, num_anchors: int, num_global: int, yaw_weight: float = 0.5)
    @torch.no_grad()
    def forward(self, online_proposals: Tensor) -> HybridPoolOutput     # [B,P,T,3]
```
- 缓冲区全部注册为 `persistent=False`（不进入 state_dict，从而保持对旧 ckpt 的 strict 加载）：`anchor_bank [A,T,3] fp32`、`global_indices [G] int64`、`global_mask [A] bool`。模块没有任何参数。
- FPS 在 `__init__` 中用 numpy float64 一次算完：起点为与库均值轨迹（xy 取均值，yaw 取圆均值）距离最小的锚点；之后反复取 `argmax min-dist`，并列取首个。
- forward 在 FP32 区，使用 `pairwise_trajectory_distance`，沿锚点维分块（例如 2048）：
  1. 计算 `d_min=min_p d`，以及 `nearest=argmin_p`。
  2. 把全局锚点的 d_min 置为 +inf，再用 `argsort(stable=True)` 取前 `N−G` 个作为局部锚点。
  3. 输出顺序为 `[局部（距离升序）, 全局（FPS 顺序）]`，集合内无重复。
- `__init__` 中校验 `0≤G≤N` 且 `N−G≤A−G`。

### 2.7 `DJ/score_module/posttraj_stage2_sampler.py`（sonnet-pool）
`Stage2AnchorSample` 末尾新增字段 `nearest_proposals: np.ndarray`（int64，形状 `[A]`，取值 `[0,P)`），值直接用第 241 行已算出的 `nearest_proposals`（转成 `.astype(np.int64)`）。其余字段和行为保持不变。

### 2.8 model 与 agent 之间的接口（sonnet-integration）
```python
# DriveJEPAModel
def forward(self, features, hybrid_inference: bool = False) -> Dict[str, Any]
def score_anchor_trajectories(self, anchors, nearest_proposals, pred, compute_cf=False,
                              compute_cf_reverse=False) -> AnchorScoreOutput
    # 依赖 pred["manifold_state"]；manifold 关闭时抛错（旧路径仍调用 score_external_trajectories）
def _score_anchor_logits(self, anchors, nearest, state: ManifoldState
                         ) -> Tuple[Tensor, Optional[AnchorRollout]]   # 训练锚点、混合锚点、精修共用
    # 训练期不分块，返回 (logits, arol)；eval 期分块，返回 (logits, None)
# DriveJEPAAgent
def forward(self, features, hybrid_inference: bool = False)
def compute_trajectory(self, agent_input)   # 混合开关关闭时调用 super()，开启时传 hybrid_inference=True
```
- `_score_anchor_logits` 只有一份实现：
  1. 先调用 `arol=FH.manifold_anchor_rollout(...)`。
  2. tangent scorer 开启时调用 `scorer.score_anchors_tangent(arol, state.tangent)`；否则调用 `scorer.score_anchors_legacy(anchors, gather(sg(q),nearest), sg(scene), arol.z_ext, F_ext)`。其中 full 模式下 `F_ext=FH.compose_full_latents(sg(full_base), arol.cluster_id, arol.dz_base, sg(FH.scene_tokens(sg(scene))))`（cf_reverse 中的 scene tokens 同样 detach），否则 `F_ext=None`。
  3. `not self.training` 时按 `chunk_size` 分块。
- `score_anchor_trajectories` 在上述基础上补充：`compute_cf` 为真时计算 `cf_pred=FH.cf_delta(arol.delta_ext)`。`compute_cf_reverse` 为真时，以锚点为参考、`ref_z=sg(z_ext)`，对 `gather(proposals,nearest)` 再跑一次 `tangent_delta`，然后用 `cf_delta` 得到 `cf_pred_reverse`。

## 3. forward 数据流（三种模式）

**A. 训练（Stage 1/joint 与 Stage 2，`self.training=True`，`hybrid_inference` 必须为 False，否则 raise）**
1. backbone → scene_map；trajectory head 输出 proposals `[B,32,T,3]` 和 q。`prop_in` 是否 detach 按 `posttraj_detach_trajectory_inputs` 处理（同 main）。
2. manifold 关闭时，流程与 main 逐位一致。manifold 开启时：
   1. 调用 `roll=FH.manifold_rollout(scene_map, prop_in, q)`。
   2. 写入 `output["candidate_future_tokens"]=roll.z_prop`（键与形状同 main）。
   3. full 模式下 `candidate_full_latents=FH.compose_full_latents(roll.full_base, cluster_id, roll.delta_prop, FH.scene_tokens(scene_map), is_medoid)`，形状 `[B,32,D,H,W]`。
   4. 打分：tangent 开启时调用 `scorer.forward_tangent(...)`；否则调用 `self.scorer(prop_in, bev_feature, scene_map, roll.z_prop, full)`，与 main 的调用一致。
   5. 写入 `output["manifold_state"]=ManifoldState(...)`，以及诊断键 `manifold_medoid_idx [B,K]`、`manifold_cluster_id [B,P]`。
   6. 若 distill 权重 >0：在 `torch.no_grad()` 下令 `output["manifold_teacher_tokens"]=FH.predict_candidate_tokens(scene_map,prop_in,q)`，形状 `[B,P,T,D]`。
3. pdm_score 与 trajectory 的算法同 main；proposals 恒为 32 条。agent 中 `compute_score(targets, pred["proposals"], test=False)` 只对这 32 条评分；`pad_loss` 开头新增红线断言 `pred["proposals"].shape[1]==config.proposal_num`。锚点只通过 `score_anchor_trajectories` 打分，零新增在线仿真。

**B. Lightning 验证（eval，非混合）**：本 agent 名称含 `perception_based`，`validation_step` 走自定义分支：`forward(features)`（hybrid 为 False）→ `compute_score(trajectory[:,None], test=True)`，**不调用 compute_loss**（这里更正协调者第 1 条的前提，但"显式入口"的结论不变）。验证评估的是 32 候选策略，与 main 可比；manifold 路径照常运行，锚点与损失均不参与。PL 验证可能处于 `inference_mode`，因此绝不能在验证中触发 grad 精修。

**C. 混合推理（`agent.compute_trajectory` → `_pad_model(features, hybrid_inference=True)`，外层 `torch.no_grad()`）**
1. 先完整执行 A 的第 1、2 步（eval 模式，没有 teacher）。
2. `pool=self._hybrid_pool(proposals.detach().float())`。锚点 logits 的计算分两种情况：manifold 开启时用 `_score_anchor_logits(pool.anchors, pool.nearest_proposal_idx, state)`（分块）；manifold 关闭时用 `score_external_trajectories(pool.anchors.to(scene_map.dtype), scene_map)`（E0 基线，此时禁止精修）。
3. 组装混合池：
   - `pool_traj = cat[proposals, anchors]`，形状 `[B,32+N,T,3]`。
   - `pool_logits = cat[pred_logit, anchor_logits]`。
   - `pool_ref = cat[arange(32), nearest_proposal_idx]`。
   - `pool_pdm = torch.sigmoid(pool_logits)[..., -1]`，与 main 的表达式相同，因此前 32 项等于在线 pdm。
4. `refine_mode!="none"` 时，调用 `refine_pool(score_fn=lambda t,r: self._score_anchor_logits(t,r,state)[0], ...)`，并用返回结果覆盖池。
5. 输出（**v2 重排不变量**）：
   - `proposals` 形状 `[B,32+N,T,3]`，`pred_logit` 形状 `[B,32+N,6]`，`pdm_score` 形状 `[B,32+N]`，`trajectory=proposals[b, argmax pdm_score]`。
   - 诊断键：`online_proposals [B,32,T,3]`、`online_pred_logit [B,32,6]`、`online_pdm_score [B,32]`、`hybrid_anchor_indices [B,N]`、`hybrid_nearest_proposal_idx [B,N]`、`hybrid_is_global [B,N]`。
   - 仅精修开启时额外输出：`refine_accepted [B]`、`refine_slot [B]`、`refine_gain [B]`、`refine_delta [B,T,3]`。
   - `proposal_list` 保持为 32 条的 refiner 列表。
- 所有开关关闭时：不出现任何新键，`forward` 新增的 kwarg 默认 False，输出与 main 完全一致。

## 4. 损失项与日志键

| 项 | 权重来源 | Stage 1 / joint | Stage 2 |
|---|---|---|---|
| 原 BCE/safety/rank/轨迹损失 | 现有字段 | 不变（输入换成 manifold 打分） | 不变 |
| `future_loss`（multihorizon） | `posttraj_future_loss_weight` | 生效，监督 matched 提案的 z_prop / F | 不计算（同 main） |
| `bi_anchor_jepa_loss`、`bi_anchor_path_loss` | `..._jepa_weight`、`..._path_weight` | enabled 时生效，与 future_loss **共享同一份** `encode_multihorizon_targets` | enabled 时在 stage2 分支单独编码一次并生效；缺少 `future_camera_features` 时 raise |
| anchor 损失（manifold 路径） | `posttraj_stage2_anchor_loss_weight` / joint 调度 | joint 且 weight>0 时生效 | `use_anchors` 时生效 |
| `cf_delta_loss`、`cf_antisym_loss` | `posttraj_cf_delta_align_weight`、`posttraj_cf_antisym_weight`（绝对权重） | 与 anchor 损失同步计算 | 同左 |
| `manifold_distill_loss` | `posttraj_manifold_distill_weight` | >0 时生效 | >0 时生效 |
| `tangent_scorer_distill_loss` | `posttraj_tangent_scorer_distill_weight` | >0 时生效 | >0 时生效 |

- 日志键只在对应功能开启时加入 loss dict（开关全关时日志键集合与 main 相同）：
  - M1：`delta_z_norm_prop`、`manifold_cluster_size_max`、`manifold_distill_loss`。
  - M2-A：`bi_anchor_jepa_loss`、`bi_anchor_jepa_loss_h{j}`、`bi_anchor_path_loss`、`bi_anchor_radius1/2`、`bi_anchor_synthetic_rate`、`bi_anchor_opposite_rate`。
  - M2-B：`cf_delta_loss`、`cf_antisym_loss`、`cf_safety_flip_rate`、`delta_z_norm_local_hard`、`delta_z_norm_balanced`（二者都来自 `AnchorScoreOutput.delta_norm` 按 `is_local_hard` 分组取均值）。
  - M3：`tangent_delta_logit_abs`（非 medoid 提案上 |delta_logit_final| 的均值）。
- `PostTrajAnchorLossOutput` 末尾追加 5 个默认值为 None 的字段：`cf_delta_loss, cf_antisym_loss, cf_safety_flip_rate, delta_z_norm_local_hard, delta_z_norm_balanced`。
- `posttraj_anchor_loss` 额外收集 `sample.nearest_proposals` 和 `sample.is_local_hard`，转成 `[B,A]` 张量；manifold 开启时改为调用 `score_anchor_trajectories`。

## 5. 参数命名、Stage 2 白名单、ckpt 加载、DDP

- **命名**：`_future_predictor` 内的新参数只能以 `delta_`、`lowrank_` 开头（`tangent_` 作保留前缀），不得以 `full_` 开头；scorer 内的新参数一律以 `tangent_` 开头；`_hybrid_pool` 没有参数。`MANIFOLD_PARAM_PREFIXES` 是唯一的前缀来源，lr 分组和加载白名单都引用它。
- **`configure_posttraj_stage2_trainable`**：`candidate_prefixes` 中追加 `"delta_","tangent_","lowrank_"`。scorer 的新模块按现有规则自动开放（`pred_col_agent.`/`pred_area.` 除外）。backbone、EMA、trajectory_head、`_future_predictor.full_` 的冻结断言保持不变；`all_candidate_*` 维持冻结（同 main）。
- **`initialize()`**：
  - manifold 和 tangent 都关闭（即无新参数）时，保持 `strict=True`。
  - 否则用 `strict=False` 加载，并断言：`unexpected` 为空；`missing` 中每个键都以 `"_pad_model."+p`（p∈`MANIFOLD_PARAM_PREFIXES`）开头。加载后打印缺失键数量（新模块保持零初始化或默认初始化）。
  - ckpt 含新模块但配置关闭时，会出现 unexpected 键 → 报错（预期行为）。
- **lr 分组**（`get_optimizers`）：两个分支都把 manifold 参数从原有组里剔除，放进独立组，设置 `lr=lr·scale` 并带自定义键 `"lr_scale": scale`；该组为空时不创建。任何参数不得出现在两个组里。
  - `PostTrajStage2ScheduleCallback` 改为 `pg["lr"]=lr*pg.get("lr_scale",1.0)`，原有组没有该键，行为与 main 相同。
  - 开关全关时，param_groups 与 main 一致。
- **DDP 未使用参数分析**（manifold 配置一律沿用 `ddp_find_unused_parameters_true`；单卡用 auto，不受影响）：
  - `scorer.external_temporal_pos`、`scorer.external_scene_proj`：manifold 下**始终未使用**，因为旧的 external pose token 路径被废弃。
  - `delta_cf_head`：cf 和 antisym 权重都为 0，或当步不计算锚点（joint warmup、Stage A）时未使用。
  - `lowrank_*`：tangent scorer 开启且当步没有 multihorizon 损失（Stage 2，或 future 权重为 0）时未使用。
  - 其余 `delta_*`、`tangent_*` 每步都被在线提案使用。K==P 时 delta 行虽被屏蔽，但仍在计算图内，算作已使用。
  - 现有的 `full_decoder`/`full_queries`/`full_norm` 在 full 模式下未使用（同 main）。

## 6. 文件归属（并行实现，严格不重叠）

**opus-core**（下一步）：
- `PF/manifold_geometry.py`（新）：实现 §2.1 全部内容。
- `PF/modules.py`：实现 §2.2 和 §2.3，包括 `TangentDeltaBlock`、`IntraClusterSALayer`、NamedTuple 定义、`MANIFOLD_PARAM_PREFIXES`，以及 `decode_full_latent` 的编码抽取（逐位不变）。
- `PF/multihorizon.py`：实现 §2.4 前半部分。
- `PF/manifold_losses.py`（新）：实现 cf 损失与 distill 损失。
- `PF/tangent_refine.py`（新）：实现 §2.5。
- `PF/__init__.py`：追加导出几何函数、NamedTuple 和常量。**不要导入 `hybrid_anchor_pool`**，由 model 直接从该文件导入。

**sonnet-pool**：
- `PF/hybrid_anchor_pool.py`（新）：实现 §2.6；从 `.manifold_geometry` 导入 `pairwise_trajectory_distance`、`wrap_angle`；在 core 完成之前先按 §2.1 的签名编写。
- `score_module/posttraj_stage2_sampler.py`：实现 §2.7。

**haiku-config**：
- `drive_jepa_config.py`：加入 §1 的全部字段，并实现 `validate_manifold_config`。
- `navsim_v1/navsim/planning/script/config/common/agent/drive_jepa_perception_based_agent.yaml`：写入全部新字段及默认值，字符串取值加引号（如 `'none'`）。
- `navsim_v1/scripts/training/run_posttraj_future_stageA.sh`：每个字段对应一个大写同名环境变量，默认值等于配置默认值，形如 `POSTTRAJ_MANIFOLD_DELTA_ENABLED="${...:-false}"`，并以 `agent.config.<field>=${VAR}` 透传；在 echo 区新增一行 manifold 摘要。

**sonnet-integration**：
- `drive_jepa_model.py`：
  - 调用 `validate_manifold_config`。
  - offsets 校验按 §1 第 5 条放宽。
  - 构造 FH 时传入新 kwargs（`yaw_weight=config.posttraj_stage2_yaw_weight`）。
  - `posttraj_hybrid_infer_enabled` 时构建 `_hybrid_pool`（`load_anchor_bank(config.anchor_trajectory_path or "./data/8192.npy")`）。
  - 实现 §3 中 A、C 两个分支，以及 `score_anchor_trajectories`、`_score_anchor_logits`（含分块）、精修调用和结果写回。
  - 修改 `configure_posttraj_stage2_trainable`。
  - `score_external_trajectories` 不改。
- `drive_jepa_agent.py`：
  - `forward(..., hybrid_inference)` 透传参数；覆盖 `compute_trajectory`。
  - 修改 `initialize` 的加载策略和 `get_optimizers` 的分组；修改 `PostTrajStage2ScheduleCallback`。
  - `posttraj_anchor_loss` 改走 manifold 路径并计算 cf 损失；`PostTrajAnchorLossOutput` 扩展字段。
  - `pad_loss`：加红线断言，复用同一份目标编码，加入 bi-anchor 和 distill 损失与相应日志。
  - `posttraj_stage2_loss`：加入 bi-anchor、cf、distill 损失与相应日志。
- 测试（由测试子代理负责，建议放在 `navsim_v1/tests/manifold_delta/`）：使用小维度（D=32、heads=4，T=8、P=32 不变）。模型级测试用 stub 替换 `ImgEncoder`（返回 `[1,512,B,D]` 元组），并设 `traj_bev=False`。

## 7. 单元测试必须覆盖的不变量

1. **全开关关闭**：state_dict 键集合与 main 完全相同；同一 seed、同一输入下 forward 的所有键和值与 main 逐位一致（CPU fp32）；旧 ckpt 能以 strict 方式加载；optimizer param_groups 与 main 一致；日志键集合不变。
2. **`encode_relative_delta`**：traj==ref 时 8 个通道全为 0，`dist` 严格为 0 且梯度有限；对两条轨迹施加同一全局 SE(2) 变换时输出不变；yaw 跨 ±π 时 dψ 很小；在 bf16 autocast 下输出仍为 fp32；normalize 输出等于 `asinh(raw/scale)`。
3. **K-Medoids**：结果确定（重复调用相同）；medoid 互异；`cluster_id[medoid_idx[k]]==k`；无空簇；32 条完全相同的提案不崩溃；K==P 时全部为 medoid。
4. **P_delta / rollout**：零初始化时 `delta≡0`、`z_prop==z_base[cluster]`；medoid 行严格为 0；与参考提案重合的锚点 `|delta|<1e-5`；K==P 时 `z_prop` 与 `predict_candidate_tokens`（全量 32 条）allclose；`delta_layers=0` 时不注册 `delta_*`/`lowrank_*` 且所有增量为 0。
5. **纯残差一致性**：精修打分函数在 Δa=0 时对池内每个候选复现 `pool_logits`（allclose 1e-5），覆盖在线提案（含 medoid）和锚点两类。
6. **M3**：medoid 行 delta_logits 恰为 0；零初始化时提案 logits 等于 `base_logits[cluster]`；在线提案的 logits 与是否存在锚点、锚点是谁无关；锚点 logits 满足置换与分块不变性；没有 NaN（包括刻意构造的空掩码行）。
7. **梯度边界**：anchor/cf 损失对 `z_prop`、`z_base`、`scene_map`、`q`、`base_logits`、`keys` 没有梯度；`delta_zero_proj`、`tangent_delta_score_head` 在零初始化下第一步就能得到非零梯度（包括 full 加 legacy scorer、只读 F 的配置）；`lowrank_v_proj` 第一步梯度在结构上恰为 0（dz≡0），从第二步开始非零。
8. **低秩**：零初始化时 ΔF=0；dz=0 的行等于 F_base；`decode_all_latents(...,1)` 与旧实现逐位一致；`decode_full_latent` 在 offset 1..4 上与旧实现逐位一致。
9. **multihorizon**：传入 `encoded_targets` 时损失值与旧调用相同；full 模式的多 offset 仅在 manifold 下可用；EMA 编码只执行一次（mock 调用计数）。
10. **选锚**：所选锚点落在半径带内；优先异侧；合成锚点的 `mean_t‖xy−xy*‖` 等于带中点；`q_index` 合法；结果确定。`path_loss` 能对 ẑ1、ẑ2 都产生梯度。
11. **cf 损失**：gather 索引正确；翻转加权正确；没有 local-hard 配对时损失为 0 且保留计算图；`cf_delta(0)==0`。
12. **混合池**：输出形状正确；`global_indices` 确定、互异且缓存；局部集合排除全局锚点；整体无重复；`nearest` 等于 argmin；与 numpy 距离一致（1e-5）；224/96 与 992/256 两套配置、B>1 均能运行；buffer 不进入 state_dict。
13. **Sampler**：`nearest_proposals` 为 int64、取值范围正确、等于 argmin；固定 seed 下原有字段与修改前一致。
14. **模型混合推理**：proposals 形状为 `[B,32+N]`；`trajectory==proposals[argmax pdm]`（含精修被接收的情况）；混合开关关闭或训练模式下传 `hybrid_inference=True` 会 raise；非混合模式下 proposals 恒为 32。
15. **精修**：steps=0 或 lr=0 时结果不变；接收条件满足"新分数大于原最大值，且安全概率 ≥ s0−tol"；信任域被遵守；在外层 `no_grad` 下能运行，在 `inference_mode` 下 raise；fanout 的 8 个方向与时间剖面正确；结果确定。
16. **Stage 2 / 加载 / 优化器**：Stage 2 下新参数可训练且冻结断言通过；`initialize()` 白名单逻辑正确（非法 missing 或任何 unexpected 都 raise）；lr 分组无重复参数，`lr_scale` 在 schedule callback 中保持生效。
17. `validate_manifold_config` 对 §1 中每条非法组合都 raise；bf16 autocast 下前向和反向都能运行。

## 8. 风险、歧义与取舍

1. **低秩初始化（实现阶段修正）**：只要 V 或 U 置零，ΔF 对 dz 的 Jacobian 在初始时就为 0。在 full 加 legacy scorer、offset 1 的配置下，dz 只被 ΔF 使用，结果是 `delta_zero_proj` 拿不到梯度，dz 恒为 0，V 也拿不到梯度，形成死锁。实测中只能依靠约 1e-9 的 GEMM 舍入噪声被 Adam 放大才逃逸出来。因此 U、V 都用默认初始化，初始时 ΔF=0 由 dz≡0 加纯残差（straight-through 精确零）保证。`lowrank_in_norm` 取 eps=1.0，用来避免 dz≈0 时 LN 的增益约为 316。
2. **纯残差基线相减是新增设计**：P_delta、ΔF、delta_logits、cf 都减去基点值，代价是在参考点上多算一次（只有 K、P 或 2 行）。好处是保证三条路径（提案、锚点、精修）一致、精修门控公平，并在结构上满足"medoid 自身增量为 0"。
3. **tangent scorer 从 main ckpt 冷启动时，簇内候选分数并列**：零初始化下同簇成员取相同的 base 分，选优退化为只在 8 个 medoid 中选。建议 Stage 2 设 `lr_scale≥10`（SafetyFinal 的 LR 为 1e-6），并开启 distill，或从 manifold 版 Stage 1 起训。legacy scorer 不受此影响，因为它仍能看到各提案自己的 q 和轨迹。
4. **规格中 "P_base(a_m)" 的解读**：按字面实现为"在 a_m 上重新跑一次 base decoder"，每个样本多 2 次解码，而不是复用 z_prop。合成锚点借用最近提案的 q。
5. **锚点特征的参考点分工**：P_delta 以最近提案 k(j) 为参考；M3 的 φ 和 dz 以所属簇的 medoid 为参考，这样 `base_logits[c]+delta` 的分解自洽。
6. **cf 对齐只用 local_hard 配对**（依据规格标题）：balanced 锚点可能离提案十几米，差分不具有切空间意义，但其 `delta_norm` 仍会记录。SmoothL1 的 β 固定为 0.1；如需调参，再提升为配置项。
7. **梯度边界采纳协调者建议**：锚点路径对参考量全部 detach，`candidate_decoder` 不再接收锚点梯度，这与 main 不同（main 中锚点会训练 candidate 路径）。锚点信号改为进入 P_delta、打分器和 cf 头。
8. **低秩残差的使用范围**：只被 legacy scorer 和 offset-1 的 JEPA 使用。在 tangent scorer 下，它只在 Stage 1 通过 JEPA 得到训练，属于预期内的未使用。
9. **Stage 2 开启 bi-anchor 的成本**：每步多一次 EMA ViT-L 前向（no_grad），并要求缓存中有 future cameras。
10. **E0 基线**：允许在没有 manifold 的情况下做混合推理（锚点走 `score_external_trajectories`，不能精修），便于把"池扩容"的效果单独拿出来评估。
11. **超出本轮文件归属的部分**：navsim_v2 评测使用独立的模型副本 `navsim_v2/navsim/agents/drive_jepa_posttraj_v2/`（较旧的分叉，且 strict 加载），本设计只在输出契约层面兼容 v2 重排，真正在 v2 上运行需要另行移植。v1 的 `run_create_submission_pickle.py` 直接调用 `agent.forward`（批大小 64），不会走混合推理，需要指派人员透传 `hybrid_inference`。
12. **`delta_cf_head` 的注册条件**：只要 manifold 开启且 `delta_layers≥1` 就注册，与 cf 权重无关，从而保证 state_dict 结构只由架构开关决定。
13. **独立审查（opus，基线 diff sha1=18bb3bd03f68）后的修正**：
    - BLOCKER-1（M3 锚点路径的零基线梯度）：见 §2.3 `score_anchors_tangent`。
    - MAJOR-1（`tangent_dz_norm` 增益）：改为 eps=1.0，与 `lowrank_in_norm` 一致。
    - MAJOR-2（tangent scorer 冷启动时簇内并列）：新增 `posttraj_tangent_scorer_distill_weight`（默认 0）。teacher 是同一打分器的 legacy 前向，在 no_grad 下用 P_base 全量 32 条 token 计算；只在训练期计算，输出键为 `tangent_teacher_logits`。
    - MAJOR-3（归因混杂）：E1 与 E0-S2 之间同时改变了锚点参考和 delta 两个因素。报告中按 E0-S2 → E1-NoDelta → E1 拆分归因。
    - m1：manifold 开启时训练锚点保持 fp32，与推理一致；bf16 在 |x|>32m 时 ulp 为 0.25m。
    - m2：锚点路径的 scene tokens 做 detach。
    - m7：见 `min_gain`。
    - 其余 MINOR 见实验目录 scratch/review。

14. **Iter1（K=32，已回滚）**：把 M1 launcher 的默认 K 改为 32（commit 7f316e5）后，在 minitest256 门禁上 EPDMS 净下降（p32 三对均值 −0.0023），NC/DAC/TTC 有个别退化；而且 K=32 训练出的 manifold 锚点几乎不再被选中，K=8 时混合池的增益也随之消失。该改动已由 801fdd1 回滚，K 默认仍为 8，细节见实验目录 PROGRESS.md。

15. **Iter2（分支 `exp/iter2-anchor-ext-pose`，单变量：manifold 锚点的 pose token 来源）**
    - 诊断依据（E1 诊断建议 ⑤）：锚点借最近在线提案的 native q 打分会继承该提案的分数（E0-S2 权重下全局锚点 bias +0.311，锚点预测与最近提案预测的相关为 0.939，而两者 GT 的相关只有 0.304），换成 external pose token 后 bias 为 −0.005、相关 0.313、选锚率 0.03。
    - 改动：新增 `posttraj_manifold_anchor_pose_source`（默认 'nearest'，与原行为逐位一致）；取 'external' 时，`_score_anchor_logits` 的 legacy 分支以 `scorer.external_pose_tokens(anchors, sg(scene))` 作为 ref_pose，训练锚点（anchor 损失；cf 头只读 Δ_ext，不受影响）与混合池锚点（h256/h1024）共用这一处，z_ext 仍为 sg(z_prop)[k]+Δ_ext，不新增任何参数或 state_dict 键。
    - 校验：取值只能是 'nearest' 或 'external'；'external' 要求 manifold 开启，且与 tangent scorer（其锚点打分不读 pose token）和 refine（Top-M 含在线提案，external pose 会让零偏移下不再复现其 native q 分数，破坏纯残差契约）互斥，违规时 raise。
    - 训练：Stage 2 下 `scorer.trajectory_embed`、`scorer.external_scene_proj`、`scorer.external_temporal_pos` 本来就可训练，且在基础 lr 组（不乘 `posttraj_manifold_lr_scale`）；取 'external' 时它们接收锚点损失梯度，§5 中"external_* 在 manifold 下始终未使用"仅对 'nearest' 成立。
    - launcher 默认仍为 'nearest'，队列用 `POSTTRAJ_MANIFOLD_ANCHOR_POSE_SOURCE=external` 开启（`run_posttraj_future_stageA.sh` 透传），单测见 `test_iter2_*`。
