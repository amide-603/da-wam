"""
conftest.py – inject sys.modules stubs for heavy deps only when they are NOT
already installed (e.g. when running outside the da-wam conda environment).

In the da-wam conda environment (activate.sh) all packages are present and
this file does nothing.  In a minimal CI environment stubs are injected so
that tests can still import the agent modules.

Detection: use importlib.util.find_spec; stub only packages that resolve to None.
"""
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import types

# ── Determine which packages need stubs ───────────────────────────────────────
_CANDIDATE_STUB_PACKAGES = ["nuplan", "mmcv", "mmdet", "pyquaternion", "nuscenes"]
_STUB_PACKAGES = frozenset(
    p for p in _CANDIDATE_STUB_PACKAGES
    if importlib.util.find_spec(p) is None
)

if _STUB_PACKAGES:
    import warnings
    import torch
    import torch.nn as nn

    warnings.warn(
        f"conftest: injecting stubs for missing packages: {sorted(_STUB_PACKAGES)}. "
        "Run inside the da-wam conda environment for full real-dep coverage.",
        stacklevel=1,
    )

    # ── _AutoClass: universal stub for imported names ─────────────────────────
    class _AutoClass:
        """Universal stub – callable, subclassable, attribute access returns itself."""

        def __init__(self, *args, **kwargs):
            pass

        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__(**kwargs)

        def __call__(self, *args, **kwargs):
            if args and callable(args[0]) and not kwargs:
                return args[0]  # identity decorator
            return self.__class__()

        def __class_getitem__(cls, item):
            return cls

        def __getattr__(self, name):
            return self.__class__

        def __iter__(self):
            return iter([])

        def __len__(self):
            return 0

        def __bool__(self):
            return True

        @classmethod
        def __get_validators__(cls):
            yield lambda v: v

        def __getitem__(self, key):
            return self.__class__()

        def __setitem__(self, key, value):
            pass

    # ── Auto-stub meta path finder ────────────────────────────────────────────
    _REAL_DUNDERS = frozenset({
        "__name__", "__loader__", "__package__", "__spec__",
        "__file__", "__path__", "__all__", "__builtins__",
        "__doc__", "__cached__",
    })

    class _AutoStubLoader(importlib.abc.Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            module.__file__ = f"<stub:{module.__name__}>"
            module.__all__ = []

            def __getattr__(name, _ac=_AutoClass, _rd=_REAL_DUNDERS):
                if name in _rd:
                    raise AttributeError(name)
                return _ac

            module.__getattr__ = __getattr__

    class _AutoStubFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            root = fullname.split(".")[0]
            if root not in _STUB_PACKAGES:
                return None
            if fullname in sys.modules:
                return None
            spec = importlib.machinery.ModuleSpec(
                fullname,
                _AutoStubLoader(),
                is_package=True,
            )
            return spec

    sys.meta_path.insert(0, _AutoStubFinder())

    # ── Specific stub classes that must be real nn.Module subclasses ──────────
    class _AutoEnumMeta(type):
        def __getattr__(cls, name):
            return name

    class _TrackedObjectType(metaclass=_AutoEnumMeta):
        pass

    class _TrajectorySampling:
        def __init__(self, *args, **kwargs):
            pass

    class _SemanticMapLayer(metaclass=_AutoEnumMeta):
        pass

    class _Quaternion:
        def __init__(self, w=1.0, x=0.0, y=0.0, z=0.0,
                     axis=None, angle=None, matrix=None, array=None, **kw):
            import numpy as _np
            if array is not None:
                self.w, self.x, self.y, self.z = (
                    float(array[0]), float(array[1]), float(array[2]), float(array[3])
                )
            else:
                self.w, self.x, self.y, self.z = float(w), float(x), float(y), float(z)

        @property
        def rotation_matrix(self):
            import numpy as _np
            return _np.eye(3)

        def __mul__(self, other):
            return self

        def normalise(self):
            return self

        def __iter__(self):
            yield self.w; yield self.x; yield self.y; yield self.z

    class _Registry(_AutoClass):
        def __init__(self, name=""):
            self._name = name
            self._module_dict = {}

        def register_module(self, name=None, force=False, module=None):
            if module is not None:
                self._module_dict[name or module.__name__] = module
                return module
            def _deco(cls):
                self._module_dict[name or cls.__name__] = cls
                return cls
            return _deco

        def build(self, cfg, **kwargs):
            return None

        def get(self, key):
            return self._module_dict.get(key)

    ATTENTION = _Registry("attention")
    FEEDFORWARD_NETWORK = _Registry("feedforward_network")
    POSITIONAL_ENCODING = _Registry("positional_encoding")
    TRANSFORMER_LAYER = _Registry("transformer_layer")
    TRANSFORMER_LAYER_SEQUENCE = _Registry("transformer_layer_sequence")

    def _identity_deco(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        def _wrap(fn):
            return fn
        return _wrap

    class _BaseModule(nn.Module):
        def __init__(self, init_cfg=None):
            super().__init__()

    class _TransformerLayerSequence(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    class _MultiScaleDeformableAttention(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    class _LearnedPositionalEncoding(nn.Module):
        def __init__(self, num_feats=128, row_num_embed=50, col_num_embed=50, **kw):
            super().__init__()
            self.row_embed = nn.Embedding(row_num_embed, num_feats)
            self.col_embed = nn.Embedding(col_num_embed, num_feats)
            self._num_feats = num_feats

        def forward(self, mask):
            B, H, W = mask.shape
            return torch.zeros(B, self._num_feats * 2, H, W, device=mask.device)

    class _ConfigDict(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError:
                raise AttributeError(name)
        def __setattr__(self, name, value):
            self[name] = value

    def _xavier_init(module, gain=1, bias=0, distribution="normal"):
        pass

    def _constant_init(module, val, bias=0):
        pass

    def _multi_scale_deformable_attn_pytorch(*args, **kwargs):
        return args[0] if args else None

    def _build_activation_layer(cfg):
        return nn.ReLU()

    def _build_norm_layer(cfg, num_features):
        return cfg.get("type", "BN"), nn.BatchNorm1d(num_features)

    def _build_feedforward_network(cfg, default_args=None):
        return None

    def _build_attention(cfg, default_args=None):
        return None

    def _build_from_cfg(cfg, registry, default_args=None):
        return None

    def _import_modules_from_strings(*args, **kwargs):
        pass

    def _digit_version(version_str):
        return tuple(int(x) for x in str(version_str).split(".")[:3] if x.isdigit())

    class _ExtModule:
        def __getattr__(self, name):
            return lambda *a, **kw: None

    def _load_ext(name, funcs):
        return _ExtModule()

    def _override(modpath, **attrs):
        """Force-set attributes on an auto-stub (or create module if needed)."""
        if modpath not in sys.modules:
            m = types.ModuleType(modpath)
            m.__file__ = f"<stub:{modpath}>"
            m.__path__ = []
            sys.modules[modpath] = m
        else:
            if "__file__" not in sys.modules[modpath].__dict__:
                sys.modules[modpath].__file__ = f"<stub:{modpath}>"
            if "__path__" not in sys.modules[modpath].__dict__:
                sys.modules[modpath].__path__ = []
        sys.modules[modpath].__dict__.update(attrs)
        if "__getattr__" not in attrs:
            def __getattr__(name, _ac=_AutoClass):
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                return _ac
            sys.modules[modpath].__getattr__ = __getattr__

    def _wire(parent, child_attr, child_modpath):
        if parent in sys.modules and child_modpath in sys.modules:
            setattr(sys.modules[parent], child_attr, sys.modules[child_modpath])

    # nuplan
    _override("nuplan.common.actor_state.tracked_objects_types",
              TrackedObjectType=_TrackedObjectType)
    _override("nuplan.planning.simulation.trajectory.trajectory_sampling",
              TrajectorySampling=_TrajectorySampling)
    _override("nuplan.common.maps.abstract_map",
              SemanticMapLayer=_SemanticMapLayer, AbstractMap=_AutoClass)
    _override("nuplan.common.actor_state.state_representation",
              StateSE2=_AutoClass, StateVector2D=_AutoClass, TimePoint=_AutoClass)
    _override("nuplan.common.maps.nuplan_map.map_factory",
              get_maps_api=lambda *a, **kw: None)
    _override("nuplan.database.maps_db.gpkg_mapsdb", MAP_LOCATIONS={})
    _override("nuplan.database.utils.pointclouds.lidar", LidarPointCloud=_AutoClass)

    # pyquaternion
    if "pyquaternion" in _STUB_PACKAGES:
        _override("pyquaternion", Quaternion=_Quaternion)

    # mmcv
    if "mmcv" in _STUB_PACKAGES:
        _override("mmcv",
                  ConfigDict=_ConfigDict,
                  deprecated_api_warning=_identity_deco,
                  build_from_cfg=_build_from_cfg)
        _override("mmcv.utils",
                  ConfigDict=_ConfigDict,
                  build_from_cfg=_build_from_cfg,
                  deprecated_api_warning=_identity_deco,
                  import_modules_from_strings=_import_modules_from_strings,
                  TORCH_VERSION=torch.__version__,
                  digit_version=_digit_version,
                  to_2tuple=lambda x: (x, x) if not isinstance(x, (tuple, list)) else tuple(x))
        _override("mmcv.utils.ext_loader", load_ext=_load_ext)
        _override("mmcv.cnn",
                  Linear=nn.Linear,
                  build_activation_layer=_build_activation_layer,
                  build_norm_layer=_build_norm_layer,
                  xavier_init=_xavier_init,
                  constant_init=_constant_init)
        _override("mmcv.cnn.bricks.registry",
                  ATTENTION=ATTENTION,
                  FEEDFORWARD_NETWORK=FEEDFORWARD_NETWORK,
                  POSITIONAL_ENCODING=POSITIONAL_ENCODING,
                  TRANSFORMER_LAYER=TRANSFORMER_LAYER,
                  TRANSFORMER_LAYER_SEQUENCE=TRANSFORMER_LAYER_SEQUENCE)
        _override("mmcv.cnn.bricks.transformer",
                  TransformerLayerSequence=_TransformerLayerSequence,
                  build_feedforward_network=_build_feedforward_network,
                  build_attention=_build_attention)
        _override("mmcv.runner.base_module",
                  BaseModule=_BaseModule,
                  ModuleList=nn.ModuleList,
                  Sequential=nn.Sequential)
        _override("mmcv.runner",
                  force_fp32=_identity_deco,
                  auto_fp16=_identity_deco)
        _override("mmcv.ops.multi_scale_deform_attn",
                  MultiScaleDeformableAttention=_MultiScaleDeformableAttention,
                  multi_scale_deformable_attn_pytorch=_multi_scale_deformable_attn_pytorch)
        _wire("mmcv", "utils", "mmcv.utils")
        _wire("mmcv", "cnn", "mmcv.cnn")
        _wire("mmcv", "runner", "mmcv.runner")
        _wire("mmcv", "ops", "mmcv.ops")
        _wire("mmcv.cnn", "bricks", "mmcv.cnn.bricks")
        _wire("mmcv.cnn.bricks", "registry", "mmcv.cnn.bricks.registry")
        _wire("mmcv.cnn.bricks", "transformer", "mmcv.cnn.bricks.transformer")
        _wire("mmcv.runner", "base_module", "mmcv.runner.base_module")
        _wire("mmcv.ops", "multi_scale_deform_attn", "mmcv.ops.multi_scale_deform_attn")
        _wire("mmcv.utils", "ext_loader", "mmcv.utils.ext_loader")

    # mmdet
    if "mmdet" in _STUB_PACKAGES:
        _override("mmdet.models.utils.positional_encoding",
                  LearnedPositionalEncoding=_LearnedPositionalEncoding)
