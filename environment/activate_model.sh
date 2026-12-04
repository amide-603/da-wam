#!/usr/bin/env bash
if [[ -n "${ZSH_VERSION:-}" ]]; then
    DA_WAM_ACTIVATION_SCRIPT="${(%):-%x}"
else
    DA_WAM_ACTIVATION_SCRIPT="${BASH_SOURCE[0]}"
fi
DA_WAM_ROOT="$(cd "$(dirname "${DA_WAM_ACTIVATION_SCRIPT}")/.." && pwd)"
unset DA_WAM_ACTIVATION_SCRIPT
export DA_WAM_ROOT
export MODEL_ENV="${MODEL_ENV:-${CONDA_PREFIX:-/home/myuser/miniconda3/envs/drive-jepa}}"
export PATH="${MODEL_ENV}/bin:${PATH}" CONDA_PREFIX="${MODEL_ENV}" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME LD_PRELOAD
MODEL_SITE_PACKAGES="$("${MODEL_ENV}/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" || return 1
export LD_LIBRARY_PATH="${MODEL_SITE_PACKAGES}/torch/lib:${MODEL_ENV}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}:/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/usr/local/cuda/compat/lib"
export NAVSIM_DEVKIT_ROOT="${DA_WAM_ROOT}/navsim_v1"
export PROJECT_ROOT="${DA_WAM_ROOT}"
export VJEPA2_ROOT="$(realpath -m "${VJEPA2_ROOT:-${DA_WAM_ROOT}/third_party/vjepa2}")"
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${VJEPA2_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
