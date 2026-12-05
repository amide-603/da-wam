#!/usr/bin/env bash
# Idea 3 E1 baseline: manifold without delta (delta layers = 0).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export POSTTRAJ_MANIFOLD_DELTA_LAYERS=0
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-MDWM_E1_NoDelta}"

exec bash "${SCRIPT_DIR}/run_mdwm_e1_m1.sh" "$@"
