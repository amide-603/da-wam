#!/usr/bin/env bash
# Idea 3 M1: manifold delta with configurable medoids and layers.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export POSTTRAJ_MANIFOLD_DELTA_ENABLED=true
export POSTTRAJ_MANIFOLD_NUM_MEDOIDS="${POSTTRAJ_MANIFOLD_NUM_MEDOIDS:-8}"
export POSTTRAJ_MANIFOLD_DELTA_LAYERS="${POSTTRAJ_MANIFOLD_DELTA_LAYERS:-1}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-MDWM_E1_M1}"

exec bash "${SCRIPT_DIR}/run_mdwm_stage2.sh" "$@"
