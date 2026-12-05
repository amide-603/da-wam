#!/usr/bin/env bash
# Idea 3 M1+M2: bi-anchor JEPA with configurable delta alignment weight.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export POSTTRAJ_BI_ANCHOR_JEPA_ENABLED=true
export POSTTRAJ_CF_DELTA_ALIGN_WEIGHT="${POSTTRAJ_CF_DELTA_ALIGN_WEIGHT:-0.25}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-MDWM_E2_M1M2}"

exec bash "${SCRIPT_DIR}/run_mdwm_e1_m1.sh" "$@"
