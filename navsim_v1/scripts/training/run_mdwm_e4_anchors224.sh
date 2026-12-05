#!/usr/bin/env bash
# Idea 3 E4: trains 32 hard + 192 balanced = 224 total anchors.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export POSTTRAJ_STAGE2_NUM_BALANCED=192
export MDWM_E4_BASE="${MDWM_E4_BASE:-run_mdwm_e3_m1m2m3.sh}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-MDWM_E4_Anchors224}"

exec bash "${SCRIPT_DIR}/${MDWM_E4_BASE}" "$@"
