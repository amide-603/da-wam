#!/usr/bin/env bash
# Idea 3 M1+M2+M3: adds tangent difference scorer to M1+M2.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export POSTTRAJ_TANGENT_DIFF_SCORER_ENABLED=true
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-MDWM_E3_M1M2M3}"

exec bash "${SCRIPT_DIR}/run_mdwm_e2_m1m2.sh" "$@"
