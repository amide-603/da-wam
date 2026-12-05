#!/usr/bin/env bash
# Idea 3 M1: manifold delta with configurable medoids and layers.
# Iter1 (exp/iter1-k32-online): K defaults to proposal_num=32, so every online proposal is its
# own medoid and is scored on its exact P_base tokens (no K-medoid quantization of the 32 online
# proposals); the manifold delta then only acts on the training / inference anchors.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export POSTTRAJ_MANIFOLD_DELTA_ENABLED=true
export POSTTRAJ_MANIFOLD_NUM_MEDOIDS="${POSTTRAJ_MANIFOLD_NUM_MEDOIDS:-32}"
export POSTTRAJ_MANIFOLD_DELTA_LAYERS="${POSTTRAJ_MANIFOLD_DELTA_LAYERS:-1}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-MDWM_E1_M1}"

exec bash "${SCRIPT_DIR}/run_mdwm_stage2.sh" "$@"
