#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINING_SCRIPTS="$ROOT/navsim_v1/scripts/training"
case "${1:-}" in
 stage-a) shift; exec bash "$TRAINING_SCRIPTS/run_posttraj_future_stageA.sh" "$@" ;;
 stage1) shift; exec bash "$TRAINING_SCRIPTS/run_posttraj_future_joint30.sh" "$@" ;;
 stage2) shift; : "${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to your Stage 1 epoch 15 checkpoint}"; export CHECKPOINT_PATH; exec bash "$TRAINING_SCRIPTS/run_posttraj_joint_e15_safety_final.sh" "$@" ;;
 *) echo 'Usage: train_navsim.sh stage-a|stage1|stage2' >&2;exit 2 ;;
esac
