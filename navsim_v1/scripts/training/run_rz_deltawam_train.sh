#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NUM_GPUS="${NUM_GPUS:-8}"
BATCH_SIZE="${BATCH_SIZE:-8}"
WARMSTART_CKPT="${WARMSTART_CKPT:-}"
FREEZE_BACKBONE="${FREEZE_BACKBONE:-False}"
FUTURE_ENABLED="${FUTURE_ENABLED:-True}"

if [[ -n "$WARMSTART_CKPT" ]]; then
  WARMSTART_CKPT="$(realpath -m "$WARMSTART_CKPT")"
fi
if [[ "$NUM_GPUS" -gt 1 ]]; then
  export TRAINER_STRATEGY="${TRAINER_STRATEGY:-ddp}"
fi
export NUM_GPUS BATCH_SIZE
export CHECKPOINT_PATH=""
export PROPOSAL_NUM=256
export LORA_RANK=32
export POSTTRAJ_STAGE2_ENABLED=false
export POSTTRAJ_JOINT_ENABLED=false
export POSTTRAJ_SAFETY_HARD_ENABLED=true
export POSTTRAJ_FUTURE_ENABLED="$FUTURE_ENABLED"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-RZ_DeltaWAM}"

exec bash "$SCRIPT_DIR/run_posttraj_future_stageA.sh" \
  +agent.config.rz_deltawam_enabled=True \
  "+agent.config.rz_warmstart_ckpt_path=$WARMSTART_CKPT" \
  "+agent.config.rz_freeze_backbone_all=$FREEZE_BACKBONE" \
  +agent.config.encoder_lr_scale=0.1 \
  "$@"
