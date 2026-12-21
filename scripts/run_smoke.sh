#!/bin/bash
# 30-step smoke: environment + data + forward/backward + one validation pass (step 20); no checkpoint kept.
#   bash scripts/run_smoke.sh [NPROC]          # default 8 GPUs, batch 8
#   BATCH=4 STEPS=50 bash scripts/run_smoke.sh 4
set -uo pipefail
. "$(dirname "$0")/_env.sh"
NPROC=${1:-8}; STEPS=${STEPS:-30}; BATCH=${BATCH:-8}
OUT="$RUNS/smoke_$(date +%m%d_%H%M%S)"
[ -f "$IW_TREE/meta/info.json" ] || "$PYTHON" "$ROOT/scripts/prepare_data.py"
GC=""; [ "${GRAD_CKPT:-0}" = 1 ] && GC="--grad-checkpoint"
cd "$CODE"
recipe_args
"$PYTHON" -m accelerate.commands.launch --config_file scripts/accelerate_configs/accelerate_zero1_ds_autocast.yaml \
  --num_processes "$NPROC" --num_machines 1 --machine_rank 0 --main_process_port $((29600 + RANDOM % 300)) \
  scripts/action_space/12_train_primitive_ddp.py "${RECIPE[@]}" \
  --epochs 1 --batch "$BATCH" --val-every 20 --out "$OUT" \
  --max-steps "$STEPS" --val-samples 64 --save-every 1000000 --log-every 5 $GC ${EXTRA:-}
rc=$?
echo "[$(date)] smoke rc=$rc out=$OUT"
exit $rc
