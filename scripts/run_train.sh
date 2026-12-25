#!/bin/bash
# Training (single node or multi node). Recipe = run 5871: 4 nodes x 8 GPUs x batch 8 = global 256, 5 epochs.
#   bash scripts/run_train.sh                                   # 1 node, 8 GPUs
#   NNODES=4 NODE_RANK=0 MASTER_ADDR=10.0.0.1 bash scripts/run_train.sh   # on every node, NODE_RANK 0..3
#   BATCH=4 GA=2 bash scripts/run_train.sh                      # 64 GB cards (DCU): same global batch per node
#   EXTRA="--max-steps 2000" TAG=t2k bash scripts/run_train.sh
# Re-running the same TAG resumes from the newest $RUNS/$TAG/ckpt_*.pt.
set -uo pipefail
. "$(dirname "$0")/_env.sh"
NPROC=${NPROC:-8}; NNODES=${NNODES:-1}; NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}; MASTER_PORT=${MASTER_PORT:-$((20000 + RANDOM % 2000))}
TAG=${TAG:-primitive_formal_$(date +%m%d_%H%M%S)}
OUT="$RUNS/$TAG"
BATCH=${BATCH:-8}; GA=${GA:-1}; EPOCHS=${EPOCHS:-5}; VAL_EVERY=${VAL_EVERY:-1000}
EXTRA=${EXTRA:-}
[ -f "$IW_TREE/meta/info.json" ] || "$PYTHON" "$ROOT/scripts/prepare_data.py"
mkdir -p "$OUT"
RESUME=${RESUME:-$(ls -t "$OUT"/ckpt_*.pt 2>/dev/null | head -1 || true)}
GC=""; [ "${GRAD_CKPT:-0}" = 1 ] && GC="--grad-checkpoint"
GAF=""; [ "$GA" != 1 ] && GAF="--grad-accum $GA"
cd "$CODE"
recipe_args
echo "[$(date)] nodes=$NNODES x $NPROC rank=$NODE_RANK batch=$BATCH ga=$GA epochs=$EPOCHS out=$OUT resume=${RESUME:-<fresh>} extra=$EXTRA"
"$PYTHON" -m accelerate.commands.launch --config_file scripts/accelerate_configs/accelerate_zero1_ds_autocast.yaml \
  --deepspeed_multinode_launcher standard \
  --num_processes $((NPROC * NNODES)) --num_machines "$NNODES" --machine_rank "$NODE_RANK" \
  --main_process_ip "$MASTER_ADDR" --main_process_port "$MASTER_PORT" \
  scripts/action_space/12_train_primitive_ddp.py "${RECIPE[@]}" \
  --epochs "$EPOCHS" --batch "$BATCH" --val-every "$VAL_EVERY" --out "$OUT" \
  ${RESUME:+--resume "$RESUME"} $GC $GAF $EXTRA
rc=$?
echo "[$(date)] train rc=$rc out=$OUT"
exit $rc
