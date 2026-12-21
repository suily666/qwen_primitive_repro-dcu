#!/bin/bash
# Common environment: package root, data / labels / models paths, PYTHONPATH, the switches DCU needs.
# Usage: . "$(dirname "$0")/_env.sh"    (every script sources it)
set -uo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export ROOT
export PYTHON=${PYTHON:-python3}
export CODE=$ROOT/code/imagewam

# ---- data / labels / weights / outputs (override with env vars) ---------------------------------------------
# The training data is NOT in this package: it is the flux3_cot_repro package's data slice, read in place.
export DATA=${DATA:-$ROOT/../flux3_cot_repro/data/zerith_flux15p_repro}
export LABELS=${LABELS:-$ROOT/../zerith_repro_labels}
export MODELS=${MODELS:-$ROOT/models}
export QWEN=${QWEN:-$MODELS/Qwen3-VL-4B-Instruct}
export WORK=${WORK:-$ROOT/work}
export IW_TREE=${IW_TREE:-$WORK/zerith_iw_repro}          # scripts/prepare_data.py writes it
export RUNS=${RUNS:-$ROOT/runs}
mkdir -p "$RUNS" "$WORK" "$MODELS"
mkdir -p "$CODE/runs"     # the trainer writes ./runs/dataset_stats.json relative to its cwd (= $CODE)
for p in "$DATA/meta/info.json" "$LABELS/primitive_labels_v10_arc8p2/shard_000.jsonl"; do
  [ -e "$p" ] || { echo "[fatal] missing $p (set DATA / LABELS, README section 3)" >&2; return 1 2>/dev/null || exit 1; }
done

export PYTHONPATH="$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
# Optional ffmpeg (torchcodec needs its shared libs; without torchcodec the loader falls back to PyAV)
if [ -n "${FFMPEG_HOME:-}" ]; then
  export PATH="$FFMPEG_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$FFMPEG_HOME/lib"   # append: DCU keeps dtk libs in front
fi

# ---- required by the recipe -----------------------------------------------------------------------------------
export IW_VERB_VOCAB=v10        # v10 labels: without it the MOVE / HOLD verb ids swap silently (0 % success)
# ---- DCU (harmless on A100) ------------------------------------------------------------------------------------
# DCU flash-attention backward returns garbage dq when v's sequence stride differs from q/k's (Qwen3-VL vision
# slices v from the packed qkv). 1 = make q/k/v contiguous before every SDPA call (flash stays on).
export IW_SDPA_CONTIG=${IW_SDPA_CONTIG:-1}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$WORK/triton_cache}
mkdir -p "$TRITON_CACHE_DIR"
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}

# The production recipe (imagewam scripts/zerith/launch_zerith_train.sh, run 5871 -> anneal 5880 = deployed model)
# + the SKU product input. Everything a user may want to change is an env var with the recipe value as default.
recipe_args() {   # fills the array RECIPE (an array keeps empty and spaced values intact)
  RECIPE=(--task -1 --task-episodes 50 --task-offset 0 \
    --sample-stride "${STRIDE:-1}" --workers "${WORKERS:-4}" --lr "${LR:-1e-4}" --photometric 0 \
    --labels "$LABELS/primitive_labels_v10_arc8p2" --K 10 \
    --depth-root '' --lambda-depth 0 --depth-batch 0 \
    --embodiment configs/embodiments/zerith_h1_waistin_15fps.json \
    --dataset "$IW_TREE" --stats "$IW_TREE/${STATS_FILE:-dataset_stats.json}" --ckpt "$QWEN" \
    --val-mode holdout --val-holdout "${VAL_HOLDOUT:-0.01}" --val-seed 42 \
    --n-recent 3 --recent-hw 180 320 \
    --latent-cot "$LABELS/latent_cot_v1/cot-zerith-v10.jsonl" --n-latent 16 --lambda-cot 0.1 --cot-weight-b 0.3 \
    --product-sidecar "$IW_TREE/meta/products.jsonl" --product-mask "${PRODUCT_MASK:-0.2}" \
    --product-img-drop "${PRODUCT_IMG_DROP:-0.1}" --sku-size 256 \
    --slot-objective flow --flow-pad-zero \
    --verb-balance 0.5 --proprio-jitter 0.005 --param-dtype bf16 --compute-dtype bf16 \
    --lora-rank "${LORA:-64}" --lora-lr "${LR:-1e-4}" --lora-targets llm,vision \
    --appearance-aug c2r_light --save-best 1 --keep-ckpts 2)
}
