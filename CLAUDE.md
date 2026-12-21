# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A minimal training package for the Qwen3-VL-4B **primitive policy** (Zerith H1 pick-and-place primitives), trained on a 600-episode, 15 fps slice of the flux3 data. It is not standalone: it reads two sibling packages in place and expects this layout:

```
<tione>/                      # this package's parent dir
├── flux3_cot_repro/          # data slice: data/zerith_flux15p_repro (parquet + mp4 + sku/)
├── zerith_repro_labels/      # labels: primitive_labels_v10_arc8p2, latent_cot_v1, ee/, stats/
└── qwen_primitive_repro/     # this package
```

`code/imagewam/` is a vendored snapshot of the larger imagewam codebase (160+ Python files; most are unrelated production paths). Only the primitive-training path is active here. There is no pytest/unit-test suite; verification is `scripts/check_data.py` and the trainer's `--data-smoke` mode.

## Commands

Every script sources `scripts/_env.sh`, which sets paths, `PYTHONPATH`, required env switches, and the canonical `recipe_args` array. Override paths/knobs with env vars (`DATA`, `LABELS`, `MODELS`/`QWEN`, `WORK`, `IW_TREE`, `RUNS`, `PYTHON`, `FFMPEG_HOME`, `LR`, `LORA`, `STRIDE`, `WORKERS`, `PRODUCT_MASK`, `PRODUCT_IMG_DROP`, `VAL_HOLDOUT`, `STATS_FILE`).

```bash
pip install -r requirements.txt        # torch/torchvision come from the platform (CUDA or DCU wheels)

# Build the trainer's LeRobot tree ($WORK/zerith_iw_repro) and self-check (CPU, seconds)
bash -c '. scripts/_env.sh && python3 scripts/prepare_data.py --recompute && python3 scripts/check_data.py'

# 30-step smoke (default 8 GPUs, batch 8; validation at step 20)
bash scripts/run_smoke.sh 8
BATCH=4 STEPS=50 bash scripts/run_smoke.sh 4
GRAD_CKPT=1 bash scripts/run_smoke.sh 8

# Data smoke only: checks assembled training samples + aug on/off, dumps PNGs, exits before training
EXTRA="--data-smoke 16" bash scripts/run_smoke.sh 1

# Full training (recipe: 4 nodes x 8 GPUs x batch 8, 5 epochs; same TAG auto-resumes from newest ckpt)
bash scripts/run_train.sh                                             # 1 node, 8 GPUs
NNODES=4 NODE_RANK=0 MASTER_ADDR=<rank0 ip> bash scripts/run_train.sh
BATCH=4 GA=2 bash scripts/run_train.sh                                # 64 GB cards
EXTRA="--max-steps 2000" TAG=t2k bash scripts/run_train.sh
```

`run_train.sh`/`run_smoke.sh` `cd code/imagewam` before launching `accelerate` and then call `scripts/action_space/12_train_primitive_ddp.py` with `${RECIPE[@]}`. That script is the single training entry point and exposes all flags; put ad-hoc flags in `EXTRA`.

## Architecture

**Pipeline**: sibling flux3 parquet/mp4 + label parquet → `scripts/prepare_data.py` writes a LeRobot v2.1 tree under `$WORK/zerith_iw_repro` (videos and SKU dir symlinked, never copied) → `PrimitiveVideoDataset` (`datasets/lerobot/primitive_video_dataset.py`) builds samples → `PromptBuilder` + `primitive_collate` → `PrimitiveTrainStep` → `Qwen3VLPrimitivePolicy`.

**Prepared state contract** (see `code/imagewam/configs/embodiments/zerith_h1_waistin_15fps.json`): `observation.state` [14] is per-arm TCP xyz + rotvec + gripper; `observation.state_iw` [17] appends waist 3 (`daogui`, `body_pitch`, `body_yaw`) and is the `state_column`; `action` = next state (unused by the waypoint head). State is the end-effector pose (`kinematics.mode = pose_state`), derived from the label package's FK of the action columns, so proprio and labels share the `dipan_link` frame. Waist is input-only, never a target.

**Model** (`models/backbones/qwen3vl_primitive.py`): frozen Qwen3-VL-4B backbone with LoRA (LLM + vision tower) + 0.2B action tower (`ActionTower`) implementing a flow-matching head over K=10 waypoint slots (arc 8+2), plus `VerbHead` (discrete verb v10) and an optional latent-CoT query table (`n_latent=16`, `datasets/lerobot/latent_cot.py`). Optional branches (slot-query tower, depth, geo, align, distillation) are absent unless their args are passed. `build_policy()` reconstructs from recorded spec; `primitive_infer.py` (`CachedPrimitiveDecoder`) is the decode path; deploy-side codec lives in `control/primitive_decode.py` / `primitive_executor.py`.

**Loss/step** (`models/backbones/primitive_train_step.py`): `PrimitiveTrainStep` is an `nn.Module` wrapping the entire encode + K-denoise step so DDP/ZeRO gradients work, and so the objective is shared with the ablation harness (keep it one copy). Flow objective is selected via `--slot-objective flow` (plus `--flow-pad-zero`), verb CE with balancing, CoT loss, etc.

**Product name + SKU image** (`datasets/lerobot/product_store.py`): per-episode sidecar `meta/products.jsonl` (copied from flux3 data). Training prepends `<task>. product: <name>` to the prompt and inserts one 256×256 SKU image **after the 3 current camera views and before the 3 recent history frames** (head view stays image 0; history frames stay at the end of the image list; every sample has 7 images). With probability `--product-mask` (0.2) the product is masked (task text unchanged + white image); independently `--product-img-drop` (0.1) swaps the image to white. Validation/deploy: no masking/drop. Disable with `--product-sidecar ""`. **Deployment parity**: the serving side (`serve_zerith_primitive.py`, not in this package) must also send the product text and SKU image, white image when absent.

**Prompt / history**: 3 current views + 3 recent frames (`--n-recent 3 --recent-hw 180 320`), 16 latent CoT tokens. `c2r_light` appearance-only augmentation is enforced geometric-free (anchor is a pixel coordinate; see `assert_geometry_free_appearance_augmentation`).

**Distribution**: `accelerate launch` with `scripts/accelerate_configs/accelerate_zero1_ds_autocast.yaml` = DeepSpeed ZeRO-1 + engine bf16 autocast (`scripts/ds_configs/ds_zero1_autocast_bf16.json`). Params stay fp32; never cast the policy to bf16 (updates round away at lr 1e-4).

## Non-negotiable invariants and known pitfalls

- `IW_VERB_VOCAB=v10` must be set (it is in `_env.sh`). Without it v10 labels silently swap MOVE/HOLD ids and success rate is 0.
- `IW_SDPA_CONTIG=1` (set in `_env.sh`) works around the Hygon DCU flash-attention backward bug in the Qwen3-VL vision tower; harmless on A100.
- Latent CoT requires SDPA attention (`IW_ATTN=sdpa`, default); the 4D CoT mask is rejected by flash-attention-2. `iw_flex` exists but is untested for speed here.
- DCU: use PyAV decode; do **not** install torchcodec (ABI-incompatible with DTK torch). A100 may use torchcodec if `FFMPEG_HOME` is set.
- Do not pass `--drop-idle`: idle/base-driving frames are already excluded by labels' `exclude_frames`.
- Trainer writes `./runs/dataset_stats.json` relative to **cwd**; the launch scripts `cd code/imagewam` and `_env.sh` creates `code/imagewam/runs`.
- Training always writes `<out>/ckpt_final.pt` (~19 GB), including smoke runs; `--save-every` only controls intermediate checkpoints. Checkpoints do not store DeepSpeed optimizer state (resume has a short re-warmup).
- GPU memory: batch 8 peaks ~68 GB at 2×A800; use `BATCH=4 GA=2` or `GRAD_CKPT=1` on 64 GB cards.
- Recipe defaults come from production run 5871 plus the SKU inputs; `recipe_args()` in `scripts/_env.sh` is the single source of truth — prefer env overrides over editing it.
- `MANIFEST.sha256` hashes the shipped package (README, requirements, scripts, code) for integrity checks; verify with `sha256sum -c MANIFEST.sha256` from the package root.
