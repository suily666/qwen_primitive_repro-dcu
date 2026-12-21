set -o pipefail

export NVTE_FORCE_ROCM_GEMM=1
export NVTE_USE_HIPBLASLT=1
export NVTE_USE_ROCBLAS=1
# 关闭 GEMM kernel 使用 atomicAdd 做 split-K 累加
export HIPBLASLT_ATOMICS_MOD=0
export ROCBLAS_ATOMICS_MOD=0 

export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
export NCCL_ALGO=Ring
export NCCL_EP_HT_EM_AG_SCAN_MODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MAMBA_DETERMINISTIC=1
export CAUSAL_CONV1D_DETERMINISTIC=1

###
export MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC=1      # MIOpen 开启确定性卷积算法
export ROCBLAS_ATOMICS_MOD=0                         # rocBLAS 禁用原子操作
export MIOPEN_DEBUG_CONV_FFT=0                       # 禁用 FFT 卷积
export MIOPEN_DEBUG_CONV_DIRECT=0                    # 禁用 Direct 卷积
export MIOPEN_DEBUG_CONV_GEMM=1                      # 仅启用 GEMM 卷积
export MIOPEN_DEBUG_CONV_WINOGRAD=0                  # 禁用 Winograd 卷积
export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM=0             # 禁用 Implicit GEMM 卷积

Use_Deterministic=1 GRAD_CKPT=1 IW_SDPA_CONTIG=1 BATCH=8 \
    bash scripts/run_smoke.sh 2 \
    2>&1 | tee logs/qwen-primitive_smoke_8*2-ga1_$(date +%Y%m%d-%H%M%S)_811.log

# TAG="prim_bw1000_8x_b8_ga4_$(date +%Y%m%d_%H%M%S)"
# LOG_DIR="${RUNS:-$PWD/runs}/$TAG"
# mkdir -p "$LOG_DIR"

# GRAD_CKPT=1 IW_SDPA_CONTIG=1 NPROC=8 BATCH=8 GA=4 EPOCHS=1 VAL_EVERY=1000000 \
#   EXTRA="--max-steps 100000" \
#   TAG="$TAG" \
#   bash scripts/run_train.sh 2>&1 | tee "$LOG_DIR/train.log"