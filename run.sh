set -o pipefail

# export NVTE_FORCE_ROCM_GEMM=1
# export NVTE_USE_HIPBLASLT=1
# export NVTE_USE_ROCBLAS=1
# # 关闭 GEMM kernel 使用 atomicAdd 做 split-K 累加
# export HIPBLASLT_ATOMICS_MOD=0
# export ROCBLAS_ATOMICS_MOD=0 

# export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
# export NCCL_ALGO=Ring
# export NCCL_EP_HT_EM_AG_SCAN_MODE=1
# export CUBLAS_WORKSPACE_CONFIG=:4096:8
# export MAMBA_DETERMINISTIC=1
# export CAUSAL_CONV1D_DETERMINISTIC=1

# ###
# export MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC=1      # MIOpen 开启确定性卷积算法
# export ROCBLAS_ATOMICS_MOD=0                         # rocBLAS 禁用原子操作
# export MIOPEN_DEBUG_CONV_FFT=0                       # 禁用 FFT 卷积
# export MIOPEN_DEBUG_CONV_DIRECT=0                    # 禁用 Direct 卷积
# export MIOPEN_DEBUG_CONV_GEMM=1                      # 仅启用 GEMM 卷积
# export MIOPEN_DEBUG_CONV_WINOGRAD=0                  # 禁用 Winograd 卷积
# export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM=0             # 禁用 Implicit GEMM 卷积


unset ROCBLAS_TENSILE_LIBPATH HIPBLASLT_TENSILE_LIBPATH PYTORCH_MIOPEN_SUGGEST_NHWC PYTORCH_MIOPEN_SUGGEST_NDHWC

# Conv2d：NHWC  Conv3d：NDHWC
export PYTORCH_MIOPEN_SUGGEST_NHWC=1
export PYTORCH_MIOPEN_SUGGEST_NDHWC=1

# BASE=/workspace/suily/tione/bak_qwen_primitive_repro/agent_del/blas_tuning_1222
# export ROCBLAS_TENSILE_LIBPATH="$BASE/rocblas/optimization_configs/new/config/library_gpu5"
# export HIPBLASLT_TENSILE_LIBPATH="$BASE/hipblaslt/optimization_configs/new/config/library_gfx936"

# IW_PROFILE_STEPS="14:15" IW_PROFILE_EXIT=1 \
# HIP_VISIBLE_DEVICES=2,3 Use_Deterministic=1 GRAD_CKPT=1 IW_SDPA_CONTIG=1 BATCH=8 \
#     bash scripts/run_smoke.sh 2 \
#     2>&1 | tee logs/qwen-primitive_smoke_8*2-ga1_$(date +%Y%m%d-%H%M%S)_811.log

# IW_PROFILE_STEPS="14:15" IW_PROFILE_EXIT=1 \
Use_Deterministic=1 IW_SDPA_CONTIG=1 GRAD_CKPT=1  NPROC=8 BATCH=8 GA=4 EPOCHS=1 VAL_EVERY=1000000 \
  EXTRA="--max-steps 100000 --save-every 1000000 --log-every 5 --val-samples 64" \
  bash scripts/run_train.sh \
  2>&1 | tee logs/qwen-primitive_train_8*8-ga4_$(date +%Y%m%d-%H%M%S)_811.log