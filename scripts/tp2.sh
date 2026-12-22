#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Serve Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) at TP=2 on two directly cabled DGX Sparks.
#   scripts/tp2.sh up [image] [extra serve args...]
#   PROFILE=fast scripts/tp2.sh up   # Fast (MXFP8 trunk) profile
#   scripts/tp2.sh down | logs [head|worker] | status | guard [steady|stop]
#
# Configure cluster nodes via environment variables or a gitignored .env.local file
# (see .env.local.example).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

REV="$(tr -d '[:space:]' < "$ROOT/overlay/VLLM_REV")"
DEFAULT_IMAGE="${IMAGE_NAME:-spark-m5nano}:${REV}"

HEAD="${HEAD:-spark-head}"
WORKER="${WORKER:-spark-worker}"
MASTER="${MASTER:-192.168.200.1}"
API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-8000}"
MODEL="${MODEL:-/models/NemoChonk-Nano-95B-A7B-Preview}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
PROFILE="${PROFILE:-lossless}"
case "${PROFILE,,}" in
  lossless|default|bf16)
    ;;
  fast|mxfp8)
    SPARK_M5_QUANTIZE_TRUNK_MXFP8="${SPARK_M5_QUANTIZE_TRUNK_MXFP8:-1}"
    SPARK_M5_FAST_FP8_LMHEAD="${SPARK_M5_FAST_FP8_LMHEAD:-1}"
    SPARK_M5_GDP_WY_OZAKI2="${SPARK_M5_GDP_WY_OZAKI2:-0}"
    SPARK_M5_SPARSE_MQA_FP8_QK="${SPARK_M5_SPARSE_MQA_FP8_QK:-1}"
    SPARK_M5_MOE_TMA_ROUTER_ORDER="${SPARK_M5_MOE_TMA_ROUTER_ORDER:-0}"
    SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS="${SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS:-8}"
    SPARK_M5_SMALL_M_MXFP8_NARROW_MAX_M="${SPARK_M5_SMALL_M_MXFP8_NARROW_MAX_M:-16}"
    ;;
  *)
    echo "ERROR: unknown PROFILE='${PROFILE}' (expected 'lossless' or 'fast')" >&2
    exit 2
    ;;
esac
WEIGHTLESS_STEER_PATH="${WEIGHTLESS_STEER_PATH:-}"
WEIGHTLESS_STEER_MODEL="${WEIGHTLESS_STEER_MODEL:-}"
WEIGHTLESS_STEER_ALPHA="${WEIGHTLESS_STEER_ALPHA:-}"
WEIGHTLESS_STEER_GENERATION_DEFAULTS="${WEIGHTLESS_STEER_GENERATION_DEFAULTS:-}"
if [ -n "$WEIGHTLESS_STEER_MODEL" ] && [ -z "$WEIGHTLESS_STEER_PATH" ]; then
  echo "ERROR: WEIGHTLESS_STEER_MODEL is set without WEIGHTLESS_STEER_PATH" >&2
  exit 2
fi
if [ -n "$WEIGHTLESS_STEER_PATH" ] && [ -z "$WEIGHTLESS_STEER_MODEL" ]; then
  WEIGHTLESS_STEER_MODEL="${SERVED_MODEL_NAME}-weightless"
fi
if [ -n "$WEIGHTLESS_STEER_PATH" ] && [ "$WEIGHTLESS_STEER_MODEL" = "$SERVED_MODEL_NAME" ]; then
  echo "ERROR: WEIGHTLESS_STEER_MODEL must differ from SERVED_MODEL_NAME for co-serving" >&2
  exit 2
fi
CACHE_DIR="${CACHE_DIR:-}"
VLLM_DEV="${VLLM_DEV:-}"
NAME="${CONTAINER_NAME:-m5nano-tp2}"
SPEC_K="${SPEC_K:-15}"
SPARK_AV_ROW_COST="${SPARK_AV_ROW_COST:-0.001}"
SPARK_AV_SINGLE_REQ_SCALE="${SPARK_AV_SINGLE_REQ_SCALE:-1.0}"
_DEFAULT_SPEC_CONFIG="{\"method\":\"mtp\",\"num_speculative_tokens\":${SPEC_K},\"draft_sample_method\":\"greedy\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":true,\"adaptive_verification_row_cost\":${SPARK_AV_ROW_COST},\"adaptive_verification_single_req_row_cost_scale\":${SPARK_AV_SINGLE_REQ_SCALE}}"
SPEC_CONFIG="${SPEC_CONFIG:-$_DEFAULT_SPEC_CONFIG}"
MEMGUARD_DIR="${MEMGUARD_DIR:-\$HOME/.local/libexec/spark-m5nano}"
MEMGUARD_ENABLE="${MEMGUARD_ENABLE:-1}"
MEMGUARD_STARTUP_GIB="${MEMGUARD_STARTUP_GIB:-4}"
MEMGUARD_STARTUP_INTERVAL="${MEMGUARD_STARTUP_INTERVAL:-0.25}"
MEMGUARD_STARTUP_WAIT="${MEMGUARD_STARTUP_WAIT:-120}"
MEMGUARD_STEADY_GIB="${MEMGUARD_STEADY_GIB:-3}"
MEMGUARD_STEADY_INTERVAL="${MEMGUARD_STEADY_INTERVAL:-2}"
MEMGUARD_WARN_GIB="${MEMGUARD_WARN_GIB:-0}"
WAIT_HEALTH_SECONDS="${WAIT_HEALTH_SECONDS:-720}"
DEFRAG_BEFORE_START="${DEFRAG_BEFORE_START:-1}"

env_args=(
  -e VLLM_USE_DEEP_GEMM=1
  -e SPARK_ERNIE_TREE_VERIFY=0
  -e "SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=${SPARK_DS41F_DSPARK_DEAD_ROWS_TAU:-0}"
  -e "SPARK_AV_TAU_C1=${SPARK_AV_TAU_C1:-0.025}"
  -e "SPARK_M5_MTP_NORM_MODE=${SPARK_M5_MTP_NORM_MODE:-1}"
  -e "SPARK_M5_MTP_NEURAL_STEPS=${SPARK_M5_MTP_NEURAL_STEPS:-3}"
  -e "SPARK_M5_MIN_NEURAL_CONF_C1=${SPARK_M5_MIN_NEURAL_CONF_C1:-0.0}"
  -e "SPARK_M5_AV_MTP_PROB_WEIGHT=${SPARK_M5_AV_MTP_PROB_WEIGHT:-0.5}"
  -e "SPARK_M5_NEURAL_CUM_TAU_C1=${SPARK_M5_NEURAL_CUM_TAU_C1:-0.08}"
  -e "SPARK_M5_NEURAL_STEP_TAU_C1=${SPARK_M5_NEURAL_STEP_TAU_C1:-0.18}"
  -e "SPARK_M5_MIN_NEURAL_DRAFTS_C1=${SPARK_M5_MIN_NEURAL_DRAFTS_C1:-1}"
  -e "SPARK_M5_MULTI_REQ_CONF_GATE=${SPARK_M5_MULTI_REQ_CONF_GATE:-1}"
  -e "SPARK_M5_NEURAL_CUM_TAU_MULTI=${SPARK_M5_NEURAL_CUM_TAU_MULTI:-0.08}"
  -e "SPARK_M5_NEURAL_STEP_TAU_MULTI=${SPARK_M5_NEURAL_STEP_TAU_MULTI:-0.18}"
  -e "SPARK_M5_MIN_NEURAL_DRAFTS_MULTI=${SPARK_M5_MIN_NEURAL_DRAFTS_MULTI:-1}"
  -e "SPARK_M5_MIN_KEEP_CONF_MULTI=${SPARK_M5_MIN_KEEP_CONF_MULTI:-0.05}"
  -e "SPARK_M5_TAIL_EXT=${SPARK_M5_TAIL_EXT:-1}"
  -e "SPARK_M5_TAIL_EXT_MIN_MATCH=${SPARK_M5_TAIL_EXT_MIN_MATCH:-4}"
  -e "SPARK_M5_TAIL_EXT_FALLBACK_ANCHOR=${SPARK_M5_TAIL_EXT_FALLBACK_ANCHOR:-2}"
  -e "SPARK_M5_TAIL_IDLE_CONF_C1=${SPARK_M5_TAIL_IDLE_CONF_C1:-0.0}"
  -e "SPARK_M5_VP_BF16_RESCORE=${SPARK_M5_VP_BF16_RESCORE:-1}"
  -e "SPARK_M5_GDP_PACKED_CHECKPOINTS=${SPARK_M5_GDP_PACKED_CHECKPOINTS:-1}"
  -e "SPARK_M5_GDP_WY_PREFILL=${SPARK_M5_GDP_WY_PREFILL:-1}"
  -e "SPARK_M5_GDP_WY_MIN_TOKENS=${SPARK_M5_GDP_WY_MIN_TOKENS:-256}"
  -e "SPARK_M5_GDP_WY_OZAKI2=${SPARK_M5_GDP_WY_OZAKI2:-1}"
  -e "SPARK_M5_PREFILL_COMM_OVERLAP=${SPARK_M5_PREFILL_COMM_OVERLAP:-1}"
  -e "SPARK_M5_PREFILL_COMM_MIN_TOKENS=${SPARK_M5_PREFILL_COMM_MIN_TOKENS:-512}"
  -e "SPARK_M5_PREFILL_SHARED_PIPE=${SPARK_M5_PREFILL_SHARED_PIPE:-1}"
  -e "SPARK_M5_PREFILL_NEXT_PROLOGUE=${SPARK_M5_PREFILL_NEXT_PROLOGUE:-1}"
  -e "SPARK_M5_PREFILL_SP_WIDERES=${SPARK_M5_PREFILL_SP_WIDERES:-1}"
  -e "SPARK_M5_PREFILL_PEER_FIRST_FFN=${SPARK_M5_PREFILL_PEER_FIRST_FFN:-1}"
  -e "SPARK_M5_PREFILL_OWN_FIRST_FFN=${SPARK_M5_PREFILL_OWN_FIRST_FFN:-1}"
  -e "SPARK_M5_PREFILL_LOCAL_GDP_DECAY_BETA=${SPARK_M5_PREFILL_LOCAL_GDP_DECAY_BETA:-1}"
  -e "SPARK_M5_PREFILL_PEER_FIRST_MIXER=${SPARK_M5_PREFILL_PEER_FIRST_MIXER:-1}"
  -e "SPARK_M5_PREFILL_DIRECT_MESH=${SPARK_M5_PREFILL_DIRECT_MESH:-1}"
  -e "SPARK_M5_PREFILL_EMBED_RS=${SPARK_M5_PREFILL_EMBED_RS:-1}"
  -e "SPARK_M5_MOE_TMA_PREFILL=${SPARK_M5_MOE_TMA_PREFILL:-1}"
  -e "SPARK_M5_MOE_TMA_MIN_M=${SPARK_M5_MOE_TMA_MIN_M:-129}"
  -e "SPARK_M5_MOE_TMA_ROUTER_ORDER=${SPARK_M5_MOE_TMA_ROUTER_ORDER:-1}"
  -e "SPARK_M5_MOE_TMA_ROUTER_MAX_M=${SPARK_M5_MOE_TMA_ROUTER_MAX_M:-1536}"
  -e "SPARK_M5_MOE_RELU2_SPARSE_W2=${SPARK_M5_MOE_RELU2_SPARSE_W2:-1}"
  -e "SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS=${SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS:-0}"
  -e "SPARK_M5_PREFILL_BANDED_MOE_RS=${SPARK_M5_PREFILL_BANDED_MOE_RS:-1}"
  -e "SPARK_M5_NATIVE_KV_FP8_WRITE=${SPARK_M5_NATIVE_KV_FP8_WRITE:-1}"
  -e "SPARK_M5_FUSE_GDP_ONORM_PREFILL=${SPARK_M5_FUSE_GDP_ONORM_PREFILL:-1}"
  -e "SPARK_M5_FUSE_CLAMPED_RELU2_MXFP8=${SPARK_M5_FUSE_CLAMPED_RELU2_MXFP8:-1}"
  -e "SPARK_M5_PREFILL_MOE_PEER_FIRST_MIXER=${SPARK_M5_PREFILL_MOE_PEER_FIRST_MIXER:-1}"
  -e "SPARK_M5_PREFILL_ZEROCOPY_P2P_TX=${SPARK_M5_PREFILL_ZEROCOPY_P2P_TX:-1}"
  -e "SPARK_M5_SPARSE_MQA_FP8_QK=${SPARK_M5_SPARSE_MQA_FP8_QK:-0}"
  -e "SPARK_M5_MOE_SPARSE_M8=${SPARK_M5_MOE_SPARSE_M8:-1}"
  -e "SPARK_M5_MOE_TILED_MAX_M=${SPARK_M5_MOE_TILED_MAX_M:-128}"
  -e "SPARK_M5_MOE_TILE8_MAX_M=${SPARK_M5_MOE_TILE8_MAX_M:-48}"
  -e "SPARK_M5_NATIVE_SPARSE_MQA=${SPARK_M5_NATIVE_SPARSE_MQA:-1}"
  -e "SPARK_M5_LMHEAD_EXACT_SCREEN=${SPARK_M5_LMHEAD_EXACT_SCREEN:-1}"
  -e "SPARK_M5_LMHEAD_2STAGE_SCREEN=${SPARK_M5_LMHEAD_2STAGE_SCREEN:-1}"
  -e "SPARK_M5_LMHEAD_SCREEN_MAX_M=${SPARK_M5_LMHEAD_SCREEN_MAX_M:-8}"
  -e "SPARK_M5_BF16_SMALL_M_LMHEAD=${SPARK_M5_BF16_SMALL_M_LMHEAD:-1}"
  -e "SPARK_M5_BF16_SMALL_M_LMHEAD_MAX_M=${SPARK_M5_BF16_SMALL_M_LMHEAD_MAX_M:-8}"
  -e "SPARK_M5_Q2_DRAFT_LM_HEAD=${SPARK_M5_Q2_DRAFT_LM_HEAD:-1}"
  -e "SPARK_M5_SMALL_M_MXFP8_GEMV=${SPARK_M5_SMALL_M_MXFP8_GEMV:-1}"
  -e "SPARK_M5_SMALL_M_MXFP8_MAX_M=${SPARK_M5_SMALL_M_MXFP8_MAX_M:-8}"
  -e "SPARK_M5_SMALL_M_MXFP8_NARROW_MAX_M=${SPARK_M5_SMALL_M_MXFP8_NARROW_MAX_M:-16}"
  -e "SPARK_M5_MXFP8_GEMV_W8A16=${SPARK_M5_MXFP8_GEMV_W8A16:-1}"
  -e "SPARK_M5_FAST_FP8_LMHEAD=${SPARK_M5_FAST_FP8_LMHEAD:-0}"
  -e "SPARK_M5_BF16_SMALL_M_GEMV=${SPARK_M5_BF16_SMALL_M_GEMV:-1}"
  -e "SPARK_M5_BF16_SMALL_M_MAX_M=${SPARK_M5_BF16_SMALL_M_MAX_M:-8}"
  -e "SPARK_M5_BF16_SMALL_M_NARROW_MAX_M=${SPARK_M5_BF16_SMALL_M_NARROW_MAX_M:-8}"
  -e "SPARK_M5_FUSE_GDP_ONORM=${SPARK_M5_FUSE_GDP_ONORM:-1}"
  -e "SPARK_M5_PACKED_MOE_ALLREDUCE=${SPARK_M5_PACKED_MOE_ALLREDUCE:-1}"
  -e "SPARK_M5_ZEROCOPY_PACKED_AR=${SPARK_M5_ZEROCOPY_PACKED_AR:-1}"
  -e "SPARK_M5_MTP_LAST_TOKEN_PREFILL=${SPARK_M5_MTP_LAST_TOKEN_PREFILL:-1}"
  -e "SPARK_M5_MTP_LOCAL_EMBED=${SPARK_M5_MTP_LOCAL_EMBED:-1}"
  -e "SPARK_M5_MTP_MULTI_DEPTH=${SPARK_M5_MTP_MULTI_DEPTH:-1}"
  -e "SPARK_M5_MTP_MULTI_DEPTHS=${SPARK_M5_MTP_MULTI_DEPTHS:-1,2,3,4,5}"
  -e "SPARK_M5_MTP_DEPTH1_PROMOTE_CONF=${SPARK_M5_MTP_DEPTH1_PROMOTE_CONF:-0.45}"
  -e "SPARK_M5_MTP_MULTI_REQ_DEPTH=${SPARK_M5_MTP_MULTI_REQ_DEPTH:-1}"
  -e "SPARK_M5_MTP_MULTI_REQ_MAX_DEPTH=${SPARK_M5_MTP_MULTI_REQ_MAX_DEPTH:-4}"
  -e "SPARK_M5_QUANTIZE_TRUNK_MXFP8=${SPARK_M5_QUANTIZE_TRUNK_MXFP8:-0}"
  -e "SPARK_M5_MOE_HYBRID_CSR=${SPARK_M5_MOE_HYBRID_CSR:-1}"
  -e "SPARK_M5_MOE_CSR_BATCHES=${SPARK_M5_MOE_CSR_BATCHES:-1}"
  -e "SPARK_M5_MOE_DESCENDING_CSR=${SPARK_M5_MOE_DESCENDING_CSR:-1}"
  -e "SPARK_M5_NATIVE_SPARSE_MQA_PREFILL=${SPARK_M5_NATIVE_SPARSE_MQA_PREFILL:-1}"
  -e "SPARK_M5_GDP_FUSED_CONV_WY=${SPARK_M5_GDP_FUSED_CONV_WY:-1}"
  -e "SPARK_M5_TREE_VERIFY=${SPARK_M5_TREE_VERIFY:-0}"
  -e "SPARK_M5_TREE_MAX_SCHED_M=${SPARK_M5_TREE_MAX_SCHED_M:-8}"
  -e "SPARK_M5_TREE_MIN_ALT_PROB=${SPARK_M5_TREE_MIN_ALT_PROB:-0.15}"
  -e "SPARK_M5_NATIVE_4H_INDEXER=${SPARK_M5_NATIVE_4H_INDEXER:-1}"
  -e "SPARK_M5_INDEXER_4H_BM64=${SPARK_M5_INDEXER_4H_BM64:-1}"
  -e "SPARK_M5_DETERMINISTIC_INDEXER_TOPK=${SPARK_M5_DETERMINISTIC_INDEXER_TOPK:-1}"
  -e "SPARK_M5_INDEXER_TP2_SHARD=${SPARK_M5_INDEXER_TP2_SHARD:-1}"
  -e "SPARK_M5_INDEXER_TP2_MIN_TOKENS=${SPARK_M5_INDEXER_TP2_MIN_TOKENS:-2048}"
  -e "SPARK_M5_INDEXER_SCORE_CAP_MIB=${SPARK_M5_INDEXER_SCORE_CAP_MIB:-16}"
  -e "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-36}"
  -e "SPARK_M5_MXFP4_DRAFT_LM_HEAD=${SPARK_M5_MXFP4_DRAFT_LM_HEAD:-1}"
  -e "SPARK_M5_COPY_DRAFTS=${SPARK_M5_COPY_DRAFTS:-1}"
  -e "SPARK_M5_COPY_MIN_MATCH=${SPARK_M5_COPY_MIN_MATCH:-8}"
  -e "SPARK_M5_COPY_MAX_DRAFTS=${SPARK_M5_COPY_MAX_DRAFTS:-31}"
  -e "SPARK_M5_COPY_MULTI_MAX_DRAFTS=${SPARK_M5_COPY_MULTI_MAX_DRAFTS:-15}"
  -e "SPARK_M5_COPY_MULTI_MIN_REQS=${SPARK_M5_COPY_MULTI_MIN_REQS:-4}"
  -e "SPARK_M5_COPY_INITIAL_DRAFTS=${SPARK_M5_COPY_INITIAL_DRAFTS:-8}"
  -e "SPARK_M5_SPARSE_MQA_DECODE_MAX_M=${SPARK_M5_SPARSE_MQA_DECODE_MAX_M:-128}"
  -e "SPARK_M5_STOCH_MTP_DRAFT=${SPARK_M5_STOCH_MTP_DRAFT:-1}"
  -e "SPARK_M5_SAFE_PREFIX_TOPP=${SPARK_M5_SAFE_PREFIX_TOPP:-1}"
  -e "SPARK_M5_SAFE_PREFIX_SYNC_TIER2=${SPARK_M5_SAFE_PREFIX_SYNC_TIER2:-1}"
  -e MAX_JOBS=8
  -e MALLOC_ARENA_MAX=2
  -e MALLOC_MMAP_THRESHOLD_=131072
  -e MALLOC_TRIM_THRESHOLD_=131072
  -e VLLM_SCHEDULER_UNCAP_PREFILL_ONLY_STEPS=1
  -e PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.85
  -e VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=67108864
  -e TILELANG_CACHE_DIR=/root/.cache/tilelang
  -e TRITON_CACHE_DIR=/root/.cache/triton
  -e CUDA_CACHE_PATH=/root/.cache/nv/ComputeCache
  -e FLASHINFER_WORKSPACE_BASE=/root/.cache/flashinfer
  -e CUTE_DSL_CACHE_DIR=/root/.cache/cute_dsl
  -e "VLLM_DISABLE_PYNCCL=${VLLM_DISABLE_PYNCCL:-1}"
  -e "SPARKNET_ROCE_HCAS=${SPARKNET_ROCE_HCAS:-rocep1s0f0,roceP2p1s0f0}"
  -e "SPARKNET_ROCE_GID_INDEX=${SPARKNET_ROCE_GID_INDEX:-3}"
  -e "SPARKNET_ROCE_PROXY_CPU=${SPARKNET_ROCE_PROXY_CPU:-fast}"
  -e "SPARKNET_ROCE_MESH_WORKER_CPU=${SPARKNET_ROCE_MESH_WORKER_CPU:-fast}"
  -e "SPARKNET_ROCE_DIRECT_MESH_MB=${SPARKNET_ROCE_DIRECT_MESH_MB:-896}"
  -e "SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=${SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES:-4194304}"
  -e "SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=${SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES:-2097152}"
  -e "SPARKNET_ROCE_ALLGATHER_MAX_BYTES=${SPARKNET_ROCE_ALLGATHER_MAX_BYTES:-4194304}"
  -e "SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=${SPARKNET_ROCE_MAX_COLLECTIVE_BYTES:-16777216}"
  -e "SPARKNET_ROCE_HOST_WAKE=${SPARKNET_ROCE_HOST_WAKE:-0}"
  -e "SPARKNET_ROCE_IDLE_SPIN_MS=${SPARKNET_ROCE_IDLE_SPIN_MS:-25}"
  -e "SPARKNET_ROCE_PREFILL_POLL_BUSY=${SPARKNET_ROCE_PREFILL_POLL_BUSY:-1}"
  -e "SPARKNET_ROCE_TIMEOUT_MS=${SPARKNET_ROCE_TIMEOUT_MS:-60000}"
  -e "SPARKNET_MULTI_CTA=${SPARKNET_MULTI_CTA:-1}"
  -e "SPARKNET_MULTI_CTA_MIN_BYTES=${SPARKNET_MULTI_CTA_MIN_BYTES:-32769}"
  -e "SPARKNET_MULTI_CTA_GRID=${SPARKNET_MULTI_CTA_GRID:-16}"
  -e NCCL_NET=IB -e NCCL_NET_PLUGIN=none -e NCCL_IB_DISABLE=0
  -e NCCL_IB_HCA==rocep1s0f0,roceP2p1s0f0 -e NCCL_IB_MERGE_NICS=1
  -e NCCL_IB_GID_INDEX=3 -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_IB_ADDR_FAMILY=AF_INET
  -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_CROSS_NIC=1
  -e NCCL_SOCKET_IFNAME=enp1s0f0np0 -e GLOO_SOCKET_IFNAME=enp1s0f0np0 -e TP_SOCKET_IFNAME=enp1s0f0np0
  -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=1 -e NCCL_NVLS_ENABLE=0 -e NCCL_MNNVL_ENABLE=0
  -e NCCL_CUMEM_ENABLE=1 -e NCCL_CUMEM_HOST_ENABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1
  -e VLLM_SHARE_PYNCCL_COMMS=1
  -e "NCCL_PROTO=${NCCL_PROTO:-^LL128}" -e "NCCL_LL128_BUFFSIZE=${NCCL_LL128_BUFFSIZE:-262144}" -e "NCCL_BUFFSIZE=${NCCL_BUFFSIZE:-4194304}" -e "NCCL_MAX_NCHANNELS=${NCCL_MAX_NCHANNELS:-8}"
  -e NCCL_DEBUG=WARN -e NCCL_DEBUG_SUBSYS=INIT
)
for kv in ${EXTRA_ENV:-}; do env_args+=(-e "$kv"); done
[ "${DEV_UNFREEZE:-0}" = "1" ] && env_args+=(-e VLLM_TILELANG_DEV_UNFREEZE=1)
if [ -n "$WEIGHTLESS_STEER_PATH" ]; then
  _glp_base="$(basename "$WEIGHTLESS_STEER_PATH")"
  env_args+=(
    -e "WEIGHTLESS_STEER_PATH=/models/glp/${_glp_base}"
    -e "WEIGHTLESS_STEER_MODEL=${WEIGHTLESS_STEER_MODEL}"
  )
  [ -n "$WEIGHTLESS_STEER_ALPHA" ] && env_args+=(-e "WEIGHTLESS_STEER_ALPHA=${WEIGHTLESS_STEER_ALPHA}")
  [ -n "$WEIGHTLESS_STEER_GENERATION_DEFAULTS" ] && env_args+=(-e "WEIGHTLESS_STEER_GENERATION_DEFAULTS=${WEIGHTLESS_STEER_GENERATION_DEFAULTS}")
fi

base_run_args=(
  --network=host --ipc=host --gpus=all --device=/dev/infiniband:/dev/infiniband:rwm
  --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 --ulimit=stack=67108864:67108864 --shm-size=16g
  --security-opt=seccomp=unconfined --cpuset-cpus=5-19
  -v "$MODEL:/models/m5nano:ro"
)
for m in ${EXTRA_MOUNTS:-}; do base_run_args+=(-v "$m"); done

node_run_args() {
  local node="$1" rhome ncache ndev
  rhome="$(ssh "$node" 'printf %s "$HOME"')"
  ncache="${CACHE_DIR:-${rhome}/.cache/spark-m5nano-jit}"
  ndev="${VLLM_DEV:-${rhome}/vllm-m5nano-dev}"
  resolved_run_args=("${base_run_args[@]}" -v "$ncache:/root/.cache")
  if [ "${DEV_TREE:-0}" = "1" ]; then
    resolved_run_args+=(-v "$ndev:/opt/spark-ernie55/vllm:ro")
  fi
  if [ -n "$WEIGHTLESS_STEER_PATH" ]; then
    local glp_resolved glp_dir
    glp_resolved="${WEIGHTLESS_STEER_PATH/#\~/$rhome}"
    glp_dir="$(dirname "$glp_resolved")"
    resolved_run_args+=(-v "${glp_dir}:/models/glp:ro")
  fi
}

GPU_MEM_UTIL_LIMIT="${GPU_MEM_UTIL_LIMIT:-${GPU_MEM_UTIL:-0.89}}"
KV_CACHE_MAX_BYTES="${KV_CACHE_MAX_BYTES:-25769803776}"
M5NANO_NON_KV_EST_GIB="${M5NANO_NON_KV_EST_GIB:-37}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
BLOCK_SIZE="${BLOCK_SIZE:-256}"
PREFIX_CACHE_RETENTION_INTERVAL="${PREFIX_CACHE_RETENTION_INTERVAL:-16896}"
MAX_CONCURRENT="${MAX_CONCURRENT:-8}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16896}"
MAX_NUM_SCHEDULED_TOKENS="${MAX_NUM_SCHEDULED_TOKENS:-16896}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-128}"

_served_names=("$SERVED_MODEL_NAME")
[ -n "$WEIGHTLESS_STEER_PATH" ] && _served_names+=("$WEIGHTLESS_STEER_MODEL")

serve=(
  /models/m5nano --served-model-name "${_served_names[@]}" --host "$API_HOST" --port "$API_PORT"
  --tokenizer-mode mistral --config-format mistral --load-format mistral
  --tensor-parallel-size 2 --nnodes 2 --master-addr "$MASTER" --master-port 29501
  --kv-cache-dtype fp8_ds_mla --max-model-len "$MAX_MODEL_LEN" --block-size "$BLOCK_SIZE"
  --prefix-cache-retention-interval "$PREFIX_CACHE_RETENTION_INTERVAL"
  --gpu-memory-utilization "$GPU_MEM_UTIL_LIMIT"
  --max-num-seqs "$MAX_CONCURRENT"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" --max-num-scheduled-tokens "$MAX_NUM_SCHEDULED_TOKENS"
  --prefill-yield short --prefill-yield-limit-s 10 --async-scheduling --mm-processor-cache-gb 0
  --compilation-config "{\"max_cudagraph_capture_size\": ${MAX_CUDAGRAPH_CAPTURE_SIZE}}"
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice
  --enable-prompt-tokens-details
)
if [ "${NO_SPEC:-0}" != "1" ] && [ -n "$SPEC_CONFIG" ]; then
  serve+=(--speculative-config "$SPEC_CONFIG")
fi

q() { printf '%q ' "$@"; }

sync_memguard() {
  for node in "$HEAD" "$WORKER"; do
    tar -C "$ROOT/scripts" -cf - memguard.sh memguard-start.sh \
      | ssh "$node" "mkdir -p \"$MEMGUARD_DIR\" && tar -xf - -C \"$MEMGUARD_DIR\" && chmod 755 \"$MEMGUARD_DIR/memguard.sh\" \"$MEMGUARD_DIR/memguard-start.sh\""
  done
}

arm_memguard() {
  local node="$1" phase="$2" mode="$3"
  local gib interval wait_s warn_gib=0
  if [ "$phase" = "startup" ]; then
    gib="$MEMGUARD_STARTUP_GIB"
    interval="$MEMGUARD_STARTUP_INTERVAL"
    wait_s="$MEMGUARD_STARTUP_WAIT"
  else
    gib="$MEMGUARD_STEADY_GIB"
    interval="$MEMGUARD_STEADY_INTERVAL"
    wait_s="0"
    warn_gib="$MEMGUARD_WARN_GIB"
  fi
  ssh "$node" "\"$MEMGUARD_DIR/memguard-start.sh\" $(printf '%q ' "$NAME" "$phase" "$gib" "$interval" "$wait_s" "$mode" "$warn_gib")"
}

stop_memguard() {
  local node="$1"
  ssh "$node" "sudo -n systemctl stop ${NAME}-memguard.service >/dev/null 2>&1 || true; sudo -n systemctl reset-failed ${NAME}-memguard.service >/dev/null 2>&1 || true"
}

probe_health_code() {
  local probe_host="$API_HOST" code=""
  if [ "$probe_host" = "0.0.0.0" ] || [ "$probe_host" = "::" ]; then
    probe_host="${API_CONNECT_HOST:-$MASTER}"
  fi
  code="$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://${probe_host}:${API_PORT}/health" || true)"
  if [ "$code" = "200" ]; then
    printf '%s' "$code"
    return 0
  fi
  if [ "$API_HOST" = "0.0.0.0" ] || [ "$API_HOST" = "::" ]; then
    code="$(ssh "$HEAD" "curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:${API_PORT}/health" 2>/dev/null || true)"
  fi
  printf '%s' "${code:-000}"
  [ "$code" = "200" ]
}

wait_for_health() {
  local deadline=$((SECONDS + WAIT_HEALTH_SECONDS))
  local tick=0
  local display_host="$API_HOST"
  if [ "$display_host" = "0.0.0.0" ] || [ "$display_host" = "::" ]; then
    display_host="${API_CONNECT_HOST:-$HEAD}"
  fi
  while ((SECONDS < deadline)); do
    if probe_health_code >/dev/null; then
      echo "API healthy at http://${display_host}:${API_PORT}/health"
      return 0
    fi
    if ((tick % 5 == 0)); then
      for node in "$HEAD" "$WORKER"; do
        local running
        running="$(ssh "$node" "docker inspect --format '{{.State.Running}}' $NAME 2>/dev/null || true")"
        if [ "$running" != "true" ]; then
          echo "$node: container $NAME stopped before becoming healthy" >&2
          for n in "$HEAD" "$WORKER"; do stop_memguard "$n"; done
          ssh "$node" "docker logs --tail 60 $NAME 2>&1 | grep -v VLLM_API_KEY || true" >&2
          ssh "$node" "journalctl -t spark-memguard -n 10 --no-pager 2>/dev/null || true" >&2
          return 1
        fi
      done
    fi
    tick=$((tick + 1))
    sleep 2
  done
  echo "Timed out after ${WAIT_HEALTH_SECONDS}s waiting for API health" >&2
  return 1
}

case "${1:-}" in
  up)
    shift
    if [ $# -ge 1 ] && [[ "$1" != --* ]]; then
      image="$1"
      shift
    else
      image="$DEFAULT_IMAGE"
    fi
    for node in "$HEAD" "$WORKER"; do
      rhome="$(ssh "$node" 'printf %s "$HOME"')"
      ncache="${CACHE_DIR:-${rhome}/.cache/spark-m5nano-jit}"
      ssh "$node" "mkdir -p $(printf '%q' "$ncache") && docker image inspect $(printf '%q' "$image") >/dev/null && test -f $(printf '%q' "$MODEL/params.json")" \
        || { echo "$node: missing $image or $MODEL/params.json" >&2; exit 1; }
      if [ -n "$WEIGHTLESS_STEER_PATH" ]; then
        glp_resolved="${WEIGHTLESS_STEER_PATH/#\~/$rhome}"
        ssh "$node" "test -f $(printf '%q' "$glp_resolved")" \
          || { echo "$node: missing WEIGHTLESS_STEER_PATH=$glp_resolved" >&2; exit 1; }
      fi
      mem_total_kb="$(ssh "$node" "awk '/^MemTotal:/ {print \$2}' /proc/meminfo")"
      if [ -n "$mem_total_kb" ] && [ "$mem_total_kb" -lt 128000000 ]; then
        mem_gib="$(awk -v kb="$mem_total_kb" 'BEGIN {printf "%.1f", kb / 1048576}')"
        echo "INFO: $node MemTotal is ${mem_gib} GiB; GPU_MEM_UTIL_LIMIT=${GPU_MEM_UTIL_LIMIT}, KV_CACHE_MAX_BYTES=${KV_CACHE_MAX_BYTES}." >&2
      fi
    done
    for node in "$WORKER" "$HEAD"; do
      stop_memguard "$node"
      ssh "$node" "docker rm -f $NAME >/dev/null 2>&1 || true"
      ssh "$node" 'for f in /dev/shm/psm_* /dev/shm/sem.mp-*; do [ -e "$f" ] || continue; fuser "$f" >/dev/null 2>&1 || rm -f "$f" 2>/dev/null || true; done'
      if [ "$DEFRAG_BEFORE_START" = "1" ]; then
        ssh "$node" "sudo -n sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null && echo 1 | sudo -n tee /proc/sys/vm/compact_memory >/dev/null"
      fi
    done
    # Coexistence-safe KV pool sizing: min(KV_CACHE_MAX_BYTES, GPU_MEM_UTIL_LIMIT).
    # vLLM ignores --gpu-memory-utilization when --kv-cache-memory-bytes is set,
    # so probe post-defrag MemAvailable on both nodes to select the safer mode.
    head_mem_line="$(ssh "$HEAD" "awk '/^MemTotal:/ {t=\$2} /^MemAvailable:/ {a=\$2} END {print t, a}' /proc/meminfo")"
    worker_mem_line="$(ssh "$WORKER" "awk '/^MemTotal:/ {t=\$2} /^MemAvailable:/ {a=\$2} END {print t, a}' /proc/meminfo")"
    read -r head_total_kb head_avail_kb <<<"$head_mem_line"
    read -r worker_total_kb worker_avail_kb <<<"$worker_mem_line"
    min_total_kb=$(( head_total_kb < worker_total_kb ? head_total_kb : worker_total_kb ))
    min_avail_kb=$(( head_avail_kb < worker_avail_kb ? head_avail_kb : worker_avail_kb ))
    kv_decision="$(awk \
      -v total_kb="$min_total_kb" \
      -v avail_kb="$min_avail_kb" \
      -v util="$GPU_MEM_UTIL_LIMIT" \
      -v non_kv_gib="$M5NANO_NON_KV_EST_GIB" \
      -v cap_bytes="$KV_CACHE_MAX_BYTES" \
      'BEGIN {
        total_b = total_kb * 1024.0;
        avail_b = avail_kb * 1024.0;
        reserve_b = (1.0 - util) * total_b;
        non_kv_b = non_kv_gib * 1073741824.0;
        allow_b = avail_b - reserve_b - non_kv_b;
        mode = (cap_bytes > 0 && allow_b >= cap_bytes) ? "cap" : "util";
        printf "%s %.2f %.2f %.2f", mode, avail_b/1073741824.0, allow_b/1073741824.0, cap_bytes/1073741824.0;
      }')"
    read -r kv_mode min_avail_gib allow_kv_gib cap_kv_gib <<<"$kv_decision"
    if [ "$kv_mode" = "cap" ]; then
      serve+=(--kv-cache-memory-bytes "$KV_CACHE_MAX_BYTES")
      echo "INFO: KV pool cap active: --kv-cache-memory-bytes ${KV_CACHE_MAX_BYTES} (${cap_kv_gib} GiB; min_avail=${min_avail_gib} GiB, allowable_kv=${allow_kv_gib} GiB >= ${cap_kv_gib} GiB)" >&2
    else
      echo "INFO: KV pool coexistence fallback: --gpu-memory-utilization ${GPU_MEM_UTIL_LIMIT} (min_avail=${min_avail_gib} GiB, allowable_kv=${allow_kv_gib} GiB < cap ${cap_kv_gib} GiB)" >&2
    fi
    if [ "$MEMGUARD_ENABLE" = "1" ]; then
      sync_memguard
      arm_memguard "$WORKER" startup prelaunch
      arm_memguard "$HEAD" startup prelaunch
    fi
    head_host_ip="${HEAD_HOST_IP:-$MASTER}"
    worker_host_ip="${WORKER_HOST_IP:-${WORKER_SYNC_IP:-}}"
    if [ -z "$worker_host_ip" ]; then
      worker_host_ip="$(ssh "$WORKER" "ip -4 route get $(printf '%q' "$MASTER") 2>/dev/null | awk '{for(i=1;i<=NF;i++) if(\$i==\"src\"){print \$(i+1); exit}}'")"
    fi
    worker_env_args=("${env_args[@]}")
    [ -n "$worker_host_ip" ] && worker_env_args+=(-e "VLLM_HOST_IP=$worker_host_ip")
    head_env_args=("${env_args[@]}" -e "VLLM_HOST_IP=$head_host_ip")
    node_run_args "$WORKER"
    worker_run_args=("${resolved_run_args[@]}")
    node_run_args "$HEAD"
    head_run_args=("${resolved_run_args[@]}")
    ssh "$WORKER" "docker run -d --name $NAME $(q "${worker_run_args[@]}" "${worker_env_args[@]}" "$image" "${serve[@]}" "$@" --node-rank 1 --headless)"
    ssh "$HEAD" "docker run -d --name $NAME $(q "${head_run_args[@]}" "${head_env_args[@]}" "$image" "${serve[@]}" "$@" --node-rank 0)"
    if [ "${NO_WAIT:-0}" != "1" ]; then
      wait_for_health
      if [ "$MEMGUARD_ENABLE" = "1" ]; then
        arm_memguard "$HEAD" steady running
        arm_memguard "$WORKER" steady running
      fi
    fi
    ;;
  down)
    for node in "$HEAD" "$WORKER"; do
      stop_memguard "$node"
      ssh "$node" "docker rm -f $NAME" || true
    done
    ;;
  guard)
    action="${2:-steady}"
    case "$action" in
      steady)
        sync_memguard
        for node in "$HEAD" "$WORKER"; do arm_memguard "$node" steady running; done
        ;;
      stop)
        for node in "$HEAD" "$WORKER"; do stop_memguard "$node"; done
        ;;
      *)
        echo "usage: $0 guard [steady|stop]" >&2; exit 2 ;;
    esac
    ;;
  logs)
    node="$HEAD"; [ "${2:-head}" = worker ] && node="$WORKER"
    ssh "$node" "docker logs --tail ${TAIL:-80} $NAME 2>&1 | grep -v VLLM_API_KEY"
    ;;
  status)
    for node in "$HEAD" "$WORKER"; do
      mg="$(ssh "$node" "sudo -n systemctl is-active ${NAME}-memguard.service 2>/dev/null || true")"
      [ -n "$mg" ] || mg="inactive"
      echo "$node: $(ssh "$node" "docker ps --filter name=$NAME --format '{{.Status}}'") $(ssh "$node" "grep -E '^MemAvailable' /proc/meminfo") memguard=$mg"
    done
    echo "health $(probe_health_code || true)"
    ;;
  *)
    sed -n '2,6p' "$0"; exit 2 ;;
esac
