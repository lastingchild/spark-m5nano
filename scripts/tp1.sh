#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Serve Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) at TP=1 on a single DGX Spark.
#   scripts/tp1.sh up [image] [extra serve args...]
#   PROFILE=fast scripts/tp1.sh up   # Fast (MXFP8 trunk) profile
#   scripts/tp1.sh down | logs | status | guard [steady|stop]
#
# Configure target node via NODE (or HEAD from .env.local; set NODE=local for local execution).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

REV="$(tr -d '[:space:]' < "$ROOT/overlay/VLLM_REV")"
DEFAULT_IMAGE="${IMAGE_NAME:-spark-m5nano}:${REV}"

NODE="${NODE:-${HEAD:-spark-head}}"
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
NAME="${CONTAINER_NAME:-m5nano-tp1}"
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
  -e "SPARK_M5_MOE_SPARSE_M8=${SPARK_M5_MOE_SPARSE_M8:-1}"
  -e "SPARK_M5_MOE_TILED_MAX_M=${SPARK_M5_MOE_TILED_MAX_M:-128}"
  -e "SPARK_M5_MOE_TILE8_MAX_M=${SPARK_M5_MOE_TILE8_MAX_M:-128}"
  -e "SPARK_M5_NATIVE_SPARSE_MQA=${SPARK_M5_NATIVE_SPARSE_MQA:-1}"
  -e "SPARK_M5_LMHEAD_EXACT_SCREEN=${SPARK_M5_LMHEAD_EXACT_SCREEN:-1}"
  -e "SPARK_M5_LMHEAD_2STAGE_SCREEN=${SPARK_M5_LMHEAD_2STAGE_SCREEN:-1}"
  -e "SPARK_M5_LMHEAD_SCREEN_MAX_M=${SPARK_M5_LMHEAD_SCREEN_MAX_M:-8}"
  -e "SPARK_M5_BF16_SMALL_M_LMHEAD=${SPARK_M5_BF16_SMALL_M_LMHEAD:-1}"
  -e "SPARK_M5_BF16_SMALL_M_LMHEAD_MAX_M=${SPARK_M5_BF16_SMALL_M_LMHEAD_MAX_M:-8}"
  -e "SPARK_M5_SMALL_M_MXFP8_GEMV=${SPARK_M5_SMALL_M_MXFP8_GEMV:-1}"
  -e "SPARK_M5_SMALL_M_MXFP8_MAX_M=${SPARK_M5_SMALL_M_MXFP8_MAX_M:-8}"
  -e "SPARK_M5_SMALL_M_MXFP8_NARROW_MAX_M=${SPARK_M5_SMALL_M_MXFP8_NARROW_MAX_M:-16}"
  -e "SPARK_M5_MXFP8_GEMV_W8A16=${SPARK_M5_MXFP8_GEMV_W8A16:-1}"
  -e "SPARK_M5_FAST_FP8_LMHEAD=${SPARK_M5_FAST_FP8_LMHEAD:-0}"
  -e "SPARK_M5_BF16_SMALL_M_GEMV=${SPARK_M5_BF16_SMALL_M_GEMV:-1}"
  -e "SPARK_M5_BF16_SMALL_M_MAX_M=${SPARK_M5_BF16_SMALL_M_MAX_M:-8}"
  -e "SPARK_M5_BF16_SMALL_M_NARROW_MAX_M=${SPARK_M5_BF16_SMALL_M_NARROW_MAX_M:-16}"
  -e "SPARK_M5_FUSE_GDP_ONORM=${SPARK_M5_FUSE_GDP_ONORM:-1}"
  -e "SPARK_M5_MTP_LAST_TOKEN_PREFILL=${SPARK_M5_MTP_LAST_TOKEN_PREFILL:-1}"
  -e "SPARK_M5_MTP_MULTI_DEPTH=${SPARK_M5_MTP_MULTI_DEPTH:-1}"
  -e "SPARK_M5_MTP_MULTI_DEPTHS=${SPARK_M5_MTP_MULTI_DEPTHS:-1,2,3,4,5}"
  -e "SPARK_M5_MTP_DEPTH1_PROMOTE_CONF=${SPARK_M5_MTP_DEPTH1_PROMOTE_CONF:-0.45}"
  -e "SPARK_M5_MTP_MULTI_REQ_DEPTH=${SPARK_M5_MTP_MULTI_REQ_DEPTH:-1}"
  -e "SPARK_M5_MTP_MULTI_REQ_MAX_DEPTH=${SPARK_M5_MTP_MULTI_REQ_MAX_DEPTH:-4}"
  -e "SPARK_M5_QUANTIZE_TRUNK_MXFP8=${SPARK_M5_QUANTIZE_TRUNK_MXFP8:-0}"
  -e "SPARK_M5_MOE_HYBRID_CSR=${SPARK_M5_MOE_HYBRID_CSR:-1}"
  -e "SPARK_M5_MOE_CSR_BATCHES=${SPARK_M5_MOE_CSR_BATCHES:-1}"
  -e "SPARK_M5_MOE_DESCENDING_CSR=${SPARK_M5_MOE_DESCENDING_CSR:-1}"
  -e "SPARK_M5_MOE_TMA_PREFILL=${SPARK_M5_MOE_TMA_PREFILL:-1}"
  -e "SPARK_M5_MOE_TMA_MIN_M=${SPARK_M5_MOE_TMA_MIN_M:-129}"
  -e "SPARK_M5_MOE_TMA_ROUTER_ORDER=${SPARK_M5_MOE_TMA_ROUTER_ORDER:-1}"
  -e "SPARK_M5_MOE_TMA_ROUTER_MAX_M=${SPARK_M5_MOE_TMA_ROUTER_MAX_M:-1536}"
  -e "SPARK_M5_MOE_RELU2_SPARSE_W2=${SPARK_M5_MOE_RELU2_SPARSE_W2:-1}"
  -e "SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS=${SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS:-0}"
  -e "SPARK_M5_NATIVE_KV_FP8_WRITE=${SPARK_M5_NATIVE_KV_FP8_WRITE:-1}"
  -e "SPARK_M5_FUSE_GDP_ONORM_PREFILL=${SPARK_M5_FUSE_GDP_ONORM_PREFILL:-1}"
  -e "SPARK_M5_FUSE_CLAMPED_RELU2_MXFP8=${SPARK_M5_FUSE_CLAMPED_RELU2_MXFP8:-1}"
  -e "SPARK_M5_FUSE_MTP_DUAL_NORM_CAT=${SPARK_M5_FUSE_MTP_DUAL_NORM_CAT:-1}"
  -e "SPARK_M5_EAGER_PREFILL=${SPARK_M5_EAGER_PREFILL:-1}"
  -e "SPARK_M5_EAGER_PREFILL_MIN_TOKENS=${SPARK_M5_EAGER_PREFILL_MIN_TOKENS:-129}"
  -e "SPARK_M5_SPARSE_MQA_FP8_QK=${SPARK_M5_SPARSE_MQA_FP8_QK:-0}"
  -e "SPARK_M5_NATIVE_SPARSE_MQA_PREFILL=${SPARK_M5_NATIVE_SPARSE_MQA_PREFILL:-1}"
  -e "SPARK_M5_GDP_FUSED_CONV_WY=${SPARK_M5_GDP_FUSED_CONV_WY:-1}"
  -e "SPARK_M5_TREE_VERIFY=${SPARK_M5_TREE_VERIFY:-0}"
  -e "SPARK_M5_TREE_MAX_SCHED_M=${SPARK_M5_TREE_MAX_SCHED_M:-8}"
  -e "SPARK_M5_TREE_MIN_ALT_PROB=${SPARK_M5_TREE_MIN_ALT_PROB:-0.15}"
  -e "SPARK_M5_NATIVE_4H_INDEXER=${SPARK_M5_NATIVE_4H_INDEXER:-1}"
  -e "SPARK_M5_INDEXER_4H_BM64=${SPARK_M5_INDEXER_4H_BM64:-1}"
  -e "SPARK_M5_DETERMINISTIC_INDEXER_TOPK=${SPARK_M5_DETERMINISTIC_INDEXER_TOPK:-1}"
  -e "SPARK_M5_INDEXER_TP2_SHARD=0"
  -e "SPARK_M5_INDEXER_SCORE_CAP_MIB=${SPARK_M5_INDEXER_SCORE_CAP_MIB:-16}"
  -e "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-36}"
  -e "SPARK_M5_Q2_DRAFT_LM_HEAD=${SPARK_M5_Q2_DRAFT_LM_HEAD:-1}"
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
  --network=host --ipc=host --gpus=all
  --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 --ulimit=stack=67108864:67108864 --shm-size=16g
  --security-opt=seccomp=unconfined --cpuset-cpus=5-19
  -v "$MODEL:/models/m5nano:ro"
)
for m in ${EXTRA_MOUNTS:-}; do base_run_args+=(-v "$m"); done

run_on_node() {
  if [ "$NODE" = "local" ] || [ "$NODE" = "localhost" ]; then
    bash -lc "$1"
  else
    ssh "$NODE" "$1"
  fi
}

node_run_args() {
  local rhome ncache ndev
  rhome="$(run_on_node 'printf %s "$HOME"')"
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

_tp1_mxfp8_active=0
if [ "${SPARK_M5_QUANTIZE_TRUNK_MXFP8:-0}" = "1" ] || [[ " ${EXTRA_ENV:-} " == *" SPARK_M5_QUANTIZE_TRUNK_MXFP8=1 "* ]]; then
  _tp1_mxfp8_active=1
fi
_default_non_kv_tp1=66
[ "$_tp1_mxfp8_active" = "1" ] && _default_non_kv_tp1=62

GPU_MEM_UTIL_LIMIT="${GPU_MEM_UTIL_LIMIT:-${GPU_MEM_UTIL:-0.89}}"
KV_CACHE_MAX_BYTES="${KV_CACHE_MAX_BYTES:-25769803776}"
M5NANO_NON_KV_EST_GIB="${M5NANO_NON_KV_EST_GIB:-$_default_non_kv_tp1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
BLOCK_SIZE="${BLOCK_SIZE:-256}"
PREFIX_CACHE_RETENTION_INTERVAL="${PREFIX_CACHE_RETENTION_INTERVAL:-8448}"
MAX_CONCURRENT="${MAX_CONCURRENT:-8}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8448}"
MAX_NUM_SCHEDULED_TOKENS="${MAX_NUM_SCHEDULED_TOKENS:-8448}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-128}"

_served_names=("$SERVED_MODEL_NAME")
[ -n "$WEIGHTLESS_STEER_PATH" ] && _served_names+=("$WEIGHTLESS_STEER_MODEL")

serve=(
  /models/m5nano --served-model-name "${_served_names[@]}" --host "$API_HOST" --port "$API_PORT"
  --tokenizer-mode mistral --config-format mistral --load-format mistral
  --tensor-parallel-size 1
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
  if [ "$NODE" = "local" ] || [ "$NODE" = "localhost" ]; then
    eval "local dst=\"$MEMGUARD_DIR\""
    mkdir -p "$dst"
    cp "$ROOT/scripts/memguard.sh" "$ROOT/scripts/memguard-start.sh" "$dst/"
    chmod 755 "$dst/memguard.sh" "$dst/memguard-start.sh"
  else
    tar -C "$ROOT/scripts" -cf - memguard.sh memguard-start.sh \
      | ssh "$NODE" "mkdir -p \"$MEMGUARD_DIR\" && tar -xf - -C \"$MEMGUARD_DIR\" && chmod 755 \"$MEMGUARD_DIR/memguard.sh\" \"$MEMGUARD_DIR/memguard-start.sh\""
  fi
}

arm_memguard() {
  local phase="$1" mode="$2"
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
  run_on_node "\"$MEMGUARD_DIR/memguard-start.sh\" $(printf '%q ' "$NAME" "$phase" "$gib" "$interval" "$wait_s" "$mode" "$warn_gib")"
}

stop_memguard() {
  run_on_node "sudo -n systemctl stop ${NAME}-memguard.service >/dev/null 2>&1 || true; sudo -n systemctl reset-failed ${NAME}-memguard.service >/dev/null 2>&1 || true"
}

probe_health_code() {
  local probe_host="$API_HOST" code=""
  if [ "$probe_host" = "0.0.0.0" ] || [ "$probe_host" = "::" ]; then
    probe_host="${API_CONNECT_HOST:-127.0.0.1}"
  fi
  code="$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://${probe_host}:${API_PORT}/health" || true)"
  if [ "$code" = "200" ]; then
    printf '%s' "$code"
    return 0
  fi
  code="$(run_on_node "curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:${API_PORT}/health" 2>/dev/null || true)"
  printf '%s' "${code:-000}"
  [ "$code" = "200" ]
}

wait_for_health() {
  local deadline=$((SECONDS + WAIT_HEALTH_SECONDS))
  local tick=0
  local display_host="$API_HOST"
  if [ "$display_host" = "0.0.0.0" ] || [ "$display_host" = "::" ]; then
    display_host="${API_CONNECT_HOST:-$NODE}"
  fi
  while ((SECONDS < deadline)); do
    if probe_health_code >/dev/null; then
      echo "API healthy at http://${display_host}:${API_PORT}/health"
      return 0
    fi
    if ((tick % 5 == 0)); then
      local running
      running="$(run_on_node "docker inspect --format '{{.State.Running}}' $NAME 2>/dev/null || true")"
      if [ "$running" != "true" ]; then
        echo "$NODE: container $NAME stopped before becoming healthy" >&2
        stop_memguard
        run_on_node "docker logs --tail 60 $NAME 2>&1 | grep -v VLLM_API_KEY || true" >&2
        run_on_node "journalctl -t spark-memguard -n 10 --no-pager 2>/dev/null || true" >&2
        return 1
      fi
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
    rhome="$(run_on_node 'printf %s "$HOME"')"
    ncache="${CACHE_DIR:-${rhome}/.cache/spark-m5nano-jit}"
    run_on_node "mkdir -p $(printf '%q' "$ncache") && docker image inspect $(printf '%q' "$image") >/dev/null && test -f $(printf '%q' "$MODEL/params.json")" \
      || { echo "$NODE: missing $image or $MODEL/params.json" >&2; exit 1; }
    if [ -n "$WEIGHTLESS_STEER_PATH" ]; then
      glp_resolved="${WEIGHTLESS_STEER_PATH/#\~/$rhome}"
      run_on_node "test -f $(printf '%q' "$glp_resolved")" \
        || { echo "$NODE: missing WEIGHTLESS_STEER_PATH=$glp_resolved" >&2; exit 1; }
    fi
    stop_memguard
    run_on_node "docker rm -f $NAME >/dev/null 2>&1 || true"
    run_on_node 'for f in /dev/shm/psm_* /dev/shm/sem.mp-*; do [ -e "$f" ] || continue; fuser "$f" >/dev/null 2>&1 || rm -f "$f" 2>/dev/null || true; done'
    if [ "$DEFRAG_BEFORE_START" = "1" ]; then
      run_on_node "sudo -n sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null && echo 1 | sudo -n tee /proc/sys/vm/compact_memory >/dev/null"
    fi

    # Coexistence-safe KV pool sizing: min(KV_CACHE_MAX_BYTES, GPU_MEM_UTIL_LIMIT).
    mem_line="$(run_on_node "awk '/^MemTotal:/ {t=\$2} /^MemAvailable:/ {a=\$2} END {print t, a}' /proc/meminfo")"
    read -r total_kb avail_kb <<<"$mem_line"
    kv_decision="$(awk \
      -v total_kb="$total_kb" \
      -v avail_kb="$avail_kb" \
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
    read -r kv_mode avail_gib allow_kv_gib cap_kv_gib <<<"$kv_decision"
    if [ "$kv_mode" = "cap" ]; then
      serve+=(--kv-cache-memory-bytes "$KV_CACHE_MAX_BYTES")
      echo "INFO: TP=1 KV pool cap active: --kv-cache-memory-bytes ${KV_CACHE_MAX_BYTES} (${cap_kv_gib} GiB; avail=${avail_gib} GiB, non_kv_est=${M5NANO_NON_KV_EST_GIB} GiB, allowable_kv=${allow_kv_gib} GiB >= ${cap_kv_gib} GiB)" >&2
    else
      echo "INFO: TP=1 KV pool coexistence fallback: --gpu-memory-utilization ${GPU_MEM_UTIL_LIMIT} (avail=${avail_gib} GiB, non_kv_est=${M5NANO_NON_KV_EST_GIB} GiB, allowable_kv=${allow_kv_gib} GiB < cap ${cap_kv_gib} GiB)" >&2
    fi

    if [ "$MEMGUARD_ENABLE" = "1" ]; then
      sync_memguard
      arm_memguard startup prelaunch
    fi
    node_run_args
    run_on_node "docker run -d --name $NAME $(q "${resolved_run_args[@]}" "${env_args[@]}" "$image" "${serve[@]}" "$@")"
    if [ "${NO_WAIT:-0}" != "1" ]; then
      wait_for_health
      if [ "$MEMGUARD_ENABLE" = "1" ]; then
        arm_memguard steady running
      fi
    fi
    ;;
  down)
    stop_memguard
    run_on_node "docker rm -f $NAME" || true
    ;;
  guard)
    action="${2:-steady}"
    case "$action" in
      steady)
        sync_memguard
        arm_memguard steady running
        ;;
      stop)
        stop_memguard
        ;;
      *)
        echo "usage: $0 guard [steady|stop]" >&2; exit 2 ;;
    esac
    ;;
  logs)
    run_on_node "docker logs --tail ${TAIL:-80} $NAME 2>&1 | grep -v VLLM_API_KEY"
    ;;
  status)
    mg="$(run_on_node "sudo -n systemctl is-active ${NAME}-memguard.service 2>/dev/null || true")"
    [ -n "$mg" ] || mg="inactive"
    echo "$NODE: $(run_on_node "docker ps --filter name=$NAME --format '{{.Status}}'") $(run_on_node "grep -E '^MemAvailable' /proc/meminfo") memguard=$mg"
    echo "health $(probe_health_code || true)"
    ;;
  *)
    sed -n '2,6p' "$0"; exit 2 ;;
esac
