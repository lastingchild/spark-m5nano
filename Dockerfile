# syntax=docker/dockerfile:1.7

# Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview) TP=2 Runtime for NVIDIA DGX Spark (GB10, SM121 / ARM64).
# Built atop the verified SM121 CUDA 13.5.37 / patched NCCL 2.30.7 / TileLang 0.1.15 runtime (`spark-ernie55:8f3312602`):
#   - Chris Owen's dgx-spark-networking (sparknet) v0.9.4 one-shot RoCEv2 collectives over ConnectX-7
#   - mistral-common 2.0.0rc1 (Tekken v15 262,144 vocab + Pixtral multimodal + reasoning/tool parsers)
#   - SM121 native CUDA custom ops (`m5nano_sm121_ops.so`: MXFP4xMXFP8 MoE, Cake/Pool GDP, MXFP4 draft lm_head)
#   - Mistral Large 5 vLLM Python overlay (`overlay/vllm/`)

ARG BASE_IMAGE=spark-ernie55:8f3312602
ARG SPARKNET_UPSTREAM=https://github.com/christopherowen/dgx-spark-networking.git
ARG SPARKNET_REV=6838c9b796f3ad38044fdf71eb7baf6b8021b04f
ARG SPARKNET_VERSION=0.9.4
ARG MISTRAL_COMMON_VERSION=2.0.0rc1

FROM ${BASE_IMAGE} AS sparknet-builder

ARG SPARKNET_UPSTREAM
ARG SPARKNET_REV

USER root

COPY patches/sparknet-v0.9.4-multicta.patch /tmp/sparknet-v0.9.4-multicta.patch

RUN set -eux; \
    mkdir -p /workspace/sparknet; \
    git -C /workspace/sparknet init; \
    git -C /workspace/sparknet remote add origin "${SPARKNET_UPSTREAM}"; \
    git -C /workspace/sparknet fetch --depth 1 origin "${SPARKNET_REV}"; \
    git -C /workspace/sparknet checkout FETCH_HEAD; \
    git -C /workspace/sparknet apply --check /tmp/sparknet-v0.9.4-multicta.patch; \
    git -C /workspace/sparknet apply /tmp/sparknet-v0.9.4-multicta.patch; \
    python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/sparknet-wheel /workspace/sparknet; \
    ls /opt/sparknet-wheel/dgx_spark_networking-*.whl

FROM ${BASE_IMAGE} AS runtime

ARG VLLM_REV=8f3312602-m5nano
ARG SPARKNET_REV
ARG SPARKNET_VERSION
ARG MISTRAL_COMMON_VERSION

USER root

LABEL local.m5nano.vllm.revision="${VLLM_REV}" \
      local.m5nano.sparknet.version="${SPARKNET_VERSION}" \
      local.m5nano.sparknet.rev="${SPARKNET_REV}" \
      local.m5nano.mistral_common.version="${MISTRAL_COMMON_VERSION}"

# Upgrade sparknet to Chris Owen's v0.9.4 and precompile fresh RoCEv2 proxy into SPARKNET_ROCE_CACHE_DIR
RUN --mount=type=bind,from=sparknet-builder,source=/opt/sparknet-wheel,target=/tmp/sparknet-wheels \
    set -eux; \
    rm -rf /opt/sparknet/roce/*; \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/sparknet-wheels/dgx_spark_networking-*.whl

# Install mistral-common 2.0.0rc1 (all runtime dependencies are already satisfied in base image)
RUN python3 -m pip install --no-cache-dir --no-deps \
      "mistral-common==${MISTRAL_COMMON_VERSION}"

# Compile AOT SM121 native CUDA custom ops (`m5nano_sm121_ops.so`) for compute_121a / sm_121a
COPY csrc/ /opt/spark-m5nano/csrc/
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    python3 /opt/spark-m5nano/csrc/build_ops.py \
      /opt/spark-m5nano/csrc/m5nano_sm121_ops.cu \
      /opt/spark-ernie55/native/m5nano_sm121_ops.so

# Apply Mistral Large 5 vLLM Python overlay (kept last for instant incremental rebuilds)
COPY overlay/vllm/ /opt/spark-ernie55/vllm/vllm/
COPY overlay/VLLM_REV /opt/spark-ernie55/vllm/VLLM_REV

# Prebuild sparknet v0.9.4 RoCE proxy and verify all native ops, tokenizers, and vLLM registries
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs:${LD_LIBRARY_PATH:-} \
    SPARKNET_VERSION=${SPARKNET_VERSION} \
    MISTRAL_COMMON_VERSION=${MISTRAL_COMMON_VERSION} \
    python3 - <<'PY'
import importlib.metadata as metadata
import os
from pathlib import Path
import torch

assert metadata.version("dgx-spark-networking") == os.environ["SPARKNET_VERSION"]
assert metadata.version("mistral-common") == os.environ["MISTRAL_COMMON_VERSION"]

from sparknet.oneshot._proxy import load as load_sparknet
from sparknet.integration.vllm import SparknetOneShotAllReduce
abi = load_sparknet().roce_abi_version()
print("sparknet v0.9.4 RoCE proxy ABI:", abi, "adapter:", SparknetOneShotAllReduce.backend_name)
assert abi == 10
from sparknet.oneshot._oneshot_split_tilelang import get_split_launcher  # noqa: F401

so_path = Path("/opt/spark-ernie55/native/m5nano_sm121_ops.so")
assert so_path.is_file(), f"missing {so_path}"
torch.ops.load_library(str(so_path))
for op_name in (
    "moe_reserve_workspace",
    "moe_mxfp4_forward",
    "cake_gdp_mtp",
    "gdp_prefill_in_pool",
    "mxfp4_linear",
    "wide_write_read_rmsnorm_mxfp8",
    "sparse_mqa_reserve_workspace",
    "sparse_mqa_fp8_decode",
    "lm_head_reserve_screen_workspace",
    "lm_head_build_exact_screen",
    "lm_head_exact_screen_argmax",
    "mtp_q2_build_draft_head",
    "mtp_q2_draft_block_stats",
    "mxfp8_small_m_gemv",
    "dsa_indexer_reserve_workspace",
    "dsa_indexer_score_4h_prefill",
    "vocab_embed_masked_bf16",
    "tp2_rank_order_sum_bf16",
):
    assert hasattr(torch.ops.m5nano_sm121, op_name), f"missing op {op_name}"

from vllm.tokenizers.mistral import MistralTokenizer  # noqa: F401
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.model_executor.models import ModelRegistry

get_quantization_config("mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts")
get_quantization_config("mistral_bf16_mxfp4_mxfp8_routed_experts")
AttentionBackendEnum.MISTRAL_SPARSE_MQA.get_class()
for arch in (
    "MistralLarge5ForCausalLM",
    "MistralLarge5ForConditionalGeneration",
    "MistralLarge5MTP",
):
    cls = ModelRegistry._try_load_model_cls(arch)
    assert cls is not None, f"failed to load {arch}"
    print("Resolved", arch, "->", cls)

print("spark-m5nano build verification passed")
PY
