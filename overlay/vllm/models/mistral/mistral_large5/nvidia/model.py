# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-native Mistral Large 5 (ML5) model implementation for NVIDIA GPUs.

Implements ML5's hybrid architecture purely on vLLM's modeling, attention,
linear-attention, MoE, and quantization stacks:

- 3-stream wide residual connections (`WideResidualConnection` / `WideResidualReadout`)
  with fused write + next-read + RMSNorm + MXFP8 input quantization.
- Hybrid GDP linear-attention (`MistralGDPAttention`) and DSA sparse MQA
  (`MistralSparseMQAAttention` + `MistralLarge5Indexer`) blocks.
- Clamped squared-ReLU dense FFNs (`ClampedReLU2FeedForward`) and shortcut
  latent MoE (`MistralLatentMoE`) blocks.
- Consolidated Mistral sublayer weight loading with on-the-fly BF16 +
  `qscale_weight` -> MXFP8 + UE8M0 conversion.
- Multimodal Pixtral wrapper (`MistralLarge5ForConditionalGeneration`).
"""

import os
from collections.abc import Callable, Iterable, Sequence
from typing import ClassVar, NamedTuple, cast

import regex as re
import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_VALUE_DTYPE,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    SupportsMambaPrefixCaching,
    SupportsPP,
)
from vllm.model_executor.models.pixtral import (
    PixtralDummyInputsBuilder,
    PixtralForConditionalGeneration,
    PixtralMultiModalProcessor,
    PixtralProcessingInfo,
    VisionLanguageAdapter,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    make_layers,
    maybe_prefix,
)
from vllm.models.mistral.common.layer_pattern import (
    MistralLarge5LayerSpec,
    blocks_of_sublayers,
    get_ml5_layer_specs,
)
from vllm.models.mistral.mistral_large5.nvidia.fp8_scales import (
    spark_quantize_trunk_mxfp8_enabled,
)
from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import (
    is_fused_allreduce_wide_residual_enabled,
    warmup_fused_allreduce_wide_residual,
)
from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral_large5.nvidia.glp import (
    MistralLarge5GLPSteering,
    build_glp_steering,
)
from vllm.models.mistral.mistral_large5.nvidia.indexer import (
    packed_hybrid_block_size,
)
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    ML5_MXFP4_MOE_METHODS,
)
from vllm.models.mistral.mistral_large5.nvidia.routed_moe_overlap import (
    RoutedMoEOverlap,
    make_routed_moe_stream,
)
from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
    ensure_sm121_ops_loaded,
    spark_fast_fp8_lmhead_enabled,
    spark_zerocopy_packed_ar_enabled,
)
from vllm.models.mistral.mistral_large5.nvidia.sp_prefill_overlap import (
    SPPrefillCommRuntime,
    can_run_sp_embed_reduce_scatter,
    can_run_sp_prefill_overlap,
    forward_sp_prefill_overlap,
)
from vllm.models.mistral.mistral_large5.nvidia.sp_residual import (
    LocalPrologue,
    SPResidual,
    gather_mxfp8,
    make_sp_residual,
    maybe_scatter_sublayer,
    sp_residual_ops,
    sp_shard,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    WideRead,
    WideReadResult,
    WideResidualConnection,
    WideResidualReadout,
    slice_quantized_activation_128,
    wide_reads,
    wide_reads_split_128,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import _encode_layer_name

logger = init_logger(__name__)

_SUBLAYER_WEIGHT = re.compile(r"^layers\.(\d+)\.(.+)$")
_CONNECTION_LOGIT = re.compile(
    r"^(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader\.|writer\.|writer\.discount\.)|_reader\.)"
    r"(read|write|retention)_logit$"
)
_VISION_ONLY_PREFIXES = (
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_projection.",
)


def mxfp8_scale_exponents(scale: torch.Tensor) -> torch.Tensor:
    """Convert power-of-two FP32 MXFP8 scales into E8M0 uint8 exponents."""
    scale_f32 = scale.float().contiguous()
    bits = scale_f32.view(torch.int32)
    if scale_f32.device.type == "cpu":
        # Positive normal power-of-two IEEE-754 float32 has sign=0, mantissa=0,
        # and biased exponent in [1, 254].
        assert torch.all((bits & 0x807FFFFF) == 0).item(), (
            "MXFP8 weight scales must be positive powers of 2"
        )
        exp = (bits >> 23) & 0xFF
        assert torch.all((exp >= 1) & (exp <= 254)).item(), (
            "MXFP8 scale exponent out of E8M0 range"
        )
        return exp.to(torch.uint8)
    # On accelerator, avoid per-tensor host syncs during 77k-tensor loads.
    return ((bits >> 23) & 0xFF).to(torch.uint8)


def _quantize_f32_blocks_to_mxfp8_mse(
    y: torch.Tensor,
    use_mse: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[R, G, 32]` FP32 blocks to `(E4M3, UE8M0, dequant_f32)` with optional 2-exp L2-MSE."""
    finfo = torch.finfo(MXFP8_VALUE_DTYPE)
    amax = y.abs().amax(dim=-1)
    bits = (amax * (1.0 / 448.0)).view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = ((mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))).to(
        torch.int32
    )
    e_hi = torch.clamp(exponent + round_up, min=1, max=254)
    e_hi = torch.where(amax == 0.0, torch.full_like(e_hi, 127), e_hi)
    sc_hi = (e_hi << 23).view(torch.float32)
    q_hi = (y / sc_hi.unsqueeze(-1)).clamp(finfo.min, finfo.max).to(MXFP8_VALUE_DTYPE)
    deq_hi = q_hi.float() * sc_hi.unsqueeze(-1)
    if not use_mse:
        return q_hi, e_hi.to(torch.uint8), deq_hi

    e_lo = torch.clamp(e_hi - 1, min=1, max=254)
    sc_lo = (e_lo << 23).view(torch.float32)
    q_lo = (y / sc_lo.unsqueeze(-1)).clamp(finfo.min, finfo.max).to(MXFP8_VALUE_DTYPE)
    deq_lo = q_lo.float() * sc_lo.unsqueeze(-1)
    err_hi = (y - deq_hi).square().sum(dim=-1)
    err_lo = (y - deq_lo).square().sum(dim=-1)
    take_lo = (amax > 0.0) & (err_lo < err_hi)
    q_out = torch.where(take_lo.unsqueeze(-1), q_lo, q_hi)
    e_out = torch.where(take_lo, e_lo, e_hi).to(torch.uint8)
    deq_out = torch.where(take_lo.unsqueeze(-1), deq_lo, deq_hi)
    return q_out, e_out, deq_out


def quantize_unscaled_bf16_weight_to_mxfp8(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize an unscaled BF16 `[M, K]` weight to SM121 block-32 MXFP8 `(E4M3, UE8M0)`."""
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    assert cols % 32 == 0, (
        f"Unscaled BF16 -> MXFP8 quantization requires K % 32 == 0, got {tuple(weight.shape)}"
    )
    if (
        weight.device.type == "cpu"
        and current_platform.is_cuda()
        and torch.cuda.is_initialized()
    ):
        dev = torch.device("cuda", current_platform.current_device())
    else:
        dev = weight.device
    use_mse = os.environ.get("SPARK_M5_MXFP8_MSE_SCALE", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )
    n_groups = cols // 32
    qweight = torch.empty((rows, cols), dtype=MXFP8_VALUE_DTYPE, device=dev)
    qscale = torch.empty((rows, n_groups), dtype=torch.uint8, device=dev)
    chunk = 4096
    for off in range(0, rows, chunk):
        end = min(rows, off + chunk)
        w_sub = weight[off:end].to(device=dev, dtype=torch.float32, non_blocking=True)
        q_sub, e_sub, _ = _quantize_f32_blocks_to_mxfp8_mse(
            w_sub.reshape(end - off, n_groups, 32), use_mse=use_mse
        )
        qweight[off:end].copy_(q_sub.reshape(end - off, cols))
        qscale[off:end].copy_(e_sub)
    return qweight, qscale


def quantize_bf16_to_rowscaled_mxfp8(
    weight: torch.Tensor,
    n_grid: int = 9,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """9-phase row-scale + L2-MSE block-32 MXFP8 `(E4M3, UE8M0, row_scale_f32)` quantizer for `lm_head`."""
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    assert cols % 32 == 0, f"Row-scaled MXFP8 requires K % 32 == 0, got {cols}"
    n_groups = cols // 32
    y = weight.float().reshape(rows, n_groups, 32)
    best_err = torch.full((rows,), float("inf"), dtype=torch.float32, device=y.device)
    best_q = torch.empty((rows, n_groups, 32), dtype=MXFP8_VALUE_DTYPE, device=y.device)
    best_e = torch.empty((rows, n_groups), dtype=torch.uint8, device=y.device)
    best_alpha = torch.ones((rows,), dtype=torch.float32, device=y.device)
    grid = max(1, int(n_grid))
    for gi in range(grid):
        frac = 0.0 if grid == 1 else (-0.5 + (gi + 0.5) / float(grid))
        alpha = float(2.0 ** frac)
        q_c, e_c, deq_c = _quantize_f32_blocks_to_mxfp8_mse(y * (1.0 / alpha), use_mse=True)
        row_err = (y - deq_c * alpha).square().sum(dim=(1, 2))
        better = row_err < best_err
        if gi == 0:
            best_err.copy_(row_err)
            best_q.copy_(q_c)
            best_e.copy_(e_c)
            best_alpha.fill_(alpha)
        else:
            best_err = torch.where(better, row_err, best_err)
            best_q = torch.where(better[:, None, None], q_c, best_q)
            best_e = torch.where(better[:, None], e_c, best_e)
            best_alpha = torch.where(
                better, torch.full_like(best_alpha, alpha), best_alpha
            )
    return best_q.reshape(rows, cols), best_e, best_alpha


def quantize_weight_to_mxfp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16 weight using its FP32 or E8M0 uint8 block scale."""
    m, n = scale.shape
    assert weight.shape[0] % m == 0 and weight.shape[1] % n == 0, (
        f"Weight shape {tuple(weight.shape)} is not divisible by scale shape "
        f"{tuple(scale.shape)}"
    )
    if (
        weight.device.type == "cpu"
        and current_platform.is_cuda()
        and torch.cuda.is_initialized()
    ):
        device = torch.device("cuda", current_platform.current_device())
        weight = weight.to(device, non_blocking=True)
        scale = scale.to(device, non_blocking=True)
    elif scale.device != weight.device:
        scale = scale.to(weight.device, non_blocking=True)
    if scale.dtype == torch.uint8:
        e8m0 = scale
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        e8m0 = mxfp8_scale_exponents(scale)
        scale_f32 = scale
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    scaled = (weight.view(m, bm, n, bn) / scale_f32.view(m, 1, n, 1)).reshape_as(weight)
    finfo = torch.finfo(MXFP8_VALUE_DTYPE)
    qweight = scaled.clamp(finfo.min, finfo.max).to(MXFP8_VALUE_DTYPE)
    return qweight, e8m0


def dequantize_fp8_weight_to_bf16(
    weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Dequantize an FP8 weight + block/tensor scale (FP32 or E8M0) to BF16."""
    if (
        weight.device.type == "cpu"
        and current_platform.is_cuda()
        and torch.cuda.is_initialized()
    ):
        device = torch.device("cuda", current_platform.current_device())
        weight = weight.to(device, non_blocking=True)
        scale = scale.to(device, non_blocking=True)
    elif scale.device != weight.device:
        scale = scale.to(weight.device, non_blocking=True)
    if scale.dtype == torch.uint8:
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        scale_f32 = scale.float()
    if scale_f32.ndim == 0 or scale_f32.numel() == 1:
        return (weight.float() * scale_f32).to(torch.bfloat16)
    m, n = scale_f32.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    deq = weight.float().view(m, bm, n, bn) * scale_f32.view(m, 1, n, 1)
    return deq.reshape_as(weight).to(torch.bfloat16)


def _make_empty_wide_residual_intermediate_tensors_factory(
    hidden_size: int,
    num_residual_streams: int,
    residual_in_fp32: bool,
):
    width = hidden_size * num_residual_streams

    def make_empty_intermediate_tensors(
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        stream_dtype = torch.float32 if residual_in_fp32 else dtype
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, width), dtype=stream_dtype, device=device
                )
            }
        )

    return make_empty_intermediate_tensors


def _map_ml5_layer_subname(rest: str) -> str:
    """Map a Mistral consolidated per-sublayer parameter path to vLLM-native names."""
    conn_match = _CONNECTION_LOGIT.match(rest)
    if conn_match is not None:
        branch, kind = conn_match.groups()
        if branch == "attention":
            return f"attention_wide_residual.{kind}_logit"
        if branch == "ffn":
            return f"ffn_wide_residual.{kind}_logit"
        return f"mlp.shortcut_wide_residual.{kind}_logit"

    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest.removeprefix("attention_norm.")
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest.removeprefix("ffn_norm.")
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest.removeprefix("shortcut_moe_pre_norm.")
    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest.startswith("attention.wo."):
        return "self_attn.o_proj." + rest.removeprefix("attention.wo.")
    if rest.startswith("attention."):
        return "self_attn." + rest.removeprefix("attention.")
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest.removeprefix("ffn.ffn.")
    if rest.startswith("feed_forward."):
        return "mlp." + rest.removeprefix("feed_forward.")
    if rest.startswith(
        (
            "gate.",
            "router_biases",
            "routed_expert_",
            "shared_experts.",
            "experts.",
        )
    ):
        return f"mlp.{rest}"
    return rest


def map_ml5_weight_name(name: str, sublayer_blocks: Sequence[int]) -> str | None:
    """Map a Mistral consolidated ML5 weight name to `MistralLarge5ForCausalLM`."""
    if name.startswith("mtp_") or ".image_tokens_fake_quantizer" in name:
        return None
    if name.startswith(_VISION_ONLY_PREFIXES):
        return None
    if name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return "model.embed_tokens.weight"
    if name == "norm.weight":
        return "model.norm.weight"
    if name == "output.weight":
        return "lm_head.weight"
    if name == "wide_residual_readout.read_logit":
        return "model.wide_residual_readout.read_logit"

    match = _SUBLAYER_WEIGHT.match(name)
    if match is not None:
        sublayer_idx = int(match.group(1))
        if sublayer_idx >= len(sublayer_blocks):
            raise ValueError(
                f"Sublayer index {sublayer_idx} in {name!r} exceeds pattern "
                f"length {len(sublayer_blocks)}"
            )
        block_idx = sublayer_blocks[sublayer_idx]
        mapped_rest = _map_ml5_layer_subname(match.group(2))
        return f"model.layers.{block_idx}.{mapped_rest}"

    return name


_PrefillCommCtx = tuple[
    torch.cuda.Stream,
    torch.cuda.Event,
    torch.cuda.Event,
    torch.cuda.Event,
    torch.cuda.Event,
    torch.cuda.Event,
    torch.cuda.Event,
    torch.cuda.Event,
    torch.cuda.Event,
]


class _PrefetchedPrologue(NamedTuple):
    m0: int
    router_logits: torch.Tensor
    routed_input: torch.Tensor
    decay_beta: torch.Tensor | None


class MistralLarge5DecoderLayer(nn.Module):
    """One fused ML5 wide-residual block: mixer (GDP or DSA) + optional FFN/MoE."""

    # Attached by `make_sp_residual` when local prologue is active.
    sp_residual_local_prologue: LocalPrologue | None = None

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        spec: MistralLarge5LayerSpec,
        layer_idx: int,
        topk_indices_buffer: torch.Tensor | None,
        fuse_wide_ar: bool,
        moe_side_stream: torch.cuda.Stream | None,
        prefill_comm_ctx: _PrefillCommCtx | None = None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.fuse_wide_ar = fuse_wide_ar
        self.routed_moe_overlap: RoutedMoEOverlap | None = None
        self._prefill_comm_ctx = prefill_comm_ctx
        self._prefill_comm_min_tokens = max(
            512, int(os.environ.get("SPARK_M5_PREFILL_COMM_MIN_TOKENS", "512"))
        )
        num_streams = config.num_residual_streams
        max_forget = config.wide_residual_max_forget

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_wide_residual = WideResidualConnection(num_streams, max_forget)

        self.post_attention_layernorm: RMSNorm | None = None
        self.ffn_wide_residual: WideResidualConnection | None = None
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward | None = None
        if spec.has_ffn:
            self.post_attention_layernorm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.ffn_wide_residual = WideResidualConnection(num_streams, max_forget)
            if spec.is_moe:
                self.mlp = MistralLatentMoE(
                    vllm_config=vllm_config,
                    config=config,
                    prefix=f"{prefix}.mlp",
                    reduce_results=not self.fuse_wide_ar,
                )
                if moe_side_stream is not None:
                    self.routed_moe_overlap = RoutedMoEOverlap.register(
                        self.mlp.experts,
                        moe_side_stream,
                        prefix,
                        vllm_config.compilation_config,
                        self.mlp.routed_prologue,
                        self.mlp.routed_epilogue,
                        self.mlp.latent_size,
                    )
                    if self.routed_moe_overlap is not None:
                        self.mlp.shared_experts.w2.reduce_results = False
            else:
                self.mlp = ClampedReLU2FeedForward(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    clamp_scale=config.activation_tanh_clamp_scale,
                    quant_config=vllm_config.quant_config,
                    prefix=f"{prefix}.mlp",
                    reduce_results=not self.fuse_wide_ar,
                )

        self.packed_moe_allreduce = (
            spec.is_moe
            and isinstance(self.mlp, MistralLatentMoE)
            and self.routed_moe_overlap is None
            and not self.fuse_wide_ar
            and vllm_config.parallel_config.tensor_parallel_size > 1
            and os.environ.get("VLLM_MISTRAL_SP_RESIDUAL", "0")
            in ("0", "", "false", "False", "off", "OFF")
            and os.environ.get("SPARK_M5_PACKED_MOE_ALLREDUCE", "1")
            not in ("0", "false", "False", "off", "OFF")
        )
        if self.packed_moe_allreduce:
            assert isinstance(self.mlp, MistralLatentMoE)
            self.mlp.experts.moe_config.skip_final_all_reduce = True
            logger.info_once(
                "ML5 Shortcut-Latent-MoE packed [mixer(3072) | routed(1024)] "
                "single RoCE AllReduce enabled (eliminating 28 target RDMA "
                "round-trips/step, bit-exact KL=0)."
            )
        mixer_reduce = (
            self.routed_moe_overlap is None
            and not self.fuse_wide_ar
            and not self.packed_moe_allreduce
        )
        self.self_attn: MistralGDPAttention | MistralSparseMQAAttention
        if spec.is_linear_attention:
            self.self_attn = MistralGDPAttention(
                vllm_config=vllm_config,
                prefix=f"{prefix}.self_attn",
                reduce_results=mixer_reduce,
            )
        else:
            assert topk_indices_buffer is not None, (
                "Sparse MQA layer requires a shared topk_indices_buffer"
            )
            self.self_attn = MistralSparseMQAAttention(
                vllm_config=vllm_config,
                config=config,
                topk_indices_buffer=topk_indices_buffer,
                has_indexer=spec.has_indexer,
                prefix=f"{prefix}.self_attn",
                reduce_results=mixer_reduce,
            )
            if prefill_comm_ctx is not None and self.self_attn.indexer is not None:
                self.self_attn.indexer.bind_prefill_comm_stream(prefill_comm_ctx[0])

        # Populated by MistralLarge5Model to fuse this block's final write with
        # the next block's reads (or the final readout on the last block).
        self.next_wide_reads: Callable[[], tuple[WideRead, ...]] | None = None
        # Plain reference, not a submodule (module __setattr__ would register it).
        object.__setattr__(self, "_next_layer", None)
        object.__setattr__(self, "_glp", None)
        self._prefetched_prologue: _PrefetchedPrologue | None = None

    def _glp_tensors_for(
        self, post_layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        glp: MistralLarge5GLPSteering | None = self._glp
        if glp is None:
            return None
        return glp.get_post_layer_tensors(post_layer_idx)

    def sp_residual_mxfp8_readers(
        self,
    ) -> tuple[nn.Module | None, nn.Module | None]:
        """Single-reader MXFP8 projections for `sp_residual`'s local prologue."""
        mixer: nn.Module | None = None
        if (
            isinstance(self.self_attn, MistralSparseMQAAttention)
            and self.self_attn.indexer is None
        ):
            mixer = self.self_attn.qkv_proj
        ffn: nn.Module | None = None
        if isinstance(self.mlp, MistralLatentMoE):
            ffn = self.mlp.shared_experts.w1
        elif isinstance(self.mlp, ClampedReLU2FeedForward):
            ffn = self.mlp.w1
        return mixer, ffn

    def input_reads(self) -> tuple[WideRead, ...]:
        """Wide-residual reads consumed at the start of this block."""
        if isinstance(self.self_attn, MistralGDPAttention):
            mixer_read = WideRead(
                self.attention_wide_residual,
                self.input_layernorm,
                self.self_attn.wqkv_gate,
            )
        else:
            mixer_read = WideRead(
                self.attention_wide_residual,
                self.input_layernorm,
                self.self_attn.qkv_proj,
                store_normed=self.self_attn.indexer is not None,
            )

        if isinstance(self.mlp, MistralLatentMoE):
            assert self.mlp.shortcut_wide_residual is not None
            assert self.mlp.shortcut_norm is not None
            shortcut_read = WideRead(
                self.mlp.shortcut_wide_residual,
                self.mlp.shortcut_norm,
                self.mlp.routed_expert_down_proj,
            )
            return (mixer_read, shortcut_read)
        return (mixer_read,)

    def forward(
        self,
        positions: torch.Tensor,
        residual_streams: torch.Tensor,
        block_input: tuple[WideReadResult, ...] | None = None,
        *,
        sp_residual: bool = False,
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...] | None]:
        num_tokens = positions.shape[-1]
        gather: Callable[[torch.Tensor], torch.Tensor] | None = None
        scatter: Callable[[torch.Tensor], torch.Tensor] | None = None
        local: LocalPrologue | None = None
        if sp_residual:
            gather, scatter = sp_residual_ops(num_tokens)
            local = self.sp_residual_local_prologue
            if local is not None and num_tokens < local.min_tokens:
                local = None
        reduce_update = self.fuse_wide_ar and not sp_residual
        overlap = self.routed_moe_overlap

        if self._uses_prefill_comm_overlap(num_tokens, sp_residual=sp_residual):
            return self._forward_prefill_comm_overlap(
                positions, residual_streams, block_input
            )

        def reads_for(reads: tuple[WideRead, ...]) -> tuple[WideRead, ...]:
            if gather is None:
                return reads
            return tuple(WideRead(read.readout, read.norm) for read in reads)

        def stored_normed(result: WideReadResult) -> torch.Tensor:
            assert result[0] is not None, "SP residual reads store the normed rows"
            return result[0]

        if block_input is None:
            _, block_input = wide_reads(
                residual_streams,
                reads_for(self.input_reads()),
                glp_tensors=self._glp_tensors_for(self.layer_idx - 1),
            )

        normed: torch.Tensor | None
        linear_input: torch.Tensor | QuantizedActivation
        if gather is not None:
            normed_mixer = stored_normed(block_input[0])
            if local is not None and local.mxfp8_mixer:
                normed = None
                linear_input = gather_mxfp8(normed_mixer, num_tokens)
            else:
                gathered = gather(normed_mixer)
                normed = gathered
                linear_input = gathered
        else:
            normed, linear_input = block_input[0]

        quant_data: torch.Tensor | None = None
        quant_scale: torch.Tensor | None = None
        if overlap is not None and gather is not None:
            assert isinstance(self.mlp, MistralLatentMoE)
            layer_name = _encode_layer_name(overlap.name)
            overlap_shortcut, router_logits = self.mlp.sp_routed_prologue(
                stored_normed(block_input[1]),
                gather,
                local is not None and local.local_moe,
            )
            token = torch.ops.vllm.mistral_large5_routed_moe_fork_routed(
                overlap_shortcut, router_logits, layer_name
            )
        elif overlap is not None:
            layer_name = _encode_layer_name(overlap.name)
            normed_shortcut, overlap_down_proj_input = block_input[1]
            assert normed_shortcut is not None, "The router reads the normed shortcut"
            overlap_shortcut = normed_shortcut
            if isinstance(overlap_down_proj_input, QuantizedActivation):
                quant_data = overlap_down_proj_input.data
                quant_scale = overlap_down_proj_input.scale
            token = torch.ops.vllm.mistral_large5_routed_moe_fork(
                overlap_shortcut,
                linear_input.data
                if isinstance(linear_input, QuantizedActivation)
                else linear_input,
                quant_data,
                quant_scale,
                layer_name,
            )

        use_zc_packed_ar = (
            self.packed_moe_allreduce
            and gather is None
            and scatter is None
            and spark_zerocopy_packed_ar_enabled()
        )
        packed_buf: torch.Tensor | None = None
        if use_zc_packed_ar:
            assert isinstance(self.mlp, MistralLatentMoE)
            shortcut_peek = block_input[1][0]
            assert shortcut_peek is not None
            packed_buf = torch.empty(
                (int(shortcut_peek.shape[0]), self.hidden_size + self.mlp.latent_size),
                dtype=shortcut_peek.dtype,
                device=shortcut_peek.device,
            )

        out_packed_arg = (packed_buf, 0) if packed_buf is not None else None
        if isinstance(self.self_attn, MistralGDPAttention):
            assert normed is not None
            mixer_output = self.self_attn(
                positions,
                normed,
                qkv_gate_input=linear_input,
                out_packed=out_packed_arg,
            )
        else:
            mixer_output = self.self_attn(
                linear_input,
                normed_hidden_states=normed,
                out_packed=out_packed_arg,
            )

        if self.packed_moe_allreduce and gather is None and scatter is None:
            assert isinstance(self.mlp, MistralLatentMoE)
            assert self.ffn_wide_residual is not None
            assert self.post_attention_layernorm is not None
            shortcut_opt, down_proj_input = block_input[1]
            assert shortcut_opt is not None
            router_logits, routed_input = self.mlp.routed_frontend(
                shortcut_opt, down_proj_input
            )
            if packed_buf is not None:
                self.mlp.forward_routed_into_packed(
                    packed_buf,
                    self.hidden_size,
                    routed_input,
                    router_logits,
                )
                packed_reduced = tensor_model_parallel_all_reduce(packed_buf)
            else:
                routed_partial = self.mlp.experts(routed_input, router_logits)
                packed_reduced = tensor_model_parallel_all_reduce(
                    torch.cat((mixer_output, routed_partial), dim=-1)
                )
            mixer_reduced = packed_reduced[:, : self.hidden_size]
            routed_reduced = packed_reduced[:, self.hidden_size :]
            ffn_read = WideRead(
                self.ffn_wide_residual,
                self.post_attention_layernorm,
                self.mlp.shared_experts.w1,
                store_normed=False,
            )
            residual_streams, (ffn_result,) = (
                self.attention_wide_residual.write_and_read(
                    residual_streams,
                    mixer_reduced,
                    None,
                    (ffn_read,),
                    reduce_update=False,
                )
            )
            routed_output = self.mlp.routed_epilogue(routed_reduced, reduced=True)
            shared_output = self.mlp.shared_experts(ffn_result[1])
            connection = self.ffn_wide_residual
            if self.next_wide_reads is None:
                return (
                    connection.write(residual_streams, routed_output + shared_output),
                    None,
                )
            return connection.write_and_read(
                residual_streams,
                routed_output,
                shared_output,
                reads_for(self.next_wide_reads()),
                reduce_update=False,
                glp_tensors=self._glp_tensors_for(self.layer_idx),
            )

        connection = self.attention_wide_residual
        update = (
            maybe_scatter_sublayer(self.self_attn, mixer_output, scatter)
            if scatter is not None
            else mixer_output
        )
        if overlap is not None:
            torch.ops.vllm.mistral_large5_routed_moe_late_fork(
                overlap_shortcut, mixer_output, layer_name, 1
            )
            if not reduce_update and scatter is None:
                update = tensor_model_parallel_all_reduce(update)
                if overlap.runs_side_all_reduce:
                    torch.ops.vllm.mistral_large5_routed_moe_late_fork(
                        overlap_shortcut, update, layer_name, 2
                    )

        extra_update: torch.Tensor | None = None
        if self.mlp is not None:
            assert self.ffn_wide_residual is not None
            assert self.post_attention_layernorm is not None
            if gather is not None:
                ffn_read = WideRead(
                    self.ffn_wide_residual, self.post_attention_layernorm
                )
            else:
                ffn_w1 = (
                    self.mlp.shared_experts.w1
                    if isinstance(self.mlp, MistralLatentMoE)
                    else self.mlp.w1
                )
                ffn_read = WideRead(
                    self.ffn_wide_residual,
                    self.post_attention_layernorm,
                    ffn_w1,
                    store_normed=False,
                )
            residual_streams, (ffn_result,) = connection.write_and_read(
                residual_streams,
                update,
                None,
                (ffn_read,),
                reduce_update=reduce_update,
            )
            if overlap is not None and reduce_update and overlap.runs_side_all_reduce:
                torch.ops.vllm.mistral_large5_routed_moe_late_fork(
                    overlap_shortcut, residual_streams, layer_name, 2
                )
            if gather is not None:
                normed_ffn = stored_normed(ffn_result)
                ffn_input: torch.Tensor | QuantizedActivation = (
                    gather_mxfp8(normed_ffn, num_tokens)
                    if local is not None and local.mxfp8_ffn
                    else gather(normed_ffn)
                )
            else:
                ffn_input = ffn_result[1]
            connection = self.ffn_wide_residual
            if isinstance(self.mlp, MistralLatentMoE):
                if overlap is not None:
                    shared_output = self.mlp.shared_experts(ffn_input)
                    if scatter is not None:
                        shared_output = maybe_scatter_sublayer(
                            self.mlp.shared_experts, shared_output, scatter
                        )
                        routed_output = torch.ops.vllm.mistral_large5_routed_moe_join(
                            token,
                            overlap_shortcut,
                            None,
                            None,
                            shared_output,
                            layer_name,
                            overlap.latent_size,
                        )
                        routed_output = self.mlp.routed_expert_norm(
                            scatter(routed_output)
                        )
                        routed_output, _ = self.mlp.routed_expert_up_proj(routed_output)
                    elif overlap.runs_side_all_reduce:
                        routed_output, shared_output = (
                            torch.ops.vllm.mistral_large5_routed_moe_join_ordered(
                                token,
                                overlap_shortcut,
                                quant_data,
                                quant_scale,
                                shared_output,
                                layer_name,
                                self.hidden_size,
                                not reduce_update,
                            )
                        )
                    else:
                        if not reduce_update:
                            shared_output = tensor_model_parallel_all_reduce(
                                shared_output
                            )
                        routed_output = torch.ops.vllm.mistral_large5_routed_moe_join(
                            token,
                            overlap_shortcut,
                            quant_data,
                            quant_scale,
                            shared_output,
                            layer_name,
                            overlap.latent_size,
                        )
                        routed_output = self.mlp.routed_epilogue(
                            routed_output, reduced=False
                        )
                else:
                    use_local_moe = (
                        gather is not None and local is not None and local.local_moe
                    )
                    if gather is not None:
                        shortcut = stored_normed(block_input[1])
                        if not use_local_moe:
                            shortcut = gather(shortcut)
                        down_proj_input: torch.Tensor | QuantizedActivation = shortcut
                    else:
                        shortcut_opt, down_proj_input = block_input[1]
                        assert shortcut_opt is not None
                        shortcut = shortcut_opt
                    routed_output, shared_output = self.mlp(
                        ffn_input,
                        shortcut,
                        down_proj_input,
                        scatter=scatter,
                        gather_routed=gather if use_local_moe else None,
                    )
                    if scatter is not None:
                        shared_output = maybe_scatter_sublayer(
                            self.mlp.shared_experts, shared_output, scatter
                        )
                if reduce_update:
                    update, extra_update = shared_output, routed_output
                else:
                    update, extra_update = routed_output, shared_output
            else:
                update = self.mlp(ffn_input)
                if scatter is not None:
                    update = maybe_scatter_sublayer(self.mlp, update, scatter)

        if self.next_wide_reads is None:
            if reduce_update:
                update = tensor_model_parallel_all_reduce(update)
            if extra_update is not None:
                update = update + extra_update
            return connection.write(residual_streams, update), None
        return connection.write_and_read(
            residual_streams,
            update,
            extra_update,
            reads_for(self.next_wide_reads()),
            reduce_update=reduce_update,
            glp_tensors=self._glp_tensors_for(self.layer_idx),
        )

    @staticmethod
    def _prefill_comm_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
        """Dispatch `comm_stream` prefill all-reduce directly to PyNCCL when active.

        Bypassing `SparknetOneShotAllReduce` on `comm_stream` guarantees that
        sub-2 MiB latent or split-half slices (`routed_partial`, `shared_0`,
        `shared_1`) never serialize against `main_stream` on SparkNet's
        single-slot RDMA ring.
        """
        tp_group = get_tp_group()
        dev_comm = getattr(tp_group, "device_communicator", None)
        if dev_comm is not None and getattr(dev_comm, "world_size", 1) > 1:
            roce_comm = getattr(dev_comm, "b12x_ar_comm", None) or getattr(
                dev_comm, "roce_ar_comm", None
            )
            if roce_comm is not None and not getattr(roce_comm, "disabled", True):
                mesh = getattr(roce_comm, "direct_mesh", None)
                if mesh is not None and not getattr(mesh, "failed", True):
                    out = tensor.contiguous().clone()
                    mesh.all_reduce_into(out, stream=torch.cuda.current_stream())
                    return out
            pynccl = getattr(dev_comm, "pynccl_comm", None)
            if pynccl is not None and not getattr(pynccl, "disabled", True):
                src = tensor if tensor.is_contiguous() else tensor.contiguous()
                out = pynccl.all_reduce(src)
                if out is not None:
                    return out
        return tensor_model_parallel_all_reduce(tensor)

    def _uses_prefill_comm_overlap(
        self, num_tokens: int, *, sp_residual: bool = False
    ) -> bool:
        reduce_update = self.fuse_wide_ar and not sp_residual
        return (
            self._prefill_comm_ctx is not None
            and num_tokens >= self._prefill_comm_min_tokens
            and isinstance(self.mlp, MistralLatentMoE)
            and self.routed_moe_overlap is None
            and not sp_residual
            and not reduce_update
            and not torch.cuda.is_current_stream_capturing()
            and not torch.compiler.is_compiling()
        )

    @staticmethod
    def _compute_down_proj_slice(
        mlp: MistralLatentMoE,
        down_in: torch.Tensor | QuantizedActivation,
        out_slice: torch.Tensor,
    ) -> None:
        down_proj = mlp.routed_expert_down_proj
        weight = getattr(down_proj, "weight", None)
        if (
            isinstance(down_in, torch.Tensor)
            and isinstance(down_proj.quant_method, UnquantizedLinearMethod)
            and getattr(down_proj, "bias", None) is None
            and isinstance(weight, torch.Tensor)
            and down_in.ndim == 2
            and down_in.dtype == weight.dtype
        ):
            torch.mm(down_in, weight.t(), out=out_slice)
        else:
            part, _ = down_proj(down_in)
            out_slice.copy_(part)

    def _prefetch_half0_prologue(
        self,
        num_tokens: int,
        m0: int,
        half0_input: tuple[WideReadResult, ...],
    ) -> None:
        normed0, _ = half0_input[0]
        shortcut0, down_in0 = half0_input[1]
        assert shortcut0 is not None
        mlp = cast(MistralLatentMoE, self.mlp)

        decay_beta_buf: torch.Tensor | None = None
        if (
            isinstance(self.self_attn, MistralGDPAttention)
            and normed0 is not None
            and self.self_attn.can_direct_mm_decay_beta(normed0)
        ):
            db_weight = cast(torch.Tensor, self.self_attn.w_decay_beta.weight)
            decay_beta_buf = normed0.new_empty((num_tokens, int(db_weight.shape[0])))
            torch.mm(normed0, db_weight.t(), out=decay_beta_buf[:m0])

        r0, _ = mlp.gate(shortcut0)
        router_logits_buf = r0.new_empty((num_tokens, int(r0.shape[-1])))
        router_logits_buf[:m0].copy_(r0)

        routed_input_buf = shortcut0.new_empty((num_tokens, mlp.latent_size))
        self._compute_down_proj_slice(mlp, down_in0, routed_input_buf[:m0])

        self._prefetched_prologue = _PrefetchedPrologue(
            m0=m0,
            router_logits=router_logits_buf,
            routed_input=routed_input_buf,
            decay_beta=decay_beta_buf,
        )

    def _forward_prefill_comm_overlap(
        self,
        positions: torch.Tensor,
        residual_streams: torch.Tensor,
        block_input: tuple[WideReadResult, ...] | None,
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...] | None]:
        """Overlap PyNCCL RDMA all-reduces (>2 MiB) behind Shortcut-Latent-MoE."""
        assert self._prefill_comm_ctx is not None
        (
            comm_stream,
            ev_m_ready,
            ev_m_done,
            ev_r_ready,
            ev_r_done,
            ev_s_ready,
            ev_s_done,
            ev_s1_ready,
            ev_s1_done,
        ) = self._prefill_comm_ctx
        main_stream = torch.cuda.current_stream()
        prefetched = self._prefetched_prologue
        self._prefetched_prologue = None

        num_tokens = int(positions.shape[-1])
        if block_input is None:
            prefetched = None
            _, block_input = wide_reads(
                residual_streams,
                self.input_reads(),
                glp_tensors=self._glp_tensors_for(self.layer_idx - 1),
            )
        normed, linear_input = block_input[0]
        shortcut, down_proj_input = block_input[1]
        assert shortcut is not None

        mlp = cast(MistralLatentMoE, self.mlp)
        orig_mixer_reduce = self.self_attn.o_proj.reduce_results
        orig_moe_skip = mlp.experts.moe_config.skip_final_all_reduce
        orig_shared_reduce = mlp.shared_experts.w2.reduce_results
        self.self_attn.o_proj.reduce_results = False
        mlp.experts.moe_config.skip_final_all_reduce = True
        mlp.shared_experts.w2.reduce_results = False

        pipe_min = max(
            512, int(os.environ.get("SPARK_M5_PREFILL_SHARED_PIPE_MIN_TOKENS", "512"))
        )
        m0 = ((num_tokens // 2 + 64) // 128) * 128
        use_shared_pipe = (
            os.environ.get("SPARK_M5_PREFILL_SHARED_PIPE", "1") != "0"
            and num_tokens >= pipe_min
            and 128 <= m0 <= (num_tokens - 128)
        )
        use_next_prologue = (
            use_shared_pipe
            and os.environ.get("SPARK_M5_PREFILL_NEXT_PROLOGUE", "1") != "0"
        )
        logger.info_once(
            "ML5 dual-stream prefill PyNCCL comm overlap active "
            "(min_tokens=%d, first_batch=%d, shared_pipe=%s, next_prologue=%s).",
            self._prefill_comm_min_tokens,
            num_tokens,
            use_shared_pipe,
            use_next_prologue,
        )

        shared_reduced: torch.Tensor | None = None
        shared_0_reduced: torch.Tensor | None = None
        shared_1_reduced: torch.Tensor | None = None
        try:
            # 1. Mixer compute on main_stream -> all_reduce(mixer_partial) on comm_stream.
            if isinstance(self.self_attn, MistralGDPAttention):
                assert normed is not None
                pre_db: torch.Tensor | None = None
                if (
                    prefetched is not None
                    and prefetched.decay_beta is not None
                    and 0 < prefetched.m0 < num_tokens
                    and self.self_attn.can_direct_mm_decay_beta(normed)
                ):
                    db_weight = cast(torch.Tensor, self.self_attn.w_decay_beta.weight)
                    torch.mm(
                        normed[prefetched.m0 :],
                        db_weight.t(),
                        out=prefetched.decay_beta[prefetched.m0 :],
                    )
                    pre_db = prefetched.decay_beta
                mixer_partial = self.self_attn(
                    positions,
                    normed,
                    qkv_gate_input=linear_input,
                    precomputed_decay_beta=pre_db,
                )
            else:
                mixer_partial = self.self_attn(
                    linear_input, normed_hidden_states=normed
                )
            if not mixer_partial.is_contiguous():
                mixer_partial = mixer_partial.contiguous()
            ev_m_ready.record(main_stream)
            mixer_partial.record_stream(comm_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev_m_ready)
                mixer_reduced = self._prefill_comm_all_reduce(mixer_partial)
                ev_m_done.record(comm_stream)

            # 2. Shortcut-Latent-MoE routed compute concurrently on main_stream.
            if prefetched is not None and 0 < prefetched.m0 < num_tokens:
                pm0 = prefetched.m0
                r1, _ = mlp.gate(shortcut[pm0:])
                prefetched.router_logits[pm0:].copy_(r1)
                router_logits = prefetched.router_logits
                down_in1 = slice_quantized_activation_128(
                    down_proj_input, pm0, num_tokens
                )
                self._compute_down_proj_slice(
                    mlp, down_in1, prefetched.routed_input[pm0:]
                )
                routed_input = prefetched.routed_input
            else:
                router_logits, _ = mlp.gate(shortcut)
                routed_input, _ = mlp.routed_expert_down_proj(down_proj_input)
            routed_partial = mlp.experts(routed_input, router_logits)
            if not routed_partial.is_contiguous():
                routed_partial = routed_partial.contiguous()
            ev_r_ready.record(main_stream)
            routed_partial.record_stream(comm_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev_r_ready)
                routed_reduced = self._prefill_comm_all_reduce(routed_partial)
                ev_r_done.record(comm_stream)

            # 3. Join mixer_reduced, update residual, run shared_experts (pipelined M0/M1 when enabled).
            main_stream.wait_event(ev_m_done)
            mixer_reduced.record_stream(main_stream)
            assert self.ffn_wide_residual is not None
            assert self.post_attention_layernorm is not None
            ffn_read = WideRead(
                self.ffn_wide_residual,
                self.post_attention_layernorm,
                mlp.shared_experts.w1,
                store_normed=False,
            )
            residual_streams, (ffn_result,) = (
                self.attention_wide_residual.write_and_read(
                    residual_streams,
                    mixer_reduced,
                    None,
                    (ffn_read,),
                    reduce_update=False,
                )
            )
            if use_shared_pipe:
                ffn_in_0 = slice_quantized_activation_128(ffn_result[1], 0, m0)
                ffn_in_1 = slice_quantized_activation_128(
                    ffn_result[1], m0, num_tokens
                )
                shared_0 = mlp.shared_experts(ffn_in_0)
                if not shared_0.is_contiguous():
                    shared_0 = shared_0.contiguous()
                ev_s_ready.record(main_stream)
                shared_0.record_stream(comm_stream)
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_s_ready)
                    shared_0_reduced = self._prefill_comm_all_reduce(shared_0)
                    ev_s_done.record(comm_stream)

                shared_1 = mlp.shared_experts(ffn_in_1)
                if not shared_1.is_contiguous():
                    shared_1 = shared_1.contiguous()
                ev_s1_ready.record(main_stream)
                shared_1.record_stream(comm_stream)
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_s1_ready)
                    shared_1_reduced = self._prefill_comm_all_reduce(shared_1)
                    ev_s1_done.record(comm_stream)
            else:
                shared_partial = mlp.shared_experts(ffn_result[1])
                if not shared_partial.is_contiguous():
                    shared_partial = shared_partial.contiguous()
                ev_s_ready.record(main_stream)
                shared_partial.record_stream(comm_stream)
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_s_ready)
                    shared_reduced = self._prefill_comm_all_reduce(shared_partial)
                    ev_s_done.record(comm_stream)

            # 4. Join routed_reduced, run latent norm + up_proj concurrently with shared_0 all-reduce.
            main_stream.wait_event(ev_r_done)
            routed_reduced.record_stream(main_stream)
            routed_output = mlp.routed_expert_norm(routed_reduced)
            routed_output, _ = mlp.routed_expert_up_proj(routed_output)

            # 5. Join shared_0 (or full shared_reduced).
            main_stream.wait_event(ev_s_done)
            if use_shared_pipe:
                assert shared_0_reduced is not None
                shared_0_reduced.record_stream(main_stream)
            else:
                assert shared_reduced is not None
                shared_reduced.record_stream(main_stream)
        finally:
            self.self_attn.o_proj.reduce_results = orig_mixer_reduce
            mlp.experts.moe_config.skip_final_all_reduce = orig_moe_skip
            mlp.shared_experts.w2.reduce_results = orig_shared_reduce

        if not use_shared_pipe:
            assert shared_reduced is not None
            if self.next_wide_reads is None:
                return (
                    self.ffn_wide_residual.write(
                        residual_streams, routed_output + shared_reduced
                    ),
                    None,
                )
            return self.ffn_wide_residual.write_and_read(
                residual_streams,
                routed_output,
                shared_reduced,
                self.next_wide_reads(),
                reduce_update=False,
                glp_tensors=self._glp_tensors_for(self.layer_idx),
            )

        assert shared_0_reduced is not None and shared_1_reduced is not None
        if self.next_wide_reads is None:
            half0_ws = self.ffn_wide_residual.write(
                residual_streams[:m0], routed_output[:m0] + shared_0_reduced
            )
            main_stream.wait_event(ev_s1_done)
            shared_1_reduced.record_stream(main_stream)
            half1_ws = self.ffn_wide_residual.write(
                residual_streams[m0:], routed_output[m0:] + shared_1_reduced
            )
            return torch.cat((half0_ws, half1_ws), dim=0), None

        next_layer = self._next_layer
        can_prefetch_next = (
            use_next_prologue
            and next_layer is not None
            and next_layer._uses_prefill_comm_overlap(num_tokens)
        )

        def _on_half0_ready(half0_res: tuple[WideReadResult, ...]) -> None:
            if can_prefetch_next and next_layer is not None:
                next_layer._prefetch_half0_prologue(num_tokens, m0, half0_res)

        def _join_shared1() -> torch.Tensor:
            main_stream.wait_event(ev_s1_done)
            assert shared_1_reduced is not None
            shared_1_reduced.record_stream(main_stream)
            return shared_1_reduced

        return wide_reads_split_128(
            residual_streams,
            self.next_wide_reads(),
            m0,
            self.ffn_wide_residual,
            routed_output[:m0],
            shared_0_reduced,
            _on_half0_ready if can_prefetch_next else None,
            _join_shared1,
            routed_output[m0:],
            glp_tensors=self._glp_tensors_for(self.layer_idx),
        )


@support_torch_compile
class MistralLarge5Model(nn.Module):
    """ML5 decoder trunk with wide-residual streams and hybrid GDP/DSA blocks."""

    sp_residual: SPResidual | None = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.layer_specs = get_ml5_layer_specs(config)
        self.num_residual_streams = config.num_residual_streams
        self.residual_in_fp32 = bool(getattr(config, "residual_in_fp32", False))

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.topk_indices_buffer: torch.Tensor | None = None
        if any(spec.use_sparse for spec in self.layer_specs):
            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            self.topk_indices_buffer = torch.empty(
                max_tokens,
                config.index_topk,
                dtype=torch.int32,
                device=current_platform.device_type,
            )

        parallel_config = vllm_config.parallel_config
        fuse_wide_ar = is_fused_allreduce_wide_residual_enabled(
            config.hidden_size,
            tp_size=parallel_config.tensor_parallel_size,
            dcp_size=parallel_config.decode_context_parallel_size,
        )
        if fuse_wide_ar:
            fuse_wide_ar = warmup_fused_allreduce_wide_residual(
                hidden_size=config.hidden_size,
                num_streams=self.num_residual_streams,
                has_mxfp8=vllm_config.quant_config is not None,
            )
        moe_side_stream = make_routed_moe_stream(vllm_config)
        prefill_comm_ctx: _PrefillCommCtx | None = None
        if (
            parallel_config.tensor_parallel_size > 1
            and current_platform.is_cuda()
            and torch.cuda.is_available()
            and os.environ.get("SPARK_M5_PREFILL_COMM_OVERLAP", "1") != "0"
        ):
            prefill_comm_ctx = (
                torch.cuda.Stream(),
                torch.cuda.Event(),
                torch.cuda.Event(),
                torch.cuda.Event(),
                torch.cuda.Event(),
                torch.cuda.Event(),
                torch.cuda.Event(),
                torch.cuda.Event(),
                torch.cuda.Event(),
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            len(self.layer_specs),
            lambda prefix: MistralLarge5DecoderLayer(
                vllm_config=vllm_config,
                config=config,
                spec=self.layer_specs[int(prefix.rsplit(".", 1)[-1])],
                layer_idx=int(prefix.rsplit(".", 1)[-1]),
                topk_indices_buffer=self.topk_indices_buffer,
                fuse_wide_ar=fuse_wide_ar,
                moe_side_stream=moe_side_stream,
                prefill_comm_ctx=prefill_comm_ctx,
                prefix=prefix,
            ),
            prefix=maybe_prefix(prefix, "layers"),
        )

        if get_pp_group().is_last_rank:
            self.wide_residual_readout = WideResidualReadout(self.num_residual_streams)
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.wide_residual_readout = PPMissingLayer()
            self.norm = PPMissingLayer()

        # Optional GLP weightless steering (same env contract as spark-ds41f).
        sched_cfg = vllm_config.scheduler_config
        glp_max_tokens = (
            max(
                int(sched_cfg.max_num_batched_tokens),
                int(getattr(sched_cfg, "max_num_scheduled_tokens", 0) or 0),
                16896,
            )
            + 128
        )
        self.glp: MistralLarge5GLPSteering | None = build_glp_steering(
            num_layers=len(self.layer_specs),
            hidden_size=config.hidden_size,
            max_tokens=glp_max_tokens,
            device=current_platform.device_type,
        )
        if self.glp is not None:
            for idx in range(self.start_layer, self.end_layer):
                layer_obj = self.layers[idx]
                if isinstance(layer_obj, MistralLarge5DecoderLayer):
                    object.__setattr__(layer_obj, "_glp", self.glp)

        # Wire cross-block wide-residual write+read fusion and next-layer prologue handle.
        for idx in range(self.start_layer, self.end_layer - 1):
            cur_layer = cast(MistralLarge5DecoderLayer, self.layers[idx])
            next_layer = cast(MistralLarge5DecoderLayer, self.layers[idx + 1])
            cur_layer.next_wide_reads = next_layer.input_reads
            object.__setattr__(cur_layer, "_next_layer", next_layer)
        if get_pp_group().is_last_rank and self.end_layer > self.start_layer:
            last_layer = cast(
                MistralLarge5DecoderLayer, self.layers[self.end_layer - 1]
            )
            last_layer.next_wide_reads = lambda: (
                WideRead(self.wide_residual_readout, self.norm),
            )

        self.sp_residual = make_sp_residual(vllm_config, self)
        self._prefill_comm_ctx = prefill_comm_ctx
        self._sp_prefill_runtime: SPPrefillCommRuntime | None = (
            SPPrefillCommRuntime(prefill_comm_ctx[0])
            if (
                prefill_comm_ctx is not None
                and parallel_config.tensor_parallel_size == 2
            )
            else None
        )
        self._prefill_comm_min_tokens = max(
            512, int(os.environ.get("SPARK_M5_PREFILL_COMM_MIN_TOKENS", "512"))
        )
        self._eager_prefill_min_tokens = (
            max(129, int(os.environ.get("SPARK_M5_EAGER_PREFILL_MIN_TOKENS", "129")))
            if prefill_comm_ctx is None
            else self._prefill_comm_min_tokens
        )
        self._compiled_once = False

        self.make_empty_intermediate_tensors = (
            _make_empty_wide_residual_intermediate_tensors_factory(
                config.hidden_size,
                self.num_residual_streams,
                self.residual_in_fp32,
            )
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def should_run_eager_prefill_overlap(self, positions: torch.Tensor) -> bool:
        """Bypass Dynamo-compiled trunk on non-captured prefills above threshold.

        `@support_torch_compile` traces `MistralLarge5Model.forward` with
        `torch.compiler.is_compiling() == True`, which constant-folded
        `_uses_prefill_comm_overlap` to `False`. Once initial compilation for
        piecewise/FULL decode CUDA graphs has completed (`_compiled_once`),
        routing `CUDAGraphMode.NONE` prefills (`num_tokens >= min_tokens`) to
        `_forward_trunk_impl` enables dual-stream `comm_stream` PyNCCL overlap
        + 128-aligned `M0/M1` shared-MLP pipelining + cross-block prologue
        prefetch without affecting Inductor or FULL decode CUDA graphs.
        """
        if (
            not self._compiled_once
            or (
                self._prefill_comm_ctx is None
                and os.environ.get("SPARK_M5_EAGER_PREFILL", "1")
                in ("0", "false", "False", "off", "OFF")
            )
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        num_tokens = int(positions.shape[-1])
        min_eager_tokens = getattr(
            self, "_eager_prefill_min_tokens", self._prefill_comm_min_tokens
        )
        if num_tokens < min_eager_tokens:
            return False
        if self.sp_residual is not None and self.sp_residual.applies(num_tokens):
            return False
        fwd_ctx = get_forward_context()
        return (
            fwd_ctx.cudagraph_runtime_mode == CUDAGraphMode.NONE
            and fwd_ctx.attn_metadata is not None
        )

    def _forward_trunk_impl(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        num_tokens = int(positions.shape[-1])
        if get_pp_group().is_first_rank:
            if (
                inputs_embeds is None
                and not self.residual_in_fp32
                and can_run_sp_prefill_overlap(self, num_tokens)
                and can_run_sp_embed_reduce_scatter(self)
            ):
                assert input_ids is not None
                return forward_sp_prefill_overlap(
                    self, positions, None, input_ids=input_ids
                )
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                assert input_ids is not None
                hidden_states = self.embed_input_ids(input_ids)
            if self.residual_in_fp32:
                hidden_states = hidden_states.float()
            if (
                not self.residual_in_fp32
                and hidden_states.dtype == torch.bfloat16
                and can_run_sp_prefill_overlap(self, num_tokens)
            ):
                return forward_sp_prefill_overlap(self, positions, hidden_states)
            residual_streams = hidden_states.repeat(1, self.num_residual_streams)
        else:
            assert intermediate_tensors is not None
            residual_streams = intermediate_tensors["hidden_states"]
        if self.sp_residual is not None and self.sp_residual.applies(num_tokens):
            residual_streams = sp_shard(residual_streams)
            with self.sp_residual.active():
                block_input: tuple[WideReadResult, ...] | None = None
                for idx in range(self.start_layer, self.end_layer):
                    layer = self.layers[idx]
                    residual_streams, block_input = layer(
                        positions, residual_streams, block_input, sp_residual=True
                    )
            assert block_input is not None and block_input[0][0] is not None
            gather, _ = sp_residual_ops(num_tokens)
            return gather(block_input[0][0])

        block_input = None
        try:
            for idx in range(self.start_layer, self.end_layer):
                layer = self.layers[idx]
                residual_streams, block_input = layer(
                    positions, residual_streams, block_input
                )
        finally:
            for idx in range(self.start_layer, self.end_layer):
                layer_obj = self.layers[idx]
                if isinstance(layer_obj, MistralLarge5DecoderLayer):
                    layer_obj._prefetched_prologue = None

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": residual_streams})

        if block_input is not None:
            output = block_input[0][0]
            assert output is not None
            return output
        return self.wide_residual_readout.read_normed(residual_streams, self.norm)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self._forward_trunk_impl(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )


class MistralLarge5HybridState(HasInnerState, IsHybrid, SupportsMambaPrefixCaching):
    """Linear-attention state layout & hybrid block packing for ML5."""

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MistralGDPAttention.state_dtype(
            cast(torch.dtype, vllm_config.model_config.dtype),
            vllm_config.cache_config,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        return MistralGDPAttention.state_shape(
            vllm_config.model_config.hf_text_config,
            vllm_config.parallel_config.tensor_parallel_size,
            vllm_config.num_verification_tokens,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_packed_hybrid_block_size(
        cls,
        vllm_config: VllmConfig,
        attn_page_size_1_token: int,
        mamba_page_size: int,
        alignment: int,
    ) -> int | None:
        return packed_hybrid_block_size(
            vllm_config, attn_page_size_1_token, mamba_page_size, alignment
        )


def _linear_precision_sets_for_module(
    root: nn.Module,
    packed_modules_mapping: dict[str, list[str]],
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Classify checkpoint-expanded layer paths by target weight precision."""
    mxfp8_linears: set[str] = set()
    bf16_linears: set[str] = set()
    mxfp8_moe_prefixes: set[str] = set()
    mxfp4_moe_prefixes: set[str] = set()
    for name, module in root.named_modules():
        if isinstance(module, LinearBase):
            parent, dot, leaf = name.rpartition(".")
            shards = packed_modules_mapping.get(leaf, [leaf])
            expanded = [f"{parent}{dot}{shard}" for shard in shards]
            if isinstance(module.quant_method, UnquantizedLinearMethod):
                bf16_linears.update(expanded)
            elif hasattr(module, "weight") and module.weight.dtype == MXFP8_VALUE_DTYPE:
                mxfp8_linears.update(expanded)
        elif isinstance(module, RoutedExperts) and isinstance(
            getattr(module, "quant_method", None),
            ML5_MXFP4_MOE_METHODS,
        ):
            mxfp4_moe_prefixes.add(f"{name}.")
            if name.endswith(".routed_experts"):
                mxfp4_moe_prefixes.add(name.removesuffix("routed_experts"))
        elif (
            hasattr(module, "w13_weight")
            and module.w13_weight.dtype == MXFP8_VALUE_DTYPE
        ):
            mxfp8_moe_prefixes.add(f"{name}.")
            if name.endswith(".routed_experts"):
                mxfp8_moe_prefixes.add(name.removesuffix("routed_experts"))
    return mxfp8_linears, mxfp8_moe_prefixes, mxfp4_moe_prefixes, bf16_linears


def prepare_ml5_weights(
    root: nn.Module,
    packed_modules_mapping: dict[str, list[str]],
    weights: Iterable[tuple[str, torch.Tensor]],
    map_name: Callable[[str], str | None],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Convert BF16 + FP32 `qscale_weight` pairs on the fly with CPU staging."""
    (
        mxfp8_linears,
        mxfp8_moe_prefixes,
        mxfp4_moe_prefixes,
        bf16_linears,
    ) = _linear_precision_sets_for_module(root, packed_modules_mapping)
    mxfp8_moe_prefix_tuple = tuple(mxfp8_moe_prefixes)
    mxfp4_moe_prefix_tuple = tuple(mxfp4_moe_prefixes)

    pending_bf16: dict[str, torch.Tensor] = {}
    pending_scales: dict[str, torch.Tensor] = {}
    already_fp8: set[str] = set()
    already_bf16: set[str] = set()
    pending_bf16_fp8_weights: dict[str, torch.Tensor] = {}
    pending_bf16_scales: dict[str, torch.Tensor] = {}

    for raw_name, tensor in weights:
        mapped_name = map_name(raw_name)
        if mapped_name is None:
            continue

        layer, _, leaf = mapped_name.rpartition(".")
        is_mxfp8_target = layer in mxfp8_linears or (
            bool(mxfp8_moe_prefix_tuple) and layer.startswith(mxfp8_moe_prefix_tuple)
        )

        if is_mxfp8_target:
            if leaf == "qscale_act":
                continue
            if leaf == "qscale_weight":
                if layer in pending_bf16:
                    bf16_w = pending_bf16.pop(layer)
                    qweight, qscale = quantize_weight_to_mxfp8(bf16_w, tensor)
                    yield f"{layer}.weight", qweight
                    yield f"{layer}.weight_scale", qscale
                elif layer in already_fp8:
                    already_fp8.remove(layer)
                    yield f"{layer}.weight_scale", mxfp8_scale_exponents(tensor)
                else:
                    pending_scales[layer] = (
                        mxfp8_scale_exponents(tensor).detach().to("cpu", copy=True)
                    )
                continue
            if leaf == "weight":
                if tensor.dtype == MXFP8_VALUE_DTYPE:
                    yield mapped_name, tensor
                    if layer in pending_scales:
                        yield f"{layer}.weight_scale", pending_scales.pop(layer)
                    else:
                        already_fp8.add(layer)
                else:
                    if layer in pending_scales:
                        scale = pending_scales.pop(layer)
                        qweight, qscale = quantize_weight_to_mxfp8(tensor, scale)
                        yield mapped_name, qweight
                        yield f"{layer}.weight_scale", qscale
                    else:
                        pending_bf16[layer] = tensor.detach().to("cpu", copy=True)
                continue
            yield mapped_name, tensor
            continue

        is_mxfp4_moe_target = bool(mxfp4_moe_prefix_tuple) and layer.startswith(
            mxfp4_moe_prefix_tuple
        )
        if is_mxfp4_moe_target:
            if leaf in ("qscale_act", "qscale_weight"):
                continue
            yield mapped_name, tensor
            continue

        if layer in bf16_linears:
            if leaf == "qscale_act":
                continue
            if leaf in ("qscale_weight", "weight_scale"):
                if layer in already_bf16:
                    continue
                if layer in pending_bf16_fp8_weights:
                    fp8_w = pending_bf16_fp8_weights.pop(layer)
                    yield (
                        f"{layer}.weight",
                        dequantize_fp8_weight_to_bf16(fp8_w, tensor),
                    )
                else:
                    pending_bf16_scales[layer] = tensor.detach().to("cpu", copy=True)
                continue
            if leaf == "weight":
                if tensor.dtype == MXFP8_VALUE_DTYPE:
                    if layer in pending_bf16_scales:
                        scale = pending_bf16_scales.pop(layer)
                        yield (
                            f"{layer}.weight",
                            dequantize_fp8_weight_to_bf16(tensor, scale),
                        )
                    else:
                        pending_bf16_fp8_weights[layer] = tensor.detach().to(
                            "cpu", copy=True
                        )
                    continue
                pending_bf16_scales.pop(layer, None)
                already_bf16.add(layer)
                yield mapped_name, tensor
                continue

        yield mapped_name, tensor

    if pending_bf16 and spark_quantize_trunk_mxfp8_enabled():
        num_dyn = len(pending_bf16)
        saved_bytes = 0
        for layer_key in sorted(list(pending_bf16.keys())):
            bf16_w = pending_bf16.pop(layer_key)
            qweight, qscale = quantize_unscaled_bf16_weight_to_mxfp8(bf16_w)
            saved_bytes += max(
                0, int(bf16_w.nbytes) - int(qweight.nbytes + qscale.nbytes)
            )
            del bf16_w
            yield f"{layer_key}.weight", qweight
            yield f"{layer_key}.weight_scale", qscale
        logger.info_once(
            "SPARK_M5_QUANTIZE_TRUNK_MXFP8=1: stream-quantized %d unscaled BF16 "
            "trunk/draft tensors to SM121 block-32 MXFP8 (freed ~%.1f MiB/rank).",
            num_dyn,
            saved_bytes / (1024.0 * 1024.0),
        )

    assert not pending_bf16, (
        f"MXFP8 target layers missing qscale_weight: {sorted(pending_bf16)[:8]}"
    )
    assert not pending_scales, (
        f"MXFP8 qscale_weight missing paired weight: {sorted(pending_scales)[:8]}"
    )
    assert not pending_bf16_fp8_weights, (
        f"Unpaired FP8 weights on BF16 layers: {sorted(pending_bf16_fp8_weights)[:8]}"
    )



class _Sm121FastFp8VocabLinearMethod(QuantizeMethodBase):
    """Streaming load-time 9-phase row-scaled MXFP8 quantization for target `lm_head` in `PROFILE=fast`.

    - Default `PROFILE=lossless` never activates this method (`SPARK_M5_FAST_FP8_LMHEAD=0`).
    - Frees ~743 MiB on TP=1 (~371.5 MiB/rank on TP=2) with zero transient 1.50 GiB BF16 startup spike.
    - Runs 1-launch W8A16 exact-BF16-activation GEMV for `M <= 12` (`KL_mean ~ 2e-5`) and
      189 TFLOPS SM121 `mm_mxfp8` Tensor Core + 0-alloc `scale_cols_bf16_inplace` for `M > 12`.
    """

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: object,
    ) -> None:
        del input_size, output_size, params_dtype, extra_weight_attrs
        n_shard = sum(output_partition_sizes)
        k = input_size_per_partition
        assert k % 128 == 0, f"SM121 Fast FP8 lm_head needs K % 128 == 0, got {k}"
        pad_n = ((n_shard + 127) // 128) * 128
        weight = nn.Parameter(
            torch.zeros((n_shard, k), dtype=MXFP8_VALUE_DTYPE),
            requires_grad=False,
        )
        weight_scale = nn.Parameter(
            torch.full((pad_n * (k // 32),), 127, dtype=torch.uint8),
            requires_grad=False,
        )
        row_scale = nn.Parameter(
            torch.ones((n_shard,), dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("weight", weight)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("row_scale", row_scale)
        layer._raw_weight_scale_2d = torch.full(
            (n_shard, k // 32), 127, dtype=torch.uint8
        )
        layer.fast_fp8_in_features = k

        def _streaming_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                swizzle_mxfp8_scale,
            )

            idx = layer.shard_indices
            src0 = int(idx.org_vocab_start_index)
            src1 = int(idx.org_vocab_end_index)
            n_org = src1 - src0
            dev = param.device
            n_grid = max(1, int(os.environ.get("SPARK_M5_FAST_FP8_LMHEAD_GRID", "9")))
            raw_sc = torch.full(
                (n_shard, k // 32), 127, dtype=torch.uint8, device=dev
            )
            chunk = 8192
            for off in range(0, n_org, chunk):
                rows = min(chunk, n_org - off)
                w_chunk = loaded_weight[src0 + off : src0 + off + rows].to(
                    device=dev, dtype=torch.bfloat16
                )
                qw, qe, qrs = quantize_bf16_to_rowscaled_mxfp8(w_chunk, n_grid=n_grid)
                param.data[off : off + rows].copy_(qw)
                raw_sc[off : off + rows].copy_(qe)
                layer.row_scale.data[off : off + rows].copy_(qrs)
                del w_chunk, qw, qe, qrs
            swiz = swizzle_mxfp8_scale(raw_sc, M=n_shard, K=k).reshape(-1)
            layer.weight_scale.data.copy_(swiz)
            layer._raw_weight_scale_2d = None
            logger.info_once(
                "SPARK_M5_FAST_FP8_LMHEAD=1: stream-quantized target lm_head (%d x %d) "
                "to 9-phase row-scaled SM121 MXFP8 (%.1f MiB/rank, saved ~%.1f MiB/rank).",
                n_shard,
                k,
                (
                    param.data.nbytes
                    + layer.weight_scale.data.nbytes
                    + layer.row_scale.data.nbytes
                )
                / (1024.0 * 1024.0),
                (
                    2 * n_shard * k
                    - (
                        param.data.nbytes
                        + layer.weight_scale.data.nbytes
                        + layer.row_scale.data.nbytes
                    )
                )
                / (1024.0 * 1024.0),
            )

        set_weight_attrs(
            weight,
            {"input_dim": 1, "output_dim": 0, "weight_loader": _streaming_loader},
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer._raw_weight_scale_2d = None

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            mxfp8_e4m3_quantize,
        )
        from vllm.utils import flashinfer as vllm_flashinfer

        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        m = int(x_2d.shape[0])
        n = int(layer.weight.shape[0])
        if m == 0:
            return torch.empty(
                (*x.shape[:-1], n), dtype=torch.bfloat16, device=x_2d.device
            )
        gemv_max_m = max(
            1, min(int(os.environ.get("SPARK_M5_FAST_FP8_LMHEAD_GEMV_MAX_M", "12")), 16)
        )
        if (
            1 <= m <= gemv_max_m
            and ensure_sm121_ops_loaded()
            and hasattr(torch.ops.m5nano_sm121, "mxfp8_w8a16_small_m_gemv")
        ):
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x_2d.device)
            torch.ops.m5nano_sm121.mxfp8_w8a16_small_m_gemv(
                x_2d,
                layer.weight,
                layer.weight_scale,
                layer.row_scale,
                bias,
                None,
                None,
                0.0,
                0,
                0,
                out,
            )
            return out.view(*x.shape[:-1], n)

        q_fp8, q_scale = mxfp8_e4m3_quantize(x_2d, is_sf_swizzled_layout=True)
        out = vllm_flashinfer.mm_mxfp8(
            q_fp8,
            layer.weight.t(),
            q_scale,
            layer.weight_scale,
            out_dtype=torch.bfloat16,
            backend="auto",
        )
        if ensure_sm121_ops_loaded() and hasattr(
            torch.ops.m5nano_sm121, "scale_cols_bf16_inplace"
        ):
            torch.ops.m5nano_sm121.scale_cols_bf16_inplace(out, layer.row_scale, bias)
        else:
            out = (out.float() * layer.row_scale.unsqueeze(0)).to(torch.bfloat16)
            if bias is not None:
                out = out + bias
        return out.view(*x.shape[:-1], n)


class _Sm121FastFp8VocabQuantConfig(QuantizationConfig):
    """Quant config attaching `_Sm121FastFp8VocabLinearMethod` to target `lm_head` in `PROFILE=fast`."""

    def get_name(self) -> str:
        return "m5nano_sm121_fast_fp8_vocab"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 120

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "_Sm121FastFp8VocabQuantConfig":
        del config
        return cls()

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> _Sm121FastFp8VocabLinearMethod:
        del layer, prefix
        return _Sm121FastFp8VocabLinearMethod()


class MistralLarge5ForCausalLM(
    nn.Module,
    MistralLarge5HybridState,
    SupportsPP,
    MixtureOfExperts,
):
    """vLLM-native text CausalLM for Mistral Large 5."""

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["wq", "wk", "wv"],
        "wqkv_gate": ["wq", "wk", "wv", "wo_gate"],
        "w_decay_beta": ["w_decay", "w_beta"],
        "conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.model = MistralLarge5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            use_fast_fp8_lmhead = (
                spark_fast_fp8_lmhead_enabled()
                and not bool(config.tie_word_embeddings)
                and vllm_config.model_config.dtype == torch.bfloat16
                and (int(config.hidden_size) % 128) == 0
                and getattr(config, "softmax_tanh_gating", None) is None
                and current_platform.is_cuda()
                and current_platform.is_device_capability_family(120)
            )
            head_qcfg = (
                _Sm121FastFp8VocabQuantConfig()
                if use_fast_fp8_lmhead
                else self.quant_config
            )
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=head_qcfg,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
            self.logits_processor = LogitsProcessor(
                config.vocab_size,
                soft_cap=getattr(config, "softmax_tanh_gating", None),
            )
            if use_fast_fp8_lmhead:
                self.logits_processor.head_dtype = torch.bfloat16
        else:
            self.lm_head = PPMissingLayer()

        self._lm_head_screen_buf: torch.Tensor | None = None
        self._lm_head_screen_disabled: bool = False
        self._lm_head_screen_max_val: torch.Tensor | None = None
        self._lm_head_screen_best_id: torch.Tensor | None = None
        self._bf16_small_m_lmhead_enabled: bool | None = None
        self._bf16_small_m_lmhead_max_m: int = max(
            1, min(int(os.environ.get("SPARK_M5_BF16_SMALL_M_LMHEAD_MAX_M", "8")), 16)
        )
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self._init_moe_metadata()

    def _init_moe_metadata(self) -> None:
        self.expert_weights = []
        self.moe_layers = []
        example_moe: MistralLatentMoE | None = None
        for layer in self.model.layers:
            if isinstance(layer, MistralLarge5DecoderLayer) and isinstance(
                layer.mlp, MistralLatentMoE
            ):
                example_moe = layer.mlp
                self.moe_layers.append(layer.mlp.experts)
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = int(getattr(self.config, "n_group", 1))
        self.num_shared_experts = int(getattr(self.config, "n_shared_experts", 0))
        if example_moe is not None:
            moe_cfg = example_moe.experts.moe_config
            num_experts = int(getattr(self.config, "n_routed_experts", 0))
            redundant = int(
                getattr(
                    example_moe.experts.expert_map_manager,
                    "num_redundant_experts",
                    0,
                )
            )
            self.num_routed_experts = num_experts
            self.num_logical_experts = num_experts
            self.num_physical_experts = moe_cfg.num_experts
            self.num_local_physical_experts = moe_cfg.num_local_experts
            self.num_redundant_experts = redundant
        else:
            self.num_routed_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_redundant_experts = 0

    def set_eplb_state(
        self,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.expert_weights = []
        for layer_idx, layer in enumerate(self.moe_layers):
            self.expert_weights.append(
                [
                    w.view(torch.uint8) if w.element_size() == 1 else w
                    for w in layer.get_expert_weights()
                ]
            )
            layer.set_eplb_state(
                moe_layer_idx=layer_idx,
                expert_load_view=expert_load_view,
                logical_to_physical_map=logical_to_physical_map,
                logical_replica_count=logical_replica_count,
            )

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.moe_layers:
            layer.moe_config.num_local_experts = num_local_physical_experts
            layer.moe_config.num_experts = num_physical_experts
            layer.expert_map_manager.num_redundant_experts = self.num_redundant_experts
            layer.update_expert_map()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if self.model.should_run_eager_prefill_overlap(positions):
            return self.model._forward_trunk_impl(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )
        out = self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
        if not torch.compiler.is_compiling():
            self.model._compiled_once = True
        return out

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def _can_use_bf16_small_m_lmhead(self) -> bool:
        if self._bf16_small_m_lmhead_enabled is not None:
            return self._bf16_small_m_lmhead_enabled
        if os.environ.get("SPARK_M5_BF16_SMALL_M_LMHEAD", "1") in (
            "0",
            "false",
            "False",
            "off",
            "OFF",
        ) or os.environ.get("SPARK_M5_BF16_SMALL_M_GEMV", "1") in (
            "0",
            "false",
            "False",
            "off",
            "OFF",
        ):
            self._bf16_small_m_lmhead_enabled = False
            return False
        if isinstance(self.lm_head, PPMissingLayer):
            self._bf16_small_m_lmhead_enabled = False
            return False
        w = getattr(self.lm_head, "weight", None)
        bias = getattr(self.lm_head, "bias", None)
        si = getattr(self.lm_head, "shard_indices", None)
        proc = getattr(self, "logits_processor", None)
        ok = bool(
            isinstance(w, torch.Tensor)
            and w.is_cuda
            and w.dtype == torch.bfloat16
            and w.ndim == 2
            and w.is_contiguous()
            and 128 <= int(w.shape[1]) <= 8192
            and (int(w.shape[1]) % 128) == 0
            and (bias is None or (isinstance(bias, torch.Tensor) and bias.dtype == torch.bfloat16))
            and si is not None
            and int(si.num_org_vocab_padding) == 0
            and int(si.num_added_elements) == 0
            and int(si.num_org_elements) == int(w.shape[0])
            and proc is not None
            and getattr(proc, "soft_cap", None) is None
            and getattr(proc, "scale", 1.0) == 1.0
            and ensure_sm121_ops_loaded()
            and hasattr(torch.ops.m5nano_sm121, "bf16_small_m_gemv")
        )
        self._bf16_small_m_lmhead_enabled = ok
        return ok

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hs2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        m = int(hs2d.shape[0])
        qm = getattr(self.lm_head, "quant_method", None)
        if isinstance(qm, _Sm121FastFp8VocabLinearMethod):
            proc = getattr(self, "logits_processor", None)
            if (
                proc is not None
                and getattr(proc, "soft_cap", None) is None
                and getattr(proc, "scale", 1.0) == 1.0
            ):
                return qm.apply(
                    self.lm_head, hs2d, getattr(self.lm_head, "bias", None)
                )
        if (
            1 <= m <= self._bf16_small_m_lmhead_max_m
            and hs2d.dtype == torch.bfloat16
            and self._can_use_bf16_small_m_lmhead()
        ):
            if hs2d.stride(-1) != 1:
                hs2d = hs2d.contiguous()
            w = self.lm_head.weight
            bias = getattr(self.lm_head, "bias", None)
            out = torch.empty(
                (m, int(w.shape[0])), dtype=torch.bfloat16, device=hs2d.device
            )
            torch.ops.m5nano_sm121.bf16_small_m_gemv(
                hs2d, w, bias, None, None, 1e-5, 0, 0, out
            )
            return out
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def ensure_lm_head_exact_screen(self) -> bool:
        if self._lm_head_screen_buf is not None:
            return True
        if self._lm_head_screen_disabled:
            return False
        if os.environ.get("SPARK_M5_LMHEAD_EXACT_SCREEN", "1") in (
            "0",
            "false",
            "False",
            "off",
            "OFF",
        ):
            self._lm_head_screen_disabled = True
            return False
        if isinstance(self.lm_head, PPMissingLayer):
            self._lm_head_screen_disabled = True
            return False
        w = getattr(self.lm_head, "weight", None)
        ws = getattr(self.lm_head, "weight_scale", None)
        rs = getattr(self.lm_head, "row_scale", None)
        si = getattr(self.lm_head, "shard_indices", None)
        proc = getattr(self, "logits_processor", None)
        is_bf16_w = isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16
        is_fp8_w = (
            isinstance(w, torch.Tensor)
            and w.dtype == MXFP8_VALUE_DTYPE
            and isinstance(ws, torch.Tensor)
            and ws.dtype == torch.uint8
            and ws.is_contiguous()
            and isinstance(rs, torch.Tensor)
            and rs.dtype == torch.float32
            and rs.is_contiguous()
        )
        if (
            not isinstance(w, torch.Tensor)
            or not w.is_cuda
            or not (is_bf16_w or is_fp8_w)
            or w.ndim != 2
            or not w.is_contiguous()
            or int(w.shape[1]) < 128
            or int(w.shape[1]) > 8192
            or (int(w.shape[1]) % 128) != 0
            or si is None
            or int(si.num_org_vocab_padding) != 0
            or int(si.num_added_elements) != 0
            or int(si.num_org_elements) <= 0
            or int(si.num_org_elements) > int(w.shape[0])
            or proc is None
            or getattr(proc, "soft_cap", None) is not None
            or getattr(proc, "scale", 1.0) != 1.0
            or not ensure_sm121_ops_loaded()
        ):
            self._lm_head_screen_disabled = True
            return False
        if is_bf16_w and (
            not hasattr(torch.ops.m5nano_sm121, "lm_head_build_exact_screen")
            or not hasattr(torch.ops.m5nano_sm121, "lm_head_exact_screen_argmax")
        ):
            self._lm_head_screen_disabled = True
            return False
        if is_fp8_w and (
            not hasattr(torch.ops.m5nano_sm121, "lm_head_build_exact_screen_fp8")
            or not hasattr(torch.ops.m5nano_sm121, "lm_head_exact_screen_argmax_fp8")
        ):
            self._lm_head_screen_disabled = True
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        local_v = int(si.num_org_elements)
        w_valid = w[:local_v]
        self._lm_head_screen_max_m = max(
            1, min(int(os.environ.get("SPARK_M5_LMHEAD_SCREEN_MAX_M", "8")), 8)
        )
        self._lm_head_screen_is_fp8 = bool(is_fp8_w)
        if is_fp8_w:
            assert ws is not None and rs is not None
            self._lm_head_screen_buf = (
                torch.ops.m5nano_sm121.lm_head_build_exact_screen_fp8(
                    w_valid, ws, rs[:local_v]
                )
            )
        else:
            self._lm_head_screen_buf = torch.ops.m5nano_sm121.lm_head_build_exact_screen(
                w_valid
            )
        self._lm_head_screen_max_val = torch.empty(
            (8,), dtype=torch.float32, device=w.device
        )
        self._lm_head_screen_best_id = torch.empty(
            (8,), dtype=torch.int64, device=w.device
        )
        logger.info_once(
            "Target %s lm_head 6-bit Cauchy-Schwarz exact argmax screen ready "
            "(shard [%d, %d), %.1f MiB read-only screen, M<=%d).",
            "Row-Scaled-MXFP8" if is_fp8_w else "BF16",
            int(si.org_vocab_start_index),
            int(si.org_vocab_end_index),
            float(self._lm_head_screen_buf.numel()) / (1024.0 * 1024.0),
            self._lm_head_screen_max_m,
        )
        return True

    def exact_screen_argmax_local(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self._lm_head_screen_buf is None and not self.ensure_lm_head_exact_screen():
            return None
        assert self._lm_head_screen_buf is not None
        assert self._lm_head_screen_max_val is not None
        assert self._lm_head_screen_best_id is not None
        hs2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        m = int(hs2d.shape[0])
        max_m = int(getattr(self, "_lm_head_screen_max_m", 8))
        if m < 1 or m > max_m or hs2d.dtype != torch.bfloat16:
            return None
        if hs2d.stride(-1) != 1:
            hs2d = hs2d.contiguous()
        si = self.lm_head.shard_indices
        local_v = int(si.num_org_elements)
        w_valid = self.lm_head.weight[:local_v]
        out_val = self._lm_head_screen_max_val[:m]
        out_id = self._lm_head_screen_best_id[:m]
        if getattr(self, "_lm_head_screen_is_fp8", False):
            torch.ops.m5nano_sm121.lm_head_exact_screen_argmax_fp8(
                hs2d,
                w_valid,
                self.lm_head.weight_scale,
                self.lm_head.row_scale[:local_v],
                self._lm_head_screen_buf,
                int(si.org_vocab_start_index),
                out_val,
                out_id,
            )
        else:
            torch.ops.m5nano_sm121.lm_head_exact_screen_argmax(
                hs2d,
                w_valid,
                self._lm_head_screen_buf,
                int(si.org_vocab_start_index),
                out_val,
                out_id,
            )
        return out_val, out_id

    def _packed_weights_mapper(self) -> WeightsMapper:
        stacked: dict[str, tuple[str, int | str]] = {}
        for idx, spec in enumerate(self.model.layer_specs):
            attn = f"model.layers.{idx}.self_attn"
            if spec.is_linear_attention:
                stacked[f"{attn}.wq."] = (f"{attn}.wqkv_gate.", 0)
                stacked[f"{attn}.wk."] = (f"{attn}.wqkv_gate.", 1)
                stacked[f"{attn}.wv."] = (f"{attn}.wqkv_gate.", 2)
                stacked[f"{attn}.wo_gate."] = (f"{attn}.wqkv_gate.", 3)
                stacked[f"{attn}.w_decay."] = (f"{attn}.w_decay_beta.", 0)
                stacked[f"{attn}.w_beta."] = (f"{attn}.w_decay_beta.", 1)
                stacked[f"{attn}.q_conv1d."] = (f"{attn}.conv1d.", 0)
                stacked[f"{attn}.k_conv1d."] = (f"{attn}.conv1d.", 1)
                stacked[f"{attn}.v_conv1d."] = (f"{attn}.conv1d.", 2)
            else:
                stacked[f"{attn}.wq."] = (f"{attn}.qkv_proj.", "q")
                stacked[f"{attn}.wk."] = (f"{attn}.qkv_proj.", "k")
                stacked[f"{attn}.wv."] = (f"{attn}.qkv_proj.", "v")
                stacked[f"{attn}.indexer.wk."] = (
                    f"{attn}.indexer.wk_weights_proj.",
                    0,
                )
                stacked[f"{attn}.indexer.weights_proj."] = (
                    f"{attn}.indexer.wk_weights_proj.",
                    1,
                )
        return WeightsMapper(orig_to_new_stacked=stacked)

    def _prepare_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        sublayer_blocks = blocks_of_sublayers(self.config.hybrid_layer_pattern)
        return prepare_ml5_weights(
            self,
            self.packed_modules_mapping,
            weights,
            lambda raw_name: map_ml5_weight_name(raw_name, sublayer_blocks),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(
            self._prepare_weights(weights),
            mapper=self._packed_weights_mapper(),
        )
        tp_group = get_tp_group()
        if tp_group.world_size > 1 and torch.distributed.is_initialized():
            torch.distributed.barrier(group=tp_group.cpu_group)
        return loaded


@MULTIMODAL_REGISTRY.register_processor(
    PixtralMultiModalProcessor,
    info=PixtralProcessingInfo,
    dummy_inputs=PixtralDummyInputsBuilder,
)
class MistralLarge5ForConditionalGeneration(
    PixtralForConditionalGeneration,
    MistralLarge5HybridState,
    MixtureOfExperts,
):
    """Pixtral multimodal wrapper around vLLM-native `MistralLarge5ForCausalLM`."""

    language_model: MistralLarge5ForCausalLM

    _trainer_vision_mapper = WeightsMapper(
        orig_to_new_regex={
            re.compile(r"(^|\.)image_tokens_fake_quantizer(\.|$)"): None
        },
        orig_to_new_substr={
            "vision_language_projection.0.": "vision_language_adapter.w_in.",
            "vision_language_projection.2": "vision_language_adapter.w_out",
        },
        orig_to_new_prefix={"mm_embeddings.": "", "mtp_": None},
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if isinstance(self.vision_language_adapter, VisionLanguageAdapter):
            self.vision_language_adapter.gelu.approximate = (
                "tanh"
                if getattr(
                    self.config.vision_config,
                    "projector_gelu_tanh_approximate",
                    False,
                )
                else "none"
            )
        if isinstance(self.pre_mm_projector_norm, RMSNorm):
            self.pre_mm_projector_norm.variance_epsilon = (
                vllm_config.model_config.hf_text_config.rms_norm_eps
            )
        self._sync_moe_metadata_from_language_model()

    def _sync_moe_metadata_from_language_model(self) -> None:
        lm = self.language_model
        self.expert_weights = lm.expert_weights
        self.moe_layers = lm.moe_layers
        self.num_moe_layers = lm.num_moe_layers
        self.num_expert_groups = lm.num_expert_groups
        self.num_shared_experts = lm.num_shared_experts
        self.num_routed_experts = lm.num_routed_experts
        self.num_logical_experts = lm.num_logical_experts
        self.num_physical_experts = lm.num_physical_experts
        self.num_local_physical_experts = lm.num_local_physical_experts
        self.num_redundant_experts = lm.num_redundant_experts

    def set_eplb_state(
        self,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.language_model.set_eplb_state(
            expert_load_view, logical_to_physical_map, logical_replica_count
        )
        self._sync_moe_metadata_from_language_model()

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        self.language_model.update_physical_experts_metadata(
            num_physical_experts, num_local_physical_experts
        )
        self._sync_moe_metadata_from_language_model()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        del kwargs
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.compute_logits_local(hidden_states)

    def ensure_lm_head_exact_screen(self) -> bool:
        return self.language_model.ensure_lm_head_exact_screen()

    def exact_screen_argmax_local(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        return self.language_model.exact_screen_argmax_local(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(self._trainer_vision_mapper.apply(weights))
