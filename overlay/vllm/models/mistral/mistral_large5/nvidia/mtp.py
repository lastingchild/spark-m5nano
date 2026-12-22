# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-native sequential MTP drafter (`MistralLarge5MTP`) for Mistral Large 5."""

import copy
import os
from collections.abc import Iterable
from typing import Any, ClassVar

import regex as re
import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from transformers import PreTrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModalEmbeddings,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    get_draft_quant_config,
    maybe_prefix,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.model_executor.weight_transfer import materialize_weight
from vllm.models.mistral.mistral_large5.nvidia.fp8_scales import (
    exclude_ml5_draft_latent_projections_without_fp8_scales,
)
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.model import (
    _map_ml5_layer_subname,
    prepare_ml5_weights,
)
from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE
from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
    ensure_sm121_ops_loaded,
    quantize_mxfp4_linear_weight,
    spark_zerocopy_packed_ar_enabled,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)

_MTP_LAYER_WEIGHT = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")


class _Sm121Mxfp4VocabLinearMethod(QuantizeMethodBase):
    """Streaming load-time MXFP4 quantization for `MistralLarge5MTP.lm_head`.

    Target `lm_head` remains untouched BF16 (`KL = 0.00000`). The draft head
    allocates only `[N_shard, K // 2]` uint8 + `[N_shard, K // 128]` uint32
    (~136 MiB/rank at TP=2) and runs the single-launch fused SM121 Tensor Core
    kernel `torch.ops.m5nano_sm121.mxfp4_linear`.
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
        assert k % 128 == 0, f"SM121 MXFP4 draft lm_head needs K % 128 == 0, got {k}"
        weight = nn.Parameter(
            torch.zeros((n_shard, k // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        weight_scale = nn.Parameter(
            torch.zeros((n_shard, k // 128), dtype=torch.uint32),
            requires_grad=False,
        )
        layer.register_parameter("weight", weight)
        layer.register_parameter("weight_scale", weight_scale)
        layer.mxfp4_in_features = k

        def _streaming_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
            idx = layer.shard_indices
            src0 = idx.org_vocab_start_index
            src1 = idx.org_vocab_end_index
            n_org = src1 - src0
            dev = param.device
            chunk = 8192
            for off in range(0, n_org, chunk):
                rows = min(chunk, n_org - off)
                w_chunk = materialize_weight(
                    loaded_weight[src0 + off : src0 + off + rows]
                ).to(device=dev, dtype=torch.bfloat16)
                p_chunk, sf_chunk = quantize_mxfp4_linear_weight(
                    w_chunk, chunk_rows=rows
                )
                param.data[off : off + rows].copy_(p_chunk)
                layer.weight_scale.data[off : off + rows].copy_(sf_chunk)
                del w_chunk, p_chunk, sf_chunk

        set_weight_attrs(
            weight,
            {"input_dim": 1, "output_dim": 0, "weight_loader": _streaming_loader},
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        pass

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        out = torch.empty(
            (x_2d.shape[0], layer.weight.shape[0]),
            dtype=torch.bfloat16,
            device=x_2d.device,
        )
        torch.ops.m5nano_sm121.mxfp4_linear(
            x_2d, layer.weight, layer.weight_scale, out
        )
        if bias is not None:
            out = out + bias
        return out.view(*x.shape[:-1], layer.weight.shape[0])


class _Sm121Mxfp4VocabQuantConfig(QuantizationConfig):
    """Minimal quant config attaching `_Sm121Mxfp4VocabLinearMethod` to draft `lm_head`."""

    def get_name(self) -> str:
        return "m5nano_sm121_mxfp4_vocab"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 120

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "_Sm121Mxfp4VocabQuantConfig":
        del config
        return cls()

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> _Sm121Mxfp4VocabLinearMethod:
        del layer, prefix
        return _Sm121Mxfp4VocabLinearMethod()


class _Sm121Q2SharedHeadPlaceholderMethod(QuantizeMethodBase):
    """Zero-footprint placeholder for `MistralLarge5MTP.lm_head` when Wave 6A Q2
    screened draft head shares `target_model.lm_head` via `load_eagle_model`
    (eliminating 1.50 GiB transient BF16 init spike and 408 MiB MXFP4 copy)."""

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
        del input_size_per_partition, output_partition_sizes, input_size, output_size
        del params_dtype, extra_weight_attrs
        placeholder = nn.Parameter(torch.empty((1,), dtype=torch.uint8), requires_grad=False)
        layer.register_parameter("weight", placeholder)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer, x, bias
        raise RuntimeError(
            "MistralLarge5MTP Q2 shared-head placeholder was not bound to target lm_head "
            "by load_eagle_model; set SPARK_M5_Q2_DRAFT_LM_HEAD=0 for standalone MTP tests."
        )


class _Sm121Q2SharedHeadQuantConfig(QuantizationConfig):
    """Placeholder quant config used when `has_own_lm_head = False` under Q2 draft head."""

    def get_name(self) -> str:
        return "m5nano_sm121_q2_shared_vocab"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 120

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "_Sm121Q2SharedHeadQuantConfig":
        del config
        return cls()

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> _Sm121Q2SharedHeadPlaceholderMethod:
        del layer, prefix
        return _Sm121Q2SharedHeadPlaceholderMethod()


def map_ml5_mtp_weight_name(
    raw_name: str,
    layer_offset: int,
    *,
    latent_moe_shortcut: bool,
    has_own_lm_head: bool = False,
) -> str | None:
    """Map a consolidated `mtp_*` checkpoint weight to `MistralLarge5MTP`."""
    if has_own_lm_head and raw_name == "output.weight":
        return "lm_head.weight"
    if not raw_name.startswith("mtp_"):
        return None
    if ".shortcut_moe_" in raw_name and not latent_moe_shortcut:
        raise ValueError(
            f"The MTP head has {raw_name}: it was trained with shortcut MoE, "
            "but params.json does not set mtp.shortcut_moe: true."
        )
    if raw_name.startswith("mtp_linear."):
        return "model.eagle_linear." + raw_name.removeprefix("mtp_linear.")
    if raw_name.startswith("mtp_norm."):
        return "model.norm." + raw_name.removeprefix("mtp_norm.")
    if raw_name.startswith("mtp_norm_e."):
        return "model.norm_e." + raw_name.removeprefix("mtp_norm_e.")
    if raw_name.startswith("mtp_norm_h."):
        return "model.norm_h." + raw_name.removeprefix("mtp_norm_h.")
    match = _MTP_LAYER_WEIGHT.match(raw_name)
    if match is None:
        return None
    layer_idx = layer_offset + int(match.group(1))
    subname = _map_ml5_layer_subname(match.group(2))
    return f"model.layers.{layer_idx}.{subname}"


def _shard_eagle_inputs(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    tp_rank: int,
    tp_size: int,
) -> torch.Tensor:
    """Slice `[inputs_embeds, hidden_states]` for this TP rank without a full cat."""
    hidden_size = inputs_embeds.shape[-1]
    total_size = 2 * hidden_size
    assert total_size % tp_size == 0, f"{total_size=} not divisible by {tp_size=}"
    shard_size = total_size // tp_size
    start = tp_rank * shard_size
    end = start + shard_size
    if end <= hidden_size:
        return inputs_embeds[..., start:end]
    if start >= hidden_size:
        return hidden_states[..., start - hidden_size : end - hidden_size]
    return torch.cat(
        (inputs_embeds[..., start:], hidden_states[..., : end - hidden_size]), dim=-1
    )


class MistralLarge5MTPInputProjection(RowParallelLinear):
    """Project `[inputs_embeds, hidden_states]` -> `hidden_size`."""

    def forward_prepared(self, proj_in: Any) -> torch.Tensor:
        out, _ = super().forward(proj_in)
        return out

    def forward(  # type: ignore[override]
        self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if self.input_is_parallel:
            proj_in = _shard_eagle_inputs(
                inputs_embeds, hidden_states, self.tp_rank, self.tp_size
            )
        else:
            proj_in = torch.cat((inputs_embeds, hidden_states), dim=-1)
        out, _ = super().forward(proj_in)
        return out


class MistralLarge5MTPDecoderLayer(nn.Module):
    """Single-residual-stream SparseMQA + MoE/dense decoder block for ML5 MTP."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        is_moe: bool,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if getattr(config, "index_topk", None) is None:
            raise ValueError(
                "MistralLarge5MTP requires mtp.dsa with index_topk configured"
            )
        self.hidden_size = config.hidden_size
        self.has_shortcut = bool(getattr(config, "latent_moe_shortcut", False))
        self.packed_moe_allreduce = (
            is_moe
            and self.has_shortcut
            and vllm_config.parallel_config.tensor_parallel_size > 1
            and os.environ.get("SPARK_M5_PACKED_MOE_ALLREDUCE", "1")
            not in ("0", "false", "False", "off", "OFF")
        )
        self.self_attn = MistralSparseMQAAttention(
            vllm_config=vllm_config,
            config=config,
            has_indexer=True,
            topk_indices_buffer=topk_indices_buffer,
            prefix=f"{prefix}.self_attn",
            reduce_results=not self.packed_moe_allreduce,
        )
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward
        if is_moe:
            self.mlp = MistralLatentMoE(
                vllm_config=vllm_config,
                config=config,
                prefix=f"{prefix}.mlp",
                has_shortcut=self.has_shortcut,
                uses_wide_residual=False,
            )
            if self.packed_moe_allreduce:
                self.mlp.experts.moe_config.skip_final_all_reduce = True
        else:
            self.mlp = ClampedReLU2FeedForward(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                clamp_scale=config.activation_tanh_clamp_scale,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        output_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, residual = self.input_layernorm(hidden_states, residual)

        shortcut_in = residual if self.has_shortcut else None
        if (
            self.packed_moe_allreduce
            and isinstance(self.mlp, MistralLatentMoE)
            and spark_zerocopy_packed_ar_enabled()
        ):
            out_rows = (
                int(output_indices.shape[0])
                if output_indices is not None
                else int(normed_attn.shape[0])
            )
            packed_buf = torch.empty(
                (out_rows, self.hidden_size + self.mlp.latent_size),
                dtype=normed_attn.dtype,
                device=normed_attn.device,
            )
            self.self_attn(
                normed_attn,
                output_indices=output_indices,
                out_packed=(packed_buf, 0),
            )
            if output_indices is not None:
                residual = residual.index_select(0, output_indices)
                if shortcut_in is not None:
                    shortcut_in = shortcut_in.index_select(0, output_indices)
            assert shortcut_in is not None and self.mlp.shortcut_norm is not None
            routed_in = self.mlp.shortcut_norm(shortcut_in)
            router_logits, routed_latent = self.mlp.routed_frontend(
                routed_in, routed_in
            )
            self.mlp.forward_routed_into_packed(
                packed_buf,
                self.hidden_size,
                routed_latent,
                router_logits,
            )
            packed_reduced = tensor_model_parallel_all_reduce(packed_buf)
            if not residual.is_contiguous():
                residual = residual.contiguous()
            normed_ffn = torch.ops.vllm.sm121_strided_add_rmsnorm_from_packed(
                packed_reduced,
                0,
                self.hidden_size,
                residual,
                self.post_attention_layernorm.weight,
                float(self.post_attention_layernorm.variance_epsilon),
            )
            routed_reduced = packed_reduced[:, self.hidden_size :]
            routed_out = self.mlp.routed_epilogue(routed_reduced, reduced=True)
            shared_out = self.mlp.shared_experts(normed_ffn)
            return routed_out + shared_out, residual

        attn_out = self.self_attn(normed_attn, output_indices=output_indices)
        if output_indices is not None:
            residual = residual.index_select(0, output_indices)
            if shortcut_in is not None:
                shortcut_in = shortcut_in.index_select(0, output_indices)

        if self.packed_moe_allreduce and isinstance(self.mlp, MistralLatentMoE):
            assert shortcut_in is not None and self.mlp.shortcut_norm is not None
            routed_in = self.mlp.shortcut_norm(shortcut_in)
            router_logits, routed_latent = self.mlp.routed_frontend(
                routed_in, routed_in
            )
            routed_partial = self.mlp.experts(routed_latent, router_logits)
            packed_reduced = tensor_model_parallel_all_reduce(
                torch.cat((attn_out, routed_partial), dim=-1)
            )
            attn_reduced = packed_reduced[:, : self.hidden_size].contiguous()
            routed_reduced = packed_reduced[:, self.hidden_size :]
            normed_ffn, residual = self.post_attention_layernorm(attn_reduced, residual)
            routed_out = self.mlp.routed_epilogue(routed_reduced, reduced=True)
            shared_out = self.mlp.shared_experts(normed_ffn)
            return routed_out + shared_out, residual

        normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)

        if isinstance(self.mlp, MistralLatentMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
            ffn_out = routed_out + shared_out
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "hidden_states": 0,
        "inputs_embeds": 0,
    }
)
class MistralLarge5MTPModel(nn.Module):
    """Inner model container for `MistralLarge5MTP` (shares target embeds/buffer)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        layer_offset: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_offset = layer_offset
        hidden_size = config.hidden_size

        # Placeholder replaced by `load_eagle_model` with the target's embeddings.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        norm_strategy = getattr(config, "mtp_norm_strategy", "eagle")
        self.norm_e: RMSNorm | None = None
        self.norm_h: RMSNorm | None = None
        if norm_strategy == "megatron":
            self.norm_e = RMSNorm(hidden_size, eps=config.rms_norm_eps)
            self.norm_h = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        elif norm_strategy != "eagle":
            raise ValueError(f"Unsupported ML5 MTP norm_strategy={norm_strategy!r}")

        self.eagle_linear = MistralLarge5MTPInputProjection(
            hidden_size * 2,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "eagle_linear"),
        )

        topk = getattr(config, "index_topk", None)
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.topk_indices_buffer = torch.empty(
            max_tokens,
            topk if topk is not None else 1,
            dtype=torch.int32,
            device=current_platform.device_type,
        )

        ffn_types = getattr(
            config, "ffn_layer_types", ["moe"] * config.num_hidden_layers
        )
        self.layers = nn.ModuleDict(
            {
                str(layer_offset + i): MistralLarge5MTPDecoderLayer(
                    vllm_config=vllm_config,
                    config=config,
                    is_moe=(ffn_types[i] == "moe"),
                    topk_indices_buffer=self.topk_indices_buffer,
                    prefix=maybe_prefix(prefix, f"layers.{layer_offset + i}"),
                )
                for i in range(config.num_hidden_layers)
            }
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.mtp_norm_mode = int(os.environ.get("SPARK_M5_MTP_NORM_MODE", "1"))
        self._prefill_output_indices: torch.Tensor | None = None
        self._compiled_once: bool = False
        self._tp2_local_embed_mode: int | None = None
        self._tp2_local_embed_split: int = 0
        object.__setattr__(self, "_tp2_rank0_hi_embed", None)

    def setup_tp2_local_embedding(self) -> bool:
        """Eliminate MTP VocabParallelEmbedding RDMA AllReduce at TP=2.

        In `MistralLarge5MTPInputProjection` (`[inputs_embeds, hidden_states]`),
        `tp_rank == 0` consumes only `inputs_embeds` and `tp_rank == 1` consumes
        only `hidden_states`. Caching Rank 1's half of `embed_tokens` on Rank 0
        (+384 MiB on Rank 0, 0 MiB on Rank 1) makes MTP embedding lookup and
        `norm_e`/`norm_h` 100% local and bit-identical without RDMA AllReduce.
        """
        if os.environ.get("SPARK_M5_MTP_LOCAL_EMBED", "1") in (
            "0",
            "false",
            "False",
            "off",
            "OFF",
        ):
            return False
        if (
            not self.eagle_linear.input_is_parallel
            or self.eagle_linear.tp_size != 2
            or not hasattr(self.embed_tokens, "weight")
        ):
            return False
        si = getattr(self.embed_tokens, "shard_indices", None)
        w = self.embed_tokens.weight
        if (
            si is None
            or not isinstance(w, torch.Tensor)
            or not w.is_cuda
            or si.num_org_vocab_padding != 0
            or si.num_added_elements != 0
            or int(si.num_org_elements) * 2 != int(self.config.vocab_size)
        ):
            return False
        local_v = int(si.num_org_elements)
        tp_rank = int(self.eagle_linear.tp_rank)
        gathered = tensor_model_parallel_all_gather(w.data[:local_v].contiguous(), dim=0)
        if tp_rank == 0:
            hi_shard = gathered[local_v : 2 * local_v].contiguous().clone()
            object.__setattr__(self, "_tp2_rank0_hi_embed", hi_shard)
            self._tp2_local_embed_mode = 0
        else:
            self._tp2_local_embed_mode = 1
        self._tp2_local_embed_split = local_v
        del gathered
        logger.info_once(
            "MTP TP=2 zero-AllReduce local embedding enabled (rank=%d, mode=%d, "
            "extra_rank_mib=%.1f).",
            tp_rank,
            self._tp2_local_embed_mode,
            (local_v * int(self.config.hidden_size) * w.element_size()) / (1024.0 * 1024.0)
            if tp_rank == 0
            else 0.0,
        )
        return True

    def set_prefill_output_indices(self, output_indices: torch.Tensor | None) -> None:
        """Compact request-tail rows right after populating the MTP attention cache."""
        self._prefill_output_indices = output_indices

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        mode = self._tp2_local_embed_mode
        if mode == 0:
            split_v = self._tp2_local_embed_split
            lo_w = self.embed_tokens.weight[:split_v]
            hi_w = self._tp2_rank0_hi_embed
            assert isinstance(hi_w, torch.Tensor)
            is_hi = input_ids >= split_v
            lo_ids = torch.clamp(torch.where(is_hi, 0, input_ids), min=0, max=split_v - 1)
            hi_ids = torch.clamp(input_ids - split_v, min=0, max=split_v - 1)
            return torch.where(
                is_hi.unsqueeze(-1),
                F.embedding(hi_ids, hi_w),
                F.embedding(lo_ids, lo_w),
            )
        if mode == 1:
            return torch.zeros(
                (*input_ids.shape, self.config.hidden_size),
                dtype=self.embed_tokens.weight.dtype,
                device=input_ids.device,
            )
        return self.embed_tokens(input_ids)

    def should_run_eager_prefill_compaction(self) -> bool:
        """Bypass Dynamo-compiled MTP decode wrapper on real prefill steps (`output_indices != None`)."""
        if (
            not self._compiled_once
            or self._prefill_output_indices is None
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        fwd_ctx = get_forward_context()
        return (
            fwd_ctx.cudagraph_runtime_mode == CUDAGraphMode.NONE
            and fwd_ctx.attn_metadata is not None
        )

    def _forward_impl(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del positions
        mode = self._tp2_local_embed_mode
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        x_proj: torch.Tensor | None = None
        if (
            mode is None
            and self.eagle_linear.tp_size == 1
            and self.eagle_linear.input_is_parallel
        ):
            from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
                linear_uses_mxfp8_dynamic_input,
            )
            from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
                sm121_mtp_dual_rmsnorm_cat_mxfp8,
            )

            norm_e_w = self.norm_e.weight if self.norm_e is not None else None
            norm_h_w = self.norm_h.weight if self.norm_h is not None else None
            norm_eps = (
                float(self.norm_e.variance_epsilon)
                if self.norm_e is not None
                else float(self.config.rms_norm_eps)
            )
            fused_cat = sm121_mtp_dual_rmsnorm_cat_mxfp8(
                inputs_embeds,
                hidden_states,
                norm_e_w,
                norm_h_w,
                norm_eps,
                quantize=linear_uses_mxfp8_dynamic_input(self.eagle_linear),
            )
            if fused_cat is not None:
                x_proj = self.eagle_linear.forward_prepared(fused_cat)

        if x_proj is None:
            if self.norm_e is not None:
                assert self.norm_h is not None
                if mode == 0:
                    inputs_embeds = self.norm_e(inputs_embeds)
                elif mode == 1:
                    hidden_states = self.norm_h(hidden_states)
                else:
                    inputs_embeds = self.norm_e(inputs_embeds)
                    hidden_states = self.norm_h(hidden_states)
            x_proj = self.eagle_linear(inputs_embeds, hidden_states)
        x = x_proj
        residual: torch.Tensor | None = None
        num_layers = self.config.num_hidden_layers
        for i in range(num_layers):
            layer = self.layers[str(self.layer_offset + i)]
            out_idx = self._prefill_output_indices if (i == num_layers - 1) else None
            x, residual = layer(x, residual, output_indices=out_idx)
        if self.mtp_norm_mode == 1:
            if residual is not None:
                x, _ = self.norm(x, residual)
            else:
                x = self.norm(x)
            return x
        return x + residual if residual is not None else x

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._forward_impl(input_ids, positions, hidden_states, inputs_embeds)


class MistralLarge5MTP(nn.Module, SupportsMultiModalEmbeddings):
    """vLLM-native sequential MTP drafter for ML5 Nano and Flash."""

    has_own_embed_tokens = False
    has_own_lm_head = False

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["wq", "wk", "wv"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None, "ML5 MTP requires a speculative config"
        assert speculative_config.draft_model_config is not None, (
            "ML5 MTP requires a draft model config"
        )

        target_model_config = vllm_config.model_config
        target_quant_config = vllm_config.quant_config
        layer_offset = target_model_config.get_total_num_hidden_layers()

        draft_model_config = copy.copy(speculative_config.draft_model_config)
        draft_hf_config = draft_model_config.hf_config.get_text_config()
        draft_model_config.hf_config = draft_hf_config
        draft_model_config.hf_text_config = draft_hf_config
        # Draft prefill shares the target's SparseMQA metadata and indexer
        # prefill workspaces, so size them from the target's max_model_len.
        draft_model_config.max_model_len = target_model_config.max_model_len

        draft_quant_config = get_draft_quant_config(vllm_config)
        if draft_quant_config is not None:
            configure_quant_config(draft_quant_config, type(self))
            draft_load_config = (
                speculative_config.draft_load_config or vllm_config.load_config
            )
            exclude_ml5_draft_latent_projections_without_fp8_scales(
                draft_quant_config,
                draft_model_config,
                str(draft_load_config.load_format),
            )

        self.config = draft_hf_config
        self.quant_config = draft_quant_config
        self.layer_offset = layer_offset

        vllm_config.model_config = draft_model_config
        vllm_config.quant_config = draft_quant_config
        try:
            self.model = MistralLarge5MTPModel(
                vllm_config=vllm_config,
                config=draft_hf_config,
                layer_offset=layer_offset,
                prefix=maybe_prefix(prefix, "model"),
            )
        finally:
            vllm_config.model_config = target_model_config
            vllm_config.quant_config = target_quant_config

        use_q2_lm_head = (
            os.environ.get("SPARK_M5_Q2_DRAFT_LM_HEAD", "1")
            not in ("0", "false", "False", "off", "OFF")
            and os.environ.get("SPARK_M5_VP_DRAFT_GREEDY", "1") != "0"
            and os.environ.get("SPARK_M5_VP_BF16_RESCORE", "1") != "0"
            and target_model_config.dtype == torch.bfloat16
            and 128 <= int(draft_hf_config.hidden_size) <= 8192
            and int(draft_hf_config.hidden_size) % 128 == 0
            and getattr(draft_hf_config, "softmax_tanh_gating", None) is None
            and ensure_sm121_ops_loaded()
            and hasattr(torch.ops.m5nano_sm121, "mtp_q2_build_draft_head")
            and hasattr(torch.ops.m5nano_sm121, "mtp_q2_draft_block_stats")
        )
        use_mxfp4_lm_head = (
            not use_q2_lm_head
            and os.environ.get("SPARK_M5_MXFP4_DRAFT_LM_HEAD", "1") != "0"
            and draft_hf_config.hidden_size % 128 == 0
            and ensure_sm121_ops_loaded()
        )
        self.has_own_lm_head = use_mxfp4_lm_head
        head_qcfg: QuantizationConfig | None = None
        if use_mxfp4_lm_head:
            head_qcfg = _Sm121Mxfp4VocabQuantConfig()
        elif use_q2_lm_head:
            head_qcfg = _Sm121Q2SharedHeadQuantConfig()
        self.lm_head = ParallelLMHead(
            draft_hf_config.vocab_size,
            draft_hf_config.hidden_size,
            quant_config=head_qcfg,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            draft_hf_config.vocab_size,
            soft_cap=getattr(draft_hf_config, "softmax_tanh_gating", None),
        )
        if (use_mxfp4_lm_head or use_q2_lm_head) and target_model_config.dtype == torch.bfloat16:
            self.logits_processor.head_dtype = torch.bfloat16

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
        handle_oov_mm_token: bool = False,
    ) -> torch.Tensor:
        del handle_oov_mm_token
        inputs_embeds = self.model.embed_input_ids(input_ids)
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        assert is_multimodal is not None
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.model.should_run_eager_prefill_compaction():
            return self.model._forward_impl(
                input_ids, positions, hidden_states, inputs_embeds
            )
        out = self.model(input_ids, positions, hidden_states, inputs_embeds)
        if not torch.compiler.is_compiling():
            self.model._compiled_once = True
        return out

    def _norm_for_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.model.mtp_norm_mode == 1:
            return hidden_states
        return self.model.norm(hidden_states)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, self._norm_for_head(hidden_states))

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(
            self.lm_head, self._norm_for_head(hidden_states), skip_gather=True
        )

    def compute_logits_local_with_normed(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normed = self._norm_for_head(hidden_states)
        logits = self.logits_processor(self.lm_head, normed, skip_gather=True)
        return logits, normed

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor.get_top_tokens(
            self.lm_head, self._norm_for_head(hidden_states)
        )

    def is_checkpoint_tensor_used(self, name: str) -> bool:
        return name.startswith("mtp_") or (
            self.has_own_lm_head and name == "output.weight"
        )

    def _packed_weights_mapper(self) -> WeightsMapper:
        stacked: dict[str, tuple[str, int | str]] = {}
        for i in range(self.config.num_hidden_layers):
            attn = f"model.layers.{self.layer_offset + i}.self_attn"
            stacked[f"{attn}.wq."] = (f"{attn}.qkv_proj.", "q")
            stacked[f"{attn}.wk."] = (f"{attn}.qkv_proj.", "k")
            stacked[f"{attn}.wv."] = (f"{attn}.qkv_proj.", "v")
            stacked[f"{attn}.indexer.wk."] = (f"{attn}.indexer.wk_weights_proj.", 0)
            stacked[f"{attn}.indexer.weights_proj."] = (
                f"{attn}.indexer.wk_weights_proj.",
                1,
            )
        return WeightsMapper(orig_to_new_stacked=stacked)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if hasattr(weights, "filtered"):
            mtp_weights = weights.filtered(self.is_checkpoint_tensor_used)
        else:
            mtp_weights = (
                (name, w) for name, w in weights if self.is_checkpoint_tensor_used(name)
            )
        latent_shortcut = bool(getattr(self.config, "latent_moe_shortcut", False))
        prepared = prepare_ml5_weights(
            self,
            self.packed_modules_mapping,
            mtp_weights,
            lambda raw_name: map_ml5_mtp_weight_name(
                raw_name,
                self.layer_offset,
                latent_moe_shortcut=latent_shortcut,
                has_own_lm_head=self.has_own_lm_head,
            ),
        )
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(prepared, mapper=self._packed_weights_mapper())
        if self.has_own_lm_head and hasattr(self.lm_head, "mxfp4_in_features"):
            logger.info_once(
                "Stream-quantized ML5 MTP draft.lm_head (%d x %d) to SM121 MXFP4 "
                "(%.2f MiB/rank; target lm_head remains lossless BF16).",
                int(self.lm_head.weight.shape[0]),
                int(self.lm_head.mxfp4_in_features),
                (self.lm_head.weight.nbytes + self.lm_head.weight_scale.nbytes)
                / (1024 * 1024),
            )
            return loaded | {"model.embed_tokens.weight", "lm_head.weight_scale"}
        return loaded | {"model.embed_tokens.weight", "lm_head.weight"}
