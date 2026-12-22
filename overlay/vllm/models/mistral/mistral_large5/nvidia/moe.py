# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Latent shortcut MoE with clamped squared-ReLU activation for Mistral Large 5."""

from collections.abc import Callable
from functools import partial
from typing import Literal, assert_never
import weakref

import torch
from torch import nn
from transformers import PreTrainedConfig

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
    sm121_bf16_small_m_max_tokens,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    ML5_MXFP4_MOE_METHODS,
    MistralMxfp4Mxfp8BF16MoEMethod,
)
from vllm.models.mistral.mistral_large5.nvidia.sp_residual import local_router_logits
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import WideResidualReadout
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)

_ML5_LATENT_MOE_REGISTRY: weakref.WeakValueDictionary[str, "MistralLatentMoE"] = (
    weakref.WeakValueDictionary()
)

RouterBiasSpace = Literal["logit", "score"]

_INT64_MIN = (
    tl.constexpr(-(2**63))
    if callable(getattr(tl, "constexpr", None))
    else -(2**63)
)


def _get_moe_padding_mask(num_tokens: int) -> torch.Tensor | None:
    if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        is_padding = get_forward_context().is_padding
        return is_padding[:num_tokens] if is_padding is not None else None
    return None


@triton.jit(do_not_specialize=["logits_stride", "routed_scale"])
def _sigmoid_bias_topk_kernel(
    logits_ptr: tl.tensor,
    bias_ptr: tl.tensor,
    topk_weights_ptr: tl.tensor,
    topk_ids_ptr: tl.tensor,
    is_padding_ptr: tl.tensor,
    logits_stride: tl.tensor,
    routed_scale: tl.tensor,
    NUM_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    BIAS_ON_LOGITS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BITONIC: tl.constexpr,
    HAS_PADDING: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * logits_stride
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < NUM_EXPERTS
    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0)
    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0)
    keys = logits + bias if BIAS_ON_LOGITS else tl.sigmoid(logits) + bias
    keys = tl.where(keys != keys, float("inf"), keys)
    bits = keys.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    packed = tl.where(col_mask, packed, _INT64_MIN)

    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOPK
    if BITONIC:
        top = tl.topk(packed, BLOCK_K)
        topk_ids = (BLOCK_E - 1 - (top & 0x7FFFFFFF)).to(tl.int32)
    else:
        topk_ids = tl.zeros((BLOCK_K,), dtype=tl.int32)
        for k in tl.static_range(TOPK):
            best = tl.max(packed, axis=0)
            packed = tl.where(packed == best, _INT64_MIN, packed)
            best_id = (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32)
            topk_ids = tl.where(k_cols == k, best_id, topk_ids)

    weights = tl.load(row_ptr + topk_ids, mask=k_mask, other=0.0)
    weights = tl.where(k_mask, tl.sigmoid(weights), 0.0)
    weights = weights / tl.sum(weights, axis=0) * routed_scale
    if HAS_PADDING:
        is_padding = tl.load(is_padding_ptr + row)
        topk_ids = tl.where(is_padding, -1, topk_ids)
        weights = tl.where(is_padding, 0.0, weights)
    tl.store(topk_ids_ptr + row * TOPK + k_cols, topk_ids, mask=k_mask)
    tl.store(topk_weights_ptr + row * TOPK + k_cols, weights, mask=k_mask)


def sigmoid_bias_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid routing with load-balancing bias (logit or score space)."""
    num_tokens, num_experts = logits.shape
    assert bias.shape == (num_experts,), f"{bias.shape=} for {num_experts=}"
    assert logits.dtype == bias.dtype == torch.float32, (
        f"Expected float32 router logits and bias, got {logits.dtype=}, {bias.dtype=}"
    )
    assert 0 < topk <= num_experts, f"{topk=} for {num_experts=}"
    assert logits.stride(1) == 1 and bias.is_contiguous()
    topk_weights = torch.empty(
        num_tokens, topk, dtype=torch.float32, device=logits.device
    )
    topk_ids = torch.empty(num_tokens, topk, dtype=torch.int32, device=logits.device)
    match bias_space:
        case "logit":
            bias_on_logits = True
        case "score":
            bias_on_logits = False
        case _:
            assert_never(bias_space)
    if num_tokens > 0:
        bitonic, num_warps = (True, 4) if num_tokens <= 256 else (False, 1)
        _sigmoid_bias_topk_kernel[(num_tokens,)](
            logits,
            bias,
            topk_weights,
            topk_ids,
            is_padding,
            logits.stride(0),
            routed_scale,
            NUM_EXPERTS=num_experts,
            TOPK=topk,
            BIAS_ON_LOGITS=bias_on_logits,
            BLOCK_E=triton.next_power_of_2(num_experts),
            BLOCK_K=max(triton.next_power_of_2(topk), 2),
            BITONIC=bitonic,
            HAS_PADDING=is_padding is not None,
            num_warps=num_warps,
        )
    return topk_weights, topk_ids


def sigmoid_bias_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    router_biases: torch.Tensor | None,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Custom routing function for `FusedMoEFactory` matching ML5 training."""
    del hidden_states
    assert renormalize, "ML5 sigmoid routing always renormalizes top-k weights"
    if is_padding is None:
        is_padding = _get_moe_padding_mask(gating_output.shape[0])
    if router_biases is not None and gating_output.is_cuda:
        return sigmoid_bias_topk(
            gating_output,
            router_biases,
            topk,
            routed_scale,
            bias_space,
            is_padding=is_padding,
        )
    logits = gating_output.float()
    scores = torch.sigmoid(logits)
    if router_biases is not None:
        bias = router_biases.float()
        keys = logits + bias if bias_space == "logit" else scores + bias
    else:
        keys = scores
    topk_ids = torch.topk(keys, k=topk, dim=-1).indices.to(torch.int32)
    topk_weights = scores.gather(1, topk_ids.long())
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True) * routed_scale
    if is_padding is not None:
        topk_ids = topk_ids.masked_fill(is_padding[:, None], -1)
        topk_weights = topk_weights.masked_fill(is_padding[:, None], 0.0)
    return topk_weights, topk_ids


def clamped_relu2(input: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """Apply ML5's tanh-clamped squared ReLU with its BF16 rounding point."""
    clamped = clamp_scale * torch.tanh(input.float() / clamp_scale)
    clamped = clamped.to(input.dtype)
    return torch.relu(clamped).square()


class ClampedReLU2TritonExperts(TritonExperts):
    """Triton experts fallback for ML5 on pre-Blackwell CUDA GPUs."""

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return (
            activation == MoEActivation.CLAMPED_RELU2_NO_MUL
            or TritonExperts._supports_activation(activation)
        )

    def activation(
        self,
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        **kwargs: object,
    ) -> None:
        if activation == MoEActivation.CLAMPED_RELU2_NO_MUL:
            clamp_scale = self.moe_config.activation_clamped_relu2_limit
            assert clamp_scale is not None, (
                "clamped_relu2_no_mul needs activation_clamped_relu2_limit"
            )
            output.copy_(clamped_relu2(input, clamp_scale))
            return
        super().activation(activation, output, input, **kwargs)


class ClampedReLU2UnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    def __init__(self, moe: FusedMoEConfig) -> None:
        supported, reason = ClampedReLU2TritonExperts.is_supported_config(
            ClampedReLU2TritonExperts,
            moe,
            None,
            None,
            moe.activation_format,
        )
        if not supported:
            raise NotImplementedError(
                "ML5 MoE Triton fallback does not support this deployment "
                f"configuration: {reason or 'unknown reason'}"
            )
        if moe.moe_backend not in ("auto", "triton"):
            raise NotImplementedError(
                "ML5 MoE Triton fallback cannot honor "
                f"moe_backend={moe.moe_backend!r}; use 'auto' or 'triton'"
            )
        FusedMoEMethodBase.__init__(self, moe)
        self.unquantized_backend = UnquantizedMoeBackend.TRITON
        self.experts_cls = ClampedReLU2TritonExperts
        self.supports_pre_processed_weights = True


class ClampedReLU2RoutedExperts(RoutedExperts):
    def _get_quant_method(
        self,
        prefix: str,
        quant_config: QuantizationConfig | None,
        moe_config: FusedMoEConfig,
    ) -> FusedMoEMethodBase:
        if (
            quant_config is not None
            and moe_config.moe_backend == "auto"
            and current_platform.is_cuda()
            and current_platform.is_device_capability(90)
        ):
            moe_config.moe_backend = "humming"
        if (
            quant_config is not None
            or not current_platform.is_cuda()
            or current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability_family(120)
        ):
            return super()._get_quant_method(prefix, quant_config, moe_config)
        return ClampedReLU2UnquantizedFusedMoEMethod(moe_config)


class MistralLatentMoE(nn.Module):
    """Shortcut latent MoE with clamped squared-ReLU routed & shared experts."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        prefix: str,
        reduce_results: bool = True,
        has_shortcut: bool = True,
        uses_wide_residual: bool = True,
    ) -> None:
        super().__init__()
        quant_config = vllm_config.quant_config
        hidden_size = config.hidden_size
        latent_size = config.moe_latent_size
        num_experts = config.n_routed_experts
        num_shared = config.n_shared_experts
        clamp_scale = config.activation_tanh_clamp_scale

        self.shortcut_wide_residual = (
            WideResidualReadout(config.num_residual_streams)
            if uses_wide_residual
            else None
        )
        self.shortcut_norm = (
            RMSNorm(hidden_size, eps=config.rms_norm_eps) if has_shortcut else None
        )

        is_sm12x = (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        )
        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            force_fp32_compute=not is_sm12x,
            prefix=f"{prefix}.gate",
        )
        if is_sm12x:
            self.gate._sm120_graph_pool_lifetime_guard = True
        self.router_biases: nn.Parameter | None = (
            nn.Parameter(torch.empty(num_experts, dtype=torch.float32))
            if getattr(config, "use_load_balancing_bias", True)
            else None
        )
        self.routed_expert_down_proj = ReplicatedLinear(
            hidden_size,
            latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.routed_expert_down_proj",
        )
        self.routed_expert_norm = RMSNorm(latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = ReplicatedLinear(
            latent_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.routed_expert_up_proj",
        )

        scoring_func = getattr(config, "scoring_func", "sigmoid")
        routed_scale = getattr(config, "routed_scaling_factor", 1.0)
        bias_space: RouterBiasSpace = getattr(config, "router_bias_space", "logit")
        score_bias: torch.Tensor | None
        routing_function: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None
        if scoring_func == "sigmoid":
            score_bias = None
            routing_function = partial(
                sigmoid_bias_routing,
                router_biases=self.router_biases,
                routed_scale=routed_scale,
                bias_space=bias_space,
            )
            # `sigmoid_bias_routing` already applies `routed_scale` to `topk_weights`.
            moe_routed_scale = 1.0
        else:
            assert bias_space == "score", f"{bias_space=} needs sigmoid scores"
            score_bias, routing_function = self.router_biases, None
            moe_routed_scale = routed_scale

        self.experts = FusedMoEFactory(
            num_experts=num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=latent_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func=scoring_func,
            routed_scaling_factor=moe_routed_scale,
            e_score_correction_bias=score_bias,
            custom_routing_function=routing_function,
            activation=MoEActivation.CLAMPED_RELU2_NO_MUL.value,
            activation_clamped_relu2_limit=clamp_scale,
            ckpt_names=("w1", "w2", None),
            router_logits_dtype=torch.float32,
            routed_experts_cls=ClampedReLU2RoutedExperts,
            reduce_results=True,
        )
        self._routing_function = routing_function
        self._top_k = int(config.num_experts_per_tok)
        self.latent_size = latent_size
        self.hidden_size = hidden_size
        self._moe_registry_key = f"{prefix}@{id(self)}"
        _ML5_LATENT_MOE_REGISTRY[self._moe_registry_key] = self
        self.shared_experts = ClampedReLU2FeedForward(
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size * num_shared,
            clamp_scale=clamp_scale,
            quant_config=quant_config,
            prefix=f"{prefix}.shared_experts",
            reduce_results=reduce_results,
        )

    def routed_prologue(
        self,
        shortcut: torch.Tensor,
        quantized: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(routed_input, router_logits)` from the normed shortcut."""
        router_logits, _ = self.gate(shortcut)
        down_in: torch.Tensor | QuantizedActivation
        if quantized is not None:
            data, scale = quantized
            down_in = QuantizedActivation(
                data=data,
                scale=scale,
                orig_dtype=shortcut.dtype,
                orig_shape=shortcut.shape,
                quant_key=kMxfp8Dynamic,
            )
        else:
            down_in = shortcut
        routed_input, _ = self.routed_expert_down_proj(down_in)
        return routed_input, router_logits

    def can_run_sp_local_routing(self) -> bool:
        """Return True when `route_tokens_local` + `apply_routed_experts_precomputed` is valid."""
        routed_experts = getattr(self.experts, "routed_experts", None)
        qm = getattr(routed_experts, "quant_method", None)
        return (
            self._routing_function is not None
            and routed_experts is not None
            and isinstance(qm, ML5_MXFP4_MOE_METHODS)
            and hasattr(qm, "apply")
            and not getattr(self.experts, "enable_eplb", False)
            and getattr(self.experts, "shared_experts", None) is None
        )

    def route_tokens_local(
        self,
        local_router_logits: torch.Tensor,
        r_start: int,
        r_end: int,
        total_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run ML5 sigmoid+bias top-k routing purely on this rank's `[r_start:r_end]` rows."""
        assert self._routing_function is not None
        is_padding = _get_moe_padding_mask(total_tokens)
        local_padding = is_padding[r_start:r_end] if is_padding is not None else None
        return self._routing_function(
            local_router_logits,
            local_router_logits,
            self._top_k,
            True,
            is_padding=local_padding,
        )

    def get_mxfp4_routed_expert_tensors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float] | None:
        """Return packed SM121 MXFP4 ``(w1, w1_scale, w2, w2_scale, clamp_scale)``."""
        if not self.can_run_sp_local_routing():
            return None
        routed_experts = getattr(self.experts, "routed_experts", None)
        qm = getattr(routed_experts, "quant_method", None)
        if not isinstance(qm, MistralMxfp4Mxfp8BF16MoEMethod):
            return None
        if float(getattr(self.experts, "routed_scaling_factor", 1.0)) != 1.0:
            return None
        w1 = getattr(routed_experts, "w13_weight", None)
        w1_scale = getattr(routed_experts, "w13_weight_scale", None)
        w2 = getattr(routed_experts, "w2_weight", None)
        w2_scale = getattr(routed_experts, "w2_weight_scale", None)
        clamp_scale = getattr(qm, "_clamp_scale", None)
        if not (
            isinstance(w1, torch.Tensor)
            and isinstance(w1_scale, torch.Tensor)
            and isinstance(w2, torch.Tensor)
            and isinstance(w2_scale, torch.Tensor)
            and w1.is_cuda
            and w2.is_cuda
            and w1.dtype == torch.uint8
            and w1_scale.dtype == torch.uint8
            and w2.dtype == torch.uint8
            and w2_scale.dtype == torch.uint8
            and clamp_scale is not None
        ):
            return None
        return (w1, w1_scale, w2, w2_scale, float(clamp_scale))

    def apply_routed_experts_precomputed(
        self,
        routed_input: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Execute SM121 MXFP4 routed experts from gathered `(routed_input, topk_w, topk_id)`."""
        routed_experts = self.experts.routed_experts
        out = routed_experts.quant_method.apply(
            routed_experts,
            routed_input,
            topk_weights,
            topk_ids,
            None,
            None,
        )
        scale = float(getattr(self.experts, "routed_scaling_factor", 1.0))
        if scale != 1.0:
            out = out * scale
        return out

    def sp_routed_prologue(
        self,
        local_shortcut: torch.Tensor,
        gather: Callable[[torch.Tensor], torch.Tensor],
        local_moe: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(routed_input, router_logits)` on an SP-residual step."""
        if local_moe:
            router_logits = local_router_logits(self.gate, local_shortcut)
            routed_input, _ = self.routed_expert_down_proj(local_shortcut)
            return gather(routed_input), router_logits
        shortcut = gather(local_shortcut)
        router_logits, _ = self.gate(shortcut)
        routed_input, _ = self.routed_expert_down_proj(shortcut)
        return routed_input, router_logits

    def _can_fuse_bf16_router_down_proj(
        self,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
    ) -> bool:
        gate_w = getattr(self.gate, "weight", None)
        down_w = getattr(self.routed_expert_down_proj, "weight", None)
        return (
            isinstance(down_proj_input, torch.Tensor)
            and down_proj_input.data_ptr() == router_input.data_ptr()
            and router_input.ndim == 2
            and router_input.dtype == torch.bfloat16
            and isinstance(
                self.routed_expert_down_proj.quant_method, UnquantizedLinearMethod
            )
            and getattr(self.routed_expert_down_proj, "bias", None) is None
            and getattr(self.gate, "bias", None) is None
            and isinstance(gate_w, torch.Tensor)
            and isinstance(down_w, torch.Tensor)
            and gate_w.dtype == torch.bfloat16
            and down_w.dtype == torch.bfloat16
        )

    def _can_fuse_bf16_mxfp8_router_down_proj(
        self,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
    ) -> bool:
        gate_w = getattr(self.gate, "weight", None)
        down_w = getattr(self.routed_expert_down_proj, "weight", None)
        down_ws = getattr(self.routed_expert_down_proj, "weight_scale", None)
        same_or_qa = isinstance(down_proj_input, QuantizedActivation) or (
            isinstance(down_proj_input, torch.Tensor)
            and down_proj_input.data_ptr() == router_input.data_ptr()
        )
        return (
            same_or_qa
            and router_input.ndim == 2
            and router_input.dtype == torch.bfloat16
            and getattr(self.routed_expert_down_proj, "bias", None) is None
            and getattr(self.gate, "bias", None) is None
            and isinstance(gate_w, torch.Tensor)
            and gate_w.dtype == torch.bfloat16
            and isinstance(down_w, torch.Tensor)
            and down_w.dtype == torch.float8_e4m3fn
            and isinstance(down_ws, torch.Tensor)
            and down_ws.dtype == torch.uint8
            and hasattr(torch.ops.vllm, "sm121_bf16_mxfp8_dual_gemv_dispatch")
        )

    def _can_fuse_bf16_norm_up_proj(self, x: torch.Tensor) -> bool:
        up_w = getattr(self.routed_expert_up_proj, "weight", None)
        norm_w = getattr(self.routed_expert_norm, "weight", None)
        return (
            x.ndim == 2
            and x.dtype == torch.bfloat16
            and isinstance(
                self.routed_expert_up_proj.quant_method, UnquantizedLinearMethod
            )
            and getattr(self.routed_expert_up_proj, "bias", None) is None
            and isinstance(up_w, torch.Tensor)
            and isinstance(norm_w, torch.Tensor)
            and up_w.dtype == torch.bfloat16
            and norm_w.dtype == torch.bfloat16
        )

    def _can_fuse_mxfp8_norm_up_proj(self, x: torch.Tensor) -> bool:
        up_w = getattr(self.routed_expert_up_proj, "weight", None)
        up_ws = getattr(self.routed_expert_up_proj, "weight_scale", None)
        norm_w = getattr(self.routed_expert_norm, "weight", None)
        return (
            x.ndim == 2
            and x.dtype == torch.bfloat16
            and getattr(self.routed_expert_up_proj, "bias", None) is None
            and isinstance(up_w, torch.Tensor)
            and up_w.dtype == torch.float8_e4m3fn
            and isinstance(up_ws, torch.Tensor)
            and up_ws.dtype == torch.uint8
            and isinstance(norm_w, torch.Tensor)
            and norm_w.dtype == torch.bfloat16
            and hasattr(torch.ops.vllm, "sm121_mxfp8_rmsnorm_gemv_dispatch")
        )

    def routed_frontend(
        self,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        max_small_m = sm121_bf16_small_m_max_tokens()
        if max_small_m > 0 and self._can_fuse_bf16_router_down_proj(
            router_input, down_proj_input
        ):
            return torch.ops.vllm.sm121_bf16_dual_gemv_dispatch(
                router_input,
                self.gate.weight,
                self.routed_expert_down_proj.weight,
                True,
                max_small_m,
            )
        if max_small_m > 0 and self._can_fuse_bf16_mxfp8_router_down_proj(
            router_input, down_proj_input
        ):
            q_data = (
                down_proj_input.data
                if isinstance(down_proj_input, QuantizedActivation)
                else None
            )
            q_scale = (
                down_proj_input.scale
                if isinstance(down_proj_input, QuantizedActivation)
                else None
            )
            return torch.ops.vllm.sm121_bf16_mxfp8_dual_gemv_dispatch(
                router_input,
                q_data,
                q_scale,
                self.gate.weight,
                self.routed_expert_down_proj.weight,
                self.routed_expert_down_proj.weight_scale,
                True,
                max_small_m,
            )
        gate_w = getattr(self.gate, "weight", None)
        if (
            max_small_m > 0
            and router_input.ndim == 2
            and router_input.dtype == torch.bfloat16
            and getattr(self.gate, "bias", None) is None
            and isinstance(gate_w, torch.Tensor)
            and gate_w.dtype == torch.bfloat16
        ):
            router_logits = torch.ops.vllm.sm121_bf16_gemv_dispatch(
                router_input, gate_w, None, True, max_small_m
            )
        else:
            router_logits, _ = self.gate(router_input)
        routed_input, _ = self.routed_expert_down_proj(down_proj_input)
        return router_logits, routed_input

    def forward_routed_into_packed(
        self,
        packed_buf: torch.Tensor,
        col_offset: int,
        routed_input: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> None:
        """Write unreduced routed-MoE partial output directly into `packed_buf[:, col_offset:]`."""
        torch.ops.vllm.mistral_large5_routed_moe_into_packed(
            packed_buf,
            col_offset,
            self.latent_size,
            routed_input,
            router_logits,
            _encode_layer_name(self._moe_registry_key),
        )

    def _execute_routed_into_view(
        self,
        routed_input: torch.Tensor,
        router_logits: torch.Tensor,
        out_view: torch.Tensor,
    ) -> None:
        routed_experts = getattr(self.experts, "routed_experts", None)
        qm = getattr(routed_experts, "quant_method", None)
        if (
            self.can_run_sp_local_routing()
            and hasattr(qm, "apply_into")
            and float(getattr(self.experts, "routed_scaling_factor", 1.0)) == 1.0
            and out_view.is_cuda
            and out_view.dtype == torch.bfloat16
            and out_view.stride(1) == 1
        ):
            assert self._routing_function is not None
            topk_weights, topk_ids = self._routing_function(
                routed_input,
                router_logits,
                self._top_k,
                True,
            )
            qm.apply_into(
                routed_experts,
                routed_input,
                topk_weights,
                topk_ids,
                out_view,
            )
            return
        out_view.copy_(self.experts(routed_input, router_logits))

    def routed_epilogue(
        self, routed_output: torch.Tensor, reduced: bool
    ) -> torch.Tensor:
        """All-reduce if needed, apply latent norm, and project back to hidden_size."""
        if not reduced:
            routed_output = tensor_model_parallel_all_reduce(routed_output)
        max_small_m = sm121_bf16_small_m_max_tokens()
        if max_small_m > 0 and self._can_fuse_bf16_norm_up_proj(routed_output):
            return torch.ops.vllm.sm121_bf16_rmsnorm_gemv_dispatch(
                routed_output,
                self.routed_expert_norm.weight,
                self.routed_expert_up_proj.weight,
                float(self.routed_expert_norm.variance_epsilon),
                max_small_m,
            )
        if max_small_m > 0 and self._can_fuse_mxfp8_norm_up_proj(routed_output):
            from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
                _sm121_small_m_gemv_max_tokens,
            )

            mxfp8_m = _sm121_small_m_gemv_max_tokens()
            if mxfp8_m > 0:
                return torch.ops.vllm.sm121_mxfp8_rmsnorm_gemv_dispatch(
                    routed_output,
                    self.routed_expert_norm.weight,
                    self.routed_expert_up_proj.weight,
                    self.routed_expert_up_proj.weight_scale,
                    float(self.routed_expert_norm.variance_epsilon),
                    mxfp8_m,
                )
        if not routed_output.is_contiguous():
            if (
                routed_output.is_cuda
                and routed_output.ndim == 2
                and routed_output.dtype == torch.bfloat16
                and routed_output.stride(1) == 1
            ):
                routed_output = torch.ops.vllm.sm121_strided_rmsnorm(
                    routed_output,
                    self.routed_expert_norm.weight,
                    float(self.routed_expert_norm.variance_epsilon),
                )
            else:
                routed_output = self.routed_expert_norm(routed_output.contiguous())
        else:
            routed_output = self.routed_expert_norm(routed_output)
        routed_output, _ = self.routed_expert_up_proj(routed_output)
        return routed_output

    def forward(
        self,
        ffn_input: torch.Tensor | QuantizedActivation,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
        *,
        scatter: Callable[[torch.Tensor], torch.Tensor] | None = None,
        gather_routed: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if gather_routed is not None:
            router_logits = local_router_logits(self.gate, router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)
            routed_input = gather_routed(routed_input)
        else:
            router_logits, routed_input = self.routed_frontend(
                router_input, down_proj_input
            )
        routed_output = self.experts(routed_input, router_logits)
        if scatter is not None:
            routed_output = scatter(routed_output)
        routed_output = self.routed_epilogue(routed_output, reduced=True)
        shared_output = self.shared_experts(ffn_input)
        return routed_output, shared_output


def _mistral_large5_routed_moe_into_packed(
    packed_buf: torch.Tensor,
    col_offset: int,
    num_cols: int,
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    layer_key: LayerNameType,
) -> None:
    if packed_buf.shape[0] == 0 or num_cols == 0:
        return
    key = _resolve_layer_name(layer_key)
    moe = _ML5_LATENT_MOE_REGISTRY.get(key)
    assert moe is not None, f"Missing MistralLatentMoE registry entry for {key}"
    out_view = packed_buf.narrow(1, col_offset, num_cols)
    moe._execute_routed_into_view(routed_input, router_logits, out_view)


def _mistral_large5_routed_moe_into_packed_fake(
    packed_buf: torch.Tensor,
    col_offset: int,
    num_cols: int,
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    layer_key: LayerNameType,
) -> None:
    del packed_buf, col_offset, num_cols, routed_input, router_logits, layer_key
    return None


direct_register_custom_op(
    op_name="mistral_large5_routed_moe_into_packed",
    op_func=_mistral_large5_routed_moe_into_packed,
    mutates_args=["packed_buf"],
    fake_impl=_mistral_large5_routed_moe_into_packed_fake,
)
