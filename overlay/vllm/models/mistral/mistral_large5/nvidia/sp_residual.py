# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-parallel wide-residual execution with fused SM100 GEMM+ReduceScatter (ML5).

On SM121 (DGX Spark GB10), `unsupported_reason` reports that the device is not
an SM100 MNNVL GPU, so `make_sp_residual` returns `None` and ML5 executes the
replicated wide-residual path with SparkNet one-shot RoCEv2 all-reduces.
"""

import contextlib
import os
from collections.abc import Callable, Iterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

import vllm.envs as envs
from vllm.config import CompilationMode, VllmConfig
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
    FlashInferCutedslMxfp8LinearKernel,
    FlashInferCutlassMxfp8LinearKernel,
)
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
    CustomRoutingRouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_VALUE_DTYPE,
    mxfp8_e4m3_quantize,
    swizzle_mxfp8_scale,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    GemmRsAr = Any

logger = init_logger(__name__)

__all__ = [
    "ROUTER_MIN_ROWS",
    "LocalPrologue",
    "LocalRouting",
    "SPResidual",
    "call_row_parallel",
    "gather_mxfp8",
    "local_router_logits",
    "make_sp_residual",
    "maybe_scatter_sublayer",
    "sp_residual_ops",
    "sp_shard",
    "takes_gathered_mxfp8",
    "unsupported_reason",
]

_active_sp: ContextVar["SPResidual | None"] = ContextVar(
    "mistral_large5_active_sp_residual", default=None
)


def _get_moe_padding_mask(num_tokens: int) -> torch.Tensor | None:
    if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        is_padding = get_forward_context().is_padding
        return is_padding[:num_tokens] if is_padding is not None else None
    return None


def call_row_parallel(
    linear: RowParallelLinear,
    x: torch.Tensor | QuantizedActivation,
) -> tuple[torch.Tensor, nn.Parameter | None]:
    """Run `linear(x)`, or fused SM100 GEMM+RS when active in SP residual."""
    active = _active_sp.get()
    if active is not None and linear in active.fused_linears:
        if isinstance(x, torch.Tensor):
            if x.ndim > 2:
                x = x.reshape(-1, x.shape[-1])
            if not x.is_contiguous():
                x = x.contiguous()
        return active.gemm_rs.apply(x, linear), None
    return linear(x)


def maybe_scatter_sublayer(
    module: nn.Module,
    x: torch.Tensor,
    scatter: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Reduce-scatter `x` unless `module`'s output projection already fused GEMM+RS."""
    active = _active_sp.get()
    if active is not None and module in active.scattered_modules:
        return x
    return scatter(x)


def sp_residual_ops(
    num_tokens: int,
) -> tuple[
    Callable[[torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor], torch.Tensor],
]:
    """(gather, scatter) for an SP wide-residual step of `num_tokens` tokens."""

    def gather(x: torch.Tensor) -> torch.Tensor:
        return sp_all_gather(x)[:num_tokens]

    return gather, sp_reduce_scatter


@dataclass(frozen=True)
class LocalPrologue:
    """A block's SP-step local prologue."""

    mxfp8_mixer: bool
    mxfp8_ffn: bool
    local_moe: bool = False
    min_tokens: int = 0


def takes_gathered_mxfp8(linear: nn.Module | None) -> bool:
    """Whether `linear` takes `gather_mxfp8`'s activation."""
    kernel = getattr(getattr(linear, "quant_method", None), "kernel", None)
    return (
        linear is not None
        and get_input_quant_key(linear) == kMxfp8Dynamic
        and type(kernel)
        in (FlashInferCutlassMxfp8LinearKernel, FlashInferCutedslMxfp8LinearKernel)
    )


def gather_mxfp8(x: torch.Tensor, num_tokens: int) -> QuantizedActivation:
    """The MXFP8 activation of the gathered `x` (this rank's rows)."""
    data, scale = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=False)
    data = tensor_model_parallel_all_gather(data.view(torch.uint8), 0)[:num_tokens]
    scale = tensor_model_parallel_all_gather(scale, 0)[:num_tokens]
    return QuantizedActivation(
        data=data.view(MXFP8_VALUE_DTYPE),
        scale=swizzle_mxfp8_scale(scale, M=num_tokens, K=x.shape[-1]),
        orig_dtype=x.dtype,
        orig_shape=data.shape,
        quant_key=kMxfp8Dynamic,
    )


ROUTER_MIN_ROWS = 512


def local_router_logits(gate: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Router logits for this rank's rows `x`, matching the gathered input's rows."""
    rows = x.shape[0]
    if rows < ROUTER_MIN_ROWS:
        x = F.pad(x, (0, 0, 0, ROUTER_MIN_ROWS - rows))
    logits, _ = gate(x)
    return logits[:rows]


class LocalRouting:
    """A MoE runner's routing function for router logits of this rank's rows."""

    def __init__(self, route: Callable[..., tuple[torch.Tensor, torch.Tensor]]) -> None:
        self.route = route

    def __call__(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = hidden_states.shape[0]
        if gating_output.shape[0] == num_tokens:
            return self.route(
                hidden_states=hidden_states,
                gating_output=gating_output,
                topk=topk,
                renormalize=renormalize,
            )
        is_padding = _get_moe_padding_mask(num_tokens)
        if is_padding is not None:
            is_padding = sp_shard(is_padding)
        weights, ids = self.route(
            hidden_states=hidden_states,
            gating_output=gating_output,
            topk=topk,
            renormalize=renormalize,
            is_padding=is_padding,
        )
        packed = torch.cat([weights.float().view(torch.int32), ids.to(torch.int32)], 1)
        packed = tensor_model_parallel_all_gather(packed, 0)[:num_tokens]
        weights = packed[:, :topk].contiguous().view(torch.float32)
        return weights, packed[:, topk:].contiguous()


def unsupported_reason(vllm_config: VllmConfig, model: Any) -> str | None:
    """Why this deployment cannot run fused GEMM+RS SP residual, or None."""
    parallel_config = vllm_config.parallel_config
    tp_size = parallel_config.tensor_parallel_size
    reasons = {
        "not a wide-residual stack": getattr(model.config, "num_residual_streams", 1)
        <= 1,
        "tensor_parallel_size is not in {2, 4, 8, 16}": not (
            1 < tp_size <= 16 and 128 % tp_size == 0
        ),
        "pipeline parallelism": parallel_config.pipeline_parallel_size > 1,
        "data parallelism": parallel_config.data_parallel_size > 1,
        "prefill context parallelism": (
            parallel_config.prefill_context_parallel_size > 1
        ),
        "ubatching is enabled": parallel_config.use_ubatching,
        "LoRA": vllm_config.lora_config is not None,
        "VLLM_BATCH_INVARIANT is enabled": envs.VLLM_BATCH_INVARIANT,
        "torch.compile is enabled": (
            vllm_config.compilation_config.mode != CompilationMode.NONE
        ),
        "model dtype is not BF16": (vllm_config.model_config.dtype != torch.bfloat16),
        "hidden_size is not a multiple of 128": model.config.hidden_size % 128 != 0,
        "not an SM100-family CUDA device": not (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
        ),
    }
    names = [name for name, hit in reasons.items() if hit]
    return ", ".join(names) or None


class SPResidual:
    """Token gate and sublayer switches for one wide-residual MistralModel."""

    def __init__(
        self,
        *,
        min_tokens: int,
        fused_linears: Sequence[tuple[nn.Module, RowParallelLinear]],
        unfused_linears: Sequence[RowParallelLinear],
        runners: Sequence[MoERunner],
        gemm_rs: "GemmRsAr",
        local_moe_layers: Sequence[Any] = (),
    ) -> None:
        self.min_tokens = min_tokens
        self.fused_linears: frozenset[RowParallelLinear] = frozenset(
            linear for _, linear in fused_linears
        )
        self.scattered_modules: frozenset[nn.Module] = frozenset(
            module for module, _ in fused_linears
        )
        self.unfused_linears = tuple(unfused_linears)
        self._toggle_linears = tuple(
            linear for linear in unfused_linears if linear.reduce_results
        )
        self.runners = tuple(runners)
        self.gemm_rs: GemmRsAr = gemm_rs
        self._local_moe_layers = list(local_moe_layers)
        self.enabled = True
        self._checked = False

    def applies(self, num_tokens: int) -> bool:
        if (
            not self.enabled
            or num_tokens <= 0
            or num_tokens < self.min_tokens
            or num_tokens > self.gemm_rs.max_M
        ):
            return False
        if not self._checked:
            self._checked = True
            if self._local_moe_layers and any(
                layer.mlp.experts.is_monolithic for layer in self._local_moe_layers
            ):
                for layer in self._local_moe_layers:
                    prologue = layer.sp_residual_local_prologue
                    if prologue is not None:
                        layer.sp_residual_local_prologue = replace(
                            prologue, local_moe=False
                        )
                self._local_moe_layers.clear()
            reduced = [r for r in self.runners if r._fused_output_is_reduced]
            if reduced:
                self.enabled = False
                return False
        return True

    @contextlib.contextmanager
    def active(self) -> Iterator[None]:
        token = _active_sp.set(self)
        for linear in self._toggle_linears:
            linear.reduce_results = False
        for runner in self.runners:
            runner.moe_config.skip_final_all_reduce = True
        try:
            yield
        finally:
            _active_sp.reset(token)
            for linear in self._toggle_linears:
                linear.reduce_results = True
            for runner in self.runners:
                runner.moe_config.skip_final_all_reduce = False


def make_sp_residual(vllm_config: VllmConfig, model: Any) -> SPResidual | None:
    """Build SP residual for a wide-residual `MistralModel`, or None when unsupported."""
    if getattr(model.config, "num_residual_streams", 1) <= 1 or not bool(
        int(os.getenv("VLLM_MISTRAL_SP_RESIDUAL", "1"))
    ):
        return None

    name = type(model).__name__
    reason = unsupported_reason(vllm_config, model)
    if reason is not None:
        if vllm_config.parallel_config.tensor_parallel_size > 1:
            logger.info_once("SP residual (gemm_rs) off for %s: %s", name, reason)
        return None
    return None
