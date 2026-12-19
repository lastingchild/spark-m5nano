# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Side-stream overlap scaffolding for ML5 MoE blocks.

On SM121 (DGX Spark GB10, 48 SMs), `m5nano_sm121::moe_mxfp4_forward` uses all
48 SMs per rank (`__launch_bounds__(256, 2)`), so single-stream execution inside
FULL CUDA Decode Graphs avoids SM contention and `_policy_for` returns `None`.
All custom ops remain registered for `model.py` compatibility.
"""

import contextlib
import dataclasses
import functools
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import torch

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CompilationConfig, CUDAGraphMode, VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.platforms import current_platform
from vllm.utils.platform_utils import get_device_name_as_file_name
from vllm.utils.torch_utils import (
    _USE_LAYERNAME,
    LayerNameType,
    _resolve_layer_name,
    current_stream,
    direct_register_custom_op,
)

logger = init_logger(__name__)


@dataclass(frozen=True)
class _OverlapPolicy:
    side_all_reduce_max_tokens: int
    green_min_tokens: int
    clc_min_tokens: int
    green_sm_count: int | None = None

    def runs_green_side_stream(self, num_tokens: int) -> bool:
        return num_tokens >= self.green_min_tokens

    def forces_clc(self, num_tokens: int) -> bool:
        return num_tokens >= self.clc_min_tokens


CONFIGS_DIR = Path(__file__).with_name("routed_moe_overlap_configs")
_SUPPORTED_EXPERTS: tuple[type, ...] = ()


def _config_device_name() -> str:
    return (
        get_device_name_as_file_name().replace("GB300", "B300").replace("GB200", "B200")
    )


def policy_file_name(
    experts_cls: type,
    num_experts: int,
    top_k: int,
    hidden: int,
    intermediate: int,
) -> str:
    return (
        f"E={num_experts},top_k={top_k},H={hidden},N={intermediate},"
        f"device_name={_config_device_name()},experts={experts_cls.__name__}.json"
    )


def _policy_for(experts_cls: type | None, moe_config: Any) -> _OverlapPolicy | None:
    if experts_cls not in _SUPPORTED_EXPERTS:
        return None
    if os.getenv("VLLM_MISTRAL_ROUTED_MOE_OVERLAP", "0") != "1":
        return None
    file_name = policy_file_name(
        experts_cls,
        moe_config.num_experts,
        moe_config.experts_per_token,
        moe_config.hidden_dim,
        moe_config.intermediate_size_per_partition,
    )
    override = os.getenv("VLLM_MISTRAL_ROUTED_MOE_OVERLAP_CONFIG_DIR")
    if override:
        override_path = Path(override)
        path = override_path if override_path.is_file() else override_path / file_name
    else:
        path = CONFIGS_DIR / file_name
    if not path.is_file():
        return None
    return _OverlapPolicy(**json.loads(path.read_text()))


@functools.cache
def _graph_capture_stream(device: int, highest_priority: bool) -> torch.cuda.Stream:
    lowest, highest = torch.cuda.Stream.priority_range()  # type: ignore[call-arg]
    return torch.cuda.Stream(device, priority=highest if highest_priority else lowest)


@functools.cache
def _install_node_priorities() -> None:
    from vllm.v1.worker.gpu.cudagraph_utils import (
        BatchExecutionDescriptor,
        CreateForwardFn,
        CudaGraphManager,
    )

    graph_init = torch.cuda.graph.__init__

    def init(
        self: torch.cuda.graph,
        cuda_graph: torch.cuda.CUDAGraph,
        pool: Any = None,
        stream: torch.cuda.Stream | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        device = torch.accelerator.current_device_index()
        if stream is not _graph_capture_stream(device, highest_priority=False):
            stream = _graph_capture_stream(device, highest_priority=True)
        graph_init(self, cuda_graph, pool, stream, *args, **kwargs)

    vllm_capture_stream = CudaGraphManager._capture_stream

    def capture_stream(
        self: CudaGraphManager, desc: BatchExecutionDescriptor
    ) -> torch.cuda.Stream:
        overlaps = self.vllm_config.compilation_config.static_forward_context
        if desc.cg_mode == CUDAGraphMode.FULL and any(
            isinstance(overlap, RoutedMoEOverlap)
            and overlap.policy.runs_green_side_stream(desc.num_tokens)
            for overlap in overlaps.values()
        ):
            return _graph_capture_stream(
                torch.accelerator.current_device_index(), highest_priority=False
            )
        return vllm_capture_stream(self, desc)

    vllm_capture = CudaGraphManager.capture

    def capture(
        self: CudaGraphManager,
        create_forward_fn: CreateForwardFn,
        progress_bar_desc: str = "Capturing CUDA graphs",
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        if stream is None:
            stream = _graph_capture_stream(
                torch.accelerator.current_device_index(), highest_priority=True
            )
        vllm_capture(self, create_forward_fn, progress_bar_desc, stream)

    torch.cuda.graph.__init__ = init  # type: ignore[method-assign]
    CudaGraphManager._capture_stream = capture_stream  # type: ignore[method-assign]
    CudaGraphManager.capture = capture  # type: ignore[method-assign]


@functools.cache
def _install_main_stream_priority() -> None:
    main_stream = torch.cuda.Stream(priority=-1)
    main_stream.wait_stream(current_stream())
    torch.cuda.set_stream(main_stream)


def make_routed_moe_stream(vllm_config: VllmConfig) -> torch.cuda.Stream | None:
    """Return a side stream when supported; on SM12x single-stream is faster."""
    if current_platform.is_cuda() and current_platform.is_device_capability_family(120):
        return None
    parallel_config = vllm_config.parallel_config
    unsupported = {
        "CUDA only": not current_platform.is_cuda(),
        "microbatching (DBO)": parallel_config.use_ubatching,
        "data parallelism": parallel_config.data_parallel_size > 1,
        "prefill context parallelism": (
            parallel_config.prefill_context_parallel_size > 1
        ),
        "sequence-parallel MoE": parallel_config.use_sequence_parallel_moe,
        "LayerName-less custom ops": not _USE_LAYERNAME,
    }
    if reasons := [reason for reason, applies in unsupported.items() if applies]:
        logger.info_once(
            "Routed MoE side stream unsupported (%s); running single-stream.",
            ", ".join(reasons),
        )
        return None
    return torch.cuda.Stream()


_PrologueFn = Callable[
    [torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None],
    tuple[torch.Tensor, torch.Tensor],
]
_EpilogueFn = Callable[[torch.Tensor, bool], torch.Tensor]


class RoutedMoEOverlap:
    """Fork/join state of one block's routed experts."""

    def __init__(
        self,
        runner: MoERunner,
        policy: _OverlapPolicy,
        side_stream: torch.cuda.Stream,
        name: str,
        prologue: _PrologueFn,
        epilogue: _EpilogueFn,
        latent_size: int,
    ) -> None:
        self.runner = runner
        self.policy = policy
        self.side_stream = side_stream
        self.name = name
        self.prologue = prologue
        self.epilogue = epilogue
        self.latent_size = latent_size
        self.fork_stream = side_stream
        self.fork_event = torch.cuda.Event()
        self.join_event = torch.cuda.Event()
        self.mixer_all_reduce_event = torch.cuda.Event()
        self.pending: torch.Tensor | None = None
        self.pending_final = False
        self.deferred = False
        self.deferred_side_epilogue = False
        self.quantized: tuple[torch.Tensor, torch.Tensor] | None = None
        self.routed: tuple[torch.Tensor, torch.Tensor] | None = None
        self.keep: tuple[torch.Tensor, ...] = ()
        self.checked_experts = False

    @property
    def runs_side_all_reduce(self) -> bool:
        return self.policy.side_all_reduce_max_tokens > 0

    @classmethod
    def register(
        cls,
        runner: MoERunner,
        side_stream: torch.cuda.Stream,
        prefix: str,
        compilation_config: CompilationConfig,
        prologue: _PrologueFn,
        epilogue: _EpilogueFn,
        latent_size: int,
    ) -> Self | None:
        experts_cls = getattr(runner._quant_method, "experts_cls", None)
        policy = _policy_for(experts_cls, runner.moe_config)
        if policy is None:
            return None
        if (
            not compilation_config.cudagraph_mode.has_full_cudagraphs()
            or get_tensor_model_parallel_world_size() == 1
        ):
            policy = dataclasses.replace(policy, side_all_reduce_max_tokens=0)
        runner.moe_config.skip_final_all_reduce = True
        _install_main_stream_priority()
        _install_node_priorities()
        name = f"{prefix}.routed_moe_overlap"
        if name in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {name}")
        overlap = cls(
            runner, policy, side_stream, name, prologue, epilogue, latent_size
        )
        compilation_config.static_forward_context[name] = overlap
        return overlap

    def fork(
        self,
        shortcut: torch.Tensor,
        quantized: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        assert self.pending is None and not self.deferred
        self.quantized = quantized
        self.pending_final = False
        self.fork_stream = self.side_stream
        if _captures_whole_forward():
            num_tokens = shortcut.shape[0]
            self._launch(
                shortcut, True, num_tokens <= self.policy.side_all_reduce_max_tokens
            )
        elif not torch.cuda.is_current_stream_capturing():
            self._launch(shortcut, False, False)
        else:
            self.deferred = True

    def fork_routed(
        self, routed_input: torch.Tensor, router_logits: torch.Tensor
    ) -> None:
        assert self.pending is None and not self.deferred
        self.quantized = None
        self.pending_final = False
        self.fork_stream = self.side_stream
        self.routed = (routed_input, router_logits)
        if _captures_whole_forward() or not torch.cuda.is_current_stream_capturing():
            self._launch(routed_input, False, False)
        else:
            self.deferred = True

    def late_fork(self, shortcut: torch.Tensor, stage: int) -> None:
        if stage == 1 and self.deferred:
            self.deferred = False
            self._launch(shortcut, False, False)
        if stage == 2 and self.deferred_side_epilogue:
            self.deferred_side_epilogue = False
            assert self.pending is not None
            self.mixer_all_reduce_event.record(current_stream())
            with torch.cuda.stream(self.fork_stream):
                self.fork_stream.wait_event(self.mixer_all_reduce_event)
                self.pending = self.epilogue(self.pending, False)
                self.pending_final = True
                self.join_event.record(self.fork_stream)

    def _launch(
        self,
        shortcut: torch.Tensor,
        side_prologue: bool,
        side_epilogue: bool,
    ) -> None:
        prologue_inputs: tuple[torch.Tensor, ...]
        if self.routed is not None:
            routed_input, router_logits = prologue_inputs = self.routed
            self.routed = None
        elif side_prologue:
            prologue_inputs = (shortcut,)
        else:
            routed_input, router_logits = self.prologue(shortcut, self.quantized)
            prologue_inputs = (routed_input, router_logits)
        self.keep = prologue_inputs
        self.fork_event.record(current_stream())
        with torch.cuda.stream(self.fork_stream):
            self.fork_stream.wait_event(self.fork_event)
            if side_prologue:
                routed_input, router_logits = self.prologue(shortcut, self.quantized)
            with contextlib.nullcontext():
                self.pending = self.runner(routed_input, router_logits)
            if side_epilogue:
                self.deferred_side_epilogue = True
            else:
                self.join_event.record(self.fork_stream)

    def join(self) -> torch.Tensor:
        assert not self.deferred and not self.deferred_side_epilogue
        output = self.pending
        assert output is not None
        current_stream().wait_event(self.join_event)
        self.pending = None
        self.keep = ()
        self.quantized = None
        return output

    def join_ordered(
        self, shared: torch.Tensor, reduce_shared: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pending_final:
            routed = self.join()
            if reduce_shared:
                shared = tensor_model_parallel_all_reduce(shared)
            return routed, shared
        if reduce_shared:
            shared = tensor_model_parallel_all_reduce(shared)
        return self.epilogue(self.join(), False), shared


def _captures_whole_forward() -> bool:
    return (
        torch.cuda.is_current_stream_capturing()
        and get_forward_context().cudagraph_runtime_mode
        in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)
        and not BreakableCUDAGraphCapture.is_active()
    )


def _get_overlap(layer_name: LayerNameType) -> RoutedMoEOverlap:
    overlap = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    assert isinstance(overlap, RoutedMoEOverlap)
    return overlap


def _quantized(
    quant_data: torch.Tensor | None, quant_scale: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if quant_data is None:
        assert quant_scale is None
        return None
    assert quant_scale is not None
    return quant_data, quant_scale


def _mistral_large5_routed_moe_fork(
    shortcut: torch.Tensor,
    mixer_input: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    layer_name: LayerNameType,
) -> torch.Tensor:
    del mixer_input
    _get_overlap(layer_name).fork(shortcut, _quantized(quant_data, quant_scale))
    return shortcut.new_empty(0)


def _mistral_large5_routed_moe_fork_fake(
    shortcut: torch.Tensor,
    mixer_input: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    layer_name: LayerNameType,
) -> torch.Tensor:
    return shortcut.new_empty(0)


def _mistral_large5_routed_moe_fork_routed(
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    _get_overlap(layer_name).fork_routed(routed_input, router_logits)
    return routed_input.new_empty(0)


def _mistral_large5_routed_moe_fork_routed_fake(
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    return routed_input.new_empty(0)


def _mistral_large5_routed_moe_late_fork(
    shortcut: torch.Tensor,
    mixer_output: torch.Tensor,
    layer_name: LayerNameType,
    stage: int,
) -> None:
    del mixer_output
    _get_overlap(layer_name).late_fork(shortcut, stage)


def _mistral_large5_routed_moe_late_fork_fake(
    shortcut: torch.Tensor,
    mixer_output: torch.Tensor,
    layer_name: LayerNameType,
    stage: int,
) -> None:
    return None


def _mistral_large5_routed_moe_join(
    token: torch.Tensor,
    shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    after: torch.Tensor,
    layer_name: LayerNameType,
    out_dim: int,
) -> torch.Tensor:
    del token, shortcut, quant_data, quant_scale, after, out_dim
    return _get_overlap(layer_name).join()


def _mistral_large5_routed_moe_join_fake(
    token: torch.Tensor,
    shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    after: torch.Tensor,
    layer_name: LayerNameType,
    out_dim: int,
) -> torch.Tensor:
    return shortcut.new_empty(shortcut.shape[0], out_dim)


def _mistral_large5_routed_moe_join_ordered(
    token: torch.Tensor,
    shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    shared: torch.Tensor,
    layer_name: LayerNameType,
    out_dim: int,
    reduce_shared: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del token, shortcut, quant_data, quant_scale, out_dim
    return _get_overlap(layer_name).join_ordered(shared, reduce_shared)


def _mistral_large5_routed_moe_join_ordered_fake(
    token: torch.Tensor,
    shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    shared: torch.Tensor,
    layer_name: LayerNameType,
    out_dim: int,
    reduce_shared: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return shortcut.new_empty(shortcut.shape[0], out_dim), torch.empty_like(shared)


direct_register_custom_op(
    op_name="mistral_large5_routed_moe_fork",
    op_func=_mistral_large5_routed_moe_fork,
    mutates_args=["mixer_input"],
    fake_impl=_mistral_large5_routed_moe_fork_fake,
    tags=(torch.Tag.needs_exact_strides,),
)
direct_register_custom_op(
    op_name="mistral_large5_routed_moe_fork_routed",
    op_func=_mistral_large5_routed_moe_fork_routed,
    fake_impl=_mistral_large5_routed_moe_fork_routed_fake,
)
direct_register_custom_op(
    op_name="mistral_large5_routed_moe_late_fork",
    op_func=_mistral_large5_routed_moe_late_fork,
    mutates_args=["mixer_output"],
    fake_impl=_mistral_large5_routed_moe_late_fork_fake,
)
direct_register_custom_op(
    op_name="mistral_large5_routed_moe_join",
    op_func=_mistral_large5_routed_moe_join,
    fake_impl=_mistral_large5_routed_moe_join_fake,
)
direct_register_custom_op(
    op_name="mistral_large5_routed_moe_join_ordered",
    op_func=_mistral_large5_routed_moe_join_ordered,
    fake_impl=_mistral_large5_routed_moe_join_ordered_fake,
)
