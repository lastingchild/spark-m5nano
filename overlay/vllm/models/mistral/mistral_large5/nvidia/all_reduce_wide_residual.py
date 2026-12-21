# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused TP all-reduce + wide-residual write/read + RMSNorm + MXFP8 custom op.

On SM121 (DGX Spark GB10), MNNVL multicast symmetric memory does not exist;
`is_fused_allreduce_wide_residual_enabled` returns `False` so every block uses
`get_tp_group().all_reduce(update)` (SparkNet one-shot RoCEv2 all-reduce)
followed by the fused Triton `mistral_large5_fused_wide_write_read_rms_norm`.
"""

import importlib.util
import logging
import os
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import (
    get_dcp_group,
    model_parallel_is_initialized,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    _fused_wide_write_read_rms_norm,
    _fused_wide_write_read_rms_norm_fake,
    _Outputs,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from typing import Any

    AllReduceWideResidual = Any

logger = logging.getLogger(__name__)

_VEC_BF16 = 8
_WARP_SIZE = 32
_MAX_THREADS_PER_BLOCK = 1024


def _align_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def pick_geometry(hidden_size: int, num_tokens: int) -> tuple[bool, int, int]:
    """Return `(reduced_input, cluster_size, threads)` tuned for 4xGB300."""
    if hidden_size <= 0 or hidden_size % _VEC_BF16 != 0:
        raise ValueError(
            f"hidden_size={hidden_size} must be positive and divisible by {_VEC_BF16}"
        )
    fragments = hidden_size // _VEC_BF16
    cluster_sizes: tuple[int, ...]
    if num_tokens <= 32:
        reduced_input, cluster_sizes, min_threads = False, (8, 4, 2, 1), 64
    elif num_tokens <= 64:
        reduced_input, cluster_sizes, min_threads = True, (4, 2, 1), 64
    else:
        reduced_input, cluster_sizes, min_threads = True, (1, 2, 4, 8), 32
    for cs in cluster_sizes:
        threads = _align_up((fragments + cs - 1) // cs, _WARP_SIZE)
        if min_threads <= threads <= _MAX_THREADS_PER_BLOCK:
            return (reduced_input, cs, threads)
    raise ValueError(
        f"Unsupported hidden_size={hidden_size} for fused AR+wide-residual "
        f"(fragments={fragments} cannot fit in <=8 CTAs x 1024 threads)"
    )


def geometries_for_hidden(hidden_size: int) -> tuple[tuple[bool, int, int], ...]:
    """Distinct `(reduced_input, cluster_size, threads)` regimes for `hidden_size`."""
    seen: list[tuple[bool, int, int]] = []
    for sample_m in (1, 64, 128):
        geom = pick_geometry(hidden_size, sample_m)
        if geom not in seen:
            seen.append(geom)
    return tuple(seen)


_WORKSPACE_CACHE: dict[tuple[int, int, int], "AllReduceWideResidual | None"] = {}


def _cutedsl_deps_available() -> bool:
    return all(
        importlib.util.find_spec(module) is not None
        for module in (
            "cutlass.cute",
            "flashinfer.comm.mnnvl_cutedsl.cute_dsl_primitives",
            "vllm.models.common.ops.moe_tail_fusion.primitives",
            "vllm.models.deepseek_v41.nvidia.ops.cute_dsl.all_reduce_mhc",
        )
    )


def is_fused_allreduce_wide_residual_enabled(
    hidden_size: int,
    *,
    tp_size: int | None = None,
    dcp_size: int = 1,
) -> bool:
    """Whether the fused CuTe DSL MNNVL all-reduce + wide-residual path is active."""
    raw = os.getenv("VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL")
    flag = None if raw is None else bool(int(raw))
    if flag is False:
        return False
    if tp_size is not None:
        if tp_size <= 1 or tp_size > 8:
            return False
        if flag is None and dcp_size not in (1, tp_size):
            return False
    if envs.VLLM_BATCH_INVARIANT or not current_platform.is_cuda():
        return False
    if current_platform.is_device_capability_family(120):
        return False
    if hidden_size <= 256 or hidden_size > 65536 or hidden_size % _VEC_BF16 != 0:
        return False
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability()[0] < 10:
        return False
    return _cutedsl_deps_available()


def _get_or_create_workspace(
    hidden_size: int, num_streams: int
) -> "AllReduceWideResidual | None":
    if not model_parallel_is_initialized():
        return None
    tp_group = get_tp_group()
    if tp_group.world_size <= 1 or tp_group.world_size > 8:
        return None
    if not is_fused_allreduce_wide_residual_enabled(
        hidden_size,
        tp_size=tp_group.world_size,
        dcp_size=get_dcp_group().world_size,
    ):
        return None
    return None


def warmup_fused_allreduce_wide_residual(
    *,
    hidden_size: int,
    num_streams: int,
    has_mxfp8: bool = True,
) -> bool:
    """Warmup hook called before CUDA graph capture (`False` on SM12x RoCE)."""
    del has_mxfp8
    return _get_or_create_workspace(hidden_size, num_streams) is not None


def _fused_allreduce_wide_write_read_rms_norm(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
    glp_dirs: torch.Tensor | None = None,
    glp_alphas: torch.Tensor | None = None,
    glp_rows: torch.Tensor | None = None,
) -> _Outputs:
    """Run TP all-reduce (`SparknetOneShotAllReduce` on SM121) + Triton wide-residual."""
    assert update is not None, "fused all-reduce wide-residual requires an update"
    assert write_logit is not None and retention_logit is not None, (
        "fused all-reduce wide-residual requires write_logit and retention_logit"
    )
    if streams.shape[0] == 0:
        return _fused_wide_write_read_rms_norm_fake(
            streams,
            update,
            extra_update,
            write_logit,
            retention_logit,
            max_forget,
            read_logit,
            weight,
            eps,
            store_normed,
            quantize,
            read_logit2,
            weight2,
            eps2,
            store_normed2,
            quantize2,
            glp_dirs,
            glp_alphas,
            glp_rows,
        )

    reduced = (
        get_tp_group().all_reduce(update)
        if model_parallel_is_initialized() and get_tp_group().world_size > 1
        else update
    )
    return _fused_wide_write_read_rms_norm(
        streams,
        reduced,
        extra_update,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        store_normed,
        quantize,
        read_logit2,
        weight2,
        eps2,
        store_normed2,
        quantize2,
        glp_dirs,
        glp_alphas,
        glp_rows,
    )


direct_register_custom_op(
    op_name="mistral_large5_fused_allreduce_wide_write_read_rms_norm",
    op_func=_fused_allreduce_wide_write_read_rms_norm,
    fake_impl=_fused_wide_write_read_rms_norm_fake,
)
