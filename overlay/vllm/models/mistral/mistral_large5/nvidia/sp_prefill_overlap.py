# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright 2026 Seoul Information Evaluation Co., Ltd.
"""Wave 4C: TP=2 128-row-aligned Sequence-Parallel WideResidual & 40-block RoCE overlap.

Eliminates the two dominant 16K prefill bottlenecks on 2x DGX Spark GB10 (SM121 +
dual 200GbE ConnectX-7 RoCEv2):

1. 50% physical LPDDR5X DRAM reduction across all 73 `WideResidual` kernel calls
   and initial stream materialization (`[M, 9216]` -> `[m_local, 9216]` per rank,
   where `m0 = ((M + 255) // 256) * 128` and `m1 = M - m0`), cutting 16K
   WideResidual time from ~226.4 ms to ~113.2 ms while freeing 50% of
   `residual_streams` activation memory.
2. 50% compute reduction on replicated MoE projections and routing across all
   28 `MistralLatentMoE` blocks (`gate`, `sigmoid_bias_topk`,
   `routed_expert_down_proj`, `routed_expert_norm`, `routed_expert_up_proj` run
   only on `m_local` rows per rank), shrinking MoE prologue wire traffic by 3.8x
   (`808 B/tok` packed `[routed_in(768) | topk_w(10) | topk_id(10)]` instead of
   `3,072 B/tok` BF16 shortcut) and MoE routed scatter traffic by 2.0x (`768 B/tok`
   direct PyNCCL `ReduceScatter` instead of `1,536 B/tok` `AllReduce`).
3. Zero-reswizzle grouped PyNCCL `MXFP8` `AllGather` (`1,584 B/tok` vs
   `3,072 B/tok` BF16): because `m0 % 128 == 0`, Rank 0 and Rank 1 `F8_128x4`
   swizzled `UE8M0` scale superblocks concatenate linearly without any
   pack/unpack copy or `swizzle_mxfp8_scale` kernel across all 32 FFN `w1`
   inputs and shared-indexer Sparse-MQA `qkv_proj` inputs.
4. Full 40-block dual-stream overlap (`28` MoE + `4` Dense-FFN + `8` Mixer-only)
   with Peer-First `M0/M1` Full-Duplex `ncclSend/ncclRecv`: Rank `r` computes its
   peer's 128-aligned slice `[p_start:p_end]` first, dispatches bidirectional
   full-duplex `Send/Recv` on `comm_stream` concurrently while `main_stream`
   computes its own slice `[r_start:r_end]`, and sums `own + recv_own` in
   0-ULP commutative BF16 (`a + b == b + a` at `world_size == 2`), bypassing
   `CudaCommunicator.reduce_scatter`'s 5.2x slower `reduce_scatter_rank_order`
   path and hiding FFN/non-MoE `o_proj` RoCE transfers across all 40 blocks.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm.distributed import get_pp_group, get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE
from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
    sm121_moe_banded_prep_w1,
    sm121_moe_banded_w2,
    sm121_tp2_3band_sum_rmsnorm_bf16,
    sm121_tp2_rank_order_sum_bf16,
    sm121_vocab_embed_masked_bf16,
    spark_moe_tma_prefill_enabled,
    spark_prefill_banded_moe_rs_enabled,
    spark_prefill_moe_peer_first_mixer_enabled,
    spark_prefill_zerocopy_p2p_tx_enabled,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    WideRead,
    WideReadResult,
    slice_quantized_activation_128,
    wide_reads,
)

if TYPE_CHECKING:
    from vllm.models.mistral.mistral_large5.nvidia.model import (
        MistralLarge5DecoderLayer,
        MistralLarge5Model,
    )

logger = init_logger(__name__)


def _env_enabled(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default) not in ("0", "false", "False", "off", "OFF")


@dataclass(frozen=True)
class SPPartition:
    """128-row-aligned TP=2 sequence partition for `[0:m0]` and `[m0:num_tokens]`."""

    num_tokens: int
    m0: int
    m1: int
    rank: int
    peer: int
    r_start: int
    r_end: int
    m_local: int
    p_start: int
    p_end: int
    m_peer: int
    row_sizes: list[int] | None

    def scale_sizes(self, hidden_size: int) -> tuple[int, list[int] | None]:
        assert hidden_size % 32 == 0, hidden_size
        groups = hidden_size // 32
        sc0 = self.m0 * groups
        sc1 = ((self.m1 + 127) // 128) * 128 * groups
        sc_total = sc0 + sc1
        expected = ((self.num_tokens + 127) // 128) * 128 * groups
        assert sc_total == expected, (sc_total, expected, self.num_tokens, self.m0)
        return sc_total, (None if sc0 == sc1 else [sc0, sc1])


def build_sp_partition(num_tokens: int, rank: int, world_size: int = 2) -> SPPartition:
    """Partition `num_tokens >= 256` across `world_size == 2` with `m0 % 128 == 0`."""
    assert world_size == 2 and rank in (0, 1), (rank, world_size)
    assert num_tokens >= 256, num_tokens
    m0 = ((num_tokens + 255) // 256) * 128
    m1 = num_tokens - m0
    assert (m0 % 128) == 0 and 128 <= m0 < num_tokens and 1 <= m1 <= m0, (
        num_tokens,
        m0,
        m1,
    )
    if rank == 0:
        r_start, r_end, m_local = 0, m0, m0
        p_start, p_end, m_peer = m0, num_tokens, m1
    else:
        r_start, r_end, m_local = m0, num_tokens, m1
        p_start, p_end, m_peer = 0, m0, m0
    row_sizes = None if m0 == m1 else [m0, m1]
    return SPPartition(
        num_tokens=num_tokens,
        m0=m0,
        m1=m1,
        rank=rank,
        peer=1 - rank,
        r_start=r_start,
        r_end=r_end,
        m_local=m_local,
        p_start=p_start,
        p_end=p_end,
        m_peer=m_peer,
        row_sizes=row_sizes,
    )


class PendingWideGather(NamedTuple):
    normed_full: torch.Tensor | None
    q_full: torch.Tensor | None
    sc_full: torch.Tensor | None
    db_both_full: torch.Tensor | None
    orig_dtype: torch.dtype
    hidden_size: int
    ev_done: torch.cuda.Event


class PendingWidePeerP2P(NamedTuple):
    own_res: WideReadResult
    normed_peer: torch.Tensor | None
    q_peer: torch.Tensor | None
    sc_peer: torch.Tensor | None
    orig_dtype: torch.dtype
    hidden_size: int
    ev_done: torch.cuda.Event


class PendingRoutedGather(NamedTuple):
    routed_in_full: torch.Tensor
    aux0_full: torch.Tensor
    aux1_full: torch.Tensor | None
    precomputed_topk: bool
    ev_done: torch.cuda.Event


class PendingReduceScatter(NamedTuple):
    local_out: torch.Tensor | None
    own_slice: torch.Tensor | None
    peer_recv_view: torch.Tensor | None
    rank: int
    ev_done: torch.cuda.Event


class PendingBandedRoutedRS(NamedTuple):
    own_bands: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    recv_bands: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    rank: int
    ev_dones: tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]


class SPPrefillCommRuntime:
    """Dedicated CUDA events paired with `comm_stream` for 40-block SP overlap."""

    def __init__(self, comm_stream: torch.cuda.Stream) -> None:
        self.comm_stream = comm_stream
        self.ev_ag_mixer_ready = torch.cuda.Event()
        self.ev_ag_mixer_done = torch.cuda.Event()
        self.ev_ag_routed_ready = torch.cuda.Event()
        self.ev_ag_routed_done = torch.cuda.Event()
        self.ev_rs_mixer_ready = torch.cuda.Event()
        self.ev_rs_mixer_done = torch.cuda.Event()
        self.ev_rs_routed_ready = torch.cuda.Event()
        self.ev_rs_routed_done = torch.cuda.Event()
        self.ev_rs_routed_b_ready = (
            torch.cuda.Event(),
            torch.cuda.Event(),
            torch.cuda.Event(),
        )
        self.ev_rs_routed_b_done = (
            torch.cuda.Event(),
            torch.cuda.Event(),
            torch.cuda.Event(),
        )
        self.ev_ag_ffn_ready = torch.cuda.Event()
        self.ev_ag_ffn_done = torch.cuda.Event()
        self.ev_p2p_ffn_ready = torch.cuda.Event()
        self.ev_p2p_ffn_done = torch.cuda.Event()
        self.ev_p2p_ffn1_ready = torch.cuda.Event()
        self.ev_p2p_ffn1_done = torch.cuda.Event()
        self.ev_p2p_mixer_ready = torch.cuda.Event()
        self.ev_p2p_mixer_done = torch.cuda.Event()


def _is_direct_mesh_backend(comm: Any) -> bool:
    return (
        hasattr(comm, "allgather_many_async")
        and hasattr(comm, "p2p_exchange_many_async")
        and hasattr(comm, "all_gather_into")
    )


def _resolve_tp2_pynccl(
    override_comm: tuple[Any, int, int] | None = None,
) -> tuple[Any, int, int] | None:
    if override_comm is not None:
        return override_comm
    tp_group = get_tp_group()
    dev_comm = getattr(tp_group, "device_communicator", None)
    if dev_comm is None or getattr(dev_comm, "world_size", 1) != 2:
        return None
    rank = int(getattr(dev_comm, "rank_in_group", 0))
    if _env_enabled("SPARK_M5_PREFILL_DIRECT_MESH", "1"):
        roce_comm = getattr(dev_comm, "b12x_ar_comm", None) or getattr(
            dev_comm, "roce_ar_comm", None
        )
        if roce_comm is not None and not getattr(roce_comm, "disabled", True):
            mesh = getattr(roce_comm, "direct_mesh", None)
            if mesh is not None and not getattr(mesh, "failed", True):
                return mesh, rank, 2
    pynccl = getattr(dev_comm, "pynccl_comm", None)
    if pynccl is None or getattr(pynccl, "disabled", True):
        return None
    return pynccl, rank, 2


def can_run_sp_embed_reduce_scatter(model: MistralLarge5Model) -> bool:
    """Return True when 4-band Zero-SM embed_tokens ReduceScatter applies."""
    if not _env_enabled("SPARK_M5_PREFILL_EMBED_RS", "1"):
        return False
    embed = getattr(model, "embed_tokens", None)
    si = getattr(embed, "shard_indices", None)
    w = getattr(embed, "weight", None)
    return (
        si is not None
        and isinstance(w, torch.Tensor)
        and w.is_cuda
        and w.dtype == torch.bfloat16
        and w.dim() == 2
        and (int(w.shape[1]) & 7) == 0
        and int(si.num_org_vocab_padding) == 0
        and int(si.num_added_elements) == 0
    )


def can_run_sp_prefill_overlap(
    model: MistralLarge5Model,
    num_tokens: int,
    *,
    override_comm: tuple[Any, int, int] | None = None,
) -> bool:
    """Return True when Wave 4C TP=2 M/2 SP WideResidual prefill overlap applies."""
    if (
        model._sp_prefill_runtime is None
        or num_tokens < max(256, model._prefill_comm_min_tokens)
        or not _env_enabled("SPARK_M5_PREFILL_SP_WIDERES", "1")
        or envs.VLLM_BATCH_INVARIANT
        or torch.cuda.is_current_stream_capturing()
        or torch.compiler.is_compiling()
    ):
        return False
    if override_comm is None:
        pp_group = get_pp_group()
        if not (pp_group.is_first_rank and pp_group.is_last_rank):
            return False
    if model.sp_residual is not None and model.sp_residual.applies(num_tokens):
        return False
    if _resolve_tp2_pynccl(override_comm) is None:
        return False
    for idx in range(model.start_layer, model.end_layer):
        layer = model.layers[idx]
        if getattr(layer, "routed_moe_overlap", None) is not None:
            return False
    return True


def _pynccl_all_gather_into(
    pynccl: Any,
    output_tensor: torch.Tensor,
    input_tensor: torch.Tensor,
    sizes: list[int] | None,
) -> None:
    if sizes is None:
        pynccl.all_gather(output_tensor, input_tensor)
    else:
        pynccl.all_gatherv(output_tensor, input_tensor, sizes=sizes)


def _pynccl_reduce_scatter_into(
    pynccl: Any,
    output_tensor: torch.Tensor,
    input_tensor: torch.Tensor,
    sizes: list[int] | None,
) -> None:
    if sizes is None:
        pynccl.reduce_scatter(output_tensor, input_tensor)
    else:
        pynccl.reduce_scatterv(output_tensor, input_tensor, sizes=sizes)


def _launch_wide_read_gather(
    rt: SPPrefillCommRuntime,
    pynccl: Any,
    part: SPPartition,
    local_res: WideReadResult,
    main_stream: torch.cuda.Stream,
    ev_ready: torch.cuda.Event,
    ev_done: torch.cuda.Event,
    *,
    gdp_full_db_weight: torch.Tensor | None = None,
) -> PendingWideGather:
    comm_stream = rt.comm_stream
    normed_local, linear_local = local_res
    has_normed = isinstance(normed_local, torch.Tensor)
    has_quant = isinstance(linear_local, QuantizedActivation)
    assert has_normed or has_quant, "WideReadResult must have normed or quantized data"

    # Wave 4E-2a: When Track B GDP (`has_quant == True`) supplies `[96, 3072]`
    # `gdp_full_db_weight`, project `db_both_local = normed_local @ w_db_full.T`
    # (`192 B/tok`) locally on `M/2` rows and drop `normed_full` (`3,072 B/tok`)
    # from the grouped RoCE `AllGather` (`4,656 -> 1,776 B/tok`, `-61.9%`).
    use_local_gdp_db = (
        has_normed
        and has_quant
        and isinstance(gdp_full_db_weight, torch.Tensor)
    )
    if use_local_gdp_db:
        assert normed_local is not None and gdp_full_db_weight is not None
        db_both_src = F.linear(normed_local, gdp_full_db_weight)
        if not db_both_src.is_contiguous():
            db_both_src = db_both_src.contiguous()
        db_both_src.record_stream(comm_stream)
        has_normed = False
    else:
        db_both_src = None

    normed_src: torch.Tensor | None = None
    q_src: torch.Tensor | None = None
    sc_src: torch.Tensor | None = None
    orig_dtype = torch.bfloat16
    hidden_size = 0

    if has_normed:
        assert normed_local is not None
        normed_src = (
            normed_local if normed_local.is_contiguous() else normed_local.contiguous()
        )
        normed_src.record_stream(comm_stream)
        orig_dtype = normed_src.dtype
        hidden_size = int(normed_src.shape[1])

    if has_quant:
        assert isinstance(linear_local, QuantizedActivation)
        q_src = (
            linear_local.data
            if linear_local.data.is_contiguous()
            else linear_local.data.contiguous()
        )
        sc_src = (
            linear_local.scale
            if linear_local.scale.is_contiguous()
            else linear_local.scale.contiguous()
        )
        q_src.record_stream(comm_stream)
        sc_src.record_stream(comm_stream)
        orig_dtype = linear_local.orig_dtype
        hidden_size = int(q_src.shape[1])

    ev_ready.record(main_stream)
    num_transfers = (
        (1 if has_normed else 0)
        + (2 if has_quant else 0)
        + (1 if db_both_src is not None else 0)
    )

    normed_full: torch.Tensor | None = None
    q_full: torch.Tensor | None = None
    sc_full: torch.Tensor | None = None
    db_both_full: torch.Tensor | None = None

    with torch.cuda.stream(comm_stream):
        comm_stream.wait_event(ev_ready)
        if _is_direct_mesh_backend(pynccl):
            ag_srcs: list[torch.Tensor] = []
            ag_outs: list[int] = []
            ag_strides: list[int] = []
            ag_kinds: list[str] = []
            if has_normed:
                assert normed_src is not None
                ag_srcs.append(normed_src)
                ag_outs.append(part.num_tokens)
                ag_strides.append(part.m0)
                ag_kinds.append("normed")
            if has_quant:
                assert q_src is not None and sc_src is not None
                sc_total, _ = part.scale_sizes(hidden_size)
                sc_stride = part.m0 * (hidden_size // 32)
                ag_srcs.extend((q_src, sc_src))
                ag_outs.extend((part.num_tokens, sc_total))
                ag_strides.extend((part.m0, sc_stride))
                ag_kinds.extend(("q", "sc"))
            if db_both_src is not None:
                ag_srcs.append(db_both_src)
                ag_outs.append(part.num_tokens)
                ag_strides.append(part.m0)
                ag_kinds.append("db")
            if pynccl.can_allgather_many(
                ag_srcs, padded_rows=ag_outs, stride_rows=ag_strides
            ):
                views, wait_fn = pynccl.allgather_many_async(
                    ag_srcs,
                    out_rows=ag_outs,
                    stride_rows=ag_strides,
                    stream=comm_stream,
                )
                wait_fn(comm_stream)
            else:
                views_list: list[torch.Tensor] = []
                for src_t, out_r, kind in zip(ag_srcs, ag_outs, ag_kinds):
                    dst_t = torch.empty(
                        (out_r, *src_t.shape[1:]),
                        dtype=src_t.dtype,
                        device=src_t.device,
                    )
                    if kind == "sc":
                        _, sc_sz = part.scale_sizes(hidden_size)
                        sz = sc_sz
                    else:
                        sz = part.row_sizes
                    if sz is None:
                        pynccl.all_gather_into(dst_t, src_t, stream=comm_stream)
                    else:
                        pynccl.all_gatherv_into(
                            dst_t, src_t, sz, stream=comm_stream
                        )
                    views_list.append(dst_t)
                views = tuple(views_list)
            for kind, view_t in zip(ag_kinds, views):
                if kind == "normed":
                    normed_full = view_t
                elif kind == "q":
                    q_full = view_t
                elif kind == "sc":
                    sc_full = view_t
                else:
                    db_both_full = view_t
        else:
            if has_normed:
                assert normed_src is not None
                normed_full = torch.empty(
                    (part.num_tokens, hidden_size),
                    dtype=normed_src.dtype,
                    device=normed_src.device,
                )
            if has_quant:
                assert q_src is not None and sc_src is not None
                sc_total, sc_sizes = part.scale_sizes(hidden_size)
                q_full = torch.empty(
                    (part.num_tokens, hidden_size),
                    dtype=q_src.dtype,
                    device=q_src.device,
                )
                sc_full = torch.empty(
                    (sc_total,),
                    dtype=sc_src.dtype,
                    device=sc_src.device,
                )
            else:
                sc_sizes = None
            if db_both_src is not None:
                db_both_full = torch.empty(
                    (part.num_tokens, int(db_both_src.shape[1])),
                    dtype=db_both_src.dtype,
                    device=db_both_src.device,
                )

            if num_transfers > 1:
                pynccl.group_start()
            if normed_full is not None and normed_src is not None:
                _pynccl_all_gather_into(
                    pynccl, normed_full, normed_src, part.row_sizes
                )
            if q_full is not None and q_src is not None:
                _pynccl_all_gather_into(pynccl, q_full, q_src, part.row_sizes)
            if sc_full is not None and sc_src is not None:
                _pynccl_all_gather_into(pynccl, sc_full, sc_src, sc_sizes)
            if db_both_full is not None and db_both_src is not None:
                _pynccl_all_gather_into(
                    pynccl, db_both_full, db_both_src, part.row_sizes
                )
            if num_transfers > 1:
                pynccl.group_end()
        ev_done.record(comm_stream)

    return PendingWideGather(
        normed_full=normed_full,
        q_full=q_full,
        sc_full=sc_full,
        db_both_full=db_both_full,
        orig_dtype=orig_dtype,
        hidden_size=hidden_size,
        ev_done=ev_done,
    )


def _join_wide_read_gather_with_db(
    pending: PendingWideGather,
    part: SPPartition,
    main_stream: torch.cuda.Stream,
) -> tuple[torch.Tensor | None, torch.Tensor | QuantizedActivation, torch.Tensor | None]:
    main_stream.wait_event(pending.ev_done)
    if pending.normed_full is not None:
        pending.normed_full.record_stream(main_stream)
    if pending.q_full is not None and pending.sc_full is not None:
        pending.q_full.record_stream(main_stream)
        pending.sc_full.record_stream(main_stream)
        linear_full: torch.Tensor | QuantizedActivation = QuantizedActivation(
            data=pending.q_full,
            scale=pending.sc_full,
            orig_dtype=pending.orig_dtype,
            orig_shape=(part.num_tokens, pending.hidden_size),
            quant_key=kMxfp8Dynamic,
        )
    else:
        assert pending.normed_full is not None
        linear_full = pending.normed_full
    precomputed_db: torch.Tensor | None = None
    if pending.db_both_full is not None:
        pending.db_both_full.record_stream(main_stream)
        local_cols = int(pending.db_both_full.shape[1]) // 2
        c0 = part.rank * local_cols
        precomputed_db = pending.db_both_full[:, c0 : c0 + local_cols]
    return pending.normed_full, linear_full, precomputed_db


def _join_wide_read_gather(
    pending: PendingWideGather,
    num_tokens: int,
    main_stream: torch.cuda.Stream,
) -> WideReadResult:
    main_stream.wait_event(pending.ev_done)
    if pending.normed_full is not None:
        pending.normed_full.record_stream(main_stream)
    if pending.q_full is not None and pending.sc_full is not None:
        pending.q_full.record_stream(main_stream)
        pending.sc_full.record_stream(main_stream)
        linear_full: torch.Tensor | QuantizedActivation = QuantizedActivation(
            data=pending.q_full,
            scale=pending.sc_full,
            orig_dtype=pending.orig_dtype,
            orig_shape=(num_tokens, pending.hidden_size),
            quant_key=kMxfp8Dynamic,
        )
    else:
        assert pending.normed_full is not None
        linear_full = pending.normed_full
    return pending.normed_full, linear_full


def _launch_wide_read_peer_p2p(
    rt: SPPrefillCommRuntime,
    pynccl: Any,
    part: SPPartition,
    local_res: WideReadResult,
    main_stream: torch.cuda.Stream,
    ev_ready: torch.cuda.Event,
    ev_done: torch.cuda.Event,
) -> PendingWidePeerP2P:
    """Exchange only `ffn_peer` via full-duplex P2P while `main_stream` starts `Own_0`."""
    comm_stream = rt.comm_stream
    normed_local, linear_local = local_res
    has_quant = isinstance(linear_local, QuantizedActivation)
    has_normed = isinstance(normed_local, torch.Tensor) and not has_quant
    assert has_normed or has_quant, "FFN WideReadResult must carry normed or quantized input"

    normed_src: torch.Tensor | None = None
    q_src: torch.Tensor | None = None
    sc_src: torch.Tensor | None = None
    orig_dtype = torch.bfloat16
    hidden_size = 0

    if has_quant:
        assert isinstance(linear_local, QuantizedActivation)
        q_src = (
            linear_local.data
            if linear_local.data.is_contiguous()
            else linear_local.data.contiguous()
        )
        sc_src = (
            linear_local.scale
            if linear_local.scale.is_contiguous()
            else linear_local.scale.contiguous()
        )
        q_src.record_stream(comm_stream)
        sc_src.record_stream(comm_stream)
        orig_dtype = linear_local.orig_dtype
        hidden_size = int(q_src.shape[1])
    else:
        assert normed_local is not None
        normed_src = (
            normed_local if normed_local.is_contiguous() else normed_local.contiguous()
        )
        normed_src.record_stream(comm_stream)
        orig_dtype = normed_src.dtype
        hidden_size = int(normed_src.shape[1])

    ev_ready.record(main_stream)
    normed_peer: torch.Tensor | None = None
    q_peer: torch.Tensor | None = None
    sc_peer: torch.Tensor | None = None

    with torch.cuda.stream(comm_stream):
        comm_stream.wait_event(ev_ready)
        if _is_direct_mesh_backend(pynccl):
            if has_quant:
                assert q_src is not None and sc_src is not None
                groups = hidden_size // 32
                sc_peer_len = ((part.m_peer + 127) // 128) * 128 * groups
                sc_stride = part.m0 * groups
                if pynccl.can_p2p_exchange_many(
                    (q_src, sc_src), (part.m0, sc_stride)
                ):
                    (q_peer, sc_peer), wait_fn = pynccl.p2p_exchange_many_async(
                        (q_src, sc_src),
                        recv_rows=(part.m_peer, sc_peer_len),
                        stride_rows=(part.m0, sc_stride),
                        stream=comm_stream,
                    )
                    wait_fn(comm_stream)
                else:
                    q_full = torch.empty(
                        (part.num_tokens, hidden_size),
                        dtype=q_src.dtype,
                        device=q_src.device,
                    )
                    sc_total, sc_sz = part.scale_sizes(hidden_size)
                    sc_full = torch.empty(
                        (sc_total,), dtype=sc_src.dtype, device=sc_src.device
                    )
                    if part.row_sizes is None:
                        pynccl.all_gather_into(q_full, q_src, stream=comm_stream)
                    else:
                        pynccl.all_gatherv_into(
                            q_full, q_src, part.row_sizes, stream=comm_stream
                        )
                    if sc_sz is None:
                        pynccl.all_gather_into(sc_full, sc_src, stream=comm_stream)
                    else:
                        pynccl.all_gatherv_into(
                            sc_full, sc_src, sc_sz, stream=comm_stream
                        )
                    q_peer = q_full[part.p_start : part.p_end]
                    sc0 = part.m0 * groups
                    sc_peer = (
                        sc_full[sc0 : sc0 + sc_peer_len]
                        if part.rank == 0
                        else sc_full[:sc0]
                    )
            else:
                assert normed_src is not None
                if pynccl.can_p2p_exchange_many((normed_src,), (part.m0,)):
                    (normed_peer,), wait_fn = pynccl.p2p_exchange_many_async(
                        (normed_src,),
                        recv_rows=(part.m_peer,),
                        stride_rows=(part.m0,),
                        stream=comm_stream,
                    )
                    wait_fn(comm_stream)
                else:
                    n_full = torch.empty(
                        (part.num_tokens, hidden_size),
                        dtype=normed_src.dtype,
                        device=normed_src.device,
                    )
                    if part.row_sizes is None:
                        pynccl.all_gather_into(
                            n_full, normed_src, stream=comm_stream
                        )
                    else:
                        pynccl.all_gatherv_into(
                            n_full, normed_src, part.row_sizes, stream=comm_stream
                        )
                    normed_peer = n_full[part.p_start : part.p_end]
        elif has_quant:
            assert q_src is not None and sc_src is not None
            groups = hidden_size // 32
            sc_peer_len = ((part.m_peer + 127) // 128) * 128 * groups
            q_peer = torch.empty(
                (part.m_peer, hidden_size),
                dtype=q_src.dtype,
                device=q_src.device,
            )
            sc_peer = torch.empty(
                (sc_peer_len,),
                dtype=sc_src.dtype,
                device=sc_src.device,
            )
            pynccl.group_start()
            pynccl.send(q_src, part.peer)
            pynccl.recv(q_peer, part.peer)
            pynccl.send(sc_src, part.peer)
            pynccl.recv(sc_peer, part.peer)
            pynccl.group_end()
        else:
            assert normed_src is not None
            normed_peer = torch.empty(
                (part.m_peer, hidden_size),
                dtype=normed_src.dtype,
                device=normed_src.device,
            )
            pynccl.group_start()
            pynccl.send(normed_src, part.peer)
            pynccl.recv(normed_peer, part.peer)
            pynccl.group_end()
        ev_done.record(comm_stream)

    return PendingWidePeerP2P(
        own_res=local_res,
        normed_peer=normed_peer,
        q_peer=q_peer,
        sc_peer=sc_peer,
        orig_dtype=orig_dtype,
        hidden_size=hidden_size,
        ev_done=ev_done,
    )


def _join_wide_read_peer_p2p(
    pending: PendingWidePeerP2P,
    part: SPPartition,
    main_stream: torch.cuda.Stream,
) -> torch.Tensor | QuantizedActivation:
    main_stream.wait_event(pending.ev_done)
    if pending.q_peer is not None and pending.sc_peer is not None:
        pending.q_peer.record_stream(main_stream)
        pending.sc_peer.record_stream(main_stream)
        return QuantizedActivation(
            data=pending.q_peer,
            scale=pending.sc_peer,
            orig_dtype=pending.orig_dtype,
            orig_shape=(part.m_peer, pending.hidden_size),
            quant_key=kMxfp8Dynamic,
        )
    assert pending.normed_peer is not None
    pending.normed_peer.record_stream(main_stream)
    return pending.normed_peer


def _run_own_first_4slot_ffn(
    rt: SPPrefillCommRuntime,
    pynccl: Any,
    part: SPPartition,
    pending_peer_in: PendingWidePeerP2P,
    ffn_fn: Callable[[torch.Tensor | QuantizedActivation], torch.Tensor],
    main_stream: torch.cuda.Stream,
    *,
    slot1_prologue_fn: Callable[[], None] | None = None,
    post_own0_fn: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Wave 4E-2b: 4-Slot `M/4` 128-Aligned `Own_0 -> Peer_0 -> Peer_1 -> Own_1` FFN pipeline.

    - Slot 1: `comm_stream` P2P-exchanges `ffn_peer` (`792 B/tok`) while `main_stream`
      runs `slot1_prologue_fn` (MoE routed epilogue) + `FFN(Own_0)` (`h_own` rows).
    - Slot 2: `main_stream` joins `ffn_peer` and computes `FFN(Peer_0)` (`h_peer` rows).
    - Slot 3: `comm_stream` P2P-exchanges `Peer_0 -> recv_own_0` (`384 B/tok`) while
      `main_stream` computes `FFN(Peer_1)` (`m_peer - h_peer` rows).
    - Slot 4: `comm_stream` P2P-exchanges `Peer_1 -> recv_own_1` (`384 B/tok`) while
      `main_stream` computes `FFN(Own_1)` (`m_local - h_own` rows) + `Own_0 + recv_own_0`,
      then joins `recv_own_1` for `Own_1 + recv_own_1` (`0-ULP` commutative BF16 sum).
    """
    comm_stream = rt.comm_stream
    h_own = (part.m_local // 256) * 128
    h_peer = (part.m_peer // 256) * 128
    assert 128 <= h_own < part.m_local and 128 <= h_peer < part.m_peer, (
        part.m_local,
        part.m_peer,
        h_own,
        h_peer,
    )

    own_linear = pending_peer_in.own_res[1]

    # Slot 1: overlap P2P(ffn_peer) on comm_stream with FFN(Own_0) + post_own0_fn
    # so main_stream starts FFN(Own_0) immediately without stalling on routed RS.
    if slot1_prologue_fn is not None:
        slot1_prologue_fn()
    own_0 = ffn_fn(slice_quantized_activation_128(own_linear, 0, h_own))
    if post_own0_fn is not None:
        post_own0_fn()

    # Slot 2 & 3: join ffn_peer, compute FFN(Peer_0) directly into DirectMesh TX
    # when zero-copy reservation applies, and overlap RDMA(Peer_0 -> recv_own_0) with FFN(Peer_1).
    peer_linear = _join_wide_read_peer_p2p(pending_peer_in, part, main_stream)
    out_cols = int(own_0.shape[1])
    out_dtype = own_0.dtype
    s_rows_0 = max(h_own, h_peer)
    min_rows_0 = min(h_own, h_peer)
    own_1_rows = part.m_local - h_own
    peer_1_rows = part.m_peer - h_peer
    s_rows_1 = max(own_1_rows, peer_1_rows)
    min_rows_1 = min(own_1_rows, peer_1_rows)
    use_mesh = _is_direct_mesh_backend(pynccl)
    can_reserve_api = (
        spark_prefill_zerocopy_p2p_tx_enabled()
        and use_mesh
        and out_dtype == torch.bfloat16
        and hasattr(pynccl, "can_reserve_p2p_exchange")
        and hasattr(pynccl, "reserve_p2p_exchange_views")
        and hasattr(pynccl, "launch_reserved_p2p_exchange_async")
        and hasattr(ffn_fn, "can_write_output_into")
    )

    if (
        can_reserve_api
        and ffn_fn.can_write_output_into(min_rows_0)
        and pynccl.can_reserve_p2p_exchange((s_rows_0,), ((out_cols,),), (out_dtype,))
    ):
        (tx_0,), (recv_own_0,), segs_0 = pynccl.reserve_p2p_exchange_views(
            send_rows=(h_peer,),
            recv_rows=(h_own,),
            stride_rows=(s_rows_0,),
            row_tails=((out_cols,),),
            dtypes=(out_dtype,),
        )
        cast(Any, ffn_fn)(slice_quantized_activation_128(peer_linear, 0, h_peer), out=tx_0)
        rt.ev_p2p_ffn_ready.record(main_stream)
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(rt.ev_p2p_ffn_ready)
            wait_fn0 = pynccl.launch_reserved_p2p_exchange_async(
                segs_0, stream=comm_stream
            )
            wait_fn0(comm_stream)
            rt.ev_p2p_ffn_done.record(comm_stream)
    else:
        send_peer_0 = ffn_fn(slice_quantized_activation_128(peer_linear, 0, h_peer))
        if not send_peer_0.is_contiguous():
            send_peer_0 = send_peer_0.contiguous()
        send_peer_0.record_stream(comm_stream)
        rt.ev_p2p_ffn_ready.record(main_stream)
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(rt.ev_p2p_ffn_ready)
            if use_mesh and pynccl.can_p2p_exchange_many((send_peer_0,), (s_rows_0,)):
                (recv_own_0,), wait_fn0 = pynccl.p2p_exchange_many_async(
                    (send_peer_0,),
                    recv_rows=(h_own,),
                    stride_rows=(s_rows_0,),
                    stream=comm_stream,
                )
                wait_fn0(comm_stream)
            elif use_mesh:
                tmp0 = torch.empty(
                    (h_own + h_peer, out_cols),
                    dtype=send_peer_0.dtype,
                    device=send_peer_0.device,
                )
                sz0 = [h_peer, h_own] if part.rank == 0 else [h_own, h_peer]
                pynccl.all_gatherv_into(tmp0, send_peer_0, sz0, stream=comm_stream)
                recv_own_0 = tmp0[h_peer:] if part.rank == 0 else tmp0[:h_own]
            else:
                recv_own_0 = torch.empty(
                    (h_own, out_cols),
                    dtype=send_peer_0.dtype,
                    device=send_peer_0.device,
                )
                pynccl.group_start()
                pynccl.send(send_peer_0, part.peer)
                pynccl.recv(recv_own_0, part.peer)
                pynccl.group_end()
            rt.ev_p2p_ffn_done.record(comm_stream)

    # Slot 3 & 4: compute FFN(Peer_1) directly into DirectMesh TX when zero-copy
    # reservation applies, and overlap RDMA(Peer_1 -> recv_own_1) with FFN(Own_1).
    if (
        can_reserve_api
        and ffn_fn.can_write_output_into(min_rows_1)
        and pynccl.can_reserve_p2p_exchange((s_rows_1,), ((out_cols,),), (out_dtype,))
    ):
        (tx_1,), (recv_own_1,), segs_1 = pynccl.reserve_p2p_exchange_views(
            send_rows=(peer_1_rows,),
            recv_rows=(own_1_rows,),
            stride_rows=(s_rows_1,),
            row_tails=((out_cols,),),
            dtypes=(out_dtype,),
        )
        cast(Any, ffn_fn)(
            slice_quantized_activation_128(peer_linear, h_peer, part.m_peer), out=tx_1
        )
        rt.ev_p2p_ffn1_ready.record(main_stream)
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(rt.ev_p2p_ffn1_ready)
            wait_fn1 = pynccl.launch_reserved_p2p_exchange_async(
                segs_1, stream=comm_stream
            )
            wait_fn1(comm_stream)
            rt.ev_p2p_ffn1_done.record(comm_stream)
    else:
        send_peer_1 = ffn_fn(
            slice_quantized_activation_128(peer_linear, h_peer, part.m_peer)
        )
        if not send_peer_1.is_contiguous():
            send_peer_1 = send_peer_1.contiguous()
        send_peer_1.record_stream(comm_stream)
        rt.ev_p2p_ffn1_ready.record(main_stream)
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(rt.ev_p2p_ffn1_ready)
            if use_mesh and pynccl.can_p2p_exchange_many((send_peer_1,), (s_rows_1,)):
                (recv_own_1,), wait_fn1 = pynccl.p2p_exchange_many_async(
                    (send_peer_1,),
                    recv_rows=(own_1_rows,),
                    stride_rows=(s_rows_1,),
                    stream=comm_stream,
                )
                wait_fn1(comm_stream)
            elif use_mesh:
                tmp1 = torch.empty(
                    (own_1_rows + peer_1_rows, out_cols),
                    dtype=send_peer_1.dtype,
                    device=send_peer_1.device,
                )
                sz1 = (
                    [peer_1_rows, own_1_rows]
                    if part.rank == 0
                    else [own_1_rows, peer_1_rows]
                )
                pynccl.all_gatherv_into(tmp1, send_peer_1, sz1, stream=comm_stream)
                recv_own_1 = tmp1[peer_1_rows:] if part.rank == 0 else tmp1[:own_1_rows]
            else:
                recv_own_1 = torch.empty(
                    (own_1_rows, out_cols),
                    dtype=send_peer_1.dtype,
                    device=send_peer_1.device,
                )
                pynccl.group_start()
                pynccl.send(send_peer_1, part.peer)
                pynccl.recv(recv_own_1, part.peer)
                pynccl.group_end()
            rt.ev_p2p_ffn1_done.record(comm_stream)

    out_local = torch.empty(
        (part.m_local, out_cols),
        dtype=own_0.dtype,
        device=own_0.device,
    )
    own_1 = ffn_fn(slice_quantized_activation_128(own_linear, h_own, part.m_local))

    main_stream.wait_event(rt.ev_p2p_ffn_done)
    recv_own_0.record_stream(main_stream)
    if own_0.dtype == torch.bfloat16:
        s0_a, s1_a = (own_0, recv_own_0) if part.rank == 0 else (recv_own_0, own_0)
        sm121_tp2_rank_order_sum_bf16(s0_a, s1_a, out_local[:h_own])
    else:
        torch.add(own_0, recv_own_0, out=out_local[:h_own])

    main_stream.wait_event(rt.ev_p2p_ffn1_done)
    recv_own_1.record_stream(main_stream)
    if own_1.dtype == torch.bfloat16:
        s0_b, s1_b = (own_1, recv_own_1) if part.rank == 0 else (recv_own_1, own_1)
        sm121_tp2_rank_order_sum_bf16(s0_b, s1_b, out_local[h_own:])
    else:
        torch.add(own_1, recv_own_1, out=out_local[h_own:])
    return out_local


def _launch_routed_prologue_gather(
    rt: SPPrefillCommRuntime,
    pynccl: Any,
    part: SPPartition,
    mlp: MistralLatentMoE,
    shortcut_local: torch.Tensor,
    down_in_local: torch.Tensor | QuantizedActivation,
    main_stream: torch.cuda.Stream,
) -> PendingRoutedGather:
    comm_stream = rt.comm_stream
    router_logits_local, _ = mlp.gate(shortcut_local)
    routed_in_local, _ = mlp.routed_expert_down_proj(down_in_local)
    if not routed_in_local.is_contiguous():
        routed_in_local = routed_in_local.contiguous()
    routed_in_local.record_stream(comm_stream)

    if mlp.can_run_sp_local_routing():
        topk_w_local, topk_id_local = mlp.route_tokens_local(
            router_logits_local,
            part.r_start,
            part.r_end,
            part.num_tokens,
        )
        if not topk_w_local.is_contiguous():
            topk_w_local = topk_w_local.contiguous()
        if not topk_id_local.is_contiguous():
            topk_id_local = topk_id_local.contiguous()
        topk_w_local.record_stream(comm_stream)
        topk_id_local.record_stream(comm_stream)

        rt.ev_ag_routed_ready.record(main_stream)
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(rt.ev_ag_routed_ready)
            if _is_direct_mesh_backend(pynccl) and pynccl.can_allgather_many(
                (routed_in_local, topk_w_local, topk_id_local),
                padded_rows=(part.num_tokens, part.num_tokens, part.num_tokens),
                stride_rows=(part.m0, part.m0, part.m0),
            ):
                (routed_in_full, topk_w_full, topk_id_full), wait_fn = (
                    pynccl.allgather_many_async(
                        (routed_in_local, topk_w_local, topk_id_local),
                        out_rows=(part.num_tokens, part.num_tokens, part.num_tokens),
                        stride_rows=(part.m0, part.m0, part.m0),
                        stream=comm_stream,
                    )
                )
                wait_fn(comm_stream)
            elif _is_direct_mesh_backend(pynccl):
                routed_in_full = torch.empty(
                    (part.num_tokens, int(routed_in_local.shape[1])),
                    dtype=routed_in_local.dtype,
                    device=routed_in_local.device,
                )
                topk_w_full = torch.empty(
                    (part.num_tokens, int(topk_w_local.shape[1])),
                    dtype=topk_w_local.dtype,
                    device=topk_w_local.device,
                )
                topk_id_full = torch.empty(
                    (part.num_tokens, int(topk_id_local.shape[1])),
                    dtype=topk_id_local.dtype,
                    device=topk_id_local.device,
                )
                for dst_t, src_t in (
                    (routed_in_full, routed_in_local),
                    (topk_w_full, topk_w_local),
                    (topk_id_full, topk_id_local),
                ):
                    if part.row_sizes is None:
                        pynccl.all_gather_into(dst_t, src_t, stream=comm_stream)
                    else:
                        pynccl.all_gatherv_into(
                            dst_t, src_t, part.row_sizes, stream=comm_stream
                        )
            else:
                routed_in_full = torch.empty(
                    (part.num_tokens, int(routed_in_local.shape[1])),
                    dtype=routed_in_local.dtype,
                    device=routed_in_local.device,
                )
                topk_w_full = torch.empty(
                    (part.num_tokens, int(topk_w_local.shape[1])),
                    dtype=topk_w_local.dtype,
                    device=topk_w_local.device,
                )
                topk_id_full = torch.empty(
                    (part.num_tokens, int(topk_id_local.shape[1])),
                    dtype=topk_id_local.dtype,
                    device=topk_id_local.device,
                )
                pynccl.group_start()
                _pynccl_all_gather_into(
                    pynccl, routed_in_full, routed_in_local, part.row_sizes
                )
                _pynccl_all_gather_into(
                    pynccl, topk_w_full, topk_w_local, part.row_sizes
                )
                _pynccl_all_gather_into(
                    pynccl, topk_id_full, topk_id_local, part.row_sizes
                )
                pynccl.group_end()
            rt.ev_ag_routed_done.record(comm_stream)

        return PendingRoutedGather(
            routed_in_full=routed_in_full,
            aux0_full=topk_w_full,
            aux1_full=topk_id_full,
            precomputed_topk=True,
            ev_done=rt.ev_ag_routed_done,
        )

    if not router_logits_local.is_contiguous():
        router_logits_local = router_logits_local.contiguous()
    router_logits_local.record_stream(comm_stream)
    rt.ev_ag_routed_ready.record(main_stream)
    with torch.cuda.stream(comm_stream):
        comm_stream.wait_event(rt.ev_ag_routed_ready)
        if _is_direct_mesh_backend(pynccl) and pynccl.can_allgather_many(
            (routed_in_local, router_logits_local),
            padded_rows=(part.num_tokens, part.num_tokens),
            stride_rows=(part.m0, part.m0),
        ):
            (routed_in_full, logits_full), wait_fn = pynccl.allgather_many_async(
                (routed_in_local, router_logits_local),
                out_rows=(part.num_tokens, part.num_tokens),
                stride_rows=(part.m0, part.m0),
                stream=comm_stream,
            )
            wait_fn(comm_stream)
        elif _is_direct_mesh_backend(pynccl):
            routed_in_full = torch.empty(
                (part.num_tokens, int(routed_in_local.shape[1])),
                dtype=routed_in_local.dtype,
                device=routed_in_local.device,
            )
            logits_full = torch.empty(
                (part.num_tokens, int(router_logits_local.shape[1])),
                dtype=router_logits_local.dtype,
                device=router_logits_local.device,
            )
            for dst_t, src_t in (
                (routed_in_full, routed_in_local),
                (logits_full, router_logits_local),
            ):
                if part.row_sizes is None:
                    pynccl.all_gather_into(dst_t, src_t, stream=comm_stream)
                else:
                    pynccl.all_gatherv_into(
                        dst_t, src_t, part.row_sizes, stream=comm_stream
                    )
        else:
            routed_in_full = torch.empty(
                (part.num_tokens, int(routed_in_local.shape[1])),
                dtype=routed_in_local.dtype,
                device=routed_in_local.device,
            )
            logits_full = torch.empty(
                (part.num_tokens, int(router_logits_local.shape[1])),
                dtype=router_logits_local.dtype,
                device=router_logits_local.device,
            )
            pynccl.group_start()
            _pynccl_all_gather_into(
                pynccl, routed_in_full, routed_in_local, part.row_sizes
            )
            _pynccl_all_gather_into(
                pynccl, logits_full, router_logits_local, part.row_sizes
            )
            pynccl.group_end()
        rt.ev_ag_routed_done.record(comm_stream)

    return PendingRoutedGather(
        routed_in_full=routed_in_full,
        aux0_full=logits_full,
        aux1_full=None,
        precomputed_topk=False,
        ev_done=rt.ev_ag_routed_done,
    )


def _join_routed_and_execute(
    mlp: MistralLatentMoE,
    pending: PendingRoutedGather,
    main_stream: torch.cuda.Stream,
) -> torch.Tensor:
    main_stream.wait_event(pending.ev_done)
    pending.routed_in_full.record_stream(main_stream)
    pending.aux0_full.record_stream(main_stream)
    if pending.precomputed_topk:
        assert pending.aux1_full is not None
        pending.aux1_full.record_stream(main_stream)
        return mlp.apply_routed_experts_precomputed(
            pending.routed_in_full,
            pending.aux0_full,
            pending.aux1_full,
        )
    return mlp.experts(pending.routed_in_full, pending.aux0_full)


def _try_run_banded_routed_experts_and_rs(
    rt: SPPrefillCommRuntime,
    pynccl: Any,
    part: SPPartition,
    mlp: MistralLatentMoE,
    pending: PendingRoutedGather,
    main_stream: torch.cuda.Stream,
) -> PendingBandedRoutedRS | None:
    """Wave 5B: TMA 128x256 W1 + 3x256-col L2-ticket W2 overlapped with Zero-SM RDMA."""
    if not (
        pending.precomputed_topk
        and int(mlp.latent_size) == 768
        and spark_moe_tma_prefill_enabled()
        and spark_prefill_banded_moe_rs_enabled()
    ):
        return None
    expert_tensors = mlp.get_mxfp4_routed_expert_tensors()
    if expert_tensors is None:
        return None
    assert pending.aux1_full is not None
    w1, w1_scale, w2, w2_scale, clamp_scale = expert_tensors

    main_stream.wait_event(pending.ev_done)
    pending.routed_in_full.record_stream(main_stream)
    pending.aux0_full.record_stream(main_stream)
    pending.aux1_full.record_stream(main_stream)

    if not sm121_moe_banded_prep_w1(
        pending.routed_in_full,
        None,
        w1,
        w1_scale,
        w2,
        pending.aux0_full,
        pending.aux1_full,
        clamp_scale,
    ):
        return None

    comm_stream = rt.comm_stream
    dev = pending.routed_in_full.device
    use_mesh = _is_direct_mesh_backend(pynccl)
    can_reserve = (
        use_mesh
        and hasattr(pynccl, "can_reserve_p2p_exchange")
        and hasattr(pynccl, "reserve_p2p_exchange_views")
        and hasattr(pynccl, "launch_reserved_p2p_exchange_async")
        and pynccl.can_reserve_p2p_exchange(
            (part.m0,), ((256,),), (torch.bfloat16,)
        )
    )

    own_list: list[torch.Tensor] = []
    recv_list: list[torch.Tensor] = []
    for b_idx in range(3):
        own_b = torch.empty((part.m_local, 256), dtype=torch.bfloat16, device=dev)
        ev_rdy = rt.ev_rs_routed_b_ready[b_idx]
        ev_dn = rt.ev_rs_routed_b_done[b_idx]
        if can_reserve:
            (tx_b,), (rx_b,), segs_b = pynccl.reserve_p2p_exchange_views(
                send_rows=(part.m_peer,),
                recv_rows=(part.m_local,),
                stride_rows=(part.m0,),
                row_tails=((256,),),
                dtypes=(torch.bfloat16,),
            )
            sm121_moe_banded_w2(
                own_b,
                tx_b,
                w2_scale,
                b_idx,
                part.r_start,
                part.r_end,
                part.p_start,
                part.p_end,
            )
            ev_rdy.record(main_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev_rdy)
                wait_fn = pynccl.launch_reserved_p2p_exchange_async(
                    segs_b, stream=comm_stream
                )
                wait_fn(comm_stream)
                ev_dn.record(comm_stream)
        else:
            peer_b = torch.empty((part.m_peer, 256), dtype=torch.bfloat16, device=dev)
            sm121_moe_banded_w2(
                own_b,
                peer_b,
                w2_scale,
                b_idx,
                part.r_start,
                part.r_end,
                part.p_start,
                part.p_end,
            )
            peer_b.record_stream(comm_stream)
            ev_rdy.record(main_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev_rdy)
                if use_mesh and pynccl.can_p2p_exchange_many((peer_b,), (part.m0,)):
                    (rx_b,), wait_fn = pynccl.p2p_exchange_many_async(
                        (peer_b,),
                        recv_rows=(part.m_local,),
                        stride_rows=(part.m0,),
                        stream=comm_stream,
                    )
                    wait_fn(comm_stream)
                elif use_mesh:
                    tmp_b = torch.empty(
                        (part.num_tokens, 256), dtype=torch.bfloat16, device=dev
                    )
                    sz = (
                        [part.m_peer, part.m_local]
                        if part.rank == 0
                        else [part.m_local, part.m_peer]
                    )
                    pynccl.all_gatherv_into(tmp_b, peer_b, sz, stream=comm_stream)
                    rx_b = (
                        tmp_b[part.m_peer :]
                        if part.rank == 0
                        else tmp_b[: part.m_local]
                    )
                else:
                    rx_b = torch.empty(
                        (part.m_local, 256), dtype=torch.bfloat16, device=dev
                    )
                    pynccl.group_start()
                    pynccl.send(peer_b, part.peer)
                    pynccl.recv(rx_b, part.peer)
                    pynccl.group_end()
                ev_dn.record(comm_stream)
        own_list.append(own_b)
        recv_list.append(rx_b)

    return PendingBandedRoutedRS(
        own_bands=(own_list[0], own_list[1], own_list[2]),
        recv_bands=(recv_list[0], recv_list[1], recv_list[2]),
        rank=part.rank,
        ev_dones=rt.ev_rs_routed_b_done,
    )


def _join_banded_routed_and_norm(
    pending: PendingBandedRoutedRS,
    mlp: MistralLatentMoE,
    main_stream: torch.cuda.Stream,
) -> torch.Tensor:
    for ev_dn, rx_b in zip(pending.ev_dones, pending.recv_bands):
        main_stream.wait_event(ev_dn)
        rx_b.record_stream(main_stream)
    s0_bands, s1_bands = (
        (pending.own_bands, pending.recv_bands)
        if pending.rank == 0
        else (pending.recv_bands, pending.own_bands)
    )
    norm_w = getattr(mlp.routed_expert_norm, "weight", None)
    eps = float(
        getattr(
            mlp.routed_expert_norm,
            "variance_epsilon",
            getattr(mlp.routed_expert_norm, "eps", 1e-5),
        )
    )
    if isinstance(norm_w, torch.Tensor) and norm_w.dtype == torch.bfloat16:
        return sm121_tp2_3band_sum_rmsnorm_bf16(s0_bands, s1_bands, norm_w, eps)
    r_red = torch.empty(
        (int(pending.own_bands[0].shape[0]), 768),
        dtype=torch.bfloat16,
        device=pending.own_bands[0].device,
    )
    for b_idx in range(3):
        c0 = b_idx * 256
        sm121_tp2_rank_order_sum_bf16(
            s0_bands[b_idx], s1_bands[b_idx], r_red[:, c0 : c0 + 256]
        )
    return mlp.routed_expert_norm(r_red)


def _launch_reduce_scatter(
    rt: SPPrefillCommRuntime,
    pynccl: Any,
    part: SPPartition,
    full_tensor: torch.Tensor,
    main_stream: torch.cuda.Stream,
    ev_ready: torch.cuda.Event,
    ev_done: torch.cuda.Event,
) -> PendingReduceScatter:
    comm_stream = rt.comm_stream
    src = full_tensor if full_tensor.is_contiguous() else full_tensor.contiguous()
    if _is_direct_mesh_backend(pynccl):
        own_slice = src[part.r_start : part.r_end]
        peer_slice = src[part.p_start : part.p_end]
        peer_slice.record_stream(comm_stream)
        ev_ready.record(main_stream)
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(ev_ready)
            if pynccl.can_p2p_exchange_many((peer_slice,), (part.m0,)):
                (peer_recv_view,), wait_fn = pynccl.p2p_exchange_many_async(
                    (peer_slice,),
                    recv_rows=(part.m_local,),
                    stride_rows=(part.m0,),
                    stream=comm_stream,
                )
                wait_fn(comm_stream)
                ev_done.record(comm_stream)
                return PendingReduceScatter(
                    local_out=None,
                    own_slice=own_slice,
                    peer_recv_view=peer_recv_view,
                    rank=part.rank,
                    ev_done=ev_done,
                )
            local_out = torch.empty(
                (part.m_local, int(src.shape[1])),
                dtype=src.dtype,
                device=src.device,
            )
            if part.row_sizes is None:
                pynccl.reduce_scatter_into(local_out, src, dim=0, stream=comm_stream)
            else:
                pynccl.reduce_scatterv_into(
                    local_out, src, part.row_sizes, dim=0, stream=comm_stream
                )
            ev_done.record(comm_stream)
        return PendingReduceScatter(
            local_out=local_out,
            own_slice=None,
            peer_recv_view=None,
            rank=part.rank,
            ev_done=ev_done,
        )

    src.record_stream(comm_stream)
    ev_ready.record(main_stream)
    with torch.cuda.stream(comm_stream):
        comm_stream.wait_event(ev_ready)
        local_out = torch.empty(
            (part.m_local, int(src.shape[1])),
            dtype=src.dtype,
            device=src.device,
        )
        _pynccl_reduce_scatter_into(pynccl, local_out, src, part.row_sizes)
        ev_done.record(comm_stream)
    return PendingReduceScatter(
        local_out=local_out,
        own_slice=None,
        peer_recv_view=None,
        rank=part.rank,
        ev_done=ev_done,
    )


def _join_reduce_scatter(
    pending: PendingReduceScatter,
    main_stream: torch.cuda.Stream,
) -> torch.Tensor:
    main_stream.wait_event(pending.ev_done)
    if pending.local_out is not None:
        pending.local_out.record_stream(main_stream)
        return pending.local_out
    assert pending.own_slice is not None and pending.peer_recv_view is not None
    pending.peer_recv_view.record_stream(main_stream)
    if pending.own_slice.dtype == torch.bfloat16:
        s0, s1 = (
            (pending.own_slice, pending.peer_recv_view)
            if pending.rank == 0
            else (pending.peer_recv_view, pending.own_slice)
        )
        return sm121_tp2_rank_order_sum_bf16(s0, s1)
    return pending.own_slice + pending.peer_recv_view


def _launch_peer_first_p2p_reduce_scatter(
    rt: SPPrefillCommRuntime,
    pynccl: Any,
    part: SPPartition,
    compute_slice_fn: Callable[[int, int], torch.Tensor],
    main_stream: torch.cuda.Stream,
    ev_ready: torch.cuda.Event,
    ev_done: torch.cuda.Event,
    *,
    compute_slice_into_fn: Callable[[int, int, torch.Tensor], torch.Tensor] | None = None,
    out_cols: int | None = None,
) -> PendingReduceScatter:
    """Compute peer slice first (zero-copy into DirectMesh TX when available) and launch RS."""
    comm_stream = rt.comm_stream
    use_mesh = _is_direct_mesh_backend(pynccl)
    if (
        spark_prefill_zerocopy_p2p_tx_enabled()
        and compute_slice_into_fn is not None
        and out_cols is not None
        and use_mesh
        and hasattr(pynccl, "can_reserve_p2p_exchange")
        and hasattr(pynccl, "reserve_p2p_exchange_views")
        and hasattr(pynccl, "launch_reserved_p2p_exchange_async")
        and pynccl.can_reserve_p2p_exchange(
            (part.m0,), ((int(out_cols),),), (torch.bfloat16,)
        )
    ):
        (tx_peer,), (recv_own,), segs = pynccl.reserve_p2p_exchange_views(
            send_rows=(part.m_peer,),
            recv_rows=(part.m_local,),
            stride_rows=(part.m0,),
            row_tails=((int(out_cols),),),
            dtypes=(torch.bfloat16,),
        )
        compute_slice_into_fn(part.p_start, part.p_end, tx_peer)
        ev_ready.record(main_stream)
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(ev_ready)
            wait_fn = pynccl.launch_reserved_p2p_exchange_async(
                segs, stream=comm_stream
            )
            wait_fn(comm_stream)
            ev_done.record(comm_stream)
    else:
        send_peer = compute_slice_fn(part.p_start, part.p_end)
        if not send_peer.is_contiguous():
            send_peer = send_peer.contiguous()
        send_peer.record_stream(comm_stream)
        ev_ready.record(main_stream)

        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(ev_ready)
            if use_mesh and pynccl.can_p2p_exchange_many((send_peer,), (part.m0,)):
                (recv_own,), wait_fn = pynccl.p2p_exchange_many_async(
                    (send_peer,),
                    recv_rows=(part.m_local,),
                    stride_rows=(part.m0,),
                    stream=comm_stream,
                )
                wait_fn(comm_stream)
            elif use_mesh:
                cols = int(send_peer.shape[1])
                tmp = torch.empty(
                    (part.num_tokens, cols),
                    dtype=send_peer.dtype,
                    device=send_peer.device,
                )
                sz = (
                    [part.m_peer, part.m_local]
                    if part.rank == 0
                    else [part.m_local, part.m_peer]
                )
                pynccl.all_gatherv_into(tmp, send_peer, sz, stream=comm_stream)
                recv_own = tmp[part.m_peer :] if part.rank == 0 else tmp[: part.m_local]
            else:
                recv_own = torch.empty(
                    (part.m_local, int(send_peer.shape[1])),
                    dtype=send_peer.dtype,
                    device=send_peer.device,
                )
                pynccl.group_start()
                pynccl.send(send_peer, part.peer)
                pynccl.recv(recv_own, part.peer)
                pynccl.group_end()
            ev_done.record(comm_stream)

    own_part = compute_slice_fn(part.r_start, part.r_end)
    return PendingReduceScatter(
        local_out=None,
        own_slice=own_part,
        peer_recv_view=recv_own,
        rank=part.rank,
        ev_done=ev_done,
    )


def _run_peer_first_p2p_reduce_scatter(
    rt: SPPrefillCommRuntime,
    pynccl: Any,
    part: SPPartition,
    compute_slice_fn: Callable[[int, int], torch.Tensor],
    main_stream: torch.cuda.Stream,
    ev_ready: torch.cuda.Event,
    ev_done: torch.cuda.Event,
    *,
    compute_slice_into_fn: Callable[[int, int, torch.Tensor], torch.Tensor] | None = None,
    out_cols: int | None = None,
) -> torch.Tensor:
    """Compute peer slice first, overlap full-duplex P2P exchange with local slice."""
    pending = _launch_peer_first_p2p_reduce_scatter(
        rt,
        pynccl,
        part,
        compute_slice_fn,
        main_stream,
        ev_ready,
        ev_done,
        compute_slice_into_fn=compute_slice_into_fn,
        out_cols=out_cols,
    )
    return _join_reduce_scatter(pending, main_stream)


def _build_sp_residual_streams_from_input_ids(
    rt: SPPrefillCommRuntime,
    comm: Any,
    part: SPPartition,
    model: MistralLarge5Model,
    input_ids: torch.Tensor,
    main_stream: torch.cuda.Stream,
) -> torch.Tensor:
    """4-band pipelined Zero-SM embed_tokens ReduceScatter -> 3-stream WideResidual."""
    comm_stream = rt.comm_stream
    embed = model.embed_tokens
    si = embed.shard_indices
    weight = embed.weight
    vocab_start = int(si.org_vocab_start_index)
    vocab_end = int(si.org_vocab_end_index)
    hidden_size = int(weight.shape[1])
    n_streams = int(model.num_residual_streams)
    ids_1d = input_ids.reshape(-1)
    if not ids_1d.is_contiguous():
        ids_1d = ids_1d.contiguous()

    residual_streams = torch.empty(
        (part.m_local, n_streams * hidden_size),
        dtype=torch.bfloat16,
        device=ids_1d.device,
    )

    num_bands = 4 if (part.m0 >= 512 and part.m1 >= 128) else 1
    step0 = max(128, ((part.m0 + num_bands - 1) // num_bands + 127) // 128 * 128)
    step1 = max(32, ((part.m1 + num_bands - 1) // num_bands + 31) // 32 * 32)
    bands: list[tuple[int, int, int, int]] = []
    for b in range(num_bands):
        a0 = min(part.m0, b * step0)
        a1 = part.m0 if b == num_bands - 1 else min(part.m0, (b + 1) * step0)
        c0 = min(part.m1, b * step1)
        c1 = part.m1 if b == num_bands - 1 else min(part.m1, (b + 1) * step1)
        if (a1 - a0) > 0 or (c1 - c0) > 0:
            bands.append((a0, a1, c0, c1))

    max_own_b = max((a1 - a0) if part.rank == 0 else (c1 - c0) for a0, a1, c0, c1 in bands)
    max_peer_b = max((c1 - c0) if part.rank == 0 else (a1 - a0) for a0, a1, c0, c1 in bands)
    own_buf = torch.empty(
        (max(1, max_own_b), hidden_size), dtype=torch.bfloat16, device=ids_1d.device
    )
    peer_bufs = (
        torch.empty(
            (max(1, max_peer_b), hidden_size), dtype=torch.bfloat16, device=ids_1d.device
        ),
        torch.empty(
            (max(1, max_peer_b), hidden_size), dtype=torch.bfloat16, device=ids_1d.device
        ),
    )
    ev_tx = (rt.ev_p2p_ffn_ready, rt.ev_p2p_ffn1_ready)
    ev_rx = (rt.ev_p2p_ffn_done, rt.ev_p2p_ffn1_done)
    use_mesh = _is_direct_mesh_backend(comm)

    for b_idx, (a0, a1, c0, c1) in enumerate(bands):
        len0 = a1 - a0
        len1 = c1 - c0
        s_rows = max(len0, len1, 1)
        if part.rank == 0:
            own_off, own_len = a0, len0
            own_ids = ids_1d[a0:a1]
            peer_len = len1
            peer_ids = ids_1d[part.m0 + c0 : part.m0 + c1]
        else:
            own_off, own_len = c0, len1
            own_ids = ids_1d[part.m0 + c0 : part.m0 + c1]
            peer_len = len0
            peer_ids = ids_1d[a0:a1]

        p_buf = peer_bufs[b_idx & 1][:peer_len]
        if peer_len > 0:
            sm121_vocab_embed_masked_bf16(
                peer_ids, weight, p_buf, vocab_start, vocab_end, peer_len
            )
        p_buf.record_stream(comm_stream)
        ev_rdy = ev_tx[b_idx & 1]
        ev_dn = ev_rx[b_idx & 1]
        ev_rdy.record(main_stream)

        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(ev_rdy)
            if use_mesh and comm.can_p2p_exchange_many((p_buf,), (s_rows,)):
                (recv_b,), wait_fn = comm.p2p_exchange_many_async(
                    (p_buf,),
                    recv_rows=(own_len,),
                    stride_rows=(s_rows,),
                    stream=comm_stream,
                )
                wait_fn(comm_stream)
            elif use_mesh:
                tmp = torch.empty(
                    (peer_len + own_len, hidden_size),
                    dtype=torch.bfloat16,
                    device=ids_1d.device,
                )
                sz = [peer_len, own_len] if part.rank == 0 else [own_len, peer_len]
                comm.all_gatherv_into(tmp, p_buf, sz, stream=comm_stream)
                recv_b = tmp[peer_len:] if part.rank == 0 else tmp[:own_len]
            else:
                recv_b = torch.empty(
                    (own_len, hidden_size),
                    dtype=torch.bfloat16,
                    device=ids_1d.device,
                )
                comm.group_start()
                if peer_len > 0:
                    comm.send(p_buf, part.peer)
                if own_len > 0:
                    comm.recv(recv_b, part.peer)
                comm.group_end()
            ev_dn.record(comm_stream)

        if own_len > 0:
            o_buf = own_buf[:own_len]
            sm121_vocab_embed_masked_bf16(
                own_ids, weight, o_buf, vocab_start, vocab_end, own_len
            )
            main_stream.wait_event(ev_dn)
            recv_b.record_stream(main_stream)
            s0, s1 = (o_buf, recv_b) if part.rank == 0 else (recv_b, o_buf)
            if n_streams == 3:
                sm121_tp2_rank_order_sum_bf16(
                    s0,
                    s1,
                    residual_streams[own_off : own_off + own_len],
                    repeat_streams=3,
                )
            else:
                summed = sm121_tp2_rank_order_sum_bf16(s0, s1)
                residual_streams[own_off : own_off + own_len].copy_(
                    summed.repeat(1, n_streams)
                )
        else:
            main_stream.wait_event(ev_dn)

    return residual_streams


def _resolve_gdp_hidden_carrier(
    num_tokens: int,
    normed_full: torch.Tensor | None,
    linear_full: torch.Tensor | QuantizedActivation,
    precomputed_decay_beta: torch.Tensor | None,
) -> torch.Tensor:
    if normed_full is not None:
        return normed_full
    assert precomputed_decay_beta is not None
    if isinstance(linear_full, QuantizedActivation):
        return torch.empty(
            (num_tokens, 0),
            dtype=linear_full.orig_dtype,
            device=linear_full.data.device,
        )
    return linear_full


def _run_mixer_full(
    layer: MistralLarge5DecoderLayer,
    positions: torch.Tensor,
    normed_full: torch.Tensor | None,
    linear_full: torch.Tensor | QuantizedActivation,
    precomputed_decay_beta: torch.Tensor | None = None,
) -> torch.Tensor:
    if isinstance(layer.self_attn, MistralGDPAttention):
        hs = _resolve_gdp_hidden_carrier(
            int(positions.shape[-1]),
            normed_full,
            linear_full,
            precomputed_decay_beta,
        )
        return layer.self_attn(
            positions,
            hs,
            qkv_gate_input=linear_full,
            precomputed_decay_beta=precomputed_decay_beta,
        )
    return layer.self_attn(
        linear_full,
        normed_hidden_states=normed_full,
    )


def _launch_mixer_peer_first_rs(
    rt: SPPrefillCommRuntime,
    pynccl: Any,
    part: SPPartition,
    layer: MistralLarge5DecoderLayer,
    positions: torch.Tensor,
    normed_full: torch.Tensor | None,
    linear_full: torch.Tensor | QuantizedActivation,
    main_stream: torch.cuda.Stream,
    ev_ready: torch.cuda.Event,
    ev_done: torch.cuda.Event,
    precomputed_decay_beta: torch.Tensor | None = None,
) -> PendingReduceScatter:
    min_rows = min(part.m_local, part.m_peer)
    if isinstance(layer.self_attn, MistralGDPAttention):
        gdp_attn = layer.self_attn
        hs = _resolve_gdp_hidden_carrier(
            part.num_tokens,
            normed_full,
            linear_full,
            precomputed_decay_beta,
        )
        core_out, gate = gdp_attn.forward_pre_oproj(
            positions,
            hs,
            qkv_gate_input=linear_full,
            precomputed_decay_beta=precomputed_decay_beta,
        )
        can_zc = gdp_attn.can_write_oproj_into(min_rows)
        return _launch_peer_first_p2p_reduce_scatter(
            rt,
            pynccl,
            part,
            lambda s, e: gdp_attn.apply_oproj_slice(core_out, gate, s, e),
            main_stream,
            ev_ready,
            ev_done,
            compute_slice_into_fn=(
                (lambda s, e, dst: gdp_attn.apply_oproj_slice(core_out, gate, s, e, out=dst))
                if can_zc
                else None
            ),
            out_cols=gdp_attn.oproj_output_cols() if can_zc else None,
        )

    dsa_attn = cast(MistralSparseMQAAttention, layer.self_attn)
    attn_out = dsa_attn.forward_pre_oproj(
        linear_full,
        normed_hidden_states=normed_full,
    )
    can_zc = dsa_attn.can_write_oproj_into(min_rows)
    return _launch_peer_first_p2p_reduce_scatter(
        rt,
        pynccl,
        part,
        lambda s, e: dsa_attn.apply_oproj_slice(attn_out, s, e),
        main_stream,
        ev_ready,
        ev_done,
        compute_slice_into_fn=(
            (lambda s, e, dst: dsa_attn.apply_oproj_slice(attn_out, s, e, out=dst))
            if can_zc
            else None
        ),
        out_cols=dsa_attn.oproj_output_cols() if can_zc else None,
    )


def _run_mixer_peer_first(
    rt: SPPrefillCommRuntime,
    pynccl: Any,
    part: SPPartition,
    layer: MistralLarge5DecoderLayer,
    positions: torch.Tensor,
    normed_full: torch.Tensor | None,
    linear_full: torch.Tensor | QuantizedActivation,
    main_stream: torch.cuda.Stream,
    precomputed_decay_beta: torch.Tensor | None = None,
) -> torch.Tensor:
    pending = _launch_mixer_peer_first_rs(
        rt,
        pynccl,
        part,
        layer,
        positions,
        normed_full,
        linear_full,
        main_stream,
        rt.ev_p2p_mixer_ready,
        rt.ev_p2p_mixer_done,
        precomputed_decay_beta=precomputed_decay_beta,
    )
    return _join_reduce_scatter(pending, main_stream)


def forward_sp_prefill_overlap(
    model: MistralLarge5Model,
    positions: torch.Tensor,
    hidden_states: torch.Tensor | None,
    *,
    input_ids: torch.Tensor | None = None,
    override_comm: tuple[Any, int, int] | None = None,
) -> torch.Tensor:
    """Execute 40-block ML5 prefill with M/2 SP WideResidual + full RoCE overlap."""
    rt = model._sp_prefill_runtime
    assert rt is not None
    comm_info = _resolve_tp2_pynccl(override_comm)
    assert comm_info is not None
    pynccl, rank, world_size = comm_info

    num_tokens = int(positions.shape[-1])
    part = build_sp_partition(num_tokens, rank, world_size)
    main_stream = torch.cuda.current_stream()

    use_peer_first_ffn = _env_enabled("SPARK_M5_PREFILL_PEER_FIRST_FFN", "1")
    use_own_first_ffn = (
        use_peer_first_ffn
        and _env_enabled("SPARK_M5_PREFILL_OWN_FIRST_FFN", "1")
        and part.m0 >= 256
        and part.m1 >= 256
    )
    use_peer_first_mixer = _env_enabled("SPARK_M5_PREFILL_PEER_FIRST_MIXER", "1")
    use_moe_peer_first_mixer = (
        use_peer_first_mixer and spark_prefill_moe_peer_first_mixer_enabled()
    )
    use_zerocopy_p2p_tx = spark_prefill_zerocopy_p2p_tx_enabled()
    use_local_gdp_db = _env_enabled("SPARK_M5_PREFILL_LOCAL_GDP_DECAY_BETA", "1")

    comm_backend_name = "Zero-SM DirectMesh" if _is_direct_mesh_backend(pynccl) else "PyNCCL"
    use_embed_rs = (
        hidden_states is None
        and input_ids is not None
        and can_run_sp_embed_reduce_scatter(model)
    )
    use_banded_moe_rs = (
        spark_moe_tma_prefill_enabled() and spark_prefill_banded_moe_rs_enabled()
    )
    logger.info_once(
        "ML5 Wave 5C TP=2 M/2 SP WideResidual + 40-block %s overlap active "
        "(min_tokens=%d, first_batch=%d, m0=%d, m1=%d, embed_rs=%s, "
        "banded_tma_moe_rs=%s, own_first_4slot_ffn=%s, local_gdp_db=%s, "
        "peer_first_mixer=%s, moe_peer_first_mixer=%s, zerocopy_p2p_tx=%s).",
        comm_backend_name,
        model._prefill_comm_min_tokens,
        num_tokens,
        part.m0,
        part.m1,
        use_embed_rs,
        use_banded_moe_rs,
        use_own_first_ffn,
        use_local_gdp_db,
        use_peer_first_mixer,
        use_moe_peer_first_mixer,
        use_zerocopy_p2p_tx,
    )

    # Materialize only this rank's M/2 wide-residual streams (`[m_local, 9216]`).
    if use_embed_rs:
        assert input_ids is not None
        residual_streams = _build_sp_residual_streams_from_input_ids(
            rt, pynccl, part, model, input_ids, main_stream
        )
    else:
        if hidden_states is None:
            assert input_ids is not None
            hidden_states = model.embed_input_ids(input_ids)
        local_hidden = hidden_states[part.r_start : part.r_end]
        if not local_hidden.is_contiguous():
            local_hidden = local_hidden.contiguous()
        residual_streams = local_hidden.repeat(1, model.num_residual_streams)

    layers: list[MistralLarge5DecoderLayer] = [
        cast("MistralLarge5DecoderLayer", model.layers[idx])
        for idx in range(model.start_layer, model.end_layer)
    ]
    saved_flags: list[tuple[MistralLarge5DecoderLayer, bool, bool | None, bool | None]] = []
    for layer in layers:
        orig_o = layer.self_attn.o_proj.reduce_results
        layer.self_attn.o_proj.reduce_results = False
        if isinstance(layer.mlp, MistralLatentMoE):
            orig_moe = layer.mlp.experts.moe_config.skip_final_all_reduce
            orig_w2 = layer.mlp.shared_experts.w2.reduce_results
            layer.mlp.experts.moe_config.skip_final_all_reduce = True
            layer.mlp.shared_experts.w2.reduce_results = False
        elif isinstance(layer.mlp, ClampedReLU2FeedForward):
            orig_moe = None
            orig_w2 = layer.mlp.w2.reduce_results
            layer.mlp.w2.reduce_results = False
        else:
            orig_moe = None
            orig_w2 = None
        saved_flags.append((layer, orig_o, orig_moe, orig_w2))

    def _gdp_db_weight_for(
        target_layer: MistralLarge5DecoderLayer,
        mixer_res: WideReadResult,
    ) -> torch.Tensor | None:
        if (
            use_local_gdp_db
            and isinstance(target_layer.self_attn, MistralGDPAttention)
            and isinstance(mixer_res[1], QuantizedActivation)
        ):
            return target_layer.self_attn.ensure_tp2_full_decay_beta_weight(pynccl)
        return None

    try:
        # Lazily populate Track B `[96, 3072]` GDP `w_decay_beta` caches on `main_stream`
        # before any asynchronous `comm_stream` collectives are in flight.
        if use_local_gdp_db:
            for lyr in layers:
                if isinstance(lyr.self_attn, MistralGDPAttention):
                    cached = getattr(lyr.self_attn, "_tp2_full_decay_beta_weight", None)
                    if cached is None:
                        lyr.self_attn.ensure_tp2_full_decay_beta_weight(pynccl)

        _, local_block_input = wide_reads(residual_streams, layers[0].input_reads())
        pending_mixer_gather = _launch_wide_read_gather(
            rt,
            pynccl,
            part,
            local_block_input[0],
            main_stream,
            rt.ev_ag_mixer_ready,
            rt.ev_ag_mixer_done,
            gdp_full_db_weight=_gdp_db_weight_for(layers[0], local_block_input[0]),
        )

        num_layers = len(layers)
        for rel_idx, layer in enumerate(layers):
            is_last_layer = rel_idx == (num_layers - 1)
            assert layer.next_wide_reads is not None

            if isinstance(layer.mlp, MistralLatentMoE):
                mlp = layer.mlp
                shortcut_local, down_in_local = local_block_input[1]
                assert shortcut_local is not None

                # Stage 1: Local M/2 MoE prologue on main_stream || AllGather(mixer_in)
                # on comm_stream, then launch AllGather(routed_in + topk) on comm_stream.
                pending_routed_gather = _launch_routed_prologue_gather(
                    rt,
                    pynccl,
                    part,
                    mlp,
                    shortcut_local,
                    down_in_local,
                    main_stream,
                )

                # Stage 2: Mixer compute on main_stream || AllGather(routed_in + topk)
                # on comm_stream, then launch ReduceScatter(mixer_partial) on comm_stream.
                normed_full, linear_full, pre_db = _join_wide_read_gather_with_db(
                    pending_mixer_gather,
                    part,
                    main_stream,
                )
                if use_moe_peer_first_mixer:
                    pending_mixer_rs = _launch_mixer_peer_first_rs(
                        rt,
                        pynccl,
                        part,
                        layer,
                        positions,
                        normed_full,
                        linear_full,
                        main_stream,
                        rt.ev_rs_mixer_ready,
                        rt.ev_rs_mixer_done,
                        precomputed_decay_beta=pre_db,
                    )
                else:
                    mixer_partial = _run_mixer_full(
                        layer,
                        positions,
                        normed_full,
                        linear_full,
                        precomputed_decay_beta=pre_db,
                    )
                    pending_mixer_rs = _launch_reduce_scatter(
                        rt,
                        pynccl,
                        part,
                        mixer_partial,
                        main_stream,
                        rt.ev_rs_mixer_ready,
                        rt.ev_rs_mixer_done,
                    )

                # Stage 3: Wave 5B TMA 128x256 W1 + 3-band L2-ticket W2 pipelined with
                # Zero-Copy DirectMesh RDMA (or Wave 5A single-tensor ReduceScatter fallback).
                pending_banded_rs = _try_run_banded_routed_experts_and_rs(
                    rt,
                    pynccl,
                    part,
                    mlp,
                    pending_routed_gather,
                    main_stream,
                )
                pending_routed_rs: PendingReduceScatter | None = None
                if pending_banded_rs is None:
                    routed_partial = _join_routed_and_execute(
                        mlp,
                        pending_routed_gather,
                        main_stream,
                    )
                    pending_routed_rs = _launch_reduce_scatter(
                        rt,
                        pynccl,
                        part,
                        routed_partial,
                        main_stream,
                        rt.ev_rs_routed_ready,
                        rt.ev_rs_routed_done,
                    )

                # Stage 4 & 5: Local M/2 attention_wide_residual || Band-2 RDMA
                # -> 4-Slot Own-First zero-bubble FFN pipeline (FFN(Own_0) starts immediately,
                # overlapping routed epilogue behind P2P(ffn_peer) via post_own0_fn).
                mixer_reduced_local = _join_reduce_scatter(pending_mixer_rs, main_stream)
                assert layer.ffn_wide_residual is not None
                assert layer.post_attention_layernorm is not None
                ffn_read = WideRead(
                    layer.ffn_wide_residual,
                    layer.post_attention_layernorm,
                    mlp.shared_experts.w1,
                    store_normed=False,
                )
                residual_streams, (ffn_local_res,) = (
                    layer.attention_wide_residual.write_and_read(
                        residual_streams,
                        mixer_reduced_local,
                        None,
                        (ffn_read,),
                        reduce_update=False,
                    )
                )

                if use_own_first_ffn:
                    pending_ffn_peer = _launch_wide_read_peer_p2p(
                        rt,
                        pynccl,
                        part,
                        ffn_local_res,
                        main_stream,
                        rt.ev_ag_ffn_ready,
                        rt.ev_ag_ffn_done,
                    )
                    routed_out_box: list[torch.Tensor] = []

                    def _run_routed_epilogue() -> None:
                        if pending_banded_rs is not None:
                            r_norm = _join_banded_routed_and_norm(
                                pending_banded_rs, mlp, main_stream
                            )
                        else:
                            assert pending_routed_rs is not None
                            r_red = _join_reduce_scatter(pending_routed_rs, main_stream)
                            r_norm = mlp.routed_expert_norm(r_red)
                        r_up, _ = mlp.routed_expert_up_proj(r_norm)
                        routed_out_box.append(r_up)

                    shared_reduced_local = _run_own_first_4slot_ffn(
                        rt,
                        pynccl,
                        part,
                        pending_ffn_peer,
                        mlp.shared_experts,
                        main_stream,
                        post_own0_fn=_run_routed_epilogue,
                    )
                    routed_out_local = routed_out_box[0]
                else:
                    pending_ffn_gather = _launch_wide_read_gather(
                        rt,
                        pynccl,
                        part,
                        ffn_local_res,
                        main_stream,
                        rt.ev_ag_ffn_ready,
                        rt.ev_ag_ffn_done,
                    )
                    if pending_banded_rs is not None:
                        routed_norm_local = _join_banded_routed_and_norm(
                            pending_banded_rs, mlp, main_stream
                        )
                    else:
                        assert pending_routed_rs is not None
                        routed_reduced_local = _join_reduce_scatter(
                            pending_routed_rs, main_stream
                        )
                        routed_norm_local = mlp.routed_expert_norm(routed_reduced_local)
                    routed_out_local, _ = mlp.routed_expert_up_proj(routed_norm_local)
                    _, ffn_in_full = _join_wide_read_gather(
                        pending_ffn_gather,
                        num_tokens,
                        main_stream,
                    )
                    if use_peer_first_ffn:
                        can_zc_sh = mlp.shared_experts.can_write_output_into(
                            min(part.m_local, part.m_peer)
                        )
                        shared_reduced_local = _run_peer_first_p2p_reduce_scatter(
                            rt,
                            pynccl,
                            part,
                            lambda s, e: mlp.shared_experts(
                                slice_quantized_activation_128(ffn_in_full, s, e)
                            ),
                            main_stream,
                            rt.ev_p2p_ffn_ready,
                            rt.ev_p2p_ffn_done,
                            compute_slice_into_fn=(
                                (
                                    lambda s, e, dst: mlp.shared_experts(
                                        slice_quantized_activation_128(
                                            ffn_in_full, s, e
                                        ),
                                        out=dst,
                                    )
                                )
                                if can_zc_sh
                                else None
                            ),
                            out_cols=(
                                int(mlp.shared_experts.w2.output_size)
                                if can_zc_sh and hasattr(mlp.shared_experts.w2, "output_size")
                                else None
                            ),
                        )
                    else:
                        shared_partial = mlp.shared_experts(ffn_in_full)
                        pending_shared_rs = _launch_reduce_scatter(
                            rt,
                            pynccl,
                            part,
                            shared_partial,
                            main_stream,
                            rt.ev_p2p_ffn_ready,
                            rt.ev_p2p_ffn_done,
                        )
                        shared_reduced_local = _join_reduce_scatter(
                            pending_shared_rs, main_stream
                        )

                # Stage 6: Local M/2 ffn_wide_residual + next-layer mixer gather launch.
                glp_t = (
                    model.glp.get_post_layer_tensors(
                        layer.layer_idx, part.r_start, part.r_end
                    )
                    if model.glp is not None
                    else None
                )
                residual_streams, local_block_input = (
                    layer.ffn_wide_residual.write_and_read(
                        residual_streams,
                        routed_out_local,
                        shared_reduced_local,
                        layer.next_wide_reads(),
                        reduce_update=False,
                        glp_tensors=glp_t,
                    )
                )

            elif isinstance(layer.mlp, ClampedReLU2FeedForward):
                dense_mlp = layer.mlp
                normed_full, linear_full, pre_db = _join_wide_read_gather_with_db(
                    pending_mixer_gather,
                    part,
                    main_stream,
                )
                if use_peer_first_mixer:
                    mixer_reduced_local = _run_mixer_peer_first(
                        rt,
                        pynccl,
                        part,
                        layer,
                        positions,
                        normed_full,
                        linear_full,
                        main_stream,
                        precomputed_decay_beta=pre_db,
                    )
                else:
                    mixer_partial = _run_mixer_full(
                        layer,
                        positions,
                        normed_full,
                        linear_full,
                        precomputed_decay_beta=pre_db,
                    )
                    pending_mixer_rs = _launch_reduce_scatter(
                        rt,
                        pynccl,
                        part,
                        mixer_partial,
                        main_stream,
                        rt.ev_rs_mixer_ready,
                        rt.ev_rs_mixer_done,
                    )
                    mixer_reduced_local = _join_reduce_scatter(
                        pending_mixer_rs, main_stream
                    )

                assert layer.ffn_wide_residual is not None
                assert layer.post_attention_layernorm is not None
                ffn_read = WideRead(
                    layer.ffn_wide_residual,
                    layer.post_attention_layernorm,
                    dense_mlp.w1,
                    store_normed=False,
                )
                residual_streams, (ffn_local_res,) = (
                    layer.attention_wide_residual.write_and_read(
                        residual_streams,
                        mixer_reduced_local,
                        None,
                        (ffn_read,),
                        reduce_update=False,
                    )
                )
                if use_own_first_ffn:
                    pending_ffn_peer = _launch_wide_read_peer_p2p(
                        rt,
                        pynccl,
                        part,
                        ffn_local_res,
                        main_stream,
                        rt.ev_ag_ffn_ready,
                        rt.ev_ag_ffn_done,
                    )
                    dense_reduced_local = _run_own_first_4slot_ffn(
                        rt,
                        pynccl,
                        part,
                        pending_ffn_peer,
                        dense_mlp,
                        main_stream,
                    )
                else:
                    pending_ffn_gather = _launch_wide_read_gather(
                        rt,
                        pynccl,
                        part,
                        ffn_local_res,
                        main_stream,
                        rt.ev_ag_ffn_ready,
                        rt.ev_ag_ffn_done,
                    )
                    _, ffn_in_full = _join_wide_read_gather(
                        pending_ffn_gather,
                        num_tokens,
                        main_stream,
                    )
                    if use_peer_first_ffn:
                        can_zc_dn = dense_mlp.can_write_output_into(
                            min(part.m_local, part.m_peer)
                        )
                        dense_reduced_local = _run_peer_first_p2p_reduce_scatter(
                            rt,
                            pynccl,
                            part,
                            lambda s, e: dense_mlp(
                                slice_quantized_activation_128(ffn_in_full, s, e)
                            ),
                            main_stream,
                            rt.ev_p2p_ffn_ready,
                            rt.ev_p2p_ffn_done,
                            compute_slice_into_fn=(
                                (
                                    lambda s, e, dst: dense_mlp(
                                        slice_quantized_activation_128(
                                            ffn_in_full, s, e
                                        ),
                                        out=dst,
                                    )
                                )
                                if can_zc_dn
                                else None
                            ),
                            out_cols=(
                                int(dense_mlp.w2.output_size)
                                if can_zc_dn and hasattr(dense_mlp.w2, "output_size")
                                else None
                            ),
                        )
                    else:
                        dense_partial = dense_mlp(ffn_in_full)
                        pending_dense_rs = _launch_reduce_scatter(
                            rt,
                            pynccl,
                            part,
                            dense_partial,
                            main_stream,
                            rt.ev_p2p_ffn_ready,
                            rt.ev_p2p_ffn_done,
                        )
                        dense_reduced_local = _join_reduce_scatter(
                            pending_dense_rs, main_stream
                        )

                glp_t = (
                    model.glp.get_post_layer_tensors(
                        layer.layer_idx, part.r_start, part.r_end
                    )
                    if model.glp is not None
                    else None
                )
                residual_streams, local_block_input = (
                    layer.ffn_wide_residual.write_and_read(
                        residual_streams,
                        dense_reduced_local,
                        None,
                        layer.next_wide_reads(),
                        reduce_update=False,
                        glp_tensors=glp_t,
                    )
                )

            else:
                # Mixer-only block (`layer.mlp is None`).
                normed_full, linear_full, pre_db = _join_wide_read_gather_with_db(
                    pending_mixer_gather,
                    part,
                    main_stream,
                )
                if use_peer_first_mixer:
                    mixer_reduced_local = _run_mixer_peer_first(
                        rt,
                        pynccl,
                        part,
                        layer,
                        positions,
                        normed_full,
                        linear_full,
                        main_stream,
                        precomputed_decay_beta=pre_db,
                    )
                else:
                    mixer_partial = _run_mixer_full(
                        layer,
                        positions,
                        normed_full,
                        linear_full,
                        precomputed_decay_beta=pre_db,
                    )
                    pending_mixer_rs = _launch_reduce_scatter(
                        rt,
                        pynccl,
                        part,
                        mixer_partial,
                        main_stream,
                        rt.ev_rs_mixer_ready,
                        rt.ev_rs_mixer_done,
                    )
                    mixer_reduced_local = _join_reduce_scatter(
                        pending_mixer_rs, main_stream
                    )

                glp_t = (
                    model.glp.get_post_layer_tensors(
                        layer.layer_idx, part.r_start, part.r_end
                    )
                    if model.glp is not None
                    else None
                )
                residual_streams, local_block_input = (
                    layer.attention_wide_residual.write_and_read(
                        residual_streams,
                        mixer_reduced_local,
                        None,
                        layer.next_wide_reads(),
                        reduce_update=False,
                        glp_tensors=glp_t,
                    )
                )

            if not is_last_layer:
                next_layer = layers[rel_idx + 1]
                pending_mixer_gather = _launch_wide_read_gather(
                    rt,
                    pynccl,
                    part,
                    local_block_input[0],
                    main_stream,
                    rt.ev_ag_mixer_ready,
                    rt.ev_ag_mixer_done,
                    gdp_full_db_weight=_gdp_db_weight_for(
                        next_layer, local_block_input[0]
                    ),
                )

        # Final readout (`local_block_input[0][0]` holds `[m_local, 3072]` post-norm).
        pending_final_gather = _launch_wide_read_gather(
            rt,
            pynccl,
            part,
            local_block_input[0],
            main_stream,
            rt.ev_ag_mixer_ready,
            rt.ev_ag_mixer_done,
        )
        final_normed_full, _ = _join_wide_read_gather(
            pending_final_gather,
            num_tokens,
            main_stream,
        )
        assert final_normed_full is not None
        return final_normed_full.clone()
    finally:
        for layer, orig_o, orig_moe, orig_w2 in saved_flags:
            layer.self_attn.o_proj.reduce_results = orig_o
            if isinstance(layer.mlp, MistralLatentMoE):
                assert orig_moe is not None and orig_w2 is not None
                layer.mlp.experts.moe_config.skip_final_all_reduce = orig_moe
                layer.mlp.shared_experts.w2.reduce_results = orig_w2
            elif isinstance(layer.mlp, ClampedReLU2FeedForward):
                assert orig_w2 is not None
                layer.mlp.w2.reduce_results = orig_w2
