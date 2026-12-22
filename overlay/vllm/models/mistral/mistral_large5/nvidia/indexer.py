# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSA lightning indexer and self-addressed FP8 key cache for Mistral Large 5."""

import math
import os
from dataclasses import dataclass, fields, replace
from typing import Any, Self

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.config import CUDAGraphMode, VllmConfig, get_current_vllm_config
from vllm.distributed import get_pp_group, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import LayerNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import get_fp8_min_max
from vllm.model_executor.layers.indexer_topk import get_indexer_topk
from vllm.model_executor.layers.sparse_attn_indexer import (
    SparseAttnIndexer,
    _gather_workspace_shapes,
    kv_cache_as_quant_view,
)
from vllm.models.mistral.common.layer_pattern import get_ml5_layer_specs
from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
    ensure_sm121_ops_loaded,
)
from vllm.models.mistral.mistral_large5.nvidia.ytree import (
    maybe_mask_ml5_ytree_indexer_topk,
    spark_m5_tree_verify_enabled,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import fp8_fp4_paged_mqa_logits, is_deep_gemm_supported
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.compressor_utils import (
    get_compressed_slot_mapping,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerBackend,
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerMetadataBuilder,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
from vllm.v1.worker.workspace import current_workspace_manager

_DEEP_GEMM_MQA_LOGITS_NUM_HEADS = (32, 64)

DEFAULT_DSA_FP8_INDEXER_Q_AMAX_FLOOR = 1e-10
DEFAULT_DSA_FP8_INDEXER_K_AMAX_FLOOR = 1e-10

# Shared BLHNC block stride alignment: LCM(528 [fp8_ds_mla MQA row], 1024 [bf16 MQA row],
# 64*132=8448 [64-token FP8 indexer page], 512 [DeepGEMM paged MQA alignment]) = 33,792 B.
_ML5_PACKED_BLOCK_STRIDE_ALIGNMENT = 33792


def _mqa_logits_use_mx_scales() -> bool:
    """SM100 DeepGEMM expects packed UE8M0 x4 scales; SM90/SM12x expects FP32 scales."""
    return bool(
        is_deep_gemm_supported()
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
    )


@triton.jit
def _pack_ue8m0_x4(scale: tl.tensor) -> tl.tensor:
    u = (scale.to(tl.uint32, bitcast=True) >> 23) & 0xFF
    packed = u | (u << 8) | (u << 16) | (u << 24)
    return packed.to(tl.int32)


_INDEXER_KERNEL_BLOCK_SIZE = 64
_TP2_INTERLEAVE_BLOCK_ROWS = 64
_DEFAULT_INDEXER_SCORE_CAP_MIB = 16
_DEEP_GEMM_JIT_WARMED = False

# Device-indexed side streams bound from `MistralLarge5Model`'s `prefill_comm_ctx`
# so TP=2 prefill indexer `AllGather` collectives serialize strictly on the exact
# same CUDA stream (`comm_stream`) as Wave 4C `SPPrefillCommRuntime`.
_PREFILL_INDEXER_COMM_STREAMS: dict[
    int, tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]
] = {}
_TP2_OWNED_INDEX_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _maybe_warmup_deep_gemm_paged_mqa(
    paged_kv_cache: torch.Tensor,
    head_dim: int,
    n_heads_padded: int = 32,
) -> bool:
    """Eagerly initialize DeepGEMM JIT before FULL decode CUDA graph capture.

    When `NO_SPEC=1` runs with `SPARK_M5_NATIVE_4H_INDEXER=1`, eager prefill
    dummy passes execute `m5nano_sm121::dsa_indexer_score_4h_prefill` instead of
    DeepGEMM, which previously delayed `deep_gemm::init_jit` (`cudaFree(nullptr)`)
    into FULL decode CUDA graph stream capture (`cudaErrorStreamCaptureUnsupported`).
    """
    global _DEEP_GEMM_JIT_WARMED
    if _DEEP_GEMM_JIT_WARMED:
        return True
    if (
        not is_deep_gemm_supported()
        or not current_platform.is_cuda()
        or not isinstance(paged_kv_cache, torch.Tensor)
        or not paged_kv_cache.is_cuda
        or paged_kv_cache.numel() == 0
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    try:
        from vllm.utils.deep_gemm import get_paged_mqa_logits_metadata

        dev = paged_kv_cache.device
        fp8_dtype = current_platform.fp8_dtype()
        q_dummy = torch.zeros(
            (1, 1, n_heads_padded, head_dim), dtype=fp8_dtype, device=dev
        )
        w_dummy = torch.zeros((1, n_heads_padded), dtype=torch.float32, device=dev)
        seq_lens = torch.ones((1, 1), dtype=torch.int32, device=dev)
        block_table = torch.zeros((1, 1), dtype=torch.int32, device=dev)
        num_sms = int(
            torch.cuda.get_device_properties(dev).multi_processor_count
        )
        sched_meta = get_paged_mqa_logits_metadata(
            seq_lens, _INDEXER_KERNEL_BLOCK_SIZE, num_sms
        )
        kv_view = kv_cache_as_quant_view(paged_kv_cache, head_dim, False)
        _ = fp8_fp4_paged_mqa_logits(
            (q_dummy, None),
            kv_view,
            w_dummy,
            seq_lens,
            block_table,
            sched_meta,
            max_model_len=_INDEXER_KERNEL_BLOCK_SIZE,
            clean_logits=False,
        )
        _DEEP_GEMM_JIT_WARMED = True
        return True
    except Exception:
        return False


def _spark_deterministic_indexer_topk_enabled() -> bool:
    return os.environ.get("SPARK_M5_DETERMINISTIC_INDEXER_TOPK", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def _run_ml5_prefill_topk(
    scores_view: torch.Tensor,
    ks_sub: torch.Tensor,
    ke_sub: torch.Tensor,
    out_topk: torch.Tensor,
    sub_rows: int,
    topk_tokens: int,
) -> None:
    if (
        _spark_deterministic_indexer_topk_enabled()
        and hasattr(torch.ops.m5nano_sm121, "dsa_indexer_topk_prefill")
        and scores_view.stride(1) == 1
        and out_topk.stride(1) == 1
    ):
        torch.ops.m5nano_sm121.dsa_indexer_topk_prefill(
            scores_view,
            ks_sub,
            ke_sub,
            out_topk,
            int(topk_tokens),
        )
        return
    ops.top_k_per_row_prefill(
        scores_view,
        ks_sub,
        ke_sub,
        out_topk,
        sub_rows,
        scores_view.stride(0),
        scores_view.stride(1),
        topk_tokens,
    )


def compute_ml5_indexer_subchunk_rows(n_kv: int, score_cap_bytes: int) -> int:
    """Bound [sub_m, n_kv] FP32 indexer score working set to score_cap_bytes.

    Wave 4D-3 defaults `SPARK_M5_INDEXER_SCORE_CAP_MIB=16` (`16 MiB < 24 MiB`
    GB10 L2 cache -> `256` @ <=16K, `128` @ 32K, `64` @ 64K, `32` @ 128K,
    `16` @ 256K), keeping the `[sub_m, n_kv]` FP32 score buffer L2-resident
    between `dsa_indexer_score_4h_prefill` (`BM=64`) and `top_k_per_row_prefill`
    instead of spilling `36 MiB` to LPDDR5X on every sub-chunk.
    """
    if n_kv <= 0:
        return 256
    budget_floats = max(1, int(score_cap_bytes) // 4)
    raw_rows = budget_floats // int(n_kv)
    if raw_rows >= 64:
        return min(256, (raw_rows // 64) * 64)
    if raw_rows >= 16:
        return (raw_rows // 16) * 16
    return max(1, raw_rows)


def tp2_interleaved64_owned_count(num_rows: int, rank: int) -> int:
    """Count global rows `g in [0, num_rows)` with `(g // 64) % 2 == rank`."""
    if num_rows <= 0:
        return 0
    full_pairs = num_rows // 128
    rem = num_rows - full_pairs * 128
    if rank == 0:
        return full_pairs * 64 + min(64, rem)
    return full_pairs * 64 + max(0, rem - 64)


def _get_tp2_interleaved64_owned_table(
    min_global_rows: int, rank: int, device: torch.device
) -> torch.Tensor:
    """Return cached 1D int64 table of global indices `(g // 64) % 2 == rank`."""
    dev_idx = 0 if device.index is None else int(device.index)
    key = (dev_idx, rank)
    num_pairs_needed = max(128, (int(min_global_rows) + 127) // 128)
    needed_local = num_pairs_needed * 64
    cached = _TP2_OWNED_INDEX_CACHE.get(key)
    if cached is not None and cached.shape[0] >= needed_local:
        return cached
    cap_pairs = 128
    while cap_pairs < num_pairs_needed:
        cap_pairs *= 2
    pair_bases = (
        torch.arange(cap_pairs, dtype=torch.int64, device=device).unsqueeze(1) * 128
        + int(rank) * 64
    )
    in_blk = torch.arange(64, dtype=torch.int64, device=device).unsqueeze(0)
    table = (pair_bases + in_blk).reshape(-1).contiguous()
    _TP2_OWNED_INDEX_CACHE[key] = table
    return table


def _get_tp2_chunk_rel_indices(
    token_start: int,
    l_start: int,
    l_end: int,
    rank: int,
    device: torch.device,
) -> torch.Tensor:
    count = l_end - l_start
    if count <= 0:
        return torch.empty((0,), dtype=torch.int64, device=device)
    if (token_start % 128) == 0:
        table = _get_tp2_interleaved64_owned_table(count * 2 + 128, rank, device)
        return table[:count]
    table = _get_tp2_interleaved64_owned_table(
        token_start + count * 2 + 128, rank, device
    )
    return table[l_start:l_end] - int(token_start)


def _ml5_tp2_sharded_indexer_enabled() -> bool:
    return os.environ.get("SPARK_M5_INDEXER_TP2_SHARD", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def _ml5_tp2_sharded_indexer_min_tokens() -> int:
    return max(128, int(os.environ.get("SPARK_M5_INDEXER_TP2_MIN_TOKENS", "2048")))


def _resolve_indexer_tp2_pynccl(
    override_comm: tuple[Any, int, int] | None = None,
) -> tuple[Any, int, int] | None:
    if override_comm is not None:
        return override_comm
    if envs.VLLM_BATCH_INVARIANT:
        return None
    pp_group = get_pp_group()
    if not (pp_group.is_first_rank and pp_group.is_last_rank):
        return None
    tp_group = get_tp_group()
    dev_comm = getattr(tp_group, "device_communicator", None)
    if dev_comm is None or getattr(dev_comm, "world_size", 1) != 2:
        return None
    rank = int(getattr(dev_comm, "rank_in_group", 0))
    if os.environ.get("SPARK_M5_PREFILL_DIRECT_MESH", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    ):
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


def _run_tp2_sharded_4h_chunks(
    *,
    num_tokens: int,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    weights: torch.Tensor,
    q_is_local: bool,
    local_topk_padded: torch.Tensor | None,
    topk_tokens: int,
    head_dim: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    prefill_metadata: Any,
    score_cap_bytes: int,
    pynccl: Any,
    rank: int,
    comm_ctx: tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event] | None,
) -> torch.Tensor:
    """Execute 64-row block-interleaved TP=2 M/2 4H scoring + top-k + AllGather.

    Under `(g // 64) % 2 == rank`, both TP ranks receive identical quadratic
    causal attention work (`sum k ~ M^2 / 4` within `<= 1.55%` at `M >= 8192` and `0.10%` at `128K` vs
    `1:3` imbalance for naive contiguous `M/2` halves), every chunk slice
    `[token_start, token_end)` maps monotonically to `[l_start, l_end)`, and
    `gathered_topk.view(2, num_pairs, 64, K).transpose(0, 1).reshape(-1, K)[:M]`
    restores all `M` rows in exact global order without an index-scatter kernel.
    """
    dev = kv_cache.device
    m_local = tp2_interleaved64_owned_count(num_tokens, rank)
    num_blks = (num_tokens + 63) // 64
    num_pairs = max(1, (num_blks + 1) // 2)
    m_pad = num_pairs * 64

    if not q_is_local:
        owned_idx = _get_tp2_interleaved64_owned_table(num_tokens, rank, dev)[:m_local]
        q_local = q_quant.index_select(0, owned_idx)[:, :4, :]
        w_local = weights.index_select(0, owned_idx)[:, :4]
    else:
        q_local = q_quant[:, :4, :]
        w_local = weights[:, :4]

    if local_topk_padded is None:
        local_topk_padded = torch.empty(
            (m_pad, topk_tokens),
            dtype=topk_indices_buffer.dtype,
            device=dev,
        )
        if m_local > 0:
            local_topk_padded[:m_local].fill_(-1)

    fp8_dtype = current_platform.fp8_dtype()
    values_spec, scales_spec = _gather_workspace_shapes(
        total_seq_lens, head_dim, fp8_dtype, False
    )
    k_quant_full, k_scale_full = current_workspace_manager().get_simultaneous(
        values_spec,
        scales_spec,
    )

    for chunk in prefill_metadata.chunks:
        t_start = int(chunk.token_start)
        t_end = int(chunk.token_end)
        l_start = tp2_interleaved64_owned_count(t_start, rank)
        l_end = tp2_interleaved64_owned_count(t_end, rank)
        m_chunk_local = l_end - l_start
        assert chunk.local_cu_seq_lens is not None
        k_quant = k_quant_full[: chunk.max_local_total_seq_lens]
        k_scale = k_scale_full[: chunk.max_local_total_seq_lens]
        if not chunk.skip_kv_gather and chunk.local_total_seq_lens > 0:
            ops.cp_gather_indexer_k_quant_cache(
                kv_cache,
                k_quant,
                k_scale,
                chunk.block_table,
                chunk.local_cu_seq_lens,
            )
        if m_chunk_local <= 0:
            continue

        topk_chunk = local_topk_padded[l_start:l_end, :topk_tokens]
        n_kv = int(k_quant.shape[0])
        if chunk.local_total_seq_lens == 0 or n_kv == 0:
            topk_chunk.fill_(-1)
            continue

        rel_idx = _get_tp2_chunk_rel_indices(t_start, l_start, l_end, rank, dev)
        ks_local = chunk.cu_seqlen_ks.index_select(0, rel_idx)
        ke_local = chunk.cu_seqlen_ke.index_select(0, rel_idx)
        q_chunk = q_local[l_start:l_end]
        w_chunk = w_local[l_start:l_end]
        k_scale_f32 = k_scale.view(torch.float32).squeeze(-1)
        sub_step = compute_ml5_indexer_subchunk_rows(n_kv, score_cap_bytes)
        for q_off in range(0, m_chunk_local, sub_step):
            sub_rows = min(sub_step, m_chunk_local - q_off)
            ks_sub = ks_local[q_off : q_off + sub_rows]
            ke_sub = ke_local[q_off : q_off + sub_rows]
            scores_view = torch.ops.m5nano_sm121.dsa_indexer_score_4h_prefill(
                q_chunk[q_off : q_off + sub_rows],
                w_chunk[q_off : q_off + sub_rows],
                k_quant,
                k_scale_f32,
                ks_sub,
                ke_sub,
            )
            _run_ml5_prefill_topk(
                scores_view,
                ks_sub,
                ke_sub,
                topk_chunk[q_off : q_off + sub_rows],
                sub_rows,
                topk_tokens,
            )

    main_stream = torch.cuda.current_stream(dev)
    use_direct_mesh = hasattr(pynccl, "allgather_many_async") and hasattr(
        pynccl, "all_gather_into"
    )
    if use_direct_mesh:
        if comm_ctx is not None and comm_ctx[0] != main_stream:
            comm_stream, ev_ready, ev_done = comm_ctx
            local_topk_padded.record_stream(comm_stream)
            ev_ready.record(main_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev_ready)
                if pynccl.can_allgather_many((local_topk_padded,)):
                    (gathered_topk,), wait_fn = pynccl.allgather_many_async(
                        (local_topk_padded,), stream=comm_stream
                    )
                    wait_fn(comm_stream)
                else:
                    gathered_topk = torch.empty(
                        (2 * m_pad, topk_tokens),
                        dtype=local_topk_padded.dtype,
                        device=dev,
                    )
                    pynccl.all_gather_into(
                        gathered_topk, local_topk_padded, stream=comm_stream
                    )
                ev_done.record(comm_stream)
            main_stream.wait_event(ev_done)
            gathered_topk.record_stream(main_stream)
        else:
            if pynccl.can_allgather_many((local_topk_padded,)):
                (gathered_topk,), wait_fn = pynccl.allgather_many_async(
                    (local_topk_padded,), stream=main_stream
                )
                wait_fn(main_stream)
            else:
                gathered_topk = torch.empty(
                    (2 * m_pad, topk_tokens),
                    dtype=local_topk_padded.dtype,
                    device=dev,
                )
                pynccl.all_gather_into(
                    gathered_topk, local_topk_padded, stream=main_stream
                )
    else:
        gathered_topk = torch.empty(
            (2 * m_pad, topk_tokens),
            dtype=local_topk_padded.dtype,
            device=dev,
        )
        if comm_ctx is not None and comm_ctx[0] != main_stream:
            comm_stream, ev_ready, ev_done = comm_ctx
            local_topk_padded.record_stream(comm_stream)
            gathered_topk.record_stream(comm_stream)
            ev_ready.record(main_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev_ready)
                pynccl.all_gather(gathered_topk, local_topk_padded)
                ev_done.record(comm_stream)
            main_stream.wait_event(ev_done)
        else:
            pynccl.all_gather(gathered_topk, local_topk_padded)

    deinterleaved = (
        gathered_topk.view(2, num_pairs, 64, topk_tokens)
        .transpose(0, 1)
        .reshape(2 * m_pad, topk_tokens)[:num_tokens]
    )
    topk_indices_buffer[:num_tokens, :topk_tokens].copy_(deinterleaved)
    return topk_indices_buffer


def _ml5_native_4h_indexer_requested() -> bool:
    return os.environ.get("SPARK_M5_NATIVE_4H_INDEXER", "1") != "0"


def _ml5_indexer_score_cap_bytes() -> int:
    mib = max(
        4,
        int(os.environ.get("SPARK_M5_INDEXER_SCORE_CAP_MIB", str(_DEFAULT_INDEXER_SCORE_CAP_MIB))),
    )
    return mib * 1024 * 1024


class ML5SelfAddressedIndexerMetadataBuilder(DeepseekV32IndexerMetadataBuilder):
    """Writes indexer keys at slots derived from the 64-token kernel block table."""

    supports_varlen_decode_cudagraph: bool = True

    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        *,
        block_table_width: int,
        **kwargs: Any,
    ) -> None:
        self.manager_block_size = kv_cache_spec.block_size
        assert self.manager_block_size % _INDEXER_KERNEL_BLOCK_SIZE == 0, (
            f"Expected manager block size divisible by {_INDEXER_KERNEL_BLOCK_SIZE}, "
            f"got {self.manager_block_size}"
        )
        self.pages_per_block = self.manager_block_size // _INDEXER_KERNEL_BLOCK_SIZE
        kernel_spec = (
            kv_cache_spec.copy_with_new_block_size(_INDEXER_KERNEL_BLOCK_SIZE)
            if self.pages_per_block > 1
            else kv_cache_spec
        )
        expanded_width = block_table_width * self.pages_per_block
        super().__init__(
            kernel_spec,
            layer_names,
            vllm_config,
            device,
            block_table_width=expanded_width,
            **kwargs,
        )
        self.kernel_block_size = _INDEXER_KERNEL_BLOCK_SIZE
        if self.use_pcp:
            raise NotImplementedError("ML5 packed DSA caches do not support PCP")
        hf_text_config = self.vllm_config.model_config.hf_text_config
        self._use_sm121_4h_subchunk = (
            self.dcp_world_size == 1
            and not self.use_pcp
            and getattr(hf_text_config, "dsa_fp8_indexer", True)
            and int(getattr(hf_text_config, "index_n_heads", 0)) == 4
            and int(getattr(hf_text_config, "index_head_dim", 0)) == 128
            and _ml5_native_4h_indexer_requested()
            and ensure_sm121_ops_loaded()
            and hasattr(torch.ops.m5nano_sm121, "dsa_indexer_score_4h_prefill")
        )
        self.slot_mapping_buffer = torch.zeros(
            self.vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int64,
            device=self.device,
        )
        self.kernel_block_table_buffer: torch.Tensor | None = None
        self.kernel_page_offsets: torch.Tensor | None = None
        self._last_query_start_loc: torch.Tensor | None = None
        self._last_mapped_block_table: torch.Tensor | None = None
        if self.pages_per_block > 1:
            self.kernel_block_table_buffer = torch.zeros(
                (self.vllm_config.scheduler_config.max_num_seqs, expanded_width),
                dtype=torch.int32,
                device=self.device,
            )
            self.kernel_page_offsets = torch.arange(
                self.pages_per_block,
                dtype=torch.int32,
                device=self.device,
            )

    def set_kernel_block_size(self, kernel_block_size: int) -> None:
        del kernel_block_size
        self.kernel_block_size = _INDEXER_KERNEL_BLOCK_SIZE

    def _split_prefill_chunks(
        self,
        compressed_seq_lens_cpu: torch.Tensor,
        prefill_query_lens_cpu: torch.Tensor,
        num_decodes: int,
        max_logits_bytes: int,
    ) -> list[tuple[slice, slice]]:
        if self._use_sm121_4h_subchunk:
            step_m = max(1, int(prefill_query_lens_cpu.sum().item()))
            effective_budget = max(
                max_logits_bytes,
                self.max_prefill_buffer_size * step_m * 4,
            )
            return super()._split_prefill_chunks(
                compressed_seq_lens_cpu,
                prefill_query_lens_cpu,
                num_decodes,
                effective_budget,
            )
        return super()._split_prefill_chunks(
            compressed_seq_lens_cpu,
            prefill_query_lens_cpu,
            num_decodes,
            max_logits_bytes,
        )

    def _map_block_table(self, block_table: torch.Tensor) -> torch.Tensor:
        if self.pages_per_block <= 1:
            return block_table
        assert self.kernel_block_table_buffer is not None
        assert self.kernel_page_offsets is not None
        layers = self.vllm_config.compilation_config.static_forward_context
        k_cache = layers.get(self.layer_names[0])
        stride = int(getattr(k_cache, "kernel_block_stride", self.pages_per_block))
        rows, cols = block_table.shape
        expanded_cols = cols * self.pages_per_block
        if (
            rows > self.kernel_block_table_buffer.shape[0]
            or expanded_cols > self.kernel_block_table_buffer.shape[1]
        ):
            self.kernel_block_table_buffer = torch.zeros(
                (
                    max(rows, self.kernel_block_table_buffer.shape[0]),
                    max(expanded_cols, self.kernel_block_table_buffer.shape[1]),
                ),
                dtype=torch.int32,
                device=self.device,
            )
        out = self.kernel_block_table_buffer.view(-1)[: rows * expanded_cols].view(
            rows, expanded_cols
        )
        torch.add(
            self.kernel_page_offsets,
            block_table.unsqueeze(-1),
            alpha=stride,
            out=out.unflatten(1, (cols, self.pages_per_block)),
        )
        return out

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> DeepseekV32IndexerMetadata:
        assert self.dcp_world_size == 1, (
            "ML5 self-addressed indexer does not support DCP"
        )
        block_table = self._map_block_table(common_attn_metadata.block_table_tensor)
        self._last_query_start_loc = common_attn_metadata.query_start_loc
        self._last_mapped_block_table = block_table
        slot_mapping = get_compressed_slot_mapping(
            common_attn_metadata.num_actual_tokens,
            common_attn_metadata.query_start_loc,
            common_attn_metadata.seq_lens,
            block_table,
            self.kv_cache_spec.block_size,
            compress_ratio=1,
            out=self.slot_mapping_buffer,
        )
        return super().build(
            common_prefix_len,
            replace(
                common_attn_metadata,
                block_table_tensor=block_table,
                slot_mapping=slot_mapping,
            ),
            fast_build,
        )

    def update_draft_decode_metadata(
        self,
        metadata: DeepseekV32IndexerMetadata,
    ) -> None:
        if (
            metadata.num_decode_tokens > 0
            and self._last_query_start_loc is not None
            and self._last_mapped_block_table is not None
        ):
            get_compressed_slot_mapping(
                metadata.num_decode_tokens,
                self._last_query_start_loc,
                metadata.seq_lens,
                self._last_mapped_block_table,
                self.kv_cache_spec.block_size,
                compress_ratio=1,
                out=self.slot_mapping_buffer,
            )
        super().update_draft_decode_metadata(metadata)


class ML5SelfAddressedIndexerBackend(DeepseekV32IndexerBackend):
    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        del kv_cache_spec
        return [MultipleOf(_INDEXER_KERNEL_BLOCK_SIZE)]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.BLHNC,)

    @staticmethod
    def get_builder_cls() -> type[ML5SelfAddressedIndexerMetadataBuilder]:
        return ML5SelfAddressedIndexerMetadataBuilder


@dataclass(frozen=True, kw_only=True)
class SelfAddressedMLASpec(MLAAttentionSpec):
    """An MLA indexer cache written at slots that address its 64-token kernel blocks.

    Keep `uses_slot_mapping=True` because this spec is unified into the same
    `UniformTypeKVCacheSpecs` group as `MistralSparseMQABackend` (`FullAttentionSpec`),
    which queries `first_spec.uses_slot_mapping` to enable group slot mappings.
    """

    @classmethod
    def from_spec(cls, spec: KVCacheSpec) -> Self:
        return cls(**{f.name: getattr(spec, f.name) for f in fields(spec) if f.init})


def _ensure_self_addressed_spec_registered() -> None:
    KVCacheSpecRegistry._ensure_registered()
    KVCacheSpecRegistry.register(
        SelfAddressedMLASpec,
        FullAttentionManager,
        uniform_type_base_spec=FullAttentionSpec,
    )


def _max_prefill_buffer_size(
    vllm_config: VllmConfig, cache_head_dim: int, cache_dtype: torch.dtype
) -> int:
    max_model_len = vllm_config.model_config.max_model_len
    factor = getattr(
        vllm_config.attention_config, "sparse_mla_prefill_workspace_factor", None
    )
    if factor is None:
        factor = int(
            os.environ.get(
                "SPARK_M5_SPARSE_MQA_WORKSPACE_FACTOR",
                "2" if max_model_len >= 128 * 1024 else "5",
            )
        )
    hf_text_config = vllm_config.model_config.hf_text_config
    if getattr(hf_text_config, "kv_lora_rank", None) is None:
        return max_model_len * (576 * 2 // 132) * factor
    latent_bytes = (hf_text_config.kv_lora_rank + hf_text_config.qk_rope_head_dim) * 2
    entry_bytes = cache_head_dim * cache_dtype.itemsize
    return max_model_len * max(1, (latent_bytes // entry_bytes) * factor)


def _padded_indexer_num_heads(num_heads: int) -> int:
    if not is_deep_gemm_supported():
        return num_heads
    return next(
        (h for h in sorted(_DEEP_GEMM_MQA_LOGITS_NUM_HEADS) if h >= num_heads),
        num_heads,
    )


@triton.jit
def _ue8m0_scale_from_amax(
    amax: tl.tensor,
    amax_floor: tl.tensor,
    fp8_max: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor]:
    amax = tl.maximum(amax, amax_floor.to(tl.float32))
    scale = amax / fp8_max
    tl.static_assert(scale.dtype == tl.float32)
    scale_bits = (scale.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    scale = scale_bits.to(tl.float32, bitcast=True)
    quant_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
    return scale, quant_scale


@triton.jit
def _fused_indexer_q_quant_scale_kernel(
    q_ptr: tl.tensor,
    q_s0: tl.tensor,
    q_s1: tl.tensor,
    weights_ptr: tl.tensor,
    weights_s0: tl.tensor,
    q_fp8_ptr: tl.tensor,
    q_fp8_s0: tl.tensor,
    q_fp8_s1: tl.tensor,
    weights_out_ptr: tl.tensor,
    weights_out_s0: tl.tensor,
    topk_indices_ptr: tl.tensor,
    topk_indices_s0: tl.tensor,
    weights_scale: tl.tensor,
    amax_floor: tl.tensor,
    N_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_BLOCK_SIZE: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    CLEAR_TOPK: tl.constexpr,
    TOPK_TOKENS: tl.constexpr,
    TOPK_CLEAR_BLOCK_SIZE: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)

    offsets = tl.arange(0, HEAD_BLOCK_SIZE)
    mask = offsets < HEAD_DIM
    out_base = q_fp8_ptr + token * q_fp8_s0 + head * q_fp8_s1

    if head < N_HEADS:
        vals = tl.load(
            q_ptr + token * q_s0 + head * q_s1 + offsets, mask=mask, other=0.0
        ).to(tl.float32)
        q_scale, quant_scale = _ue8m0_scale_from_amax(
            tl.max(tl.abs(vals)), amax_floor, FP8_MAX
        )
        quant = tl.clamp(vals * quant_scale, FP8_MIN, FP8_MAX).to(
            q_fp8_ptr.dtype.element_ty
        )
        tl.store(out_base + offsets, quant, mask=mask)
        weight = tl.load(weights_ptr + token * weights_s0 + head).to(tl.float32)
        tl.store(
            weights_out_ptr + token * weights_out_s0 + head,
            weight * q_scale * weights_scale,
        )
    else:
        zeros = tl.zeros((HEAD_BLOCK_SIZE,), dtype=q_fp8_ptr.dtype.element_ty)
        tl.store(out_base + offsets, zeros, mask=mask)
        tl.store(weights_out_ptr + token * weights_out_s0 + head, 0.0)

    if CLEAR_TOPK and head == 0:
        topk_row = topk_indices_ptr + token * topk_indices_s0
        neg_one = tl.full((TOPK_CLEAR_BLOCK_SIZE,), -1, dtype=tl.int32)
        for start in tl.static_range(0, TOPK_TOKENS, TOPK_CLEAR_BLOCK_SIZE):
            t_offs = start + tl.arange(0, TOPK_CLEAR_BLOCK_SIZE)
            tl.store(topk_row + t_offs, neg_one, mask=t_offs < TOPK_TOKENS)


def _ml5_indexer_q_quant_scale(
    q: torch.Tensor,
    weights: torch.Tensor,
    n_heads_padded: int,
    weights_scale: float,
    amax_floor: float,
    topk_indices_buffer: torch.Tensor | None,
    k_cache_prefix: LayerNameType,
    allow_unpadded_prefill: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert current_platform.is_cuda()
    if not torch.compiler.is_compiling():
        assert math.isfinite(amax_floor) and amax_floor >= 0.0
    assert q.ndim == 3 and q.stride(-1) == 1
    assert weights.ndim == 2 and weights.stride(-1) == 1
    num_tokens, n_heads, head_dim = q.shape
    assert head_dim == 128, f"Expected indexer head_dim=128, got {head_dim}"
    assert weights.shape == (num_tokens, n_heads)
    assert n_heads_padded >= n_heads

    fp8_dtype = current_platform.fp8_dtype()
    q_fp8 = torch.empty(
        (num_tokens, n_heads_padded, head_dim), dtype=fp8_dtype, device=q.device
    )
    weights_out = torch.empty(
        (num_tokens, n_heads_padded), dtype=torch.float32, device=q.device
    )
    if num_tokens == 0:
        return q_fp8, weights_out

    clear_topk = topk_indices_buffer is not None
    if topk_indices_buffer is not None:
        assert topk_indices_buffer.ndim == 2 and topk_indices_buffer.stride(-1) == 1
        assert topk_indices_buffer.shape[0] >= num_tokens
        topk_tokens = topk_indices_buffer.shape[1]
        topk_stride = topk_indices_buffer.stride(0)
        topk_ptr = topk_indices_buffer
    else:
        topk_tokens = 1
        topk_stride = 0
        topk_ptr = q

    launch_heads = n_heads_padded
    if (
        allow_unpadded_prefill
        and (_DEEP_GEMM_JIT_WARMED or not is_deep_gemm_supported())
        and n_heads < n_heads_padded
        and k_cache_prefix
        and not torch.cuda.is_current_stream_capturing()
    ):
        attn_metadata = get_forward_context().attn_metadata
        if isinstance(attn_metadata, dict):
            meta = attn_metadata.get(_resolve_layer_name(k_cache_prefix))
            if (
                isinstance(meta, DeepseekV32IndexerMetadata)
                and meta.num_decodes == 0
                and meta.num_prefills > 0
            ):
                launch_heads = n_heads

    fp8_min, fp8_max = get_fp8_min_max()
    _fused_indexer_q_quant_scale_kernel[(num_tokens, launch_heads)](
        q,
        q.stride(0),
        q.stride(1),
        weights,
        weights.stride(0),
        q_fp8,
        q_fp8.stride(0),
        q_fp8.stride(1),
        weights_out,
        weights_out.stride(0),
        topk_ptr,
        topk_stride,
        float(weights_scale),
        float(amax_floor),
        N_HEADS=n_heads,
        HEAD_DIM=head_dim,
        HEAD_BLOCK_SIZE=triton.next_power_of_2(head_dim),
        FP8_MIN=float(fp8_min),
        FP8_MAX=float(fp8_max),
        CLEAR_TOPK=clear_topk,
        TOPK_TOKENS=topk_tokens,
        TOPK_CLEAR_BLOCK_SIZE=256,
        num_warps=1,
    )
    return q_fp8, weights_out


def _ml5_indexer_q_quant_scale_fake(
    q: torch.Tensor,
    weights: torch.Tensor,
    n_heads_padded: int,
    weights_scale: float,
    amax_floor: float,
    topk_indices_buffer: torch.Tensor | None,
    k_cache_prefix: LayerNameType,
    allow_unpadded_prefill: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del (
        weights,
        weights_scale,
        amax_floor,
        topk_indices_buffer,
        k_cache_prefix,
        allow_unpadded_prefill,
    )
    return (
        torch.empty(
            (q.shape[0], n_heads_padded, q.shape[2]),
            dtype=current_platform.fp8_dtype(),
            device=q.device,
        ),
        torch.empty((q.shape[0], n_heads_padded), dtype=torch.float32, device=q.device),
    )


@triton.jit
def _fp8_quant_and_cache_write(
    vals: tl.tensor,
    mask: tl.tensor,
    slot_idx: tl.tensor,
    kv_cache_ptr: tl.tensor,
    kv_cache_scale_ptr: tl.tensor,
    cache_block_size: tl.tensor,
    cache_block_stride: tl.tensor,
    offsets: tl.tensor,
    amax_floor: tl.tensor,
    HEAD_DIM: tl.constexpr,
    MX_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
) -> None:
    vals = vals.to(tl.float32)
    scale, quant_scale = _ue8m0_scale_from_amax(
        tl.max(tl.abs(vals)), amax_floor, FP8_MAX
    )
    fp8_dtype = tl.float8e4b8 if USE_FNUZ else tl.float8e4nv
    k_fp8 = tl.clamp(vals * quant_scale, -FP8_MAX, FP8_MAX).to(fp8_dtype)

    slot_idx = slot_idx.to(tl.int64)
    block_idx = slot_idx // cache_block_size
    block_offset = slot_idx % cache_block_size
    block_start = block_idx * cache_block_stride

    tl.store(
        kv_cache_ptr + block_start + block_offset * HEAD_DIM + offsets,
        k_fp8,
        mask=mask,
    )
    scale_byte_off = block_start + cache_block_size * HEAD_DIM + block_offset * 4
    if MX_SCALE:
        scale = _pack_ue8m0_x4(scale)
    tl.store(kv_cache_scale_ptr + scale_byte_off // 4, scale)


@triton.jit
def _fused_indexer_k_norm_cache_kernel(
    index_k_ptr: tl.tensor,
    index_k_stride: tl.tensor,
    layer_norm_w_ptr: tl.tensor,
    layer_norm_b_ptr: tl.tensor,
    layer_norm_eps: tl.tensor,
    slot_mapping_ptr: tl.tensor,
    num_cache_tokens: tl.tensor,
    indexer_cache_ptr: tl.tensor,
    indexer_cache_scale_ptr: tl.tensor,
    indexer_cache_block_size: tl.tensor,
    indexer_cache_block_stride: tl.tensor,
    amax_floor: tl.tensor,
    INDEX_K_DIM: tl.constexpr,
    INDEX_K_BLOCK_SIZE: tl.constexpr,
    INDEXER_CACHE_MX_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    USE_FNUZ: tl.constexpr,
) -> None:
    tok_idx = tl.program_id(0).to(tl.int64)
    slot_idx = tl.load(
        slot_mapping_ptr + tok_idx, mask=tok_idx < num_cache_tokens, other=-1
    )
    if slot_idx < 0:
        return

    index_k_block = tl.arange(0, INDEX_K_BLOCK_SIZE)
    index_k_mask = index_k_block < INDEX_K_DIM
    index_k = tl.load(
        index_k_ptr + tok_idx * index_k_stride + index_k_block,
        mask=index_k_mask,
        other=0.0,
    ).to(tl.float32)
    index_k_w = tl.load(layer_norm_w_ptr + index_k_block, mask=index_k_mask).to(
        tl.float32
    )
    index_k_b = tl.load(layer_norm_b_ptr + index_k_block, mask=index_k_mask).to(
        tl.float32
    )

    mean = tl.sum(index_k, axis=0) / INDEX_K_DIM
    diff = tl.where(index_k_mask, index_k - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / INDEX_K_DIM
    rstd = tl.rsqrt(var + layer_norm_eps)
    normed = (index_k - mean) * rstd * index_k_w + index_k_b
    normed = normed.to(index_k_ptr.dtype.element_ty).to(tl.float32)

    _fp8_quant_and_cache_write(
        normed,
        index_k_mask,
        slot_idx,
        indexer_cache_ptr,
        indexer_cache_scale_ptr,
        indexer_cache_block_size,
        indexer_cache_block_stride,
        index_k_block,
        amax_floor,
        INDEX_K_DIM,
        INDEXER_CACHE_MX_SCALE,
        FP8_MAX,
        USE_FNUZ,
    )


def _ml5_indexer_k_norm_cache_write(
    index_k: torch.Tensor,
    layer_norm_weight: torch.Tensor,
    layer_norm_bias: torch.Tensor,
    layer_norm_eps: float,
    indexer_k_cache: torch.Tensor,
    k_cache_prefix: LayerNameType,
    amax_floor: float = DEFAULT_DSA_FP8_INDEXER_K_AMAX_FLOOR,
) -> None:
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        return
    metadata: Any = attn_metadata[_resolve_layer_name(k_cache_prefix)]
    slot_mapping = metadata.slot_mapping
    num_tokens = index_k.shape[0]
    if num_tokens == 0 or slot_mapping.shape[0] == 0:
        return

    assert indexer_k_cache.numel() > 0
    assert index_k.ndim == 2 and index_k.stride(-1) == 1
    head_dim = index_k.shape[1]
    assert head_dim == 128, f"Expected indexer head_dim=128, got {head_dim}"
    assert indexer_k_cache.ndim == 3 and indexer_k_cache.stride(-1) == 1
    assert indexer_k_cache.shape[2] == head_dim + 4

    use_mx_scale = _mqa_logits_use_mx_scales()
    cache_fp8_ptr = (
        indexer_k_cache.view(current_platform.fp8_dtype())
        if indexer_k_cache.dtype == torch.uint8
        else indexer_k_cache
    )
    cache_scale_view = indexer_k_cache.view(torch.uint8).view(
        torch.int32 if use_mx_scale else torch.float32
    )
    _fused_indexer_k_norm_cache_kernel[(num_tokens,)](
        index_k,
        index_k.stride(0),
        layer_norm_weight,
        layer_norm_bias,
        float(layer_norm_eps),
        slot_mapping,
        slot_mapping.shape[0],
        cache_fp8_ptr,
        cache_scale_view,
        indexer_k_cache.shape[1],
        indexer_k_cache.stride(0),
        float(amax_floor),
        INDEX_K_DIM=head_dim,
        INDEX_K_BLOCK_SIZE=triton.next_power_of_2(head_dim),
        INDEXER_CACHE_MX_SCALE=use_mx_scale,
        FP8_MAX=float(get_fp8_min_max()[1]),
        USE_FNUZ=current_platform.is_fp8_fnuz(),
        num_warps=1,
    )


def _ml5_indexer_k_norm_cache_write_fake(
    index_k: torch.Tensor,
    layer_norm_weight: torch.Tensor,
    layer_norm_bias: torch.Tensor,
    layer_norm_eps: float,
    indexer_k_cache: torch.Tensor,
    k_cache_prefix: LayerNameType,
    amax_floor: float = DEFAULT_DSA_FP8_INDEXER_K_AMAX_FLOOR,
) -> None:
    del (
        index_k,
        layer_norm_weight,
        layer_norm_bias,
        layer_norm_eps,
        indexer_k_cache,
        k_cache_prefix,
        amax_floor,
    )
    return None


direct_register_custom_op(
    op_name="mistral_large5_indexer_q_quant_scale",
    op_func=_ml5_indexer_q_quant_scale,
    mutates_args=["topk_indices_buffer"],
    fake_impl=_ml5_indexer_q_quant_scale_fake,
)

direct_register_custom_op(
    op_name="mistral_large5_indexer_k_norm_cache_write",
    op_func=_ml5_indexer_k_norm_cache_write,
    mutates_args=["indexer_k_cache"],
    fake_impl=_ml5_indexer_k_norm_cache_write_fake,
)


def _ml5_indexer_ytree_mask(
    hidden_states: torch.Tensor,
    topk_indices_buffer: torch.Tensor,
) -> None:
    maybe_mask_ml5_ytree_indexer_topk(topk_indices_buffer, int(hidden_states.shape[0]))


def _ml5_indexer_ytree_mask_fake(
    hidden_states: torch.Tensor,
    topk_indices_buffer: torch.Tensor,
) -> None:
    del hidden_states, topk_indices_buffer
    return None


direct_register_custom_op(
    op_name="mistral_large5_indexer_ytree_mask",
    op_func=_ml5_indexer_ytree_mask,
    mutates_args=["topk_indices_buffer"],
    fake_impl=_ml5_indexer_ytree_mask_fake,
)


def _ml5_sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool,
    use_pcp: bool,
    dense_mha_metadata_layer_name: LayerNameType,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = True,
    topk_backend: str = "auto",
    use_sm121_4h_prefill: bool = False,
    score_cap_bytes: int = _DEFAULT_INDEXER_SCORE_CAP_MIB * 1024 * 1024,
) -> torch.Tensor:
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if not isinstance(attn_metadata, dict) or not use_sm121_4h_prefill:
        return torch.ops.vllm.sparse_attn_indexer(
            hidden_states,
            k_cache_prefix,
            kv_cache,
            q_quant,
            None,
            None,
            weights,
            quant_block_size,
            scale_fmt,
            topk_tokens,
            head_dim,
            max_model_len,
            total_seq_lens,
            topk_indices_buffer,
            skip_k_cache_insert,
            use_pcp,
            dense_mha_metadata_layer_name,
            use_fp4_cache,
            dcp_rank,
            dcp_world_size,
            cp_kv_cache_interleave_size,
            skip_topk_buffer_clear,
            candidate_blocks=None,
            candidate_block_size=0,
            candidate_write=False,
            topk_backend=topk_backend,
        )

    resolved_prefix = _resolve_layer_name(k_cache_prefix)
    attn_metadata_narrowed = attn_metadata[resolved_prefix]
    assert isinstance(attn_metadata_narrowed, DeepseekV32IndexerMetadata)
    global _DEEP_GEMM_JIT_WARMED
    has_prefill = attn_metadata_narrowed.num_prefills > 0
    has_decode = attn_metadata_narrowed.num_decodes > 0
    needs_eager_deep_gemm_warmup = (
        not _DEEP_GEMM_JIT_WARMED
        and is_deep_gemm_supported()
        and (has_prefill or has_decode)
        and not torch.cuda.is_current_stream_capturing()
    )
    if (
        not has_prefill
        or needs_eager_deep_gemm_warmup
        or torch.cuda.is_current_stream_capturing()
        or use_fp4_cache
        or use_pcp
        or dcp_world_size > 1
    ):
        if needs_eager_deep_gemm_warmup:
            _DEEP_GEMM_JIT_WARMED = True
        return torch.ops.vllm.sparse_attn_indexer(
            hidden_states,
            k_cache_prefix,
            kv_cache,
            q_quant,
            None,
            None,
            weights,
            quant_block_size,
            scale_fmt,
            topk_tokens,
            head_dim,
            max_model_len,
            total_seq_lens,
            topk_indices_buffer,
            skip_k_cache_insert,
            use_pcp,
            dense_mha_metadata_layer_name,
            use_fp4_cache,
            dcp_rank,
            dcp_world_size,
            cp_kv_cache_interleave_size,
            skip_topk_buffer_clear,
            candidate_blocks=None,
            candidate_block_size=0,
            candidate_write=False,
            topk_backend=topk_backend,
        )

    if forward_context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
        dense_mha_layer = _resolve_layer_name(dense_mha_metadata_layer_name)
        if dense_mha_layer:
            mla_metadata = attn_metadata.get(dense_mha_layer)
            prefill_mha = getattr(mla_metadata, "prefill", None)
            if (
                getattr(prefill_mha, "use_dense_mha", False)
                and getattr(mla_metadata, "num_decode_tokens", -1) == 0
            ):
                return topk_indices_buffer

    num_tokens = int(hidden_states.shape[0])
    prefill_metadata = attn_metadata_narrowed.prefill
    assert prefill_metadata is not None
    if (
        not has_decode
        and num_tokens >= _ml5_tp2_sharded_indexer_min_tokens()
        and _ml5_tp2_sharded_indexer_enabled()
    ):
        comm_info = _resolve_indexer_tp2_pynccl()
        if comm_info is not None:
            pynccl, tp_rank, _ = comm_info
            dev_idx = (
                0 if hidden_states.device.index is None else int(hidden_states.device.index)
            )
            return _run_tp2_sharded_4h_chunks(
                num_tokens=num_tokens,
                kv_cache=kv_cache,
                q_quant=q_quant,
                weights=weights,
                q_is_local=False,
                local_topk_padded=None,
                topk_tokens=topk_tokens,
                head_dim=head_dim,
                total_seq_lens=total_seq_lens,
                topk_indices_buffer=topk_indices_buffer,
                prefill_metadata=prefill_metadata,
                score_cap_bytes=score_cap_bytes,
                pynccl=pynccl,
                rank=tp_rank,
                comm_ctx=_PREFILL_INDEXER_COMM_STREAMS.get(dev_idx),
            )

    if not skip_topk_buffer_clear:
        topk_indices_buffer[:num_tokens] = -1
    fp8_dtype = current_platform.fp8_dtype()
    values_spec, scales_spec = _gather_workspace_shapes(
        total_seq_lens, head_dim, fp8_dtype, False
    )
    k_quant_full, k_scale_full = current_workspace_manager().get_simultaneous(
        values_spec,
        scales_spec,
    )

    for chunk in prefill_metadata.chunks:
        cu_seqlen_ks = chunk.cu_seqlen_ks
        cu_seqlen_ke = chunk.cu_seqlen_ke
        assert chunk.local_cu_seq_lens is not None
        k_quant = k_quant_full[: chunk.max_local_total_seq_lens]
        k_scale = k_scale_full[: chunk.max_local_total_seq_lens]
        if not chunk.skip_kv_gather and chunk.local_total_seq_lens > 0:
            ops.cp_gather_indexer_k_quant_cache(
                kv_cache,
                k_quant,
                k_scale,
                chunk.block_table,
                chunk.local_cu_seq_lens,
            )

        q_chunk = q_quant[chunk.token_start : chunk.token_end, :4, :]
        w_chunk = weights[chunk.token_start : chunk.token_end, :4]
        topk_chunk = topk_indices_buffer[
            chunk.token_start : chunk.token_end, :topk_tokens
        ]
        m_chunk = int(q_chunk.shape[0])
        n_kv = int(k_quant.shape[0])
        if chunk.local_total_seq_lens == 0 or m_chunk == 0 or n_kv == 0:
            topk_chunk.fill_(-1)
            continue

        k_scale_f32 = k_scale.view(torch.float32).squeeze(-1)
        sub_step = compute_ml5_indexer_subchunk_rows(n_kv, score_cap_bytes)
        for q_off in range(0, m_chunk, sub_step):
            sub_rows = min(sub_step, m_chunk - q_off)
            ks_sub = cu_seqlen_ks[q_off : q_off + sub_rows]
            ke_sub = cu_seqlen_ke[q_off : q_off + sub_rows]
            scores_view = torch.ops.m5nano_sm121.dsa_indexer_score_4h_prefill(
                q_chunk[q_off : q_off + sub_rows],
                w_chunk[q_off : q_off + sub_rows],
                k_quant,
                k_scale_f32,
                ks_sub,
                ke_sub,
            )
            _run_ml5_prefill_topk(
                scores_view,
                ks_sub,
                ke_sub,
                topk_chunk[q_off : q_off + sub_rows],
                sub_rows,
                topk_tokens,
            )

    if has_decode:
        decode_metadata = attn_metadata_narrowed.decode
        assert decode_metadata is not None
        num_decode_tokens = attn_metadata_narrowed.num_decode_tokens
        kv_cache_view = kv_cache_as_quant_view(kv_cache, head_dim, False)
        decode_lens = decode_metadata.decode_lens
        if num_decode_tokens == 0:
            padded_q = q_quant[:1].reshape(1, 1, *q_quant.shape[1:])
        elif decode_metadata.requires_padding:
            padded_q = pack_seq_triton(q_quant[:num_decode_tokens], decode_lens)
        else:
            padded_q = q_quant[:num_decode_tokens].reshape(
                decode_lens.shape[0], -1, *q_quant.shape[1:]
            )
        batch_size = padded_q.shape[0]
        next_n = padded_q.shape[1]
        num_padded_tokens = batch_size * next_n
        seq_lens = decode_metadata.seq_lens[:batch_size]
        logits = fp8_fp4_paged_mqa_logits(
            (padded_q, None),
            kv_cache_view,
            weights[:num_padded_tokens],
            seq_lens,
            decode_metadata.block_table,
            decode_metadata.schedule_metadata,
            max_model_len=max_model_len,
            clean_logits=False,
            indices=decode_metadata.indices,
        )
        topk_decode = topk_indices_buffer[:num_padded_tokens, :topk_tokens]
        get_indexer_topk(topk_backend)(
            logits,
            seq_lens,
            next_n,
            topk_decode,
            topk_tokens,
            attn_metadata_narrowed.max_seq_len,
        )
        if decode_metadata.requires_padding:
            unpacked = unpack_seq_triton(
                topk_decode.reshape(batch_size, -1, topk_decode.shape[-1]),
                decode_lens,
            )
            topk_indices_buffer[: unpacked.shape[0], : unpacked.shape[-1]] = unpacked

    return topk_indices_buffer


def _ml5_sparse_attn_indexer_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool,
    use_pcp: bool,
    dense_mha_metadata_layer_name: LayerNameType,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = True,
    topk_backend: str = "auto",
    use_sm121_4h_prefill: bool = False,
    score_cap_bytes: int = _DEFAULT_INDEXER_SCORE_CAP_MIB * 1024 * 1024,
) -> torch.Tensor:
    del (
        hidden_states,
        k_cache_prefix,
        kv_cache,
        q_quant,
        weights,
        quant_block_size,
        scale_fmt,
        topk_tokens,
        head_dim,
        max_model_len,
        total_seq_lens,
        skip_k_cache_insert,
        use_pcp,
        dense_mha_metadata_layer_name,
        use_fp4_cache,
        dcp_rank,
        dcp_world_size,
        cp_kv_cache_interleave_size,
        skip_topk_buffer_clear,
        topk_backend,
        use_sm121_4h_prefill,
        score_cap_bytes,
    )
    return topk_indices_buffer


direct_register_custom_op(
    op_name="mistral_large5_sparse_attn_indexer",
    op_func=_ml5_sparse_attn_indexer,
    mutates_args=["topk_indices_buffer"],
    fake_impl=_ml5_sparse_attn_indexer_fake,
    dispatch_key=current_platform.dispatch_key,
)


def indexer_cache_row(config: PreTrainedConfig) -> tuple[int, torch.dtype]:
    head_dim = config.index_head_dim
    if getattr(config, "dsa_fp8_indexer", True):
        return head_dim + head_dim // 128 * 4, torch.uint8
    return head_dim, torch.bfloat16


def _draft_row_bytes_per_token(
    vllm_config: VllmConfig, attn_page_size_1_token: int
) -> int:
    spec_config = getattr(vllm_config, "speculative_config", None)
    if spec_config is None or spec_config.draft_model_config is None:
        return 0
    draft = spec_config.draft_model_config.hf_config.get_text_config()
    if (
        getattr(draft, "model_type", None) != "mistral_large5_mtp"
        or getattr(draft, "index_topk", None) is None
    ):
        return 0
    draft_layer_types = getattr(draft, "layer_types", None) or ["full_attention"] * int(
        getattr(draft, "num_hidden_layers", 0)
    )
    draft_attn = sum(lt == "full_attention" for lt in draft_layer_types)
    if not draft_attn:
        return 0
    draft_index_width, draft_index_dtype = indexer_cache_row(draft)
    return draft_attn * (
        attn_page_size_1_token + draft_index_width * draft_index_dtype.itemsize
    )


def packed_hybrid_block_size(
    vllm_config: VllmConfig,
    attn_page_size_1_token: int,
    state_bytes: int,
    alignment: int,
) -> int | None:
    """Block size of a sparse MQA hybrid whose indexers share the attention blocks."""
    config = vllm_config.model_config.hf_text_config
    if getattr(config, "index_topk", None) is None:
        return None
    specs = get_ml5_layer_specs(config)
    num_states = sum(spec.is_linear_attention for spec in specs)
    num_attn = sum(not spec.is_linear_attention for spec in specs)
    num_indexers = sum(spec.has_indexer for spec in specs)
    if not (num_attn and num_states and num_indexers):
        return None
    index_width, index_dtype = indexer_cache_row(config)
    row_bytes_per_token = (
        num_attn * attn_page_size_1_token
        + num_indexers * index_width * index_dtype.itemsize
        + _draft_row_bytes_per_token(vllm_config, attn_page_size_1_token)
    )
    states_per_row = cdiv(num_states, cdiv(num_states, num_attn))
    block_size = alignment * cdiv(
        states_per_row * state_bytes, alignment * row_bytes_per_token
    )
    user_block_size = alignment * cdiv(vllm_config.cache_config.block_size, alignment)
    return max(block_size, user_block_size)


class MistralIndexerCache(nn.Module, AttentionLayerBase):
    """Self-addressed FP8/BF16 key cache of the ML5 DSA indexer."""

    def __init__(
        self,
        *,
        head_dim: int,
        dtype: torch.dtype,
        prefix: str,
        self_addressed: bool = True,
    ) -> None:
        super().__init__()
        self.self_addressed = self_addressed
        self.kv_cache = torch.tensor([], dtype=dtype)
        self.paged_kv_cache = self.kv_cache
        self.head_dim = head_dim
        self.dtype = dtype
        self.prefix = prefix
        self.pages_per_block: int = 1
        self.kernel_block_stride: int = 1
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate sparse-indexer layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        cache = kv_cache.squeeze(1)
        self.kv_cache = cache
        if (
            self.self_addressed
            and cache.ndim == 3
            and cache.shape[1] != _INDEXER_KERNEL_BLOCK_SIZE
        ):
            assert cache.shape[1] % _INDEXER_KERNEL_BLOCK_SIZE == 0, (
                f"Expected indexer block size divisible by {_INDEXER_KERNEL_BLOCK_SIZE}, "
                f"got {cache.shape}"
            )
            page_stride = _INDEXER_KERNEL_BLOCK_SIZE * cache.stride(1)
            assert cache.stride(0) % page_stride == 0, (
                f"Packed indexer block stride {cache.stride(0)} is not divisible by "
                f"64-token page stride {page_stride}"
            )
            self.pages_per_block = cache.shape[1] // _INDEXER_KERNEL_BLOCK_SIZE
            self.kernel_block_stride = cache.stride(0) // page_stride
            num_pages = (
                cache.shape[0] - 1
            ) * self.kernel_block_stride + self.pages_per_block
            self.paged_kv_cache = cache.as_strided(
                (num_pages, _INDEXER_KERNEL_BLOCK_SIZE, cache.shape[2]),
                (page_stride, cache.stride(1), cache.stride(2)),
            )
            _maybe_warmup_deep_gemm_paged_mqa(
                self.paged_kv_cache,
                128,
                _padded_indexer_num_heads(4),
            )
            return
        self.pages_per_block = 1
        self.kernel_block_stride = 1
        self.paged_kv_cache = cache
        if cache.ndim == 3 and cache.shape[2] == 132:
            _maybe_warmup_deep_gemm_paged_mqa(
                self.paged_kv_cache,
                128,
                _padded_indexer_num_heads(4),
            )

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        if self.self_addressed:
            _ensure_self_addressed_spec_registered()
        spec: KVCacheSpec = MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.head_dim,
            dtype=self.dtype,
            cache_role=SparseCacheRole.INDEXER,
            block_stride_alignment=_ML5_PACKED_BLOCK_STRIDE_ALIGNMENT,
        )
        if self.self_addressed:
            spec = SelfAddressedMLASpec.from_spec(spec)
        return spec

    def forward(self) -> None:
        return None

    def get_attn_backend(self) -> type[AttentionBackend]:
        if self.self_addressed:
            return ML5SelfAddressedIndexerBackend
        return DeepseekV32IndexerBackend


class _PagedIndexerCacheRef:
    """View proxy exposing `MistralIndexerCache.paged_kv_cache` to `SparseAttnIndexer`."""

    def __init__(self, k_cache: MistralIndexerCache) -> None:
        self._k_cache = k_cache

    @property
    def prefix(self) -> str:
        return self._k_cache.prefix

    @property
    def kv_cache(self) -> torch.Tensor:
        return self._k_cache.paged_kv_cache


class MistralLarge5Indexer(nn.Module):
    """DSA lightning indexer for ML5 (NoPE, no SSMax, 8 heads padded to 32)."""

    quant_block_size = 128

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
    ) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.topk_tokens = config.index_topk
        self.is_fp8 = getattr(config, "dsa_fp8_indexer", True)
        self.n_heads_padded = (
            _padded_indexer_num_heads(self.n_heads) if self.is_fp8 else self.n_heads
        )
        self.q_amax_floor = float(
            getattr(
                config,
                "dsa_fp8_indexer_q_amax_floor",
                DEFAULT_DSA_FP8_INDEXER_Q_AMAX_FLOOR,
            )
        )
        self.k_amax_floor = float(
            getattr(
                config,
                "dsa_fp8_indexer_k_amax_floor",
                DEFAULT_DSA_FP8_INDEXER_K_AMAX_FLOOR,
            )
        )
        eps = getattr(config, "indexer_norm_eps", 1e-6)

        self.q_input_norm = LayerNorm(hidden_size, eps=eps)
        self.wq_b = ReplicatedLinear(
            hidden_size,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.wq_b",
        )
        self.wk_weights_proj = MergedColumnParallelLinear(
            hidden_size,
            [self.head_dim, self.n_heads],
            bias=False,
            quant_config=None,
            disable_tp=True,
            prefix=f"{prefix}.wk_weights_proj",
        )
        self.k_norm = LayerNorm(self.head_dim, eps=eps)
        self.weights_scale = self.head_dim**-0.5 * self.n_heads**-0.5
        self.topk_indices_buffer = topk_indices_buffer
        self._is_target_layer = prefix.startswith("model.layers.")
        self._enable_ytree_mask = (
            self._is_target_layer and spark_m5_tree_verify_enabled()
        )
        self.use_fused_fp8 = (
            self.is_fp8
            and current_platform.is_cuda()
            and self.head_dim == 128
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
        )

        cache_head_dim, cache_dtype = indexer_cache_row(config)
        self.k_cache = MistralIndexerCache(
            head_dim=cache_head_dim,
            dtype=cache_dtype,
            prefix=f"{prefix}.k_cache",
            self_addressed=True,
        )
        max_total_seq_len = _max_prefill_buffer_size(
            vllm_config, cache_head_dim, cache_dtype
        )
        self.indexer_op = SparseAttnIndexer(
            _PagedIndexerCacheRef(self.k_cache),
            self.quant_block_size,
            "ue8m0",
            self.topk_tokens,
            self.head_dim,
            vllm_config.model_config.max_model_len,
            max_total_seq_len,
            topk_indices_buffer,
            skip_k_cache_insert=self.use_fused_fp8,
        )
        self._score_cap_bytes = _ml5_indexer_score_cap_bytes()
        self._use_sm121_4h_indexer = (
            self.use_fused_fp8
            and self.n_heads == 4
            and self.head_dim == 128
            and not self.indexer_op.use_fp4_cache
            and not self.indexer_op.use_pcp
            and self.indexer_op.dcp_world_size == 1
            and self.indexer_op.candidate_blocks is None
            and not _mqa_logits_use_mx_scales()
            and _ml5_native_4h_indexer_requested()
            and ensure_sm121_ops_loaded()
            and hasattr(torch.ops.m5nano_sm121, "dsa_indexer_score_4h_prefill")
        )
        self._prefill_comm_ctx: (
            tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event] | None
        ) = None
        if self._use_sm121_4h_indexer:
            torch.ops.m5nano_sm121.dsa_indexer_reserve_workspace(
                self._score_cap_bytes,
                torch.device("cuda", torch.cuda.current_device()),
            )

    def bind_prefill_comm_stream(
        self, comm_stream: torch.cuda.Stream | None
    ) -> None:
        """Bind `comm_stream` so TP=2 prefill `AllGather` serializes on PyNCCL stream."""
        if comm_stream is None:
            self._prefill_comm_ctx = None
            return
        ctx = (comm_stream, torch.cuda.Event(), torch.cuda.Event())
        self._prefill_comm_ctx = ctx
        dev_idx = (
            torch.cuda.current_device()
            if comm_stream.device.index is None
            else int(comm_stream.device.index)
        )
        _PREFILL_INDEXER_COMM_STREAMS[dev_idx] = ctx

    def _can_tp2_shard_prefill_indexer(
        self,
        num_tokens: int,
        *,
        override_comm: tuple[Any, int, int] | None = None,
    ) -> tuple[Any, int, DeepseekV32IndexerMetadata] | None:
        if (
            not self.use_fused_fp8
            or not self._use_sm121_4h_indexer
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
            or num_tokens < _ml5_tp2_sharded_indexer_min_tokens()
            or not _ml5_tp2_sharded_indexer_enabled()
        ):
            return None
        if not _DEEP_GEMM_JIT_WARMED and is_deep_gemm_supported() and override_comm is None:
            return None
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if not isinstance(attn_metadata, dict):
            return None
        meta = attn_metadata.get(self.k_cache.prefix)
        if (
            not isinstance(meta, DeepseekV32IndexerMetadata)
            or meta.num_prefills <= 0
            or meta.num_decodes > 0
            or meta.prefill is None
        ):
            return None
        op = self.indexer_op
        if op.use_fp4_cache or op.use_pcp or op.dcp_world_size > 1:
            return None
        if forward_context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
            dense_mha_layer = op.dense_mha_metadata_layer_name
            if dense_mha_layer:
                mla_metadata = attn_metadata.get(dense_mha_layer)
                prefill_mha = getattr(mla_metadata, "prefill", None)
                if (
                    getattr(prefill_mha, "use_dense_mha", False)
                    and getattr(mla_metadata, "num_decode_tokens", -1) == 0
                ):
                    return None
        comm_info = _resolve_indexer_tp2_pynccl(override_comm)
        if comm_info is None:
            return None
        pynccl, rank, _ = comm_info
        return pynccl, rank, meta

    def _forward_tp2_sharded_prefill(
        self,
        hidden_states: torch.Tensor,
        *,
        pynccl: Any,
        rank: int,
        meta: DeepseekV32IndexerMetadata,
        comm_stream_override: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """Shard `q_input_norm + wq_b + q_quant_scale + 4H score + topk` by M/2."""
        num_tokens = int(hidden_states.shape[0])
        dev = hidden_states.device
        encoded_prefix = _encode_layer_name(self.k_cache.prefix)

        # Replicated K projection + LayerNorm + FP8 cache write for all M tokens.
        kw, _ = self.wk_weights_proj(hidden_states)
        k, weights_all = kw.split([self.head_dim, self.n_heads], dim=-1)
        assert self.k_norm.weight is not None and self.k_norm.bias is not None
        torch.ops.vllm.mistral_large5_indexer_k_norm_cache_write(
            k,
            self.k_norm.weight,
            self.k_norm.bias,
            float(self.k_norm.eps),
            self.k_cache.paged_kv_cache,
            encoded_prefix,
            self.k_amax_floor,
        )

        # 64-row block-interleaved M/2 query projection and quantization.
        m_local = tp2_interleaved64_owned_count(num_tokens, rank)
        num_blks = (num_tokens + 63) // 64
        num_pairs = max(1, (num_blks + 1) // 2)
        m_pad = num_pairs * 64
        local_topk_padded = torch.empty(
            (m_pad, self.topk_tokens),
            dtype=self.topk_indices_buffer.dtype,
            device=dev,
        )
        if m_local > 0:
            owned_idx = _get_tp2_interleaved64_owned_table(num_tokens, rank, dev)[
                :m_local
            ]
            h_local = hidden_states.index_select(0, owned_idx)
            w_local = weights_all.index_select(0, owned_idx)
            q_in_local = self.q_input_norm(h_local)
            q_local, _ = self.wq_b(q_in_local)
            q_local = q_local.view(m_local, self.n_heads, self.head_dim)
            q_fp8_local, w_scaled_local = (
                torch.ops.vllm.mistral_large5_indexer_q_quant_scale(
                    q_local,
                    w_local,
                    self.n_heads_padded,
                    self.weights_scale,
                    self.q_amax_floor,
                    local_topk_padded[:m_local],
                    encoded_prefix,
                    True,
                )
            )
        else:
            q_fp8_local = torch.empty(
                (0, self.n_heads_padded, self.head_dim),
                dtype=current_platform.fp8_dtype(),
                device=dev,
            )
            w_scaled_local = torch.empty(
                (0, self.n_heads_padded),
                dtype=torch.float32,
                device=dev,
            )

        comm_ctx = self._prefill_comm_ctx
        if comm_stream_override is not None:
            if comm_ctx is not None and comm_ctx[0] == comm_stream_override:
                active_comm_ctx = comm_ctx
            else:
                active_comm_ctx = (
                    comm_stream_override,
                    torch.cuda.Event(),
                    torch.cuda.Event(),
                )
        else:
            active_comm_ctx = comm_ctx

        assert meta.prefill is not None
        res = _run_tp2_sharded_4h_chunks(
            num_tokens=num_tokens,
            kv_cache=self.k_cache.paged_kv_cache,
            q_quant=q_fp8_local,
            weights=w_scaled_local,
            q_is_local=True,
            local_topk_padded=local_topk_padded,
            topk_tokens=self.topk_tokens,
            head_dim=self.head_dim,
            total_seq_lens=self.indexer_op.max_total_seq_len,
            topk_indices_buffer=self.topk_indices_buffer,
            prefill_metadata=meta.prefill,
            score_cap_bytes=self._score_cap_bytes,
            pynccl=pynccl,
            rank=rank,
            comm_ctx=active_comm_ctx,
        )
        if self._enable_ytree_mask:
            torch.ops.vllm.mistral_large5_indexer_ytree_mask(
                hidden_states, self.topk_indices_buffer
            )
        return res

    def can_compact_prefill_rows(self, num_tokens: int) -> bool:
        """Return True when `forward_selected_rows` can score only `output_indices`."""
        if (
            not self.use_fused_fp8
            or not self._use_sm121_4h_indexer
            or num_tokens <= 1
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
            or (is_deep_gemm_supported() and not _DEEP_GEMM_JIT_WARMED)
        ):
            return False
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if not isinstance(attn_metadata, dict):
            return False
        meta = attn_metadata.get(self.k_cache.prefix)
        if (
            not isinstance(meta, DeepseekV32IndexerMetadata)
            or meta.num_prefills <= 0
            or meta.num_decodes > 0
            or meta.prefill is None
        ):
            return False
        op = self.indexer_op
        if op.use_fp4_cache or op.use_pcp or op.dcp_world_size > 1:
            return False
        if forward_context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
            dense_mha_layer = op.dense_mha_metadata_layer_name
            if dense_mha_layer:
                mla_metadata = attn_metadata.get(dense_mha_layer)
                prefill_mha = getattr(mla_metadata, "prefill", None)
                if (
                    getattr(prefill_mha, "use_dense_mha", False)
                    and getattr(mla_metadata, "num_decode_tokens", -1) == 0
                ):
                    return False
        return True

    def forward_selected_rows(
        self,
        hidden_states: torch.Tensor,
        output_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Wave 4E-1: Write all `M` FP8 indexer keys, score & top-k only `output_indices`."""
        num_tokens = int(hidden_states.shape[0])
        k_out = int(output_indices.shape[0])
        if k_out <= 0 or k_out >= num_tokens or not self.can_compact_prefill_rows(num_tokens):
            full_buf = self.forward(hidden_states)
            idx_i64 = (
                output_indices
                if output_indices.dtype == torch.int64
                else output_indices.to(torch.int64)
            )
            return full_buf.index_select(0, idx_i64)[:, : self.topk_tokens]

        dev = hidden_states.device
        idx_i64 = (
            output_indices
            if output_indices.dtype == torch.int64
            else output_indices.to(torch.int64)
        )
        encoded_prefix = _encode_layer_name(self.k_cache.prefix)

        # 1. Populate self-addressed FP8 key cache for ALL M prompt tokens.
        kw, _ = self.wk_weights_proj(hidden_states)
        k, weights_all = kw.split([self.head_dim, self.n_heads], dim=-1)
        assert self.k_norm.weight is not None and self.k_norm.bias is not None
        torch.ops.vllm.mistral_large5_indexer_k_norm_cache_write(
            k,
            self.k_norm.weight,
            self.k_norm.bias,
            float(self.k_norm.eps),
            self.k_cache.paged_kv_cache,
            encoded_prefix,
            self.k_amax_floor,
        )

        # 2. Project & quantize queries ONLY for the `k_out` request-tail tokens.
        h_sel = hidden_states.index_select(0, idx_i64)
        w_sel = weights_all.index_select(0, idx_i64)
        q_in_sel = self.q_input_norm(h_sel)
        q_sel, _ = self.wq_b(q_in_sel)
        q_sel = q_sel.view(k_out, self.n_heads, self.head_dim)
        compact_topk = torch.full(
            (k_out, self.topk_tokens),
            -1,
            dtype=self.topk_indices_buffer.dtype,
            device=dev,
        )
        q_fp8_sel, w_scaled_sel = (
            torch.ops.vllm.mistral_large5_indexer_q_quant_scale(
                q_sel,
                w_sel,
                self.n_heads_padded,
                self.weights_scale,
                self.q_amax_floor,
                compact_topk,
                encoded_prefix,
                True,
            )
        )

        # 3. Score & select top-k ONLY on chunks containing `output_indices`.
        attn_metadata = get_forward_context().attn_metadata
        assert isinstance(attn_metadata, dict)
        meta = attn_metadata[self.k_cache.prefix]
        assert isinstance(meta, DeepseekV32IndexerMetadata) and meta.prefill is not None

        fp8_dtype = current_platform.fp8_dtype()
        values_spec, scales_spec = _gather_workspace_shapes(
            self.indexer_op.max_total_seq_len, self.head_dim, fp8_dtype, False
        )
        k_quant_full, k_scale_full = current_workspace_manager().get_simultaneous(
            values_spec,
            scales_spec,
        )

        pending_gather_chunk: Any = None
        for chunk in meta.prefill.chunks:
            if not chunk.skip_kv_gather:
                pending_gather_chunk = chunk
            t_start = int(chunk.token_start)
            t_end = int(chunk.token_end)
            in_chunk = (idx_i64 >= t_start) & (idx_i64 < t_end)
            sel_pos = torch.nonzero(in_chunk, as_tuple=False).squeeze(-1)
            m_sel = int(sel_pos.numel())
            if m_sel <= 0:
                continue

            if pending_gather_chunk is not None:
                assert pending_gather_chunk.local_cu_seq_lens is not None
                if pending_gather_chunk.local_total_seq_lens > 0:
                    ops.cp_gather_indexer_k_quant_cache(
                        self.k_cache.paged_kv_cache,
                        k_quant_full[: pending_gather_chunk.max_local_total_seq_lens],
                        k_scale_full[: pending_gather_chunk.max_local_total_seq_lens],
                        pending_gather_chunk.block_table,
                        pending_gather_chunk.local_cu_seq_lens,
                    )
                pending_gather_chunk = None

            k_quant = k_quant_full[: chunk.max_local_total_seq_lens]
            k_scale = k_scale_full[: chunk.max_local_total_seq_lens]
            n_kv = int(k_quant.shape[0])
            if chunk.local_total_seq_lens == 0 or n_kv == 0:
                continue

            rel_idx = idx_i64.index_select(0, sel_pos) - t_start
            ks_sel = chunk.cu_seqlen_ks.index_select(0, rel_idx)
            ke_sel = chunk.cu_seqlen_ke.index_select(0, rel_idx)
            q_sub = q_fp8_sel.index_select(0, sel_pos)[:, :4, :]
            w_sub = w_scaled_sel.index_select(0, sel_pos)[:, :4]
            sel_topk = torch.full(
                (m_sel, self.topk_tokens),
                -1,
                dtype=compact_topk.dtype,
                device=dev,
            )
            k_scale_f32 = k_scale.view(torch.float32).squeeze(-1)
            sub_step = compute_ml5_indexer_subchunk_rows(n_kv, self._score_cap_bytes)
            for q_off in range(0, m_sel, sub_step):
                sub_rows = min(sub_step, m_sel - q_off)
                ks_sub = ks_sel[q_off : q_off + sub_rows]
                ke_sub = ke_sel[q_off : q_off + sub_rows]
                scores_view = torch.ops.m5nano_sm121.dsa_indexer_score_4h_prefill(
                    q_sub[q_off : q_off + sub_rows],
                    w_sub[q_off : q_off + sub_rows],
                    k_quant,
                    k_scale_f32,
                    ks_sub,
                    ke_sub,
                )
                _run_ml5_prefill_topk(
                    scores_view,
                    ks_sub,
                    ke_sub,
                    sel_topk[q_off : q_off + sub_rows],
                    sub_rows,
                    self.topk_tokens,
                )
            compact_topk.index_copy_(0, sel_pos, sel_topk)

        self.topk_indices_buffer[:num_tokens, : self.topk_tokens].index_copy_(
            0, idx_i64, compact_topk
        )
        return compact_topk

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        override_comm: tuple[Any, int, int] | None = None,
        comm_stream_override: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        sharded = self._can_tp2_shard_prefill_indexer(
            int(hidden_states.shape[0]),
            override_comm=override_comm,
        )
        if sharded is not None:
            pynccl, rank, meta = sharded
            return self._forward_tp2_sharded_prefill(
                hidden_states,
                pynccl=pynccl,
                rank=rank,
                meta=meta,
                comm_stream_override=comm_stream_override,
            )
        q_in = self.q_input_norm(hidden_states)
        q, _ = self.wq_b(q_in)
        q = q.view(-1, self.n_heads, self.head_dim)
        kw, _ = self.wk_weights_proj(hidden_states)
        k, weights = kw.split([self.head_dim, self.n_heads], dim=-1)

        if self.use_fused_fp8:
            encoded_prefix = _encode_layer_name(self.k_cache.prefix)
            q_fp8, weights = torch.ops.vllm.mistral_large5_indexer_q_quant_scale(
                q,
                weights,
                self.n_heads_padded,
                self.weights_scale,
                self.q_amax_floor,
                self.topk_indices_buffer,
                encoded_prefix,
                self._use_sm121_4h_indexer,
            )
            assert self.k_norm.weight is not None and self.k_norm.bias is not None
            torch.ops.vllm.mistral_large5_indexer_k_norm_cache_write(
                k,
                self.k_norm.weight,
                self.k_norm.bias,
                float(self.k_norm.eps),
                self.k_cache.paged_kv_cache,
                encoded_prefix,
                self.k_amax_floor,
            )
            op = self.indexer_op
            res = torch.ops.vllm.mistral_large5_sparse_attn_indexer(
                hidden_states,
                encoded_prefix,
                self.k_cache.paged_kv_cache,
                q_fp8,
                weights,
                op.quant_block_size,
                op.scale_fmt,
                op.topk_tokens,
                op.head_dim,
                op.max_model_len,
                op.max_total_seq_len,
                op.topk_indices_buffer,
                op.skip_k_cache_insert,
                op.use_pcp,
                _encode_layer_name(op.dense_mha_metadata_layer_name),
                op.use_fp4_cache,
                op.dcp_rank,
                op.dcp_world_size,
                op.cp_kv_cache_interleave_size,
                True,
                op.topk_backend,
                self._use_sm121_4h_indexer,
                self._score_cap_bytes,
            )
            if self._enable_ytree_mask:
                torch.ops.vllm.mistral_large5_indexer_ytree_mask(
                    hidden_states, self.topk_indices_buffer
                )
            return res

        k = self.k_norm(k)
        if self.n_heads_padded != self.n_heads:
            pad_heads = self.n_heads_padded - self.n_heads
            q = F.pad(q, (0, 0, 0, pad_heads))
            weights = F.pad(weights, (0, pad_heads))

        if not self.is_fp8:
            weights = weights * self.weights_scale
            res = self.indexer_op(hidden_states, q, k, weights)
            if self._enable_ytree_mask:
                torch.ops.vllm.mistral_large5_indexer_ytree_mask(
                    hidden_states, self.topk_indices_buffer
                )
            return res

        q_fp8, q_scale = per_token_group_quant_fp8(
            q.reshape(-1, self.head_dim),
            self.quant_block_size,
            column_major_scales=False,
            use_ue8m0=True,
        )
        q_fp8 = q_fp8.view(-1, self.n_heads_padded, self.head_dim)
        q_scale = q_scale.view(-1, self.n_heads_padded)
        weights = weights * q_scale * self.weights_scale
        res = self.indexer_op(hidden_states, q_fp8, k, weights)
        if self._enable_ytree_mask:
            torch.ops.vllm.mistral_large5_indexer_ytree_mask(
                hidden_states, self.topk_indices_buffer
            )
        return res
