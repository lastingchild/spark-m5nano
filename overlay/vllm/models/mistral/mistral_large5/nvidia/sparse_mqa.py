# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-k sparse attention for MQA layers with K and V of head size 256 (SM90/SM100/SM12x)."""

import functools
import os
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, cast

import numpy as np
import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm import _custom_ops as ops
import torch.nn.functional as F

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import get_dcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.models.mistral.mistral_large5.nvidia.indexer import MistralLarge5Indexer
from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
    ensure_sm121_ops_loaded,
    sm121_bf16_small_m_max_tokens,
)
from vllm.models.mistral.mistral_large5.nvidia.sp_residual import _active_sp
from vllm.utils import flashinfer as vllm_flashinfer
from vllm.models.mistral.mistral_large5.nvidia.sp_residual import call_row_parallel
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    write_fp8_rows,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import (
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fp8_gather_bf16,
    triton_sparse_mqa_fwd,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends import fa_utils
from vllm.v1.attention.backends.mla.sparse_utils import (
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
    triton_filter_and_convert_dcp_index,
)
from vllm.v1.attention.backends.registry import (
    AttentionBackendEnum,
    register_backend,
)
from vllm.v1.attention.backends.utils import (
    split_decodes_and_prefills,
    split_prefill_chunks,
)
from vllm.v1.attention.ops.dcp import MLADCPManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

_HEAD_SIZE = 256
_MAX_NUM_HEADS = 128

_ROWS_PER_PREFILL_QUERY = 256
_HOPPER_SMALL_HEAD_ROWS_PER_QUERY = 160
_HOPPER_ROWS_PER_64HEAD_TILE = 560


def _align_blocks_to_rows(spec: AttentionSpec, rows: int = 1) -> AttentionSpec:
    if hasattr(spec, "block_stride_alignment"):
        return replace(
            spec, block_stride_alignment=rows * spec.state_content_size_bytes
        )
    return spec


def _rows_per_prefill_query(num_heads: int) -> int:
    if current_platform.is_cuda() and current_platform.is_device_capability_family(
        120
    ):
        # On SM12x (GB10), direct FP8 `triton_sparse_mqa_fp8_fwd` halves L2 KV
        # bandwidth and is 1.5x faster than BF16 gather + `triton_sparse_mqa_fwd`.
        return 0
    if current_platform.is_cuda() and current_platform.is_device_capability_family(100):
        return _ROWS_PER_PREFILL_QUERY
    if num_heads <= 32:
        return _HOPPER_SMALL_HEAD_ROWS_PER_QUERY
    return _HOPPER_ROWS_PER_64HEAD_TILE * ((num_heads + 63) // 64)


def num_fp8_prefills(
    query_lens: np.ndarray,
    seq_lens: np.ndarray,
    rows_per_prefill_query: int = _ROWS_PER_PREFILL_QUERY,
) -> int:
    saved = query_lens.astype(np.int64) * rows_per_prefill_query - seq_lens
    suffix = np.concatenate((np.cumsum(saved[::-1])[::-1], [0]))
    return int(np.argmax(suffix))


def _prefill_workspace_rows(vllm_config: VllmConfig) -> int:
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
    return max_model_len * factor


_SPARSE_MQA_KERNEL_NAMES = (
    "flash_mla_sparse_mqa_fwd",
    "flash_mla_sparse_mqa_fp8_fwd",
    "sparse_mqa_fp8_gather_bf16",
)


@functools.cache
def _sm100_sparse_mqa_kernels() -> tuple[Any, Any, Any] | None:
    try:
        from vllm.third_party.flashmla import flash_mla_interface as flashmla

        if hasattr(torch.ops._flashmla_C, "sparse_mqa_prefill_fwd") and all(
            hasattr(flashmla, name) for name in _SPARSE_MQA_KERNEL_NAMES
        ):
            logger.info_once("SPARSE_MQA runs vLLM's FlashMLA kernels on SM100.")
            return tuple(getattr(flashmla, n) for n in _SPARSE_MQA_KERNEL_NAMES)
    except ImportError:
        pass
    return None


class MistralSparseMQABackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8_ds_mla",
    ]
    forward_includes_kv_cache_update: bool = False

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (
            KVCacheLayout.BLHNC,
            KVCacheLayout.LBNHC,
            KVCacheLayout.LBHNC,
            KVCacheLayout.BLNHC,
            KVCacheLayout.BHLNC,
            KVCacheLayout.LHBNC,
        )

    @staticmethod
    def get_name() -> str:
        return "MISTRAL_SPARSE_MQA"

    @staticmethod
    def get_impl_cls() -> type["SparseMQAImpl"]:
        return SparseMQAImpl

    @staticmethod
    def get_builder_cls() -> type["SparseMQAMetadataBuilder"]:
        return SparseMQAMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        del kv_cache_spec
        return [MultipleOf(64)]

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [_HEAD_SIZE]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if spec.dtype == torch.uint8:  # fp8_ds_mla: FP8 K and V, and 4 scales
            spec = replace(spec, state_content_bytes=FP8_ROW_BYTES)
        return _align_blocks_to_rows(spec)

    @classmethod
    def supports_head_size_v(cls, head_size: int, head_size_v: int) -> bool:
        del head_size
        return head_size_v == _HEAD_SIZE

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major in (9, 10, 12)

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return True


@dataclass
class SparseMQAPrefillChunk:
    tokens: slice
    requests: slice
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    workspace_starts: torch.Tensor
    num_rows: int
    rows: torch.Tensor | None = field(default=None, compare=False)


@dataclass
class SparseMQAPrefill:
    request_ids: torch.Tensor
    workspace_starts: torch.Tensor
    chunks: list[SparseMQAPrefillChunk]


@dataclass
class SparseMQAMetadata(AttentionMetadata):
    num_actual_tokens: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    token_to_req: torch.Tensor
    num_fp8_tokens: int = 0
    prefill: SparseMQAPrefill | None = None
    cold_single_prefill_len: int = 0
    cold_dense_cu_seqlens: torch.Tensor | None = None


class SparseMQAMetadataBuilder(AttentionMetadataBuilder[SparseMQAMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_varlen_decode_cudagraph: ClassVar[bool] = True
    supports_update_block_table = True
    supports_draft_decode_metadata_update = True

    def update_draft_decode_metadata(self, metadata: SparseMQAMetadata) -> None:
        del metadata

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self.token_to_req_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )
        self.is_fp8 = kv_cache_spec.dtype == torch.uint8
        self.index_topk = int(
            getattr(vllm_config.model_config.hf_text_config, "index_topk", 2048)
        )
        if self.is_fp8:
            self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
            self.workspace_rows = _prefill_workspace_rows(vllm_config)
            local_heads = vllm_config.model_config.get_num_attention_heads(
                vllm_config.parallel_config
            )
            self.rows_per_prefill_query = _rows_per_prefill_query(local_heads)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SparseMQAMetadata:
        del common_prefix_len, fast_build
        assert (
            self.dcp_size == 1 or common_attn_metadata.dcp_local_seq_lens is not None
        ), f"DCP={self.dcp_size} requires dcp_local_seq_lens"
        metadata = SparseMQAMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
            token_to_req=common_attn_metadata.token_to_req_indices(
                self.token_to_req_buffer
            ),
        )
        if not self.is_fp8 or self.dcp_size > 1:
            return metadata
        assert self.reorder_batch_threshold is not None
        num_decodes, num_prefills, _, _ = split_decodes_and_prefills(
            common_attn_metadata, decode_threshold=self.reorder_batch_threshold
        )
        query_start_loc = common_attn_metadata.query_start_loc_cpu.numpy()
        cold_single_len = 0
        cold_cu: torch.Tensor | None = None
        if (
            self.rows_per_prefill_query == 0
            and num_decodes == 0
            and num_prefills == 1
            and common_attn_metadata.num_reqs == 1
        ):
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            if seq_lens_cpu is not None:
                q_len = int(query_start_loc[1] - query_start_loc[0])
                s_len = int(seq_lens_cpu[0])
                if q_len == s_len and q_len >= 128:
                    cold_single_len = q_len
                    n_dense = min(q_len, self.index_topk)
                    cold_cu = torch.tensor(
                        [0, n_dense], dtype=torch.int32, device=self.device
                    )
        if num_prefills:
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            prefills = slice(num_decodes, num_decodes + num_prefills)
            num_short = num_fp8_prefills(
                np.diff(query_start_loc[num_decodes : prefills.stop + 1]),
                seq_lens_cpu[prefills].numpy(),
                self.rows_per_prefill_query,
            )
            num_decodes += num_short
            num_prefills -= num_short
        num_fp8_tokens = int(query_start_loc[num_decodes])
        return replace(
            metadata,
            num_fp8_tokens=num_fp8_tokens,
            cold_single_prefill_len=cold_single_len,
            cold_dense_cu_seqlens=cold_cu,
            prefill=self._build_prefill(
                common_attn_metadata, num_decodes, num_prefills, num_fp8_tokens
            )
            if num_prefills
            else None,
        )

    def _build_prefill(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        first_prefill: int,
        num_prefills: int,
        num_fp8_tokens: int,
    ) -> SparseMQAPrefill:
        query_start_loc = common_attn_metadata.query_start_loc_cpu.numpy()
        seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
        assert seq_lens_cpu is not None
        requests = slice(first_prefill, first_prefill + num_prefills)
        prefill_seq_lens = seq_lens_cpu[requests]
        query_lens = np.diff(query_start_loc[first_prefill : requests.stop + 1])

        num_tokens = common_attn_metadata.num_actual_tokens
        request_ids_cpu = torch.full((num_tokens,), -1, dtype=torch.int32)
        request_ids_cpu[num_fp8_tokens : num_fp8_tokens + query_lens.sum()] = (
            torch.from_numpy(
                np.repeat(np.arange(num_prefills, dtype=np.int32), query_lens)
            )
        )
        starts_cpu = torch.zeros(num_prefills, dtype=torch.int32)
        starts_cpu[1:] = torch.cumsum(prefill_seq_lens[:-1], dim=0)
        workspace_starts = torch.empty(
            num_prefills, dtype=torch.int32, device=self.device
        )
        chunks = []
        for start, end in split_prefill_chunks(prefill_seq_lens, self.workspace_rows):
            starts_cpu[start:end] -= starts_cpu[start].item()
            chunk_requests = slice(first_prefill + start, first_prefill + end)
            chunks.append(
                SparseMQAPrefillChunk(
                    tokens=slice(
                        int(query_start_loc[chunk_requests.start]),
                        int(query_start_loc[chunk_requests.stop]),
                    ),
                    requests=chunk_requests,
                    block_table=common_attn_metadata.block_table_tensor[chunk_requests],
                    seq_lens=common_attn_metadata.seq_lens[chunk_requests],
                    workspace_starts=workspace_starts[start:end],
                    num_rows=int(prefill_seq_lens[start:end].sum()),
                )
            )
        workspace_starts.copy_(starts_cpu.pin_memory(), non_blocking=True)
        return SparseMQAPrefill(
            request_ids=request_ids_cpu.pin_memory().to(self.device, non_blocking=True),
            workspace_starts=workspace_starts,
            chunks=chunks,
        )

    def update_block_table(
        self,
        metadata: SparseMQAMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> SparseMQAMetadata:
        prefill = metadata.prefill
        if prefill is not None:
            prefill = replace(
                prefill,
                chunks=[
                    replace(chunk, block_table=blk_table[chunk.requests], rows=None)
                    for chunk in prefill.chunks
                ],
            )
        return replace(
            metadata, block_table=blk_table, slot_mapping=slot_mapping, prefill=prefill
        )


class SparseMQAImpl(AttentionImpl[SparseMQAMetadata]):
    supports_dcp: bool = True
    can_return_lse_for_decode: bool = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
    ) -> None:
        if alibi_slopes is not None or sliding_window is not None:
            raise NotImplementedError("SPARSE_MQA supports no ALiBi or sliding window")
        if logits_soft_cap:
            raise NotImplementedError("SPARSE_MQA supports no logits soft cap")
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError("SPARSE_MQA only supports decoder attention")
        if self.pcp_world_size > 1:
            raise NotImplementedError(
                "SPARSE_MQA supports no prefill context parallelism"
            )
        if num_kv_heads != 1:
            raise NotImplementedError("SPARSE_MQA needs exactly one KV head")
        if kv_cache_dtype not in MistralSparseMQABackend.supported_kv_cache_dtypes:
            raise NotImplementedError(
                "SPARSE_MQA needs a 16-bit or fp8_ds_mla KV cache, got "
                f"{kv_cache_dtype!r}"
            )
        if head_size != _HEAD_SIZE:
            raise NotImplementedError(f"SPARSE_MQA needs head size {_HEAD_SIZE}")
        if num_heads * self.dcp_world_size > _MAX_NUM_HEADS:
            raise NotImplementedError(
                f"SPARSE_MQA supports at most {_MAX_NUM_HEADS} heads per rank "
                "times the DCP size"
            )
        self.is_fp8 = kv_cache_dtype == "fp8_ds_mla"
        sm100_kernels = (
            _sm100_sparse_mqa_kernels()
            if current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
            else None
        )
        bf16_kernel = sm100_kernels[0] if sm100_kernels is not None else triton_sparse_mqa_fwd
        self.kernel = bf16_kernel
        self.fp8_kv_cache_scale_floor = 0.0
        if self.is_fp8:
            if sm100_kernels is not None:
                self.kernel = sm100_kernels[1]
                self.dequantize_rows = sm100_kernels[2]
            else:
                self.kernel = triton_sparse_mqa_fp8_fwd
                self.dequantize_rows = triton_sparse_mqa_fp8_gather_bf16
            vllm_config = get_current_vllm_config()
            self.prefill_kernel = bf16_kernel
            workspace_rows = _prefill_workspace_rows(vllm_config)
            self.workspace_spec = (
                (workspace_rows, 1, 2 * _HEAD_SIZE),
                torch.bfloat16,
            )
            current_workspace_manager().get_simultaneous(self.workspace_spec)
            text_config = vllm_config.model_config.hf_text_config
            self.fp8_kv_cache_scale_floor = float(
                getattr(text_config, "dsa_fp8_kv_cache_scale_floor", 0.0)
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = 1
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self._use_sm121_sparse_mqa = (
            self.is_fp8
            and self.dcp_world_size == 1
            and 1 <= self.num_heads <= 16
            and os.environ.get("SPARK_M5_NATIVE_SPARSE_MQA", "1") != "0"
            and ensure_sm121_ops_loaded()
            and hasattr(torch.ops.m5nano_sm121, "sparse_mqa_fp8_decode")
        )
        self._use_sm121_sparse_mqa_prefill = (
            self._use_sm121_sparse_mqa
            and os.environ.get("SPARK_M5_NATIVE_SPARSE_MQA_PREFILL", "1") != "0"
            and hasattr(torch.ops.m5nano_sm121, "sparse_mqa_fp8_prefill")
        )
        self._sm121_sparse_mqa_decode_max_m = max(
            1,
            min(128, int(os.environ.get("SPARK_M5_SPARSE_MQA_DECODE_MAX_M", "128"))),
        )
        if self._use_sm121_sparse_mqa:
            torch.ops.m5nano_sm121.sparse_mqa_reserve_workspace(
                self._sm121_sparse_mqa_decode_max_m,
                self.num_heads,
                torch.device("cuda", torch.cuda.current_device()),
            )
        if self.dcp_world_size > 1:
            vllm_config = get_current_vllm_config()
            self.cp_kv_cache_interleave_size = (
                vllm_config.parallel_config.cp_kv_cache_interleave_size
            )
            self.dcp_manager = MLADCPManager(
                vllm_config=vllm_config,
                device=get_dcp_group().device,
                num_heads=num_heads,
                query_head_dim=head_size,
                output_head_dim=head_size,
                query_dtype=cast("torch.dtype", vllm_config.model_config.dtype),
                output_dtype=cast("torch.dtype", vllm_config.model_config.dtype),
                padded_num_heads=None,
                is_lse_base_on_e=True,
                use_pcp=False,
            )

    def _run_fp8_attn(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        valid_counts: torch.Tensor | None,
        out: torch.Tensor,
    ) -> None:
        dec_max_m = getattr(self, "_sm121_sparse_mqa_decode_max_m", 128)
        if self._use_sm121_sparse_mqa and 0 < q.shape[0] <= dec_max_m:
            torch.ops.m5nano_sm121.sparse_mqa_fp8_decode(
                q, kv, indices, valid_counts, out, self.scale
            )
            return
        if self._use_sm121_sparse_mqa_prefill and q.shape[0] > dec_max_m:
            torch.ops.m5nano_sm121.sparse_mqa_fp8_prefill(
                q, kv, indices, valid_counts, out, self.scale
            )
            return
        self.kernel(q, kv, indices, self.scale, None, valid_counts, out)

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.is_fp8:
            write_fp8_rows(
                key,
                value,
                kv_cache[:, 0],
                slot_mapping,
                scale_floor=self.fp8_kv_cache_scale_floor,
            )
            return
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        ops.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            cast("Any", layer)._k_scale,
            cast("Any", layer)._v_scale,
        )

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: SparseMQAMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del key, value
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("SPARSE_MQA supports no fused output quant")
        if attn_metadata is None:
            return output.fill_(0)
        num_tokens = attn_metadata.num_actual_tokens
        query, output = query[:num_tokens], output[:num_tokens]
        topk_indices = cast("Any", layer).topk_indices_buffer[:num_tokens]
        page_size = kv_cache.shape[2]
        rows, block_stride_rows = flat_kv_row_view(kv_cache[:, 0], page_size)
        if self.dcp_world_size > 1:
            output.copy_(
                self._forward_dcp(
                    query,
                    rows,
                    attn_metadata.token_to_req[:num_tokens],
                    attn_metadata.block_table,
                    topk_indices,
                    page_size,
                    block_stride_rows,
                )
            )
            return output
        prefill = attn_metadata.prefill
        fa_varlen = getattr(fa_utils, "flash_attn_varlen_func", None)
        if (
            prefill is None
            and self.is_fp8
            and fa_varlen is not None
            and attn_metadata.cold_single_prefill_len == num_tokens
            and attn_metadata.cold_dense_cu_seqlens is not None
            and not torch.cuda.is_current_stream_capturing()
        ):
            n_dense = min(num_tokens, topk_indices.shape[1])
            kv = rows.unsqueeze(1)
            (workspace,) = current_workspace_manager().get_simultaneous(
                self.workspace_spec
            )
            dense_slots = _slot_mapping_to_flat_rows(
                attn_metadata.slot_mapping[:n_dense],
                page_size,
                block_stride_rows,
            )
            dense_kv = self.dequantize_rows(kv, dense_slots, workspace[:n_dense])
            cu = attn_metadata.cold_dense_cu_seqlens
            fa_varlen(
                query[:n_dense],
                dense_kv[:, :, : self.head_size],
                dense_kv[:, :, self.head_size :],
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=n_dense,
                max_seqlen_k=n_dense,
                softmax_scale=self.scale,
                causal=True,
                out=output[:n_dense],
            )
            if num_tokens > n_dense:
                tail_indices, tail_valid = triton_convert_req_index_to_global_index(
                    attn_metadata.token_to_req[n_dense:num_tokens],
                    attn_metadata.block_table,
                    topk_indices[n_dense:num_tokens],
                    BLOCK_SIZE=page_size,
                    BLOCK_STRIDE_ROWS=block_stride_rows,
                    NUM_TOPK_TOKENS=topk_indices.shape[1],
                    HAS_PREFILL_WORKSPACE=False,
                    prefill_workspace_request_ids=None,
                    prefill_workspace_starts=None,
                    return_valid_counts=True,
                )
                self._run_fp8_attn(
                    query[n_dense:],
                    kv,
                    tail_indices.unsqueeze(1),
                    tail_valid,
                    output[n_dense:],
                )
            return output
        global_indices, valid_counts = triton_convert_req_index_to_global_index(
            attn_metadata.token_to_req[:num_tokens],
            attn_metadata.block_table,
            topk_indices,
            BLOCK_SIZE=page_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
            HAS_PREFILL_WORKSPACE=prefill is not None,
            prefill_workspace_request_ids=None
            if prefill is None
            else prefill.request_ids,
            prefill_workspace_starts=None
            if prefill is None
            else prefill.workspace_starts,
            return_valid_counts=True,
        )
        kv = rows.unsqueeze(1)
        indices = global_indices.unsqueeze(1)
        if prefill is None:
            self._run_fp8_attn(query, kv, indices, valid_counts, output)
            return output
        fp8 = slice(attn_metadata.num_fp8_tokens)
        if fp8.stop:
            self._run_fp8_attn(
                query[fp8],
                kv,
                indices[fp8],
                valid_counts[fp8],
                output[fp8],
            )
        (workspace,) = current_workspace_manager().get_simultaneous(self.workspace_spec)
        for chunk in prefill.chunks:
            if chunk.rows is None:
                chunk.rows = _workspace_rows(chunk, page_size, block_stride_rows)
            chunk_kv = self.dequantize_rows(kv, chunk.rows, workspace[: chunk.num_rows])
            self.prefill_kernel(
                query[chunk.tokens],
                chunk_kv,
                indices[chunk.tokens],
                self.scale,
                None,
                valid_counts[chunk.tokens],
                output[chunk.tokens],
            )
        return output

    def _forward_dcp(
        self,
        query: torch.Tensor,
        rows: torch.Tensor,
        token_to_req: torch.Tensor,
        block_table: torch.Tensor,
        topk_indices: torch.Tensor,
        page_size: int,
        block_stride_rows: int,
    ) -> torch.Tensor:
        assert self.dcp_manager.query_gather is not None
        query = self.dcp_manager.query_gather(query.contiguous())
        local_indices, valid_counts = triton_filter_and_convert_dcp_index(
            token_to_req,
            block_table,
            topk_indices,
            dcp_size=self.dcp_world_size,
            dcp_rank=self.dcp_rank,
            cp_kv_cache_interleave_size=self.cp_kv_cache_interleave_size,
            BLOCK_SIZE=page_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
            return_valid_counts=True,
        )
        out, _, lse = self.kernel(
            query,
            rows.unsqueeze(1),
            local_indices.unsqueeze(1),
            self.scale,
            None,
            valid_counts,
        )
        return self.dcp_manager.combine(out, lse)  # type: ignore[call-arg]


def _slot_mapping_to_flat_rows(
    slot_mapping: torch.Tensor,
    page_size: int,
    block_stride_rows: int,
) -> torch.Tensor:
    """Map logical `block_id * page_size + offset` slots to physical rows in
    `flat_kv_row_view` (`block_id * block_stride_rows + offset`).

    In unified `BLHNC` hybrid pools, other layers' pages and GDP recurrent
    states sit between consecutive blocks of a Sparse-MQA cache, so
    `block_stride_rows > page_size` and block 0 is reserved as the null block.
    """
    if block_stride_rows == page_size:
        return slot_mapping.to(torch.int32)
    slots_i64 = slot_mapping.to(torch.int64)
    phys_rows = (
        torch.div(slots_i64, page_size, rounding_mode="floor") * block_stride_rows
        + torch.remainder(slots_i64, page_size)
    )
    return torch.where(slots_i64 >= 0, phys_rows, -1).to(torch.int32)


def _workspace_rows(
    chunk: SparseMQAPrefillChunk, page_size: int, block_stride_rows: int
) -> torch.Tensor:
    device = chunk.seq_lens.device
    requests = torch.repeat_interleave(
        torch.arange(chunk.seq_lens.shape[0], device=device),
        chunk.seq_lens,
        output_size=chunk.num_rows,
    )
    positions = (
        torch.arange(chunk.num_rows, device=device) - chunk.workspace_starts[requests]
    )
    blocks = chunk.block_table[requests, positions // page_size]
    return (blocks * block_stride_rows + positions % page_size).to(torch.int32)


if "MISTRAL_SPARSE_MQA" in AttentionBackendEnum._member_map_:
    register_backend(AttentionBackendEnum["MISTRAL_SPARSE_MQA"])(
        MistralSparseMQABackend
    )
else:
    register_backend(AttentionBackendEnum.CUSTOM)(MistralSparseMQABackend)


class MistralSparseMQAAttention(nn.Module):
    """Sparse MQA (DSA) attention layer for Mistral Large 5 (NoPE)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        has_indexer: bool,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        quant_config = vllm_config.quant_config
        cache_config = vllm_config.cache_config
        hidden_size = config.hidden_size
        total_num_heads = config.num_attention_heads
        total_num_kv_heads = config.num_key_value_heads
        head_dim = getattr(config, "head_dim", hidden_size // total_num_heads)
        v_head_dim = getattr(config, "v_head_dim", None) or head_dim

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            head_dim,
            total_num_heads,
            total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
            v_head_size=v_head_dim,
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.head_dim = head_dim
        self.v_head_dim = v_head_dim
        self.q_size = self.num_heads * head_dim
        self.kv_size = self.num_kv_heads * head_dim
        self.v_size = self.num_kv_heads * v_head_dim
        self.scaling = head_dim**-0.5

        self.o_proj = RowParallelLinear(
            total_num_heads * v_head_dim,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.indexer: MistralLarge5Indexer | None = (
            MistralLarge5Indexer(
                vllm_config=vllm_config,
                config=config,
                topk_indices_buffer=topk_indices_buffer,
                prefix=f"{prefix}.indexer",
            )
            if has_indexer
            else None
        )

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            head_size_v=self.v_head_dim,
            prefix=f"{prefix}.attn",
            attn_type=AttentionType.DECODER,
            attn_backend=MistralSparseMQABackend,
        )
        self.attn.register_buffer(
            "topk_indices_buffer", topk_indices_buffer, persistent=False
        )

    def _apply_o_proj(
        self,
        attn_output: torch.Tensor,
        out_packed: tuple[torch.Tensor, int] | None = None,
    ) -> torch.Tensor:
        o_w = getattr(self.o_proj, "weight", None)
        max_small_m = sm121_bf16_small_m_max_tokens()
        if out_packed is not None and not self.o_proj.reduce_results and _active_sp.get() is None:
            packed_buf, col_offset = out_packed
            if (
                attn_output.ndim == 2
                and attn_output.dtype == torch.bfloat16
                and not isinstance(self.o_proj, BaseLayerWithLoRA)
                and isinstance(self.o_proj.quant_method, UnquantizedLinearMethod)
                and getattr(self.o_proj, "bias", None) is None
                and isinstance(o_w, torch.Tensor)
                and o_w.dtype == torch.bfloat16
                and hasattr(torch.ops.vllm, "sm121_bf16_gemv_into_packed")
            ):
                num_out = int(o_w.shape[0])
                torch.ops.vllm.sm121_bf16_gemv_into_packed(
                    packed_buf,
                    col_offset,
                    num_out,
                    attn_output,
                    o_w,
                    None,
                    max_small_m,
                )
                return packed_buf.narrow(1, col_offset, num_out)
            o_ws = getattr(self.o_proj, "weight_scale", None)
            if (
                attn_output.ndim == 2
                and attn_output.dtype == torch.bfloat16
                and not isinstance(self.o_proj, BaseLayerWithLoRA)
                and isinstance(o_w, torch.Tensor)
                and o_w.dtype == torch.float8_e4m3fn
                and isinstance(o_ws, torch.Tensor)
                and o_ws.dtype == torch.uint8
                and hasattr(torch.ops.vllm, "sm121_mxfp8_linear_into_packed")
            ):
                from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
                    _sm121_small_m_gemv_max_tokens,
                )

                num_out = int(o_w.shape[0])
                torch.ops.vllm.sm121_mxfp8_linear_into_packed(
                    packed_buf,
                    col_offset,
                    num_out,
                    attn_output,
                    None,
                    None,
                    o_w,
                    o_ws,
                    getattr(self.o_proj, "bias", None),
                    _sm121_small_m_gemv_max_tokens(),
                )
                return packed_buf.narrow(1, col_offset, num_out)

        if (
            max_small_m > 0
            and _active_sp.get() is None
            and attn_output.ndim == 2
            and 1 <= int(attn_output.shape[0]) <= max_small_m
            and attn_output.dtype == torch.bfloat16
            and not isinstance(self.o_proj, BaseLayerWithLoRA)
            and isinstance(self.o_proj.quant_method, UnquantizedLinearMethod)
            and getattr(self.o_proj, "bias", None) is None
            and isinstance(o_w, torch.Tensor)
            and o_w.dtype == torch.bfloat16
        ):
            proj = torch.ops.vllm.sm121_bf16_gemv_dispatch(
                attn_output, o_w, None, False, max_small_m
            )
            if self.o_proj.reduce_results and self.o_proj.tp_size > 1:
                from vllm.distributed import tensor_model_parallel_all_reduce

                proj = tensor_model_parallel_all_reduce(proj)
            if out_packed is not None:
                packed_buf, col_offset = out_packed
                dst = packed_buf.narrow(1, col_offset, int(proj.shape[1]))
                dst.copy_(proj)
                return dst
            return proj

        output, _ = call_row_parallel(self.o_proj, attn_output)
        if out_packed is not None:
            packed_buf, col_offset = out_packed
            dst = packed_buf.narrow(1, col_offset, int(output.shape[1]))
            dst.copy_(output)
            return dst
        return output

    def _split_project_last_token_q_and_full_kv(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        normed_hidden_states: torch.Tensor | None,
        idx_i64: torch.Tensor,
        num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Project `[wk, wv]` (`512` cols) on `num_tokens` rows and `wq` only on `idx_i64`."""
        if (
            isinstance(self.qkv_proj, BaseLayerWithLoRA)
            or getattr(self.qkv_proj, "bias", None) is not None
            or (self.q_size % 128) != 0
            or ((self.kv_size + self.v_size) % 128) != 0
        ):
            return None
        w = getattr(self.qkv_proj, "weight", None)
        if not isinstance(w, torch.Tensor) or w.ndim != 2 or not w.is_contiguous():
            return None
        k_in = int(w.shape[1])
        kv_cols = self.kv_size + self.v_size
        if int(w.shape[0]) != self.q_size + kv_cols or (k_in % 128) != 0:
            return None

        hs_bf16 = (
            normed_hidden_states
            if isinstance(normed_hidden_states, torch.Tensor)
            else (hidden_states if isinstance(hidden_states, torch.Tensor) else None)
        )
        if hs_bf16 is None or hs_bf16.dtype != torch.bfloat16:
            return None
        hs_all = hs_bf16[:num_tokens]
        hs_sel = hs_all.index_select(0, idx_i64)

        w_q = w[: self.q_size]
        w_kv = w[self.q_size :]

        if isinstance(self.qkv_proj.quant_method, UnquantizedLinearMethod) and w.dtype == torch.bfloat16:
            kv_all = F.linear(hs_all, w_kv)
            max_small_m = sm121_bf16_small_m_max_tokens()
            q_sel = torch.ops.vllm.sm121_bf16_gemv_dispatch(
                hs_sel, w_q, None, False, max_small_m
            )
            key, value = kv_all.split([self.kv_size, self.v_size], dim=-1)
            return q_sel, key, value

        ws = getattr(self.qkv_proj, "weight_scale", None)
        if (
            w.dtype == torch.float8_e4m3fn
            and isinstance(ws, torch.Tensor)
            and ws.dtype == torch.uint8
            and ws.is_contiguous()
            and ws.numel() == (self.q_size + kv_cols) * (k_in // 32)
            and hasattr(torch.ops.vllm, "sm121_mxfp8_linear_dispatch")
        ):
            from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
                _sm121_small_m_gemv_max_tokens,
            )

            sc_split = self.q_size * (k_in // 32)
            ws_q = ws[:sc_split]
            ws_kv = ws[sc_split:]
            if (
                isinstance(hidden_states, QuantizedActivation)
                and int(hidden_states.data.shape[0]) == num_tokens
            ):
                q_in, sc_in = hidden_states.data, hidden_states.scale
            else:
                q_in, sc_in = mxfp8_e4m3_quantize(
                    hs_all, is_sf_swizzled_layout=True
                )
            kv_all = vllm_flashinfer.mm_mxfp8(
                q_in,
                w_kv.t(),
                sc_in,
                ws_kv,
                out_dtype=torch.bfloat16,
                backend="auto",
            )
            q_sel = torch.ops.vllm.sm121_mxfp8_linear_dispatch(
                hs_sel,
                None,
                None,
                w_q,
                ws_q,
                None,
                _sm121_small_m_gemv_max_tokens(),
            )
            key, value = kv_all.split([self.kv_size, self.v_size], dim=-1)
            return q_sel, key, value

        return None

    def _try_forward_last_token_prefill(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        normed_hidden_states: torch.Tensor | None,
        output_indices: torch.Tensor,
        out_packed: tuple[torch.Tensor, int] | None,
    ) -> torch.Tensor | None:
        """Wave 4E-1: Populate M-token MTP KV & Indexer caches, run Q/Indexer/Attn on `output_indices`."""
        if (
            os.environ.get("SPARK_M5_MTP_LAST_TOKEN_PREFILL", "1")
            in ("0", "false", "False", "off", "OFF")
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        fwd_ctx = get_forward_context()
        attn_map = fwd_ctx.attn_metadata
        if not isinstance(attn_map, dict):
            return None
        layer_name = getattr(self.attn, "layer_name", None)
        if not isinstance(layer_name, str):
            return None
        attn_meta = attn_map.get(layer_name)
        if not isinstance(attn_meta, SparseMQAMetadata):
            return None
        impl = getattr(self.attn, "impl", None)
        if not isinstance(impl, SparseMQAImpl) or not impl.is_fp8 or impl.dcp_world_size != 1:
            return None
        kvc_list = getattr(self.attn, "kv_cache", None)
        ve = int(getattr(fwd_ctx, "virtual_engine", 0))
        if not isinstance(kvc_list, list) or ve >= len(kvc_list):
            return None
        kv_cache = kvc_list[ve]
        if not isinstance(kv_cache, torch.Tensor) or kv_cache.numel() == 0:
            return None

        num_tokens = int(attn_meta.num_actual_tokens)
        k_out = int(output_indices.shape[0])
        if k_out <= 0 or k_out >= num_tokens:
            return None
        if self.indexer is not None and not self.indexer.can_compact_prefill_rows(num_tokens):
            return None

        idx_i64 = (
            output_indices
            if output_indices.dtype == torch.int64
            else output_indices.to(torch.int64)
        )
        split_qkv = self._split_project_last_token_q_and_full_kv(
            hidden_states, normed_hidden_states, idx_i64, num_tokens
        )
        if split_qkv is None:
            return None
        q_sel_2d, key_all, value_all = split_qkv

        # 1. Populate all `num_tokens` FP8 Sparse-MQA KV cache rows.
        impl.do_kv_cache_update(
            self.attn,
            key_all,
            value_all,
            kv_cache,
            attn_meta.slot_mapping[:num_tokens],
        )

        # 2. Populate all `num_tokens` FP8 Indexer K cache rows & score ONLY `idx_i64`.
        if self.indexer is not None:
            indexer_input = (
                normed_hidden_states
                if normed_hidden_states is not None
                else hidden_states
            )
            assert isinstance(indexer_input, torch.Tensor)
            topk_sel = self.indexer.forward_selected_rows(
                indexer_input[:num_tokens], idx_i64
            )
        else:
            topk_sel = cast("Any", self.attn).topk_indices_buffer.index_select(
                0, idx_i64
            )

        # 3. Run Sparse-MQA attention ONLY on `k_out` (`num_reqs`) query rows directly over FP8 KV cache.
        page_size = int(kv_cache.shape[2])
        rows, block_stride_rows = flat_kv_row_view(kv_cache[:, 0], page_size)
        req_sel = attn_meta.token_to_req[:num_tokens].index_select(0, idx_i64)
        global_indices, valid_counts = triton_convert_req_index_to_global_index(
            req_sel,
            attn_meta.block_table,
            topk_sel,
            BLOCK_SIZE=page_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=int(topk_sel.shape[1]),
            HAS_PREFILL_WORKSPACE=False,
            prefill_workspace_request_ids=None,
            prefill_workspace_starts=None,
            return_valid_counts=True,
        )
        q_sel_3d = q_sel_2d.view(k_out, self.num_heads, self.head_dim)
        attn_out_3d = torch.empty(
            (k_out, self.num_heads, self.v_head_dim),
            dtype=q_sel_2d.dtype,
            device=q_sel_2d.device,
        )
        impl._run_fp8_attn(
            q_sel_3d,
            rows.unsqueeze(1),
            global_indices.unsqueeze(1),
            valid_counts,
            attn_out_3d,
        )
        attn_out_2d = attn_out_3d.view(k_out, self.num_heads * self.v_head_dim)
        return self._apply_o_proj(attn_out_2d, out_packed=out_packed)

    def forward(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        normed_hidden_states: torch.Tensor | None = None,
        output_indices: torch.Tensor | None = None,
        *,
        out_packed: tuple[torch.Tensor, int] | None = None,
    ) -> torch.Tensor:
        if output_indices is not None:
            fast_out = self._try_forward_last_token_prefill(
                hidden_states,
                normed_hidden_states,
                output_indices,
                out_packed,
            )
            if fast_out is not None:
                return fast_out
        qkv, _ = self.qkv_proj(hidden_states)
        query, key, value = qkv.split([self.q_size, self.kv_size, self.v_size], dim=-1)
        if self.indexer is not None:
            indexer_input = (
                normed_hidden_states
                if normed_hidden_states is not None
                else hidden_states
            )
            assert isinstance(indexer_input, torch.Tensor)
            self.indexer(indexer_input)
        attn_output = self.attn(query, key, value)
        if output_indices is not None:
            attn_output = attn_output.index_select(0, output_indices)
        return self._apply_o_proj(attn_output, out_packed=out_packed)

    def forward_pre_oproj(
        self,
        hidden_states: torch.Tensor | QuantizedActivation,
        normed_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run QKV projection, lightning indexer, and Sparse-MQA up to `attn_output`."""
        qkv, _ = self.qkv_proj(hidden_states)
        query, key, value = qkv.split([self.q_size, self.kv_size, self.v_size], dim=-1)
        if self.indexer is not None:
            indexer_input = (
                normed_hidden_states
                if normed_hidden_states is not None
                else hidden_states
            )
            assert isinstance(indexer_input, torch.Tensor)
            self.indexer(indexer_input)
        return self.attn(query, key, value)

    def oproj_output_cols(self) -> int:
        from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
            row_parallel_output_cols,
        )

        return row_parallel_output_cols(self.o_proj)

    def can_write_oproj_into(self, min_rows: int) -> bool:
        from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
            can_apply_row_parallel_into,
        )

        return can_apply_row_parallel_into(self.o_proj, min_rows)

    def apply_oproj_slice(
        self,
        attn_output: torch.Tensor,
        start: int,
        end: int,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply `o_proj` on token slice `[start:end]`."""
        sub = attn_output[start:end]
        if out is not None:
            from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
                try_apply_row_parallel_into,
            )

            if try_apply_row_parallel_into(self.o_proj, sub, out):
                return out
        proj, _ = call_row_parallel(self.o_proj, sub)
        if out is not None:
            out.copy_(proj)
            return out
        return proj
