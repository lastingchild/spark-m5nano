#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""GPU regression verifier for Wave 3E (`sparse_mqa.py` cold-dense unified-pool slot mapping).

Reproduces the exact unified `BLHNC` hybrid KV-pool geometry where:
  - `block_stride_rows >> page_size` (inter-layer MQA/Indexer/GDP state bytes sit between
    consecutive blocks of a given Sparse-MQA layer),
  - physical block 0 is vLLM's reserved null block (`block_id >= 1`), and
  - Null Block 0 + inter-layer gap bytes contain raw `0x7F` (FP8 E4M3 NaN) / `+Inf` floats.

Verifies on live SM121 hardware:
  1. Untranslated logical `slot_mapping` reads poisoned gap bytes and produces NaNs (confirming bug repro).
  2. `_slot_mapping_to_flat_rows` + `triton_sparse_mqa_fp8_gather_bf16` produces 0 NaN/Inf and
     bit-exact (`torch.equal`) BF16 K/V rows matching compact `block_stride_rows == page_size` gather
     across non-contiguous blocks (`q_len = 131`, `q_len = 300`, and `q_len = 2304 > index_topk`).
"""

from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERLAY_ROOT = REPO_ROOT / "overlay"
if str(OVERLAY_ROOT) not in sys.path:
    sys.path.insert(0, str(OVERLAY_ROOT))


def _slot_mapping_to_flat_rows_local(
    slot_mapping: torch.Tensor,
    page_size: int,
    block_stride_rows: int,
) -> torch.Tensor:
    if block_stride_rows == page_size:
        return slot_mapping.to(torch.int32)
    slots_i64 = slot_mapping.to(torch.int64)
    phys_rows = (
        torch.div(slots_i64, page_size, rounding_mode="floor") * block_stride_rows
        + torch.remainder(slots_i64, page_size)
    )
    return torch.where(slots_i64 >= 0, phys_rows, -1).to(torch.int32)


def main() -> int:
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
        _slot_mapping_to_flat_rows,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import (
        FP8_ROW_BYTES,
        write_fp8_rows,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import (
        triton_sparse_mqa_fp8_gather_bf16,
    )
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    dev = torch.device("cuda", 0)
    torch.manual_seed(20261221)

    num_blocks = 32
    page_size = 128
    block_stride_rows = 2496  # realistic unified BLHNC hybrid block stride >> page_size

    # Allocate a unified pool buffer poisoned with 0x7F (FP8 E4M3 NaN & large FP32 scale)
    raw_pool = torch.full(
        (num_blocks, block_stride_rows, FP8_ROW_BYTES),
        0x7F,
        dtype=torch.uint8,
        device=dev,
    )
    strided_cache = raw_pool[:, :page_size, :]
    assert strided_cache.stride(0) == block_stride_rows * FP8_ROW_BYTES

    compact_cache = torch.zeros(
        (num_blocks, page_size, FP8_ROW_BYTES),
        dtype=torch.uint8,
        device=dev,
    )

    for q_len in (131, 300, 2304):
        n_blocks_needed = (q_len + page_size - 1) // page_size
        # Block 0 is reserved null block in vLLM V1; use non-contiguous physical blocks >= 1
        phys_blocks = torch.tensor(
            [1 + i * 2 for i in range(n_blocks_needed)],
            dtype=torch.int64,
            device=dev,
        )
        pos = torch.arange(q_len, dtype=torch.int64, device=dev)
        slot_mapping = phys_blocks[pos // page_size] * page_size + (pos % page_size)

        key = torch.randn((q_len, 256), dtype=torch.bfloat16, device=dev) * 0.7
        val = torch.randn((q_len, 256), dtype=torch.bfloat16, device=dev) * 0.7

        write_fp8_rows(key, val, strided_cache, slot_mapping)
        write_fp8_rows(key, val, compact_cache, slot_mapping)

        rows_strided, bsr_strided = flat_kv_row_view(strided_cache, page_size)
        rows_compact, bsr_compact = flat_kv_row_view(compact_cache, page_size)
        assert bsr_strided == block_stride_rows
        assert bsr_compact == page_size

        n_dense = min(q_len, 2048)

        # 1) Confirm untranslated logical slots read NaN poison on strided unified cache
        buggy_slots = slot_mapping[:n_dense].to(torch.int32)
        buggy_kv = triton_sparse_mqa_fp8_gather_bf16(
            rows_strided.unsqueeze(1), buggy_slots
        )
        assert torch.isnan(buggy_kv).any(), (
            f"Expected poisoned gap read to produce NaN for buggy_slots at q_len={q_len}"
        )

        # 2) Confirm translated physical row indices are finite and bit-identical to compact cache
        fixed_slots = _slot_mapping_to_flat_rows(
            slot_mapping[:n_dense], page_size, bsr_strided
        )
        assert torch.equal(
            fixed_slots,
            _slot_mapping_to_flat_rows_local(
                slot_mapping[:n_dense], page_size, bsr_strided
            ),
        )
        fixed_kv = triton_sparse_mqa_fp8_gather_bf16(
            rows_strided.unsqueeze(1), fixed_slots
        )
        ref_kv = triton_sparse_mqa_fp8_gather_bf16(
            rows_compact.unsqueeze(1), slot_mapping[:n_dense].to(torch.int32)
        )
        assert torch.isfinite(fixed_kv).all(), f"Non-finite values in fixed_kv at q_len={q_len}"
        assert torch.equal(fixed_kv, ref_kv), f"Gather mismatch vs compact cache at q_len={q_len}"
        print(
            f"[PASS] q_len={q_len:4d} (n_dense={n_dense:4d}, blocks={n_blocks_needed:2d}): "
            f"0 NaN/Inf and 100% bit-exact BF16 gather parity across stride={bsr_strided} rows"
        )

    # 3) Negative sentinel (-1) preservation check
    sentinel_slots = torch.tensor([128, -1, 257, -1], dtype=torch.int64, device=dev)
    mapped_sentinels = _slot_mapping_to_flat_rows(
        sentinel_slots, page_size, block_stride_rows
    )
    expected_sentinels = torch.tensor(
        [block_stride_rows, -1, 2 * block_stride_rows + 1, -1],
        dtype=torch.int32,
        device=dev,
    )
    assert torch.equal(mapped_sentinels, expected_sentinels)
    print("[PASS] Negative padding sentinel (-1) preservation verified")
    print("ALL WAVE 3E COLD-DENSE UNIFIED-POOL SLOT MAPPING CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
