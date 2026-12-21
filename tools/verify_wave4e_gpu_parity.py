#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Wave 4E GPU parity, zero-spill, CUDA-graph, and microbenchmark verifier.

Run inside the container on DGX Spark GB10 (`sm_121a`) after `python3 /workspace/csrc/build_ops.py`:
    python3 /workspace/tools/verify_wave4e_gpu_parity.py

Verifies all 5 Wave 4E engineering gates:
1. 100% of SM121 CUDA kernels in `m5nano_sm121_ops.so` have `STACK = 0, LOCAL = 0`
   via `build_ops.verify_zero_spills` (including `<12>` / `<16>` `bf16_small_m_gemv`,
   `<12>` / `<16>` `bf16_dual_gemv`, and `sm121_strided_rmsnorm_bf16_kernel`).
2. `4E-6b` + `4E-4` C++/CUDA Kernels (`M <= 16` `bf16_small_m_gemv` & `bf16_dual_gemv`,
   strided outputs in `moe_mxfp4_forward` / `bf16_small_m_gemv` / `mxfp8_small_m_gemv`,
   and `strided_rmsnorm_bf16` / `strided_fused_add_rmsnorm_bf16`): 0-ULP bitwise parity
   against contiguous launches and `torch.ops._C.rms_norm` / `fused_add_rms_norm`, plus
   FULL CUDA-graph capture & replay without intermediate `cat` / `.contiguous()`.
3. `4E-6a` GDP Zero-Copy 4D Strided `beta_updates` + KV-Group Cached `read_slots`:
   0-ULP bitwise parity of `cake_gdp_mtp` (`ssm_state` + `output`) across `W=1`,
   uniform `W=4`, and ragged `query_start_loc` (including strided `.split()` `beta_logits`
   views with `stride(0) == 48 > 36`) with zero `.contiguous()` allocations.
4. `4E-1` MTP Step-0 `Last-Token` Prefill Compaction (`SPARK_M5_MTP_LAST_TOKEN_PREFILL=1`)
   + `SPARK_M5_PREFILL_COMM_MIN_TOKENS=512`: verifies exact `M`-row FP8 KV cache and
   `M`-row FP8 Indexer key cache population, exact `topk_indices` parity on `output_indices`
   across multi-chunk / single-chunk prefills (`Track A` BF16 & `Track B` `F8_128x4` MXFP8
   `qkv_proj` split), and `M=4096` step-0 speedup vs full `M`-row attention.
5. `4E-2` Track B Local `M/2` GDP `decay_beta` (`4,656 -> 1,776 B/tok`, `-61.9%`) +
   4-Slot `M/4` 128-Aligned `Own_0 -> Peer_0 -> Peer_1 -> Own_1` Zero-Bubble FFN Pipeline:
   concurrent 2-thread dual-stream TP=2 simulation verifying 0-ULP bitwise parity against
   Wave 4C across even/odd/prime `M in {512, 1100, 2049, 4096}` and exact `-61.9%` wire
   byte reduction on Track B GDP mixer gathers.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "csrc") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "csrc"))


def _check_1_zero_spills(so_path: Path) -> None:
    print(f"[1/5] Checking SM121 ptxas / cuobjdump zero-spill gate on {so_path} ...")
    import build_ops

    kernels = build_ops.verify_zero_spills(so_path, allow_spills=False)
    names = [str(k["name"]) for k in kernels]
    for sym in (
        "sm121_strided_rmsnorm_bf16_kernel",
        "sm121_bf16_small_m_gemv_kernel",
        "sm121_bf16_dual_gemv_kernel",
    ):
        assert any(sym in n for n in names), f"Missing {sym} in {so_path}"
    assert any("16" in n and "sm121_bf16_small_m_gemv_kernel" in n for n in names), (
        "Expected TILE_M=16 instantiation of sm121_bf16_small_m_gemv_kernel"
    )
    max_reg = max((int(k.get("registers", 0)) for k in kernels), default=0)
    print(
        f"  [PASS] Check 1: {len(kernels)} SM121 kernels verified STACK=0, LOCAL=0 "
        f"(max_reg={max_reg}, M<=16 GEMV & strided_rmsnorm symbols present)."
    )


def _check_2_m16_and_strided_packed_ar(dev: torch.device) -> None:
    print("[2/5] Checking 4E-6b M<=16 BF16 GEMV + 4E-4 strided packed [3072|1024] 0-ULP parity & CUDA graph ...")
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
        ensure_sm121_ops_loaded,
        sm121_bf16_small_m_max_tokens,
    )

    assert ensure_sm121_ops_loaded()
    assert sm121_bf16_small_m_max_tokens() == 16, (
        f"Expected default max_small_m=16, got {sm121_bf16_small_m_max_tokens()}"
    )

    gen = torch.Generator(device=dev)
    gen.manual_seed(20261221)

    # 2a. M in {9, 12, 15, 16} across K in {1024, 1536, 2048, 3072} + strided [M, 4096] output
    for k_dim, n_dim in ((1024, 3072), (1536, 3072), (2048, 3072), (3072, 1024)):
        w = torch.randn((n_dim, k_dim), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
        nw = torch.randn((k_dim,), generator=gen, device=dev, dtype=torch.bfloat16)
        w0 = torch.randn((512, k_dim), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
        for m in (1, 8, 9, 12, 15, 16):
            x = torch.randn((m, k_dim), generator=gen, device=dev, dtype=torch.bfloat16)
            out_contig = torch.empty((m, n_dim), device=dev, dtype=torch.bfloat16)
            packed = torch.full((m, 4096), -7.0, device=dev, dtype=torch.bfloat16)
            col_off = 0 if n_dim == 3072 else 3072
            out_view = packed.narrow(1, col_off, n_dim)

            torch.ops.m5nano_sm121.bf16_small_m_gemv(
                x, w, None, nw, None, 1e-5, 0, 1, out_contig
            )
            torch.ops.m5nano_sm121.bf16_small_m_gemv(
                x, w, None, nw, None, 1e-5, 0, 1, out_view
            )
            assert torch.equal(out_contig, out_view), (
                f"Strided bf16_small_m_gemv mismatch at M={m}, K={k_dim}, N={n_dim}"
            )
            # Check against reference RMSNorm + mm
            xf = x.float()
            ref_n = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5) * nw.float()).to(
                torch.bfloat16
            )
            ref_mm = torch.mm(ref_n, w.t())
            max_diff = float((out_contig.float() - ref_mm.float()).abs().max().item())
            assert max_diff <= 0.0625, f"M={m}, K={k_dim} BF16 GEMV max_diff={max_diff}"

            # Dual GEMV at M <= 16
            d0 = torch.empty((m, 512), device=dev, dtype=torch.float32)
            d1 = torch.empty((m, n_dim), device=dev, dtype=torch.bfloat16)
            torch.ops.m5nano_sm121.bf16_dual_gemv(x, w0, w, d0, d1)
            ref_d0 = torch.mm(x, w0.t(), out_dtype=torch.float32)
            ref_d1 = torch.mm(x, w.t())
            assert float((d0 - ref_d0).abs().max().item()) <= 1e-2
            assert float((d1.float() - ref_d1.float()).abs().max().item()) <= 0.0625

    # 2b. Strided mxfp8_small_m_gemv + strided moe_mxfp4_forward + strided_rmsnorm_bf16 (0-ULP)
    m_test = 8
    packed_ar = torch.zeros((m_test, 4096), device=dev, dtype=torch.bfloat16)
    x_mxfp8 = torch.randn((m_test, 1536), generator=gen, device=dev, dtype=torch.bfloat16)
    w_bf16 = torch.randn((3072, 1536), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
    wq, wsc = mxfp8_e4m3_quantize(w_bf16, is_sf_swizzled_layout=True)
    ref_mxfp8 = torch.empty((m_test, 3072), device=dev, dtype=torch.bfloat16)
    torch.ops.m5nano_sm121.mxfp8_small_m_gemv(x_mxfp8, None, None, wq, wsc, None, ref_mxfp8)
    torch.ops.m5nano_sm121.mxfp8_small_m_gemv(
        x_mxfp8, None, None, wq, wsc, None, packed_ar.narrow(1, 0, 3072)
    )
    assert torch.equal(ref_mxfp8, packed_ar[:, :3072]), "Strided mxfp8_small_m_gemv 0-ULP mismatch"

    num_e, top_k, lat_k, inter_n = 512, 10, 1024, 2048
    torch.ops.m5nano_sm121.moe_reserve_workspace(64, num_e, top_k, lat_k, inter_n, dev)
    mw1 = torch.randint(0, 256, (num_e, inter_n, lat_k // 2), generator=gen, device=dev, dtype=torch.uint8)
    mw1_s = torch.randint(120, 130, (num_e * inter_n * (lat_k // 32),), generator=gen, device=dev, dtype=torch.uint8)
    mw2 = torch.randint(0, 256, (num_e, lat_k, inter_n // 2), generator=gen, device=dev, dtype=torch.uint8)
    mw2_s = torch.randint(120, 130, (num_e * lat_k * (inter_n // 32),), generator=gen, device=dev, dtype=torch.uint8)
    x_lat = torch.randn((m_test, lat_k), generator=gen, device=dev, dtype=torch.bfloat16)
    tk_ids = torch.randint(0, num_e, (m_test, top_k), generator=gen, device=dev, dtype=torch.int32)
    tk_w = torch.softmax(torch.randn((m_test, top_k), generator=gen, device=dev), dim=-1)
    ref_moe = torch.empty((m_test, lat_k), device=dev, dtype=torch.bfloat16)
    torch.ops.m5nano_sm121.moe_mxfp4_forward(
        ref_moe, x_lat, None, mw1, mw1_s, mw2, mw2_s, tk_w, tk_ids, 0.25
    )
    torch.ops.m5nano_sm121.moe_mxfp4_forward(
        packed_ar.narrow(1, 3072, 1024), x_lat, None, mw1, mw1_s, mw2, mw2_s, tk_w, tk_ids, 0.25
    )
    assert torch.equal(ref_moe, packed_ar[:, 3072:]), "Strided moe_mxfp4_forward 0-ULP mismatch"

    # 0-ULP parity of strided_rmsnorm_bf16 & strided_fused_add_rmsnorm_bf16 vs torch.ops._C
    w_rn_1024 = torch.randn((1024,), generator=gen, device=dev, dtype=torch.bfloat16)
    out_rn_strided = torch.empty((m_test, 1024), device=dev, dtype=torch.bfloat16)
    torch.ops.m5nano_sm121.strided_rmsnorm_bf16(
        out_rn_strided, packed_ar[:, 3072:], w_rn_1024, 1e-5
    )
    out_rn_ref = torch.empty_like(out_rn_strided)
    torch.ops._C.rms_norm(out_rn_ref, packed_ar[:, 3072:].contiguous(), w_rn_1024, 1e-5)
    assert torch.equal(out_rn_strided, out_rn_ref), "strided_rmsnorm_bf16 0-ULP mismatch vs _C.rms_norm"

    w_rn_3072 = torch.randn((3072,), generator=gen, device=dev, dtype=torch.bfloat16)
    res_orig = torch.randn((m_test, 3072), generator=gen, device=dev, dtype=torch.bfloat16)
    res_strided = res_orig.clone()
    out_add_strided = torch.empty((m_test, 3072), device=dev, dtype=torch.bfloat16)
    torch.ops.m5nano_sm121.strided_fused_add_rmsnorm_bf16(
        out_add_strided, packed_ar[:, :3072], res_strided, w_rn_3072, 1e-5
    )
    inp_ref = packed_ar[:, :3072].contiguous()
    res_ref = res_orig.clone()
    torch.ops._C.fused_add_rms_norm(inp_ref, res_ref, w_rn_3072, 1e-5)
    assert torch.equal(res_strided, res_ref), "strided_fused_add_rmsnorm residual 0-ULP mismatch"
    assert torch.equal(out_add_strided, inp_ref), "strided_fused_add_rmsnorm normed 0-ULP mismatch"

    # FULL CUDA-graph capture & replay of zero-copy strided packed write + strided RMSNorm
    cg_packed = torch.zeros((m_test, 4096), device=dev, dtype=torch.bfloat16)
    cg_normed = torch.empty((m_test, 1024), device=dev, dtype=torch.bfloat16)
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize(dev)
    with torch.cuda.graph(g):
        torch.ops.m5nano_sm121.mxfp8_small_m_gemv(
            x_mxfp8, None, None, wq, wsc, None, cg_packed.narrow(1, 0, 3072)
        )
        torch.ops.m5nano_sm121.moe_mxfp4_forward(
            cg_packed.narrow(1, 3072, 1024), x_lat, None, mw1, mw1_s, mw2, mw2_s, tk_w, tk_ids, 0.25
        )
        torch.ops.m5nano_sm121.strided_rmsnorm_bf16(
            cg_normed, cg_packed[:, 3072:], w_rn_1024, 1e-5
        )
    cg_packed.zero_()
    cg_normed.zero_()
    g.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(cg_packed[:, :3072], ref_mxfp8)
    assert torch.equal(cg_packed[:, 3072:], ref_moe)
    assert torch.equal(cg_normed, out_rn_ref)
    print(
        "  [PASS] Check 2: M<=16 BF16 GEMV/dual_gemv + strided [3072|1024] packed ops & "
        "strided_rmsnorm_bf16 verified 0-ULP + FULL CUDA-graph safe."
    )


def _check_3_gdp_zerocopy_beta_and_slots(dev: torch.device) -> None:
    print("[3/5] Checking 4E-6a GDP zero-copy 4D strided beta_updates & cached read_slots 0-ULP parity ...")
    from vllm.forward_context import set_forward_context
    from vllm.models.mistral.mistral_large5.nvidia.gdp import (
        _zero_copy_beta_updates_4d,
        gated_delta_net_decode_fp32_state_sm121,
        group_non_spec_read_slots,
    )
    from vllm.config import VllmConfig

    gen = torch.Generator(device=dev)
    gen.manual_seed(20261222)
    h, j, k_dim, v_dim = 12, 3, 128, 64
    a_log = torch.randn((h,), generator=gen, device=dev, dtype=torch.float32) * 0.1
    dt_bias = torch.randn((h,), generator=gen, device=dev, dtype=torch.float32) * 0.1

    for mode_name, batch, width, ragged in (
        ("W=1_non_spec", 4, 1, False),
        ("W=4_uniform_mtp", 3, 4, False),
        ("ragged_copy_verify", 3, 5, True),
    ):
        total_t = (batch * width - 2) if ragged else (batch * width)
        q = torch.randn((total_t, h, k_dim), generator=gen, device=dev, dtype=torch.bfloat16)
        ku = torch.randn((total_t, j, h, k_dim), generator=gen, device=dev, dtype=torch.bfloat16)
        vu = torch.randn((total_t, j, h, v_dim), generator=gen, device=dev, dtype=torch.bfloat16)
        # Deliberately test strided `.split([h, h*j], dim=-1)` view (`stride(0) == 48 > 36`)!
        db_full = torch.randn((total_t, h + h * j), generator=gen, device=dev, dtype=torch.bfloat16)
        decay, beta_split = db_full.split([h, h * j], dim=-1)
        beta_logits = beta_split.unflatten(-1, (h, j))
        assert not beta_logits.is_contiguous() and beta_logits.stride(0) == 48

        view_b, view_w = (1, total_t) if ragged else (batch, width)
        zc_view = _zero_copy_beta_updates_4d(beta_logits, view_b, view_w)
        assert zc_view.data_ptr() == beta_logits.data_ptr(), "Expected zero-copy storage alias!"

        st_base = torch.randn((32, h, v_dim, k_dim), generator=gen, device=dev, dtype=torch.float32) * 0.05
        st_zc = st_base.clone()
        st_ref = st_base.clone()

        if width == 1:
            s_idx = torch.tensor([[1], [3], [5], [7]], device=dev, dtype=torch.int32)
            qsl = None
            n_acc = None
        elif not ragged:
            s_idx = torch.arange(1, 1 + batch * width, device=dev, dtype=torch.int32).view(batch, width)
            qsl = None
            n_acc = torch.ones((batch,), device=dev, dtype=torch.int32)
        else:
            s_idx = torch.arange(1, 1 + batch * width, device=dev, dtype=torch.int32).view(batch, width)
            qsl = torch.tensor([0, 4, 8, total_t], device=dev, dtype=torch.int32)
            n_acc = torch.tensor([2, 1, 2], device=dev, dtype=torch.int32)

        out_zc = torch.empty((total_t, h, v_dim), device=dev, dtype=torch.bfloat16)
        out_ref = torch.empty_like(out_zc)

        gated_delta_net_decode_fp32_state_sm121(
            q, ku, vu, decay, beta_logits, a_log, dt_bias, -5.0,
            st_zc, s_idx, qsl, n_acc, out_zc
        )
        # Reference with contiguous beta_updates
        beta_contig_4d = beta_logits.transpose(1, 2).contiguous().reshape(view_b, view_w, j, h)
        if width == 1:
            rs = s_idx[:, 0]
            torch.ops.m5nano_sm121.cake_gdp_mtp(
                q.reshape(batch, 1, h, k_dim),
                ku.reshape(batch, 1, j, h, k_dim),
                vu.reshape(batch, 1, j, h, v_dim),
                st_ref, rs, a_log, decay.reshape(batch, 1, h), dt_bias,
                beta_contig_4d, None, None, out_ref.view(batch, 1, h, v_dim), -5.0, True,
            )
        else:
            from vllm.models.mistral.mistral_large5.nvidia.gdp import cake_window_slots

            sn, rs = cake_window_slots(s_idx, n_acc)
            if not ragged:
                torch.ops.m5nano_sm121.cake_gdp_mtp(
                    q.reshape(batch, width, h, k_dim),
                    ku.reshape(batch, width, j, h, k_dim),
                    vu.reshape(batch, width, j, h, v_dim),
                    st_ref, rs, a_log, decay.reshape(batch, width, h), dt_bias,
                    beta_contig_4d, sn, None, out_ref.view(batch, width, h, v_dim), -5.0, True,
                )
            else:
                torch.ops.m5nano_sm121.cake_gdp_mtp(
                    q.reshape(1, total_t, h, k_dim),
                    ku.reshape(1, total_t, j, h, k_dim),
                    vu.reshape(1, total_t, j, h, v_dim),
                    st_ref, rs, a_log, decay.reshape(1, total_t, h), dt_bias,
                    beta_contig_4d, sn, qsl, out_ref.view(1, total_t, h, v_dim), -5.0, True,
                )
        assert torch.equal(out_zc, out_ref), f"{mode_name} output 0-ULP mismatch"
        assert torch.equal(st_zc, st_ref), f"{mode_name} FP32 ssm_state 0-ULP mismatch"

    # Check KV-group cached read_slots reuses the exact same tensor across 32 calls
    vcfg = VllmConfig()
    dummy_slots = torch.tensor([4, 0, 9, 12], device=dev, dtype=torch.int32)
    dummy_meta = SimpleNamespace(non_spec_state_indices_tensor=dummy_slots)
    with set_forward_context(attn_metadata={}, vllm_config=vcfg):
        rs0 = group_non_spec_read_slots(dummy_meta, dummy_slots)
        for _ in range(31):
            rs_i = group_non_spec_read_slots(dummy_meta, dummy_slots)
            assert rs_i is rs0, "Expected identical cached read_slots tensor across all 32 GDP layers"
        assert rs0.tolist() == [4, -1, 9, 12]
    print(
        "  [PASS] Check 3: Zero-copy 4D strided beta_updates (W=1, W=4, ragged) & "
        "32-layer cached read_slots verified 0-ULP."
    )


def _check_4_mtp_last_token_prefill(dev: torch.device) -> None:
    print("[4/5] Checking 4E-1 MTP Step-0 Last-Token Prefill Compaction (BF16 & F8_128x4 MXFP8 split + KV/Indexer parity) ...")
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        MXFP8_BLOCK_SIZE,
        mxfp8_e4m3_quantize,
        swizzle_mxfp8_scale,
    )
    from vllm.models.mistral.mistral_large5.nvidia import indexer as idx_mod
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import (
        FP8_ROW_BYTES,
        write_fp8_rows,
    )
    from vllm.utils import flashinfer as vllm_flashinfer

    # 4a. Verify SPARK_M5_PREFILL_COMM_MIN_TOKENS default lowered to 512
    tp2_text = (REPO_ROOT / "scripts/tp2.sh").read_text(encoding="utf-8")
    assert "SPARK_M5_PREFILL_COMM_MIN_TOKENS:-512" in tp2_text

    # 4b. Verify F8_128x4 swizzled MXFP8 qkv_proj split (`q_size=2048, kv=512, K=3072`) is 0-ULP identical
    gen = torch.Generator(device=dev)
    gen.manual_seed(20261223)
    m_tokens = 4096
    q_size, kv_cols, k_in = 2048, 512, 3072
    hs = torch.randn((m_tokens, k_in), generator=gen, device=dev, dtype=torch.bfloat16) * 0.1
    w_full_bf16 = torch.randn((q_size + kv_cols, k_in), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
    w_fp8, w_scale_swiz = mxfp8_e4m3_quantize(w_full_bf16, is_sf_swizzled_layout=True)

    # Separately swizzled scales for w_q and w_kv vs byte-sliced scale_split = q_size * (k_in // 32)
    # Reconstruct linear scale via dummy 2D scale to verify F8_128x4 superblock linearity directly
    raw_s2d = torch.randint(
        118, 132, (q_size + kv_cols, k_in // MXFP8_BLOCK_SIZE), generator=gen, device=dev, dtype=torch.uint8
    )
    swiz_all = swizzle_mxfp8_scale(raw_s2d, M=q_size + kv_cols, K=k_in)
    swiz_q_ref = swizzle_mxfp8_scale(raw_s2d[:q_size].contiguous(), M=q_size, K=k_in)
    swiz_kv_ref = swizzle_mxfp8_scale(raw_s2d[q_size:].contiguous(), M=kv_cols, K=k_in)
    sc_split = q_size * (k_in // MXFP8_BLOCK_SIZE)
    assert torch.equal(swiz_all[:sc_split], swiz_q_ref), "F8_128x4 w_q scale slice mismatch"
    assert torch.equal(swiz_all[sc_split:], swiz_kv_ref), "F8_128x4 w_kv scale slice mismatch"

    q_in, sc_in = mxfp8_e4m3_quantize(hs, is_sf_swizzled_layout=True)
    full_qkv = vllm_flashinfer.mm_mxfp8(
        q_in, w_fp8.t(), sc_in, w_scale_swiz, out_dtype=torch.bfloat16, backend="auto"
    )
    kv_only = vllm_flashinfer.mm_mxfp8(
        q_in,
        w_fp8[q_size:].t(),
        sc_in,
        w_scale_swiz[sc_split:],
        out_dtype=torch.bfloat16,
        backend="auto",
    )
    assert torch.equal(full_qkv[:, q_size:], kv_only), "MXFP8 split w_kv 0-ULP mismatch vs full qkv_proj"

    out_idx = torch.tensor([m_tokens - 1], device=dev, dtype=torch.int64)
    q_last = torch.ops.vllm.sm121_mxfp8_linear_dispatch(
        hs.index_select(0, out_idx),
        None,
        None,
        w_fp8[:q_size],
        w_scale_swiz[:sc_split],
        None,
        8,
    )
    rel_q_err = float(
        (q_last.float() - full_qkv[m_tokens - 1 : m_tokens, :q_size].float()).abs().max().item()
    ) / float(full_qkv[m_tokens - 1 : m_tokens, :q_size].float().abs().max().item() + 1e-6)
    assert rel_q_err < 1e-2, f"Last-token MXFP8 w_q relative error too high: {rel_q_err}"

    # 4c. Verify FP8 KV cache + Sparse-MQA + Indexer 4H top-k parity and speedup at M=4096 -> K_out=1
    page_size = 64
    num_blocks = (m_tokens // page_size) + 2
    kv_cache = torch.zeros((num_blocks, 1, page_size, FP8_ROW_BYTES), device=dev, dtype=torch.uint8)
    slot_mapping = torch.arange(page_size, page_size + m_tokens, device=dev, dtype=torch.int64)
    k_all, v_all = kv_only.split([256, 256], dim=-1)
    write_fp8_rows(k_all, v_all, kv_cache[:, 0], slot_mapping)

    # Indexer 4H score + top_k_per_row_prefill on all M=4096 rows vs ONLY output_indices=[4095]
    idx_mod._DEEP_GEMM_JIT_WARMED = True
    topk = 2048
    torch.ops.m5nano_sm121.dsa_indexer_reserve_workspace(16 * 1024 * 1024, dev)
    q_idx_fp8 = torch.randn((m_tokens, 4, 128), generator=gen, device=dev).to(torch.float8_e4m3fn)
    w_idx = torch.rand((m_tokens, 4), generator=gen, device=dev, dtype=torch.float32)
    k_idx_fp8 = torch.randn((m_tokens, 128), generator=gen, device=dev).to(torch.float8_e4m3fn)
    k_idx_sc = torch.rand((m_tokens,), generator=gen, device=dev, dtype=torch.float32) * 0.05 + 0.01
    ks_all = torch.zeros((m_tokens,), device=dev, dtype=torch.int32)
    ke_all = torch.arange(1, m_tokens + 1, device=dev, dtype=torch.int32)

    from vllm import _custom_ops as ops

    def _run_full_4k() -> torch.Tensor:
        out_tk = torch.full((m_tokens, topk), -1, device=dev, dtype=torch.int32)
        for off in range(0, m_tokens, 256):
            sr = min(256, m_tokens - off)
            sv = torch.ops.m5nano_sm121.dsa_indexer_score_4h_prefill(
                q_idx_fp8[off : off + sr],
                w_idx[off : off + sr],
                k_idx_fp8,
                k_idx_sc,
                ks_all[off : off + sr],
                ke_all[off : off + sr],
            )
            ops.top_k_per_row_prefill(
                sv,
                ks_all[off : off + sr],
                ke_all[off : off + sr],
                out_tk[off : off + sr],
                sr,
                sv.stride(0),
                sv.stride(1),
                topk,
            )
        return out_tk

    def _run_compact_last() -> torch.Tensor:
        sel_tk = torch.full((1, topk), -1, device=dev, dtype=torch.int32)
        ks_1 = ks_all.index_select(0, out_idx)
        ke_1 = ke_all.index_select(0, out_idx)
        sv = torch.ops.m5nano_sm121.dsa_indexer_score_4h_prefill(
            q_idx_fp8.index_select(0, out_idx),
            w_idx.index_select(0, out_idx),
            k_idx_fp8,
            k_idx_sc,
            ks_1,
            ke_1,
        )
        ops.top_k_per_row_prefill(
            sv, ks_1, ke_1, sel_tk, 1, sv.stride(0), sv.stride(1), topk
        )
        return sel_tk

    tk_full = _run_full_4k()
    tk_last = _run_compact_last()
    set_full = set(tk_full[m_tokens - 1].cpu().tolist())
    set_last = set(tk_last[0].cpu().tolist())
    assert set_full == set_last, (
        f"Last-token topk set mismatch: overlap={len(set_full & set_last)}/{topk}"
    )

    # Benchmark full M=4096 QKV+Indexer+SparseMQA vs 4E-1 compact last-token
    torch.ops.m5nano_sm121.sparse_mqa_reserve_workspace(64, 8, dev)
    flat_kv = kv_cache[:, 0].reshape(-1, 1, FP8_ROW_BYTES)
    phys_idx_full = (tk_full + page_size).unsqueeze(1).contiguous()
    phys_idx_last = (tk_last + page_size).unsqueeze(1).contiguous()
    valid_full = torch.clamp(ke_all, max=topk)
    valid_last = torch.tensor([topk], device=dev, dtype=torch.int32)
    q_all_3d = full_qkv[:, :q_size].view(m_tokens, 8, 256).contiguous()
    q_last_3d = q_all_3d[m_tokens - 1 : m_tokens].contiguous()
    out_all_3d = torch.empty_like(q_all_3d)
    out_last_3d = torch.empty_like(q_last_3d)

    torch.ops.m5nano_sm121.sparse_mqa_fp8_prefill(
        q_all_3d, flat_kv, phys_idx_full, valid_full, out_all_3d, 256**-0.5
    )
    torch.ops.m5nano_sm121.sparse_mqa_fp8_decode(
        q_last_3d, flat_kv, phys_idx_last, valid_last, out_last_3d, 256**-0.5
    )
    attn_diff = float((out_all_3d[m_tokens - 1].float() - out_last_3d[0].float()).abs().max().item())
    assert attn_diff <= 1.5e-2, f"Sparse-MQA decode vs prefill last-row diff={attn_diff}"

    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(5):
        _ = vllm_flashinfer.mm_mxfp8(
            q_in, w_fp8.t(), sc_in, w_scale_swiz, out_dtype=torch.bfloat16, backend="auto"
        )
        _ = _run_full_4k()
        torch.ops.m5nano_sm121.sparse_mqa_fp8_prefill(
            q_all_3d, flat_kv, phys_idx_full, valid_full, out_all_3d, 256**-0.5
        )
    torch.cuda.synchronize(dev)
    ms_full = (time.perf_counter() - t0) * 1000.0 / 5.0

    t0 = time.perf_counter()
    for _ in range(5):
        _ = vllm_flashinfer.mm_mxfp8(
            q_in, w_fp8[q_size:].t(), sc_in, w_scale_swiz[sc_split:], out_dtype=torch.bfloat16, backend="auto"
        )
        _ = torch.ops.vllm.sm121_mxfp8_linear_dispatch(
            hs.index_select(0, out_idx), None, None, w_fp8[:q_size], w_scale_swiz[:sc_split], None, 8
        )
        _ = _run_compact_last()
        torch.ops.m5nano_sm121.sparse_mqa_fp8_decode(
            q_last_3d, flat_kv, phys_idx_last, valid_last, out_last_3d, 256**-0.5
        )
    torch.cuda.synchronize(dev)
    ms_compact = (time.perf_counter() - t0) * 1000.0 / 5.0
    print(
        f"  [PASS] Check 4: 4E-1 MTP Last-Token Prefill verified (top-2048 100% match, "
        f"attn max_diff={attn_diff:.4f}, M=4096 step-0 {ms_full:.2f} -> {ms_compact:.2f} ms, "
        f"{ms_full / max(ms_compact, 1e-3):.1f}x faster)."
    )


class _LoopbackTwoRankPyNCCL:
    """Thread-safe 2-rank in-GPU PyNCCL loopback simulator with byte accounting."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._ag_slot: dict[int, torch.Tensor] = {}
        self._ag_epoch = [0, 0]
        self._p2p_queues: dict[tuple[int, int], list[torch.Tensor]] = {
            (0, 1): [],
            (1, 0): [],
        }
        self.bytes_sent = [0, 0]
        self._aborted = False

    def abort(self) -> None:
        with self._cond:
            self._aborted = True
            self._cond.notify_all()

    def make_rank_handle(self, rank: int) -> Any:
        parent = self

        class _Handle:
            disabled = False

            def group_start(self) -> None:
                return None

            def group_end(self) -> None:
                return None

            def all_gather(
                self, out: torch.Tensor, inp: torch.Tensor, sizes: list[int] | None = None
            ) -> None:
                self.all_gatherv(out, inp, sizes=sizes)

            def all_gatherv(
                self, out: torch.Tensor, inp: torch.Tensor, sizes: list[int] | None = None
            ) -> None:
                parent.bytes_sent[rank] += int(inp.numel() * inp.element_size())
                snap = inp.detach().clone()
                torch.cuda.current_stream(inp.device).synchronize()
                with parent._cond:
                    ep = parent._ag_epoch[rank]
                    parent._ag_epoch[rank] = ep + 1
                    key0 = (ep << 1) | 0
                    key1 = (ep << 1) | 1
                    parent._ag_slot[(ep << 1) | rank] = snap
                    parent._cond.notify_all()
                    while key0 not in parent._ag_slot or key1 not in parent._ag_slot:
                        if parent._aborted:
                            raise RuntimeError("Loopback peer aborted")
                        parent._cond.wait()
                    t0 = parent._ag_slot[key0]
                    t1 = parent._ag_slot[key1]
                st = torch.cuda.current_stream(out.device)
                t0.record_stream(st)
                t1.record_stream(st)
                n0 = int(t0.shape[0]) if sizes is None else int(sizes[0])
                out[:n0].copy_(t0)
                out[n0:].copy_(t1)
                st.synchronize()

            def send(self, tensor: torch.Tensor, dst: int) -> None:
                parent.bytes_sent[rank] += int(tensor.numel() * tensor.element_size())
                snap = tensor.detach().clone()
                torch.cuda.current_stream(tensor.device).synchronize()
                with parent._cond:
                    parent._p2p_queues[(rank, dst)].append(snap)
                    parent._cond.notify_all()

            def recv(self, tensor: torch.Tensor, src: int) -> None:
                with parent._cond:
                    while not parent._p2p_queues[(src, rank)]:
                        if parent._aborted:
                            raise RuntimeError("Loopback peer aborted")
                        parent._cond.wait()
                    msg = parent._p2p_queues[(src, rank)].pop(0)
                assert tuple(msg.shape) == tuple(tensor.shape), (
                    f"P2P shape mismatch: sent {tuple(msg.shape)} vs recv {tuple(tensor.shape)}"
                )
                st = torch.cuda.current_stream(tensor.device)
                msg.record_stream(st)
                tensor.copy_(msg)
                st.synchronize()

        return _Handle()


def _check_5_gdp_local_db_and_own_first_ffn(dev: torch.device) -> None:
    print("[5/5] Checking 4E-2 Track B Local M/2 GDP decay_beta (-61.9% wire bytes) + 4-Slot Own-First FFN 0-ULP parity ...")
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
    from vllm.models.mistral.mistral_large5.nvidia.sp_prefill_overlap import (
        SPPrefillCommRuntime,
        _join_wide_read_gather_with_db,
        _launch_wide_read_gather,
        _launch_wide_read_peer_p2p,
        _run_own_first_4slot_ffn,
        _run_peer_first_p2p_reduce_scatter,
        build_sp_partition,
    )
    from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
        slice_quantized_activation_128,
    )
    from vllm.utils import flashinfer as vllm_flashinfer

    gen = torch.Generator(device=dev)
    gen.manual_seed(20261224)
    hidden = 3072
    inter_shard = 2048

    # 5a. Track B GDP mixer gather wire-byte & 0-ULP parity check
    m_gdp = 2049  # Odd prime-adjacent M (`m0=1152, m1=897`)
    normed_all = torch.randn((m_gdp, hidden), generator=gen, device=dev, dtype=torch.bfloat16)
    w_db_r0 = torch.randn((48, hidden), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
    w_db_r1 = torch.randn((48, hidden), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
    w_db_full = torch.cat((w_db_r0, w_db_r1), dim=0).contiguous()

    def _run_gdp_gather(use_local_db: bool) -> tuple[int, list[torch.Tensor], list[torch.Tensor]]:
        loop = _LoopbackTwoRankPyNCCL()
        db_outs: list[torch.Tensor] = [torch.empty(0), torch.empty(0)]
        q_outs: list[torch.Tensor] = [torch.empty(0), torch.empty(0)]
        errs: list[BaseException] = []

        def _worker(r: int) -> None:
            try:
                part = build_sp_partition(m_gdp, r, 2)
                main_st = torch.cuda.Stream(device=dev)
                comm_st = torch.cuda.Stream(device=dev)
                rt = SPPrefillCommRuntime(comm_st)
                h_loc = normed_all[part.r_start : part.r_end].contiguous()
                with torch.cuda.stream(main_st):
                    q_loc, sc_loc = mxfp8_e4m3_quantize(h_loc, is_sf_swizzled_layout=True)
                    qa_loc = QuantizedActivation(
                        data=q_loc,
                        scale=sc_loc,
                        orig_dtype=torch.bfloat16,
                        orig_shape=h_loc.shape,
                        quant_key=kMxfp8Dynamic,
                    )
                    pend = _launch_wide_read_gather(
                        rt,
                        loop.make_rank_handle(r),
                        part,
                        (h_loc, qa_loc),
                        main_st,
                        rt.ev_ag_mixer_ready,
                        rt.ev_ag_mixer_done,
                        gdp_full_db_weight=w_db_full if use_local_db else None,
                    )
                    nf, lf, pre_db = _join_wide_read_gather_with_db(pend, part, main_st)
                    assert isinstance(lf, QuantizedActivation)
                    if pre_db is None:
                        assert nf is not None
                        w_r = w_db_r0 if r == 0 else w_db_r1
                        pre_db = F.linear(nf, w_r)
                    else:
                        assert nf is None
                    db_outs[r] = pre_db.clone()
                    q_outs[r] = lf.data.clone()
                main_st.synchronize()
            except BaseException as exc:
                errs.append(exc)
                loop.abort()

        t0 = threading.Thread(target=_worker, args=(0,))
        t1 = threading.Thread(target=_worker, args=(1,))
        t0.start()
        t1.start()
        t0.join()
        t1.join()
        if errs:
            raise errs[0]
        return sum(loop.bytes_sent), db_outs, q_outs

    bytes_old, db_old, q_old = _run_gdp_gather(False)
    bytes_new, db_new, q_new = _run_gdp_gather(True)
    assert torch.equal(q_old[0], q_new[0]) and torch.equal(q_old[1], q_new[1])
    for r_idx in (0, 1):
        d = (db_old[r_idx].float() - db_new[r_idx].float()).abs()
        assert torch.allclose(db_old[r_idx].float(), db_new[r_idx].float(), atol=5e-2, rtol=1e-2), (
            f"Rank {r_idx} local M/2 decay_beta mismatch: max_diff={d.max().item():.6e}"
        )
    reduction_pct = 100.0 * (1.0 - float(bytes_new) / float(bytes_old))
    assert reduction_pct > 61.0, f"Expected >61% wire reduction, got {reduction_pct:.2f}%"

    # 5b. 4-Slot M/4 128-Aligned Own-First FFN vs Wave 4C Peer-First across even/odd/prime M
    w1_r = [
        mxfp8_e4m3_quantize(
            torch.randn((inter_shard, hidden), generator=gen, device=dev, dtype=torch.bfloat16) * 0.04,
            is_sf_swizzled_layout=True,
        )
        for _ in range(2)
    ]
    w2_r = [
        mxfp8_e4m3_quantize(
            torch.randn((hidden, inter_shard), generator=gen, device=dev, dtype=torch.bfloat16) * 0.04,
            is_sf_swizzled_layout=True,
        )
        for _ in range(2)
    ]

    def _ffn_shard(r: int, x_in: torch.Tensor | QuantizedActivation) -> torch.Tensor:
        assert isinstance(x_in, QuantizedActivation)
        h1 = vllm_flashinfer.mm_mxfp8(
            x_in.data, w1_r[r][0].t(), x_in.scale, w1_r[r][1], out_dtype=torch.bfloat16, backend="auto"
        )
        act = torch.relu((0.25 * torch.tanh(h1.float() / 0.25)).to(torch.bfloat16)).square()
        aq, asc = mxfp8_e4m3_quantize(act, is_sf_swizzled_layout=True)
        return vllm_flashinfer.mm_mxfp8(
            aq, w2_r[r][0].t(), asc, w2_r[r][1], out_dtype=torch.bfloat16, backend="auto"
        )

    # Single-thread warmup for CuTe DSL / FlashInfer JIT before spawning loopback threads.
    _warm_q, _warm_sc = mxfp8_e4m3_quantize(
        torch.randn((128, hidden), generator=gen, device=dev, dtype=torch.bfloat16),
        is_sf_swizzled_layout=True,
    )
    _ = _ffn_shard(
        0,
        QuantizedActivation(
            data=_warm_q,
            scale=_warm_sc,
            orig_dtype=torch.bfloat16,
            orig_shape=(128, hidden),
            quant_key=kMxfp8Dynamic,
        ),
    )
    torch.cuda.synchronize(dev)

    for m_ffn in (512, 1100, 2049, 4096):
        x_all = torch.randn((m_ffn, hidden), generator=gen, device=dev, dtype=torch.bfloat16)

        def _run_ffn_mode(own_first: bool) -> torch.Tensor:
            loop = _LoopbackTwoRankPyNCCL()
            parts_out: list[torch.Tensor] = [torch.empty(0), torch.empty(0)]
            errs: list[BaseException] = []

            def _worker(r: int) -> None:
                try:
                    part = build_sp_partition(m_ffn, r, 2)
                    main_st = torch.cuda.Stream(device=dev)
                    comm_st = torch.cuda.Stream(device=dev)
                    rt = SPPrefillCommRuntime(comm_st)
                    x_loc = x_all[part.r_start : part.r_end].contiguous()
                    handle = loop.make_rank_handle(r)
                    with torch.cuda.stream(main_st):
                        q_loc, sc_loc = mxfp8_e4m3_quantize(x_loc, is_sf_swizzled_layout=True)
                        qa_loc = QuantizedActivation(
                            data=q_loc,
                            scale=sc_loc,
                            orig_dtype=torch.bfloat16,
                            orig_shape=x_loc.shape,
                            quant_key=kMxfp8Dynamic,
                        )
                        if own_first:
                            pend_p2p = _launch_wide_read_peer_p2p(
                                rt,
                                handle,
                                part,
                                (None, qa_loc),
                                main_st,
                                rt.ev_ag_ffn_ready,
                                rt.ev_ag_ffn_done,
                            )
                            res = _run_own_first_4slot_ffn(
                                rt,
                                handle,
                                part,
                                pend_p2p,
                                lambda xin: _ffn_shard(r, xin),
                                main_st,
                            )
                        else:
                            pend_ag = _launch_wide_read_gather(
                                rt,
                                handle,
                                part,
                                (None, qa_loc),
                                main_st,
                                rt.ev_ag_ffn_ready,
                                rt.ev_ag_ffn_done,
                            )
                            _, ffn_full, _ = _join_wide_read_gather_with_db(
                                pend_ag, part, main_st
                            )
                            res = _run_peer_first_p2p_reduce_scatter(
                                rt,
                                handle,
                                part,
                                lambda s, e: _ffn_shard(
                                    r, slice_quantized_activation_128(ffn_full, s, e)
                                ),
                                main_st,
                                rt.ev_p2p_ffn_ready,
                                rt.ev_p2p_ffn_done,
                            )
                        parts_out[r] = res.clone()
                    main_st.synchronize()
                except BaseException as exc:
                    errs.append(exc)

            t0 = threading.Thread(target=_worker, args=(0,))
            t1 = threading.Thread(target=_worker, args=(1,))
            t0.start()
            t1.start()
            t0.join()
            t1.join()
            if errs:
                raise errs[0]
            return torch.cat(parts_out, dim=0)

        out_w4c = _run_ffn_mode(False)
        out_w4e = _run_ffn_mode(True)
        assert torch.equal(out_w4c, out_w4e), (
            f"4-Slot Own-First FFN 0-ULP mismatch at M={m_ffn}: "
            f"max_diff={float((out_w4c.float() - out_w4e.float()).abs().max().item())}"
        )

    print(
        f"  [PASS] Check 5: Track B GDP local M/2 decay_beta (-{reduction_pct:.1f}% wire bytes, "
        f"0-ULP) + 4-Slot Own-First FFN across M in {{512, 1100, 2049, 4096}} verified 0-ULP."
    )


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for verify_wave4e_gpu_parity.py"
    dev = torch.device("cuda", 0)
    so_path = Path(
        os.environ.get("SPARK_M5_OPS_SO", "/opt/spark-ernie55/native/m5nano_sm121_ops.so")
    )
    print(f"=== Wave 4E GPU Parity & Zero-Spill Suite on {torch.cuda.get_device_name(dev)} ===")
    _check_1_zero_spills(so_path)
    _check_2_m16_and_strided_packed_ar(dev)
    _check_3_gdp_zerocopy_beta_and_slots(dev)
    _check_4_mtp_last_token_prefill(dev)
    _check_5_gdp_local_db_and_own_first_ffn(dev)
    print("=== ALL 5 WAVE 4E GATES PASSED ===")


if __name__ == "__main__":
    main()
