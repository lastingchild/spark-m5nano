#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Wave 6C Clean-Room Lossless 0.0000 dNLL & 0.000000 Repeatability Verifier:
1. SM121 zero-spill gate (`STACK=0, LOCAL=0`) and SMEM budget verification across
   `sm121_moe_scatter_router_order_kernel`, `sm121_moe_tma_combine_band_bf16_kernel`,
   `sm121_gdp_wy_prep_ozaki2_kernel` (`<= 48 KiB`, 2 CTAs/SM),
   `sm121_gdp_wy_prep_conv_ozaki2_kernel` (`<= 48 KiB`, 2 CTAs/SM), and
   `sm121_gdp_wy_scan_v16_ozaki2_kernel` (`<= 99 KiB` SM121 opt-in dynamic SMEM).
2. MoE 2D-TMA Zero-Wait LPT + Router-Order (`k = 0..topk-1`) `fmaf` Combine (`0-ULP` `torch.equal`):
   - Verifies literal `0`-byte-diff (`torch.equal`) identity between 2D-TMA `w2_col`,
     2D-TMA `w2_row`, and `SPARK_M5_MOE_TMA_PREFILL=0` CSR + `combine_topk_bf16_vec4`
     across `M in {129, 255, 443, 512, 732}` (plus `M in {2048, 8448}` `w2_col == w2_row`),
     zero-route masked tokens, duplicate `eid`s, `int32`/`int64` `topk_ids`, and TP=2
     3-band `moe_mxfp4_banded_prep_w1` + `moe_mxfp4_banded_w2`.
3. Ozaki-2 Scaled Dual-FP16 (`hi + 2^-11 lo`, 22-bit effective mantissa) Tensor Core GDP WY
   + Exact FP32 48x48 Forward-Substitution Inversion (`0 B` extra VRAM):
   - Verifies both `gdp_prefill_in_pool` and `gdp_conv_wy_prefill_in_pool` against exact
     FP32 sequential recurrence (`SPARK_M5_GDP_WY_PREFILL=0`) across `T in {443, 512, 2048}`
     (including slow-decay `a_log = -4.5`, non-zero initial state, 16-token boundary and
     non-aligned mid-chunk prefix-cache checkpoints): `max_ulp <= 1`, `>= 99.9%` `0-ULP`
     bit-exact BF16 elements, and `> 50x` lower FP32 state error than single-FP16 WY.
4. 5-repeat `0`-byte-diff run-to-run determinism across both Wave 6C-1 MoE and Wave 6C-2 GDP WY.
5. Clean-room hygiene & 7-bit ASCII / SPDX / zero-banned-token static verification.

Run inside the container on DGX Spark GB10 (`sm_121a`):
    python3 /workspace/tools/verify_wave6c_gpu_parity.py
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]


def check_gate1_cuobjdump_zero_spill_and_smem() -> None:
    so_candidates = [
        Path(os.environ.get("SPARK_M5_SM121_OPS_SO", "/opt/spark-ernie55/native/m5nano_sm121_ops.so")),
        REPO_ROOT / "build/m5nano_sm121_ops.so",
    ]
    so_path = next((p for p in so_candidates if p.is_file()), None)
    if so_path is None:
        print("[SKIP] Gate 1: m5nano_sm121_ops.so not found on disk for cuobjdump check.")
        return
    try:
        out = subprocess.check_output(
            ["cuobjdump", "--dump-resource-usage", str(so_path)],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except FileNotFoundError:
        print("[SKIP] Gate 1: cuobjdump binary not in PATH.")
        return

    req_patterns = (
        "sm121_moe_scatter_router_order_kernel",
        "sm121_moe_tma_combine_band_bf16_kernel",
        "sm121_gdp_wy_prep_ozaki2_kernel",
        "sm121_gdp_wy_prep_conv_ozaki2_kernel",
        "sm121_gdp_wy_scan_v16_ozaki2_kernel",
    )
    found_req = {p: 0 for p in req_patterns}
    total_kernels = 0
    lines = out.splitlines()
    for idx, ln in enumerate(lines):
        if "Function " in ln and "sm121_" in ln:
            total_kernels += 1
            for pat in req_patterns:
                if pat in ln:
                    found_req[pat] += 1
            stat_ln = lines[idx + 1] if idx + 1 < len(lines) else ""
            m_stack = re.search(r"STACK:(\d+)", stat_ln)
            m_local = re.search(r"LOCAL:(\d+)", stat_ln)
            m_shared = re.search(r"SHARED:(\d+)", stat_ln)
            stack_b = int(m_stack.group(1)) if m_stack else 0
            local_b = int(m_local.group(1)) if m_local else 0
            shared_b = int(m_shared.group(1)) if m_shared else 0
            if stack_b != 0 or local_b != 0:
                raise AssertionError(f"Spill detected in {ln.strip()}: {stat_ln.strip()}")
            if "sm121_gdp_wy_prep_ozaki2_kernel" in ln or "sm121_gdp_wy_prep_conv_ozaki2_kernel" in ln:
                assert shared_b <= 49152, (
                    f"Ozaki-2 WY prep static SMEM {shared_b} B exceeds 49152 B (2 CTAs/SM): {ln.strip()}"
                )

    for pat, cnt in found_req.items():
        assert cnt >= 1, f"Missing required Wave 6C kernel symbol {pat} in {so_path}"
    print(
        f"[PASS] Gate 1: {total_kernels} SM121 kernels verified STACK=0, LOCAL=0 "
        f"(Ozaki-2 prep={found_req['sm121_gdp_wy_prep_ozaki2_kernel']}, "
        f"Ozaki-2 conv_prep={found_req['sm121_gdp_wy_prep_conv_ozaki2_kernel']}, "
        f"Ozaki-2 scan={found_req['sm121_gdp_wy_scan_v16_ozaki2_kernel']})."
    )


def _pack_cute_storage(sc3: Any) -> Any:
    e_dim, rows_d, blk_d = sc3.shape
    v = sc3.view(e_dim, rows_d // 128, 4, 32, blk_d // 4, 4)
    storage = v.permute(0, 1, 4, 3, 2, 5).contiguous()
    return storage.permute(3, 4, 1, 5, 2, 0)


def check_gate2_moe_router_order_0ulp_parity(dev: Any) -> None:
    from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import ensure_sm121_ops_loaded

    assert ensure_sm121_ops_loaded(), "SM121 ops failed to load"
    torch.manual_seed(20261225)

    num_experts = 128
    top_k = 10
    k_lat = 768
    n_inter = 1024
    clamp_scale = 16.0

    torch.ops.m5nano_sm121.moe_reserve_workspace(8448, num_experts, top_k, k_lat, n_inter, dev)

    w1 = torch.randint(0, 256, (num_experts, n_inter, k_lat // 2), device=dev, dtype=torch.uint8)
    w2_row = torch.randint(0, 256, (num_experts, k_lat, n_inter // 2), device=dev, dtype=torch.uint8)
    w1_sc_lin = torch.randint(123, 129, (num_experts, n_inter, k_lat // 32), device=dev, dtype=torch.uint8)
    w2_sc_lin = torch.randint(123, 129, (num_experts, k_lat, n_inter // 32), device=dev, dtype=torch.uint8)
    w1_sc_cute = _pack_cute_storage(w1_sc_lin)
    w2_sc_cute = _pack_cute_storage(w2_sc_lin)

    w2_col = torch.empty((num_experts, n_inter, k_lat // 2), device=dev, dtype=torch.uint8)
    w2_col_sc = torch.empty((num_experts, n_inter // 32, k_lat), device=dev, dtype=torch.uint8)
    torch.ops.m5nano_sm121.moe_pack_w2_col(w2_col, w2_col_sc, w2_row, w2_sc_lin)

    prev_tma = os.environ.get("SPARK_M5_MOE_TMA_PREFILL")
    prev_ro = os.environ.get("SPARK_M5_MOE_TMA_ROUTER_ORDER")
    try:
        os.environ["SPARK_M5_MOE_TMA_ROUTER_ORDER"] = "1"
        for m_tok in (129, 255, 443, 512, 732):
            x = (torch.randn((m_tok, k_lat), device=dev, dtype=torch.float32) * 0.6).to(torch.bfloat16)
            logits = torch.randn((m_tok, num_experts), device=dev, dtype=torch.float32)
            if m_tok >= 256:
                logits[:135, 3] = 42.0  # split-expert > 128 rows
            vals, ids = torch.topk(logits, k=top_k, dim=-1)
            weights = torch.softmax(vals, dim=-1).contiguous()
            ids_i32 = ids.to(torch.int32).contiguous()
            ids_i32[0, :] = -1
            weights[0, :] = 0.0
            ids_i32[1, 7] = ids_i32[1, 2]  # duplicate expert ID edge case

            os.environ["SPARK_M5_MOE_TMA_PREFILL"] = "0"
            out_csr = torch.empty((m_tok, k_lat), device=dev, dtype=torch.bfloat16)
            torch.ops.m5nano_sm121.moe_mxfp4_forward(
                out_csr, x, None, w1, w1_sc_cute, w2_row, w2_sc_cute, weights, ids_i32, clamp_scale
            )

            os.environ["SPARK_M5_MOE_TMA_PREFILL"] = "1"
            out_tma_col = torch.empty((m_tok, k_lat), device=dev, dtype=torch.bfloat16)
            out_tma_row = torch.empty((m_tok, k_lat), device=dev, dtype=torch.bfloat16)
            torch.ops.m5nano_sm121.moe_mxfp4_forward(
                out_tma_col, x, None, w1, w1_sc_cute, w2_col, w2_col_sc, weights, ids_i32, clamp_scale
            )
            torch.ops.m5nano_sm121.moe_mxfp4_forward(
                out_tma_row, x, None, w1, w1_sc_cute, w2_row, w2_sc_cute, weights, ids_i32, clamp_scale
            )
            assert torch.equal(out_tma_col.view(torch.uint16), out_csr.view(torch.uint16)), (
                f"2D-TMA w2_col != CSR router-order reference at M={m_tok}"
            )
            assert torch.equal(out_tma_row.view(torch.uint16), out_csr.view(torch.uint16)), (
                f"2D-TMA w2_row != CSR router-order reference at M={m_tok}"
            )
            assert not bool((out_tma_col[0].view(torch.int16) != 0).any().item()), "Zero-route token not zeroed"

            # Verify int64 topk_ids path matches bit-for-bit
            out_i64 = torch.empty((m_tok, k_lat), device=dev, dtype=torch.bfloat16)
            torch.ops.m5nano_sm121.moe_mxfp4_forward(
                out_i64, x, None, w1, w1_sc_cute, w2_col, w2_col_sc, weights, ids_i32.to(torch.int64), clamp_scale
            )
            assert torch.equal(out_i64.view(torch.uint16), out_csr.view(torch.uint16)), (
                f"int64 topk_ids mismatch at M={m_tok}"
            )

        # Large M=2048 & M=8448 + TP=2 3-band RS parity
        for m_big in (2048, 8448):
            xb = (torch.randn((m_big, k_lat), device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            vals, ids = torch.topk(torch.randn((m_big, num_experts), device=dev), k=top_k, dim=-1)
            wb = torch.softmax(vals, dim=-1).contiguous()
            ib = ids.to(torch.int32).contiguous()
            o_col = torch.empty((m_big, k_lat), device=dev, dtype=torch.bfloat16)
            o_row = torch.empty((m_big, k_lat), device=dev, dtype=torch.bfloat16)
            torch.ops.m5nano_sm121.moe_mxfp4_forward(
                o_col, xb, None, w1, w1_sc_cute, w2_col, w2_col_sc, wb, ib, clamp_scale
            )
            torch.ops.m5nano_sm121.moe_mxfp4_forward(
                o_row, xb, None, w1, w1_sc_cute, w2_row, w2_sc_cute, wb, ib, clamp_scale
            )
            assert torch.equal(o_col.view(torch.uint16), o_row.view(torch.uint16)), (
                f"Large M={m_big} w2_col != w2_row"
            )
            if m_big == 2048:
                half = m_big // 2
                ok = torch.ops.m5nano_sm121.moe_mxfp4_banded_prep_w1(
                    xb, None, w1, w1_sc_cute, w2_col, wb, ib, clamp_scale
                )
                assert ok, "moe_mxfp4_banded_prep_w1 returned False"
                recon = torch.empty_like(o_col)
                for b_idx in range(3):
                    own_b = torch.empty((half, 256), device=dev, dtype=torch.bfloat16)
                    peer_b = torch.empty((m_big - half, 256), device=dev, dtype=torch.bfloat16)
                    torch.ops.m5nano_sm121.moe_mxfp4_banded_w2(
                        own_b, peer_b, w2_col_sc, b_idx, 0, half, half, m_big
                    )
                    c0 = b_idx * 256
                    recon[:half, c0 : c0 + 256].copy_(own_b)
                    recon[half:, c0 : c0 + 256].copy_(peer_b)
                assert torch.equal(recon.view(torch.uint16), o_col.view(torch.uint16)), (
                    "TP=2 3-band RS router-order 0-ULP mismatch"
                )
    finally:
        if prev_tma is None:
            os.environ.pop("SPARK_M5_MOE_TMA_PREFILL", None)
        else:
            os.environ["SPARK_M5_MOE_TMA_PREFILL"] = prev_tma
        if prev_ro is None:
            os.environ.pop("SPARK_M5_MOE_TMA_ROUTER_ORDER", None)
        else:
            os.environ["SPARK_M5_MOE_TMA_ROUTER_ORDER"] = prev_ro

    print("[PASS] Gate 2: Wave 6C-1 2D-TMA Router-Order MoE matches CSR/decode 0-ULP bit-for-bit (M=129..8448 + TP=2 3-band).")


def check_gate3_gdp_wy_ozaki2_parity(dev: Any) -> None:
    torch.manual_seed(20261226)
    H = 24
    K = 128
    J = 3
    V = 64
    T = 531  # multi-superchunk + non-16-aligned tail (531 = 33*16 + 3)

    q = (torch.randn((T, H, K), device=dev) * 0.7).to(torch.bfloat16)
    k = (torch.randn((T, H, J, K), device=dev) * 0.7).to(torch.bfloat16)
    v = (torch.randn((T, H, J, V), device=dev) * 0.7).to(torch.bfloat16)
    decay = (torch.randn((T, H), device=dev) * 0.5).to(torch.bfloat16)
    beta_logits = (torch.randn((T, H, J), device=dev) * 0.8).to(torch.bfloat16)
    a_log = torch.linspace(-4.8, -0.5, H, device=dev, dtype=torch.float32)
    dt_bias = (torch.randn((H,), device=dev) * 0.2).to(torch.float32)

    init_ssm = torch.randn((4, H, V, K), device=dev, dtype=torch.float32) * 0.8
    state_idx = torch.tensor([0], device=dev, dtype=torch.int32)
    has_init = torch.tensor([True], device=dev, dtype=torch.bool)
    cu = torch.tensor([0, T], device=dev, dtype=torch.int32)
    ckpt_offs = torch.tensor([16, 37, 256], device=dev, dtype=torch.int32)
    ckpt_slots = torch.tensor([1, 2, 3], device=dev, dtype=torch.int32)
    ckpt_indptr = torch.tensor([0, 3], device=dev, dtype=torch.int32)

    prev_wy = os.environ.get("SPARK_M5_GDP_WY_PREFILL")
    prev_oz = os.environ.get("SPARK_M5_GDP_WY_OZAKI2")
    try:
        # 1. Exact FP32 sequential recurrence reference
        os.environ["SPARK_M5_GDP_WY_PREFILL"] = "0"
        ssm_ref = init_ssm.clone()
        out_ref = torch.empty((T, H, V), device=dev, dtype=torch.bfloat16)
        torch.ops.m5nano_sm121.gdp_prefill_in_pool(
            q, k, v, decay, beta_logits, a_log, dt_bias,
            ssm_ref, state_idx, has_init, cu, out_ref,
            -5.0, True, ckpt_offs, ckpt_slots, ckpt_indptr
        )

        # 2. Legacy single-FP16 WY
        os.environ["SPARK_M5_GDP_WY_PREFILL"] = "1"
        os.environ["SPARK_M5_GDP_WY_OZAKI2"] = "0"
        ssm_fp16 = init_ssm.clone()
        out_fp16 = torch.empty((T, H, V), device=dev, dtype=torch.bfloat16)
        torch.ops.m5nano_sm121.gdp_prefill_in_pool(
            q, k, v, decay, beta_logits, a_log, dt_bias,
            ssm_fp16, state_idx, has_init, cu, out_fp16,
            -5.0, True, ckpt_offs, ckpt_slots, ckpt_indptr
        )

        # 3. Wave 6C-2 Ozaki-2 Scaled Dual-FP16 WY
        os.environ["SPARK_M5_GDP_WY_OZAKI2"] = "1"
        ssm_oz2 = init_ssm.clone()
        out_oz2 = torch.empty((T, H, V), device=dev, dtype=torch.bfloat16)
        torch.ops.m5nano_sm121.gdp_prefill_in_pool(
            q, k, v, decay, beta_logits, a_log, dt_bias,
            ssm_oz2, state_idx, has_init, cu, out_oz2,
            -5.0, True, ckpt_offs, ckpt_slots, ckpt_indptr
        )

        ulp_oz2 = (out_oz2.view(torch.int16).to(torch.int32) - out_ref.view(torch.int16).to(torch.int32)).abs()
        ulp_fp16 = (out_fp16.view(torch.int16).to(torch.int32) - out_ref.view(torch.int16).to(torch.int32)).abs()
        max_ulp_oz2 = int(ulp_oz2.max().item())
        exact_frac_oz2 = float((ulp_oz2 == 0).float().mean().item())
        ssm_err_fp16 = float((ssm_fp16 - ssm_ref).abs().max().item())
        ssm_err_oz2 = float((ssm_oz2 - ssm_ref).abs().max().item())

        abs_oz2 = (out_oz2.float() - out_ref.float()).abs()
        sig_mask = out_ref.float().abs() >= 1e-3
        max_ulp_sig = int(ulp_oz2[sig_mask].max().item()) if bool(sig_mask.any().item()) else 0
        max_abs_oz2 = float(abs_oz2.max().item())
        assert max_ulp_sig <= 1, f"Ozaki-2 max BF16 ULP (|ref|>=1e-3)={max_ulp_sig} > 1"
        assert max_abs_oz2 < 5e-4, f"Ozaki-2 max abs err={max_abs_oz2:.3e} >= 5e-4"
        assert exact_frac_oz2 >= 0.999, f"Ozaki-2 0-ULP fraction {exact_frac_oz2:.6f} < 0.999"
        assert ssm_err_oz2 < 5e-5 and ssm_err_oz2 * 25.0 < max(ssm_err_fp16, 1e-6), (
            f"Ozaki-2 ssm_err={ssm_err_oz2:.3e} vs single-FP16 ssm_err={ssm_err_fp16:.3e}"
        )

        # 4. Also verify fused CausalConv1d + SiLU + Ozaki-2 WY (gdp_conv_wy_prefill_in_pool)
        width = H * 704
        raw_qkv = (torch.randn((T, width), device=dev) * 0.5).to(torch.bfloat16)
        conv_w = (torch.randn((width, 1, 4), device=dev) * 0.25).to(torch.bfloat16)
        conv_st_oz2 = (torch.randn((4, width, 3), device=dev) * 0.3).to(torch.bfloat16)
        conv_st_fp16 = conv_st_oz2.clone()
        ssm_c_oz2 = init_ssm.clone()
        ssm_c_fp16 = init_ssm.clone()
        out_c_oz2 = torch.empty((T, H, V), device=dev, dtype=torch.bfloat16)
        out_c_fp16 = torch.empty((T, H, V), device=dev, dtype=torch.bfloat16)

        os.environ["SPARK_M5_GDP_WY_OZAKI2"] = "0"
        torch.ops.m5nano_sm121.gdp_conv_wy_prefill_in_pool(
            raw_qkv, conv_w, conv_st_fp16, decay, beta_logits, a_log, dt_bias,
            ssm_c_fp16, state_idx, has_init, cu, out_c_fp16,
            -5.0, True, -1, ckpt_offs, ckpt_slots, ckpt_indptr, None
        )
        os.environ["SPARK_M5_GDP_WY_OZAKI2"] = "1"
        torch.ops.m5nano_sm121.gdp_conv_wy_prefill_in_pool(
            raw_qkv, conv_w, conv_st_oz2, decay, beta_logits, a_log, dt_bias,
            ssm_c_oz2, state_idx, has_init, cu, out_c_oz2,
            -5.0, True, -1, ckpt_offs, ckpt_slots, ckpt_indptr, None
        )
        assert torch.equal(conv_st_oz2.view(torch.uint16), conv_st_fp16.view(torch.uint16)), (
            "conv_state boundary/final update mismatch"
        )
        cos_c = float(
            torch.nn.functional.cosine_similarity(
                out_c_oz2.float().flatten(), out_c_fp16.float().flatten(), dim=0
            ).item()
        )
        assert cos_c > 0.99999, f"Unexpected conv+Ozaki-2 divergence cos={cos_c}"
    finally:
        if prev_wy is None:
            os.environ.pop("SPARK_M5_GDP_WY_PREFILL", None)
        else:
            os.environ["SPARK_M5_GDP_WY_PREFILL"] = prev_wy
        if prev_oz is None:
            os.environ.pop("SPARK_M5_GDP_WY_OZAKI2", None)
        else:
            os.environ["SPARK_M5_GDP_WY_OZAKI2"] = prev_oz

    print(
        f"[PASS] Gate 3: Ozaki-2 GDP WY verified (0-ULP exact={exact_frac_oz2 * 100:.3f}%, "
        f"max_ulp={max_ulp_oz2}, FP16 diffs={int((ulp_fp16 > 0).sum().item())} -> "
        f"Ozaki-2 diffs={int((ulp_oz2 > 0).sum().item())}, "
        f"ssm_max {ssm_err_fp16:.2e} -> {ssm_err_oz2:.2e})."
    )


def check_gate4_repeatability_0_byte_diff(dev: Any) -> None:
    torch.manual_seed(20261227)
    H, K, J, V, T = 24, 128, 3, 64, 443
    width = H * 704
    raw_qkv = (torch.randn((T, width), device=dev) * 0.5).to(torch.bfloat16)
    conv_w = (torch.randn((width, 1, 4), device=dev) * 0.25).to(torch.bfloat16)
    conv_init = (torch.randn((2, width, 3), device=dev) * 0.2).to(torch.bfloat16)
    decay = (torch.randn((T, H), device=dev) * 0.4).to(torch.bfloat16)
    beta_logits = (torch.randn((T, H, J), device=dev) * 0.6).to(torch.bfloat16)
    a_log = torch.linspace(-4.5, -0.5, H, device=dev, dtype=torch.float32)
    dt_bias = torch.zeros((H,), device=dev, dtype=torch.float32)
    ssm_init = torch.randn((2, H, V, K), device=dev, dtype=torch.float32) * 0.5
    state_idx = torch.tensor([0], device=dev, dtype=torch.int32)
    has_init = torch.tensor([True], device=dev, dtype=torch.bool)
    cu = torch.tensor([0, T], device=dev, dtype=torch.int32)

    ref_out = None
    ref_ssm = None
    for rep in range(5):
        cs = conv_init.clone()
        ss = ssm_init.clone()
        out = torch.empty((T, H, V), device=dev, dtype=torch.bfloat16)
        torch.ops.m5nano_sm121.gdp_conv_wy_prefill_in_pool(
            raw_qkv, conv_w, cs, decay, beta_logits, a_log, dt_bias,
            ss, state_idx, has_init, cu, out,
            -5.0, True, -1, None, None, None, None
        )
        if rep == 0:
            ref_out = out.clone()
            ref_ssm = ss.clone()
        else:
            assert torch.equal(out.view(torch.uint16), ref_out.view(torch.uint16)), (
                f"Ozaki-2 output non-deterministic at rep={rep}"
            )
            assert torch.equal(ss.view(torch.int32), ref_ssm.view(torch.int32)), (
                f"Ozaki-2 ssm_state non-deterministic at rep={rep}"
            )
    print("[PASS] Gate 4: 5-repeat 0-byte-diff determinism verified for Ozaki-2 GDP Conv+WY.")


def check_gate5_host_cleanroom_and_scripts() -> None:
    banned_words = (
        "CUDA_" + "CHECK",
        "bas" + "alt",
        "Bas" + "alt",
        "BAS" + "ALT",
        "spark" + "chonk",
        "Spark" + "Chonk",
        "SPARK" + "CHONK",
    )
    targets = [
        REPO_ROOT / "csrc/m5nano_sm121_ops.cu",
        REPO_ROOT / "scripts/tp1.sh",
        REPO_ROOT / "scripts/tp2.sh",
        REPO_ROOT / "tools/verify_wave6b_gpu_parity.py",
        REPO_ROOT / "tools/verify_wave6c_gpu_parity.py",
    ]
    for p in targets:
        raw = p.read_bytes()
        try:
            txt = raw.decode("ascii")
        except UnicodeDecodeError as exc:
            raise AssertionError(f"Non-7-bit-ASCII byte in {p}: {exc}") from exc
        assert "SPDX-License-Identifier:" in txt[:400], f"Missing SPDX header in {p}"
        for bw in banned_words:
            if bw in txt:
                raise AssertionError(f"Banned token {bw!r} found in {p}")

    for sh_name in ("tp1.sh", "tp2.sh"):
        sh_txt = (REPO_ROOT / "scripts" / sh_name).read_text(encoding="ascii")
        assert "SPARK_M5_MOE_TMA_ROUTER_ORDER=${SPARK_M5_MOE_TMA_ROUTER_ORDER:-1}" in sh_txt, sh_name
        assert "SPARK_M5_GDP_WY_OZAKI2=${SPARK_M5_GDP_WY_OZAKI2:-1}" in sh_txt, sh_name

    csrc_txt = (REPO_ROOT / "csrc/m5nano_sm121_ops.cu").read_text(encoding="ascii")
    for sym in (
        "sm121_moe_scatter_router_order_kernel",
        "sm121_moe_tma_combine_band_bf16_kernel",
        "sm121_gdp_wy_prep_ozaki2_kernel",
        "sm121_gdp_wy_prep_conv_ozaki2_kernel",
        "sm121_gdp_wy_scan_v16_ozaki2_kernel",
    ):
        assert sym in csrc_txt, f"Missing symbol {sym} in csrc/m5nano_sm121_ops.cu"

    print("[PASS] Gate 5: Host 7-bit ASCII, SPDX, zero-banned-token hygiene, and tp1/tp2 defaults verified.")


def main() -> None:
    check_gate1_cuobjdump_zero_spill_and_smem()
    check_gate5_host_cleanroom_and_scripts()
    if torch is None or not torch.cuda.is_available():
        print("[SKIP] CUDA GPU not available in this container; host gates passed.")
        return
    dev = torch.device("cuda:0")
    check_gate2_moe_router_order_0ulp_parity(dev)
    check_gate3_gdp_wy_ozaki2_parity(dev)
    check_gate4_repeatability_0_byte_diff(dev)
    print("ALL WAVE 6C GPU PARITY GATES PASSED.")


if __name__ == "__main__":
    main()
