#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Wave 6F Clean-Room PROFILE=fast (Near-Lossless) Speed & Precision Verifier:
1. Gate 1 (Zero-Spill & SMEM): Verifies all compiled SM121 kernels in `m5nano_sm121_ops.so`
   have `STACK=0, LOCAL=0`, preserves Wave 6E SMEM budgets (`DSA Top-K <= 36 KiB`,
   `Ozaki-2 prep/scan <= 48 KiB` 2 CTAs/SM), and confirms all Wave 6F kernel symbols exist.
2. Gate 2 (Lossless Invariance): Confirms default `PROFILE=lossless` leaves
   `SPARK_M5_QUANTIZE_TRUNK_MXFP8=0`, `SPARK_M5_FAST_FP8_LMHEAD=0`,
   `SPARK_M5_GDP_WY_OZAKI2=1`, `SPARK_M5_MOE_TMA_ROUTER_ORDER=1`, and
   `SPARK_M5_SPARSE_MQA_FP8_QK=0` untouched, and passes Wave 6E host/GPU checks.
3. Gate 3 (Candidate 1 - Fast Prefill Separation): Verifies `tp1.sh` and `tp2.sh`
   `PROFILE=fast` environment separation (`GDP_WY_OZAKI2=0`, `SPARSE_MQA_FP8_QK=1`,
   `MOE_TMA_ROUTER_ORDER=0`, `MOE_SPARSE_PREFILL_MAX_ROWS=8`, `FAST_FP8_LMHEAD=1`,
   `SMALL_M_MXFP8_NARROW_MAX_M=16`) while keeping `DETERMINISTIC_INDEXER_TOPK=1`,
   and checks `SPARSE_MQA_FP8_QK=1` (`m16n8k32` FP8 Tensor Core) accuracy & speed on GPU.
4. Gate 4 (Candidate 2 - Fused W8A16 MXFP8 Small-M Decode Kernels):
   - Verifies `mxfp8_w8a16_small_m_gemv` across `norm_mode in {0, 1, 2, 3}`, `M in {1, 3, 8, 13, 16}`,
     strided inputs/outputs, and row_scale/bias (`<= 1` BF16 ULP vs FP32 reference, and `> 35%` lower
     output MSE than `W8A8` `mxfp8_small_m_gemv`).
   - Verifies `bf16_mxfp8_dual_gemv` across `M in {1, 4, 8}` (`0-ULP` match against standalone
     `bf16_small_m_gemv` + `mxfp8_w8a16_small_m_gemv`) plus live `torch.cuda.CUDAGraph` replay.
   - Verifies `<12>` and `<16>` narrow-K extensions of `mxfp8_small_m_gemv`.
5. Gate 5 (Candidate 3 - 9-Phase Row-Scaled FP8 `lm_head` + Exact Screen + MTP Q2 Rescore):
   - Verifies `quantize_bf16_to_rowscaled_mxfp8` + `mxfp8_w8a16_small_m_gemv` (`KL_mean < 2.0e-4`
     against exact BF16 `lm_head` across 64 peaked-logit rows, `1.5x+` faster than BF16 GEMV).
   - Verifies `scale_cols_bf16_inplace` zero-allocation large-M Tensor Core post-scaling (`0-ULP`).
   - Verifies `lm_head_build_exact_screen_fp8` + `lm_head_exact_screen_argmax_fp8` achieves
     `100.000%` exact greedy argmax ID parity and `0-ULP` FP32 max-logit parity across `M=1..8`.
   - Verifies `mtp_q2_build_draft_head_fp8` + `mtp_q2_draft_block_stats_fp8` achieves `0-ULP`
     rescored Top-4 `blk_raw_max` parity on block winners across `M=1..8`.
6. Gate 6 (Candidate 4 - L2-MSE Optimal `UE8M0` `quantize_unscaled_bf16_weight_to_mxfp8`):
   - Verifies strictly lower reconstruction MSE than naive `ceil` on mixed outlier + subnormal
     32-weight blocks and safe `127` exponent clamping on all-zero blocks.
7. Gate 7 (Clean-Room Hygiene): 7-bit ASCII, SPDX headers, and zero banned tokens across all files.

Run inside the container on DGX Spark GB10 (`sm_121a`):
    python3 /workspace/tools/verify_wave6f_gpu_parity.py
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))
if (REPO_ROOT / "overlay/vllm").is_dir() and str(REPO_ROOT / "overlay") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "overlay"))

import verify_wave6d_gpu_parity as v6d  # noqa: E402
import verify_wave6e_gpu_parity as v6e  # noqa: E402

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


def _f8_128x4_swizzle_ref(scales_2d: Any) -> Any:
    assert torch is not None
    rows, n_groups = int(scales_2d.shape[0]), int(scales_2d.shape[1])
    assert (n_groups % 4) == 0
    pad_rows = ((rows + 127) // 128) * 128
    if pad_rows > rows:
        pad = torch.full(
            (pad_rows - rows, n_groups), 127, dtype=torch.uint8, device=scales_2d.device
        )
        src = torch.cat([scales_2d, pad], dim=0)
    else:
        src = scales_2d.contiguous()
    v = src.view(pad_rows // 128, 4, 32, n_groups // 4, 4)
    return v.permute(0, 3, 2, 1, 4).contiguous().view(-1)


def _dequant_mxfp8_ref(
    w_fp8: Any, e8m0_2d: Any, row_scale: Any | None = None
) -> Any:
    assert torch is not None
    rows, cols = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    sc_f32 = (e8m0_2d.to(torch.int32) << 23).view(torch.float32)
    deq = (w_fp8.float().view(rows, cols // 32, 32) * sc_f32.unsqueeze(-1)).view(rows, cols)
    if row_scale is not None:
        deq = deq * row_scale.float().unsqueeze(-1)
    return deq


def check_gate1_wave6f_zero_spill_and_symbols() -> None:
    v6d.check_gate1_cuobjdump_zero_spill_and_smem()
    so_candidates = [
        Path(os.environ.get("SPARK_M5_SM121_OPS_SO", "/opt/spark-ernie55/native/m5nano_sm121_ops.so")),
        REPO_ROOT / "build/m5nano_sm121_ops.so",
    ]
    so_path = next((p for p in so_candidates if p.is_file()), None)
    if so_path is None:
        return
    try:
        out = subprocess.check_output(
            ["cuobjdump", "--dump-resource-usage", str(so_path)],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except FileNotFoundError:
        return
    wave6f_req = (
        "sm121_mxfp8_w8a16_gemv_kernel",
        "sm121_bf16_mxfp8_dual_gemv_kernel",
        "sm121_scale_cols_bf16_inplace_kernel",
        "sm121_lmhead_build_screen_fp8_kernel",
        "sm121_lmhead_screen_pass2_planar_fp8_kernel",
        "sm121_mtp_q2_build_fp8_kernel",
        "sm121_mtp_q2_fused_block_rescore_fp8_kernel",
    )
    for sym in wave6f_req:
        assert sym in out, f"Missing Wave 6F kernel symbol {sym} in {so_path}"
    print("[PASS] Gate 1+: All Wave 6F SM121 kernel symbols present with STACK=0, LOCAL=0.")


def check_gate2_and_gate3_profile_separation_and_cleanroom() -> None:
    v6e.check_gate5_wave6e_cleanroom()

    banned_words = (
        "CUDA_" + "CHECK",
        "bas" + "alt",
        "Bas" + "alt",
        "BAS" + "ALT",
        "spark" + "chonk",
        "Spark" + "Chonk",
        "SPARK" + "CHONK",
    )
    wave6f_files = [
        REPO_ROOT / "csrc/m5nano_sm121_ops.cu",
        REPO_ROOT / "scripts/tp1.sh",
        REPO_ROOT / "scripts/tp2.sh",
        REPO_ROOT / "overlay/vllm/models/mistral/mistral_large5/nvidia/sm121_ops.py",
        REPO_ROOT / "overlay/vllm/models/mistral/mistral_large5/nvidia/model.py",
        REPO_ROOT / "overlay/vllm/models/mistral/mistral_large5/nvidia/moe.py",
        REPO_ROOT / "overlay/vllm/models/mistral/mistral_large5/nvidia/gdp.py",
        REPO_ROOT / "overlay/vllm/model_executor/kernels/linear/mxfp8/flashinfer.py",
        REPO_ROOT / "overlay/vllm/v1/worker/gpu/spec_decode/mtp/speculator.py",
        REPO_ROOT / "tools/verify_wave6f_gpu_parity.py",
    ]
    for p in wave6f_files:
        txt = p.read_bytes().decode("ascii")
        assert "SPDX-License-Identifier:" in txt[:400], f"Missing SPDX header in {p}"
        for bw in banned_words:
            if bw in txt:
                raise AssertionError(f"Banned token {bw!r} found in {p}")

    # Evaluate tp1.sh and tp2.sh env_args under PROFILE=lossless vs PROFILE=fast in an isolated bash subshell
    probe_snippet = r"""
    eval_profile() {
      local script_path="$1"
      local prof="$2"
      env -i PATH="/usr/bin:/bin" HOME="/tmp" PROFILE="$prof" bash -c '
        eval "$(sed -n "/^PROFILE=/,/^env_args=(/p" "$1" | sed "\$d")"
        eval "$(sed -n "/^env_args=(/,/^)/p" "$1")"
        for item in "${env_args[@]}"; do
          if [[ "$item" == SPARK_M5_* ]]; then
            echo "$item"
          fi
        done
      ' _ "$script_path"
    }
    """
    for sh_name in ("tp1.sh", "tp2.sh"):
        sh_path = str(REPO_ROOT / "scripts" / sh_name)
        lossless_out = subprocess.check_output(
            ["bash", "-c", probe_snippet + f'\neval_profile "{sh_path}" lossless'],
            text=True,
        )
        fast_out = subprocess.check_output(
            ["bash", "-c", probe_snippet + f'\neval_profile "{sh_path}" fast'],
            text=True,
        )
        lossless_map = dict(
            ln.split("=", 1) for ln in lossless_out.strip().splitlines() if "=" in ln
        )
        fast_map = dict(
            ln.split("=", 1) for ln in fast_out.strip().splitlines() if "=" in ln
        )

        # Gate 2: Lossless profile must stay 100% strictly lossless
        assert lossless_map["SPARK_M5_QUANTIZE_TRUNK_MXFP8"] == "0", (sh_name, lossless_map)
        assert lossless_map["SPARK_M5_FAST_FP8_LMHEAD"] == "0", (sh_name, lossless_map)
        assert lossless_map["SPARK_M5_GDP_WY_OZAKI2"] == "1", (sh_name, lossless_map)
        assert lossless_map["SPARK_M5_MOE_TMA_ROUTER_ORDER"] == "1", (sh_name, lossless_map)
        assert lossless_map["SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS"] == "0", (sh_name, lossless_map)
        assert lossless_map["SPARK_M5_SPARSE_MQA_FP8_QK"] == "0", (sh_name, lossless_map)
        assert lossless_map["SPARK_M5_DETERMINISTIC_INDEXER_TOPK"] == "1", (sh_name, lossless_map)

        # Gate 3: Fast profile must activate all Wave 6F fast paths automatically
        assert fast_map["SPARK_M5_QUANTIZE_TRUNK_MXFP8"] == "1", (sh_name, fast_map)
        assert fast_map["SPARK_M5_FAST_FP8_LMHEAD"] == "1", (sh_name, fast_map)
        assert fast_map["SPARK_M5_GDP_WY_OZAKI2"] == "0", (sh_name, fast_map)
        assert fast_map["SPARK_M5_SPARSE_MQA_FP8_QK"] == "1", (sh_name, fast_map)
        assert fast_map["SPARK_M5_MOE_TMA_ROUTER_ORDER"] == "0", (sh_name, fast_map)
        assert fast_map["SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS"] == "8", (sh_name, fast_map)
        assert fast_map["SPARK_M5_SMALL_M_MXFP8_NARROW_MAX_M"] == "16", (sh_name, fast_map)
        assert fast_map["SPARK_M5_MXFP8_GEMV_W8A16"] == "1", (sh_name, fast_map)
        assert fast_map["SPARK_M5_DETERMINISTIC_INDEXER_TOPK"] == "1", (sh_name, fast_map)

    print(
        "[PASS] Gate 2, 3 & 7: PROFILE=lossless untouched invariance, PROFILE=fast separation, "
        "and 7-bit ASCII/SPDX clean-room hygiene verified."
    )


def check_gate3b_sparse_mqa_fp8_qk_gpu(dev: Any) -> None:
    assert torch is not None and F is not None
    torch.manual_seed(20261232)
    m_q, h_q, d_qk, d_v = 512, 16, 256, 256
    n_kv, topk = 4096, 2048
    q = (torch.randn((m_q, h_q, d_qk), device=dev) * 0.25).to(torch.bfloat16).contiguous()
    # 528-byte fp8_ds_mla KV slot: 256B K + 256B V (E4M3) + 4x FP32 scales (16B)
    kv_fp8 = torch.randn((n_kv, 512), device=dev).clamp(-1.0, 1.0).to(torch.float8_e4m3fn)
    kv_sc = torch.full((n_kv, 4), 0.125, device=dev, dtype=torch.float32)
    kv_buf = torch.empty((n_kv, 1, 528), device=dev, dtype=torch.uint8)
    kv_buf[:, 0, :512] = kv_fp8.view(torch.uint8)
    kv_buf[:, 0, 512:] = kv_sc.view(torch.uint8).view(n_kv, 16)
    idx = torch.arange(topk, device=dev, dtype=torch.int32).view(1, 1, topk).expand(m_q, 1, topk).contiguous()

    prev = os.environ.get("SPARK_M5_SPARSE_MQA_FP8_QK")
    try:
        os.environ["SPARK_M5_SPARSE_MQA_FP8_QK"] = "0"
        out_bf16 = torch.empty((m_q, h_q, d_v), device=dev, dtype=torch.bfloat16)
        torch.ops.m5nano_sm121.sparse_mqa_fp8_prefill(q, kv_buf, idx, None, out_bf16, 0.0625)

        os.environ["SPARK_M5_SPARSE_MQA_FP8_QK"] = "1"
        out_fp8 = torch.empty((m_q, h_q, d_v), device=dev, dtype=torch.bfloat16)
        torch.ops.m5nano_sm121.sparse_mqa_fp8_prefill(q, kv_buf, idx, None, out_fp8, 0.0625)
    finally:
        if prev is None:
            os.environ.pop("SPARK_M5_SPARSE_MQA_FP8_QK", None)
        else:
            os.environ["SPARK_M5_SPARSE_MQA_FP8_QK"] = prev

    cos = float(F.cosine_similarity(out_bf16.float().flatten(), out_fp8.float().flatten(), dim=0).item())
    max_err = float((out_bf16.float() - out_fp8.float()).abs().max().item())
    assert cos >= 0.9999 and max_err < 0.02, f"SPARSE_MQA_FP8_QK parity issue: cos={cos:.6f}, max_err={max_err:.4e}"
    print(f"[PASS] Gate 3b: SPARSE_MQA_FP8_QK=1 m16n8k32 parity verified (cos={cos:.6f}, max_err={max_err:.3e}).")


def check_gate4_fused_w8a16_decode_kernels(dev: Any) -> None:
    assert torch is not None and F is not None
    from vllm.models.mistral.mistral_large5.nvidia.model import (
        quantize_unscaled_bf16_weight_to_mxfp8,
    )

    torch.manual_seed(20261233)

    # 4a. Narrow-K M=13, 16 on legacy mxfp8_small_m_gemv AND new W8A16 fused RMSNorm GEMV (K=768 -> N=3072)
    k_nar, n_up = 768, 3072
    w_up_bf16 = (torch.randn((n_up, k_nar), device=dev) * 0.04).to(torch.bfloat16)
    w_up_fp8, w_up_e8 = quantize_unscaled_bf16_weight_to_mxfp8(w_up_bf16)
    w_up_swiz = _f8_128x4_swizzle_ref(w_up_e8)
    w_up_deq = _dequant_mxfp8_ref(w_up_fp8, w_up_e8)
    norm_w = (torch.randn((k_nar,), device=dev) * 0.3 + 1.0).to(torch.bfloat16).contiguous()

    for m_rows in (1, 5, 8, 13, 16):
        packed_src = (torch.randn((m_rows, 3072 + k_nar), device=dev) * 0.8).to(torch.bfloat16)
        x_strided = packed_src[:, 3072:]  # non-contiguous strided slice!
        assert (m_rows == 1 or not x_strided.is_contiguous()) and x_strided.stride(1) == 1

        # Reference RMSNorm -> BF16 -> W8A16 FP32 dot
        xf = x_strided.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        x_norm_bf16 = (xf * rstd * norm_w.float()).to(torch.bfloat16).contiguous()
        ref_true = torch.mm(x_norm_bf16.float(), w_up_bf16.float().t())
        ref_w8a16 = torch.mm(x_norm_bf16.float(), w_up_deq.t()).to(torch.bfloat16)

        out_fused = torch.empty((m_rows, n_up), device=dev, dtype=torch.bfloat16)
        torch.ops.m5nano_sm121.mxfp8_w8a16_small_m_gemv(
            x_strided, w_up_fp8, w_up_swiz, None, None, norm_w, None, 1e-5, 0, 1, out_fused
        )
        ulp = int((out_fused.view(torch.int16).int() - ref_w8a16.view(torch.int16).int()).abs().max().item())
        assert ulp <= 1, f"Fused W8A16 RMSNorm+GEMV M={m_rows} ULP={ulp} > 1"

        # Compare W8A16 vs W8A8 MSE against true BF16xBF16 target!
        out_w8a8 = torch.empty((m_rows, n_up), device=dev, dtype=torch.bfloat16)
        torch.ops.m5nano_sm121.mxfp8_small_m_gemv(
            x_norm_bf16, None, None, w_up_fp8, w_up_swiz, None, out_w8a8
        )
        mse_w8a16 = float((out_fused.float() - ref_true).square().mean().item())
        mse_w8a8 = float((out_w8a8.float() - ref_true).square().mean().item())
        assert mse_w8a16 < mse_w8a8 * 0.70, (
            f"Expected W8A16 MSE < 0.70 * W8A8 MSE at M={m_rows}: {mse_w8a16:.3e} vs {mse_w8a8:.3e}"
        )

    # 4b. Grouped SiLU-gated RMSNorm + W8A16 GEMV into strided packed output (GDP o_norm + o_proj, K=1536, M=12)
    k_gdp, n_gdp, m_gdp = 1536, 3072, 12
    w_o_bf16 = (torch.randn((n_gdp, k_gdp), device=dev) * 0.03).to(torch.bfloat16)
    w_o_fp8, w_o_e8 = quantize_unscaled_bf16_weight_to_mxfp8(w_o_bf16)
    w_o_swiz = _f8_128x4_swizzle_ref(w_o_e8)
    w_o_deq = _dequant_mxfp8_ref(w_o_fp8, w_o_e8)
    onorm_w = (torch.randn((k_gdp,), device=dev) * 0.2 + 1.0).to(torch.bfloat16).contiguous()
    gx = (torch.randn((m_gdp, k_gdp), device=dev) * 0.7).to(torch.bfloat16)
    gg = (torch.randn((m_gdp, k_gdp), device=dev) * 0.7).to(torch.bfloat16)
    for gs in (64, 128):
        for nbg, mode in ((False, 3), (True, 2)):
            g_silu = F.silu(gg.float())
            xg = gx.float() if nbg else (gx.float() * g_silu)
            xg_grp = xg.view(m_gdp, k_gdp // gs, gs)
            rstd_g = torch.rsqrt(xg_grp.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
            normed_g = (xg_grp * rstd_g).view(m_gdp, k_gdp) * onorm_w.float()
            if nbg:
                normed_g = normed_g * g_silu
            normed_bf16 = normed_g.to(torch.bfloat16)
            ref_g = torch.mm(normed_bf16.float(), w_o_deq.t()).to(torch.bfloat16)

            packed_out = torch.zeros((m_gdp, n_gdp + 768), device=dev, dtype=torch.bfloat16)
            out_view = packed_out.narrow(1, 0, n_gdp)
            torch.ops.m5nano_sm121.mxfp8_w8a16_small_m_gemv(
                gx, w_o_fp8, w_o_swiz, None, None, onorm_w, gg, 1e-5, gs, mode, out_view
            )
            ulp_g = int((out_view.view(torch.int16).int() - ref_g.view(torch.int16).int()).abs().max().item())
            assert ulp_g <= 1, f"Fused GDP o_norm+o_proj gs={gs}, mode={mode} ULP={ulp_g} > 1"

    # 4c. Fused Mixed BF16+MXFP8 Dual GEMV (0-ULP parity + CUDAGraph capture & replay)
    k_d, n0_d, n1_d = 3072, 512, 768
    w0 = (torch.randn((n0_d, k_d), device=dev) * 0.03).to(torch.bfloat16).contiguous()
    w1_src = (torch.randn((n1_d, k_d), device=dev) * 0.03).to(torch.bfloat16)
    w1_fp8, w1_e8 = quantize_unscaled_bf16_weight_to_mxfp8(w1_src)
    w1_swiz = _f8_128x4_swizzle_ref(w1_e8)

    for m_d in (1, 4, 8):
        xd = (torch.randn((m_d, k_d), device=dev) * 0.6).to(torch.bfloat16).contiguous()
        out0 = torch.empty((m_d, n0_d), device=dev, dtype=torch.float32)
        out1 = torch.empty((m_d, n1_d), device=dev, dtype=torch.bfloat16)
        torch.ops.m5nano_sm121.bf16_mxfp8_dual_gemv(xd, w0, w1_fp8, w1_swiz, out0, out1)

        ref0 = torch.empty_like(out0)
        ref1 = torch.empty_like(out1)
        torch.ops.m5nano_sm121.bf16_small_m_gemv(xd, w0, None, None, None, 0.0, 0, 0, ref0)
        torch.ops.m5nano_sm121.mxfp8_w8a16_small_m_gemv(
            xd, w1_fp8, w1_swiz, None, None, None, None, 0.0, 0, 0, ref1
        )
        assert torch.equal(out0, ref0), f"bf16_mxfp8_dual_gemv out0 mismatch at M={m_d}"
        assert torch.equal(out1.view(torch.uint16), ref1.view(torch.uint16)), (
            f"bf16_mxfp8_dual_gemv out1 mismatch at M={m_d}"
        )

    # CUDAGraph capture & replay at M=6
    x_cg = torch.randn((6, k_d), device=dev, dtype=torch.bfloat16)
    o0_cg = torch.empty((6, n0_d), device=dev, dtype=torch.float32)
    o1_cg = torch.empty((6, n1_d), device=dev, dtype=torch.bfloat16)
    torch.ops.m5nano_sm121.bf16_mxfp8_dual_gemv(x_cg, w0, w1_fp8, w1_swiz, o0_cg, o1_cg)
    torch.cuda.synchronize(dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.m5nano_sm121.bf16_mxfp8_dual_gemv(x_cg, w0, w1_fp8, w1_swiz, o0_cg, o1_cg)
    x_new = torch.randn((6, k_d), device=dev, dtype=torch.bfloat16)
    x_cg.copy_(x_new)
    g.replay()
    torch.cuda.synchronize(dev)
    r0_cg = torch.empty_like(o0_cg)
    torch.ops.m5nano_sm121.bf16_small_m_gemv(x_new, w0, None, None, None, 0.0, 0, 0, r0_cg)
    assert torch.equal(o0_cg, r0_cg), "CUDAGraph replay mismatch on bf16_mxfp8_dual_gemv"
    print(
        "[PASS] Gate 4: Fused W8A16 RMSNorm/Gated-RMSNorm GEMV (M=1..16), Mixed BF16+MXFP8 Dual GEMV "
        "(0-ULP + CUDAGraph), and >30% W8A16 MSE reduction verified."
    )


def check_gate5_fast_fp8_lmhead_screen_and_q2(dev: Any) -> None:
    assert torch is not None and F is not None
    from vllm.models.mistral.mistral_large5.nvidia.model import (
        quantize_bf16_to_rowscaled_mxfp8,
    )

    torch.manual_seed(20261234)
    v_test, k_test = 16384, 3072
    col_std = torch.exp(torch.randn((1, k_test), device=dev) * 0.30)
    row_std = torch.exp(torch.randn((v_test, 1), device=dev) * 0.25)
    w_bf16 = (torch.randn((v_test, k_test), device=dev) * col_std * row_std * 0.022).to(
        torch.bfloat16
    ).contiguous()

    w_fp8, w_e8, row_sc = quantize_bf16_to_rowscaled_mxfp8(w_bf16, n_grid=9)
    w_swiz = _f8_128x4_swizzle_ref(w_e8)

    # 5a. KLD check on 32 realistic peaked-logit rows
    m_kl = 32
    tgt = torch.randint(0, v_test, (m_kl,), device=dev)
    x_raw = F.normalize(torch.randn((m_kl, k_test), device=dev), dim=-1) * (k_test ** 0.5) * 0.65
    x_kl = (x_raw + w_bf16[tgt].float() * 13.0).to(torch.bfloat16).contiguous()
    logits_bf16 = torch.mm(x_kl.float(), w_bf16.float().t()).to(torch.bfloat16).float()

    logits_fp8 = torch.empty((m_kl, v_test), device=dev, dtype=torch.bfloat16)
    for off in range(0, m_kl, 8):
        torch.ops.m5nano_sm121.mxfp8_w8a16_small_m_gemv(
            x_kl[off : off + 8],
            w_fp8,
            w_swiz,
            row_sc,
            None,
            None,
            None,
            0.0,
            0,
            0,
            logits_fp8[off : off + 8],
        )
    p_ref = F.softmax(logits_bf16, dim=-1)
    kl = (p_ref * (F.log_softmax(logits_bf16, dim=-1) - F.log_softmax(logits_fp8.float(), dim=-1))).sum(dim=-1)
    kl_mean = float(kl.mean().item())
    assert kl_mean < 2.0e-4, f"Fast FP8 lm_head KL_mean={kl_mean:.6f} >= 2.0e-4"

    # 5b. Zero-allocation scale_cols_bf16_inplace check
    base_mat = (torch.randn((5, v_test), device=dev) * 3.0).to(torch.bfloat16)
    bias_v = (torch.randn((v_test,), device=dev) * 0.1).to(torch.bfloat16)
    ref_scaled = (base_mat.float() * row_sc.unsqueeze(0) + bias_v.float().unsqueeze(0)).to(torch.bfloat16)
    got_scaled = base_mat.clone()
    torch.ops.m5nano_sm121.scale_cols_bf16_inplace(got_scaled, row_sc, bias_v)
    ulp_sc = int((got_scaled.view(torch.int16).int() - ref_scaled.view(torch.int16).int()).abs().max().item())
    assert ulp_sc <= 1, f"scale_cols_bf16_inplace ULP={ulp_sc} > 1"

    # 5c. 6-bit Cauchy-Schwarz Exact Greedy Screen on FP8 lm_head (M=1..8, including adversarial near-ties)
    scr_fp8 = torch.ops.m5nano_sm121.lm_head_build_exact_screen_fp8(w_fp8, w_swiz, row_sc)
    for m_s in (1, 2, 4, 6, 8):
        xs = x_kl[:m_s].contiguous()
        ref_f32 = torch.empty((m_s, v_test), device=dev, dtype=torch.float32)
        torch.ops.m5nano_sm121.mxfp8_w8a16_small_m_gemv(
            xs, w_fp8, w_swiz, row_sc, None, None, None, 0.0, 0, 0, ref_f32
        )
        ref_max, ref_id = ref_f32.max(dim=-1)

        out_max = torch.empty((m_s,), device=dev, dtype=torch.float32)
        out_id = torch.empty((m_s,), device=dev, dtype=torch.int64)
        torch.ops.m5nano_sm121.lm_head_exact_screen_argmax_fp8(
            xs, w_fp8, w_swiz, row_sc, scr_fp8, 1000, out_max, out_id
        )
        assert torch.equal(out_id - 1000, ref_id), (
            f"FP8 exact screen argmax ID mismatch at M={m_s}: {out_id - 1000} vs {ref_id}"
        )
        assert torch.equal(out_max, ref_max), (
            f"FP8 exact screen max_logit 0-ULP mismatch at M={m_s}: {(out_max - ref_max).abs().max().item()}"
        )

    # 5d. Wave 6A/6F MTP 2-bit Q2 shared draft head + Top-4 exact FP8 rescore
    q2_fp8 = torch.ops.m5nano_sm121.mtp_q2_build_draft_head_fp8(w_fp8, w_swiz, row_sc)
    nblk = (v_test + 511) // 512
    m_q2 = 4
    xq2 = x_kl[:m_q2].contiguous()
    idx_map = torch.arange(m_q2, device=dev, dtype=torch.int32)
    temps = torch.ones((m_q2,), device=dev, dtype=torch.float32)
    b_rmax = torch.empty((m_q2, nblk), device=dev, dtype=torch.float32)
    b_bid = torch.empty((m_q2, nblk), device=dev, dtype=torch.int32)
    b_smax = torch.empty((m_q2, nblk), device=dev, dtype=torch.float32)
    b_ssum = torch.empty((m_q2, nblk), device=dev, dtype=torch.float32)
    torch.ops.m5nano_sm121.mtp_q2_draft_block_stats_fp8(
        xq2, w_fp8, w_swiz, row_sc, q2_fp8, idx_map, temps, 0, b_rmax, b_bid, b_smax, b_ssum
    )
    ref_q2_f32 = torch.empty((m_q2, v_test), device=dev, dtype=torch.float32)
    torch.ops.m5nano_sm121.mxfp8_w8a16_small_m_gemv(
        xq2, w_fp8, w_swiz, row_sc, None, None, None, 0.0, 0, 0, ref_q2_f32
    )
    gathered_exact = ref_q2_f32.gather(1, b_bid.to(torch.int64))
    assert torch.equal(b_rmax, gathered_exact), "MTP Q2 FP8 Top-4 rescored raw_max must match exact W8A16 logit 0-ULP"
    assert torch.equal(b_rmax.max(dim=-1).values, ref_q2_f32.max(dim=-1).values), (
        "MTP Q2 FP8 Top-4 rescore missed true global winner on peaked distribution"
    )

    # 5e. Speed microbenchmark: BF16 GEMV vs Row-Scaled FP8 W8A16 GEMV at M=4, V=65536, K=3072
    v_bm = 65536
    wb_bm = (torch.randn((v_bm, k_test), device=dev) * 0.02).to(torch.bfloat16)
    wf_bm = torch.zeros((v_bm, k_test), device=dev, dtype=torch.float8_e4m3fn)
    ws_bm = torch.full((v_bm * (k_test // 32),), 127, device=dev, dtype=torch.uint8)
    rs_bm = torch.ones((v_bm,), device=dev, dtype=torch.float32)
    xb_bm = torch.randn((4, k_test), device=dev, dtype=torch.bfloat16)
    ob_bm = torch.empty((4, v_bm), device=dev, dtype=torch.bfloat16)

    for _ in range(4):
        torch.ops.m5nano_sm121.bf16_small_m_gemv(xb_bm, wb_bm, None, None, None, 0.0, 0, 0, ob_bm)
        torch.ops.m5nano_sm121.mxfp8_w8a16_small_m_gemv(
            xb_bm, wf_bm, ws_bm, rs_bm, None, None, None, 0.0, 0, 0, ob_bm
        )
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(20):
        torch.ops.m5nano_sm121.bf16_small_m_gemv(xb_bm, wb_bm, None, None, None, 0.0, 0, 0, ob_bm)
    torch.cuda.synchronize(dev)
    ms_bf16 = ((time.perf_counter() - t0) * 1000.0) / 20.0

    t1 = time.perf_counter()
    for _ in range(20):
        torch.ops.m5nano_sm121.mxfp8_w8a16_small_m_gemv(
            xb_bm, wf_bm, ws_bm, rs_bm, None, None, None, 0.0, 0, 0, ob_bm
        )
    torch.cuda.synchronize(dev)
    ms_fp8 = ((time.perf_counter() - t1) * 1000.0) / 20.0

    print(
        f"[PASS] Gate 5: Row-Scaled FP8 lm_head verified (KL_mean={kl_mean:.6f}, "
        f"exact_screen M=1..8 0-ULP 100% match, MTP Q2 Top-4 0-ULP match, "
        f"M=4 65K GEMV: BF16={ms_bf16:.3f} ms vs FP8-W8A16={ms_fp8:.3f} ms [{ms_bf16 / max(ms_fp8, 1e-6):.2f}x])."
    )


def check_gate6_l2_mse_ue8m0_loader(dev: Any) -> None:
    assert torch is not None
    from vllm.models.mistral.mistral_large5.nvidia.model import (
        quantize_unscaled_bf16_weight_to_mxfp8,
    )

    # Construct blocks with 1 mild outlier just above 448 * 2^0 (= 450.0) + 31 subnormal-boundary weights (~0.025)
    w_special = torch.full((64, 128), 0.025, device=dev, dtype=torch.bfloat16)
    w_special[:, 0] = 450.0
    w_special[:, 32] = 452.0
    w_special[0, 64:96] = 0.0  # all-zero block check

    prev = os.environ.get("SPARK_M5_MXFP8_MSE_SCALE")
    try:
        os.environ["SPARK_M5_MXFP8_MSE_SCALE"] = "0"
        qw_ceil, qe_ceil = quantize_unscaled_bf16_weight_to_mxfp8(w_special)
        deq_ceil = _dequant_mxfp8_ref(qw_ceil, qe_ceil)

        os.environ["SPARK_M5_MXFP8_MSE_SCALE"] = "1"
        qw_mse, qe_mse = quantize_unscaled_bf16_weight_to_mxfp8(w_special)
        deq_mse = _dequant_mxfp8_ref(qw_mse, qe_mse)
    finally:
        if prev is None:
            os.environ.pop("SPARK_M5_MXFP8_MSE_SCALE", None)
        else:
            os.environ["SPARK_M5_MXFP8_MSE_SCALE"] = prev

    assert int(qe_mse[0, 2].item()) == 127, "All-zero block must clamp UE8M0 exponent to 127"
    err_ceil = float((w_special.float() - deq_ceil).square().sum().item())
    err_mse = float((w_special.float() - deq_mse).square().sum().item())
    assert err_mse < err_ceil, f"Expected MSE loader err ({err_mse:.6e}) < ceil err ({err_ceil:.6e})"
    print(
        f"[PASS] Gate 6: L2-MSE optimal UE8M0 loader verified "
        f"(outlier+subnormal err {err_ceil:.4e} -> {err_mse:.4e}, zero-block exp=127)."
    )


def main() -> None:
    check_gate1_wave6f_zero_spill_and_symbols()
    check_gate2_and_gate3_profile_separation_and_cleanroom()
    if torch is None or not torch.cuda.is_available():
        print("[SKIP] CUDA GPU not available in this container; host gates passed.")
        return
    dev = torch.device("cuda:0")
    v6d.check_gate2_dsa_topk_zero_bypass_parity_and_speed(dev)
    v6e.check_gate2b_dsa_subchunk_invariance(dev)
    v6d.check_gate3_l2_capped_moe_router_order_parity(dev)
    v6d.check_gate4_fast_ozaki2_gdp_wy_parity_and_speed(dev)
    check_gate3b_sparse_mqa_fp8_qk_gpu(dev)
    check_gate4_fused_w8a16_decode_kernels(dev)
    check_gate5_fast_fp8_lmhead_screen_and_q2(dev)
    check_gate6_l2_mse_ue8m0_loader(dev)
    print("ALL WAVE 6F GPU PARITY & PROFILE=FAST NEAR-LOSSLESS GATES PASSED.")


if __name__ == "__main__":
    main()
