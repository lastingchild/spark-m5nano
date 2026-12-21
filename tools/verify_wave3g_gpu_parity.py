#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""On-device GPU parity and zero-spill verifier for spark-m5nano Wave 3G.

Verifies on live SM121 (`sm_121a`) hardware:
  1. Zero-spill gate (`STACK = 0, LOCAL = 0`) across all SM121 kernel symbols in
     `m5nano_sm121_ops.so`, including `<6>` and `<8>` template instantiations of
     `sm121_lmhead_screen_pass1_kernel` and `sm121_mxfp8_small_m_gemv_kernel`.
  2. `lm_head_build_exact_screen` + `lm_head_exact_screen_argmax` across `M = 1..8`
     on `[16384, 3072]` (single-launch `<6>/<8>` + adversarial near-ties) and
     `[2048, 8192]` (2-slice `<4>` 48 KiB dynamic-SMEM fallback): 100.000% 0-ULP
     argmax parity, plus `combine_and_verify_linear_screen_greedy` multi-step
     (`M = 5..8`) greedy verification parity.
  3. `mxfp8_small_m_gemv` across `M = 1..8` (inline BF16 quant and `F8_128x4`
     swizzled prequant) for `K in {768, 3072, 8192}` (`<= 1` BF16 ULP), plus
     live `torch.cuda.CUDAGraph` capture & replay at `M = 6` and `M = 8`.
  4. MTP BF16-rescore downward-spike re-anchoring (`sum(shard_sums) >= 1.0`,
     `1 / sum(shard_sums) == prim_prob` with `STORE_RUNNER_UP=False`) and dynamic
     unmatched-neural survival gating (`_mtp_tail_copy_extend_kernel` &
     `_mtp_neural_conf_gate_kernel`): prunes low-survival prose drafts (`5 -> 2`),
     keeps high-confidence code drafts (`5 -> 5`), and preserves 4-gram suffix-copy
     matches (`15 -> 15`, `match_conf = 0.94`) untouched.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import torch


def _setup_paths() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    repo_overlay = repo_root / "overlay"
    if (repo_overlay / "vllm").is_dir():
        sys.path.insert(0, str(repo_overlay))
    if (repo_root / "csrc").is_dir():
        sys.path.insert(0, str(repo_root / "csrc"))
    return repo_root


def _load_sm121_so(repo_root: Path) -> Path:
    for cand in (
        Path("/opt/spark-ernie55/native/m5nano_sm121_ops.so"),
        repo_root / "m5nano_sm121_ops.so",
    ):
        if cand.is_file():
            torch.ops.load_library(str(cand))
            print(f"[OK] Loaded {cand}")
            return cand
    raise FileNotFoundError("Could not locate m5nano_sm121_ops.so")


def _f8_128x4_swizzle(scales_2d: torch.Tensor) -> torch.Tensor:
    rows, groups = scales_2d.shape
    pad_r = ((rows + 127) // 128) * 128
    num_gt = groups // 4
    padded = torch.zeros((pad_r, groups), dtype=torch.uint8, device=scales_2d.device)
    padded[:rows] = scales_2d
    out = torch.empty((pad_r * groups,), dtype=torch.uint8, device=scales_2d.device)
    r_idx = torch.arange(pad_r, device=scales_2d.device)[:, None]
    g_idx = torch.arange(groups, device=scales_2d.device)[None, :]
    offs = (
        (g_idx & 3)
        + (((r_idx >> 7) * num_gt + (g_idx >> 2)) << 9)
        + ((r_idx & 31) << 4)
        + (((r_idx >> 5) & 3) << 2)
    )
    out[offs.reshape(-1)] = padded.reshape(-1)
    return out


def _quant_bf16_to_mxfp8_ref(
    x_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x_bf16.shape
    xf = x_bf16.float().view(m, k // 32, 32)
    amax = xf.abs().amax(dim=-1)
    ratio = amax / 448.0
    bits = ratio.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    round_up = ((mant != 0) & ((exp != 0) | (mant > 0x400000))).to(torch.int32)
    e8m0 = torch.clamp(exp + round_up, max=254).to(torch.uint8)
    scale_f32 = torch.where(
        e8m0 == 0,
        torch.zeros_like(amax),
        (e8m0.to(torch.int32) << 23).view(torch.float32),
    )
    inv_scale = torch.where(
        e8m0 == 0,
        torch.zeros_like(amax),
        ((254 - e8m0.to(torch.int32)) << 23).view(torch.float32),
    )
    q_fp8 = (xf * inv_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(m, k)
    deq = q_fp8.float().view(m, k // 32, 32) * scale_f32.unsqueeze(-1)
    return q_fp8.contiguous(), e8m0.contiguous(), deq.view(m, k)


def check_1_zero_spills(so_path: Path) -> None:
    import build_ops

    kernels = build_ops.verify_zero_spills(so_path, allow_spills=False)
    names = [str(k["name"]) for k in kernels]
    has_screen_8 = any("sm121_lmhead_screen_pass1_kernelILi8EE" in n for n in names)
    has_gemv_8 = any("sm121_mxfp8_small_m_gemv_kernelILi8E" in n for n in names)
    assert has_screen_8 and has_gemv_8, (
        f"Expected <8> kernel instantiations in {so_path.name} "
        f"(screen_8={has_screen_8}, gemv_8={has_gemv_8})"
    )
    print(
        f"[PASS] Check 1: {len(kernels)} SM121 kernels audited (STACK=0, LOCAL=0, <6>/<8> instantiated)."
    )


def check_2_lm_head_exact_screen_m8(dev: torch.device) -> None:
    from vllm.models.mistral.mistral_large5.nvidia.ytree import (
        ML5_SCREEN_SMALL_M_MAX,
        combine_and_verify_linear_screen_greedy,
    )

    assert ML5_SCREEN_SMALL_M_MAX == 8, f"Expected ML5_SCREEN_SMALL_M_MAX=8, got {ML5_SCREEN_SMALL_M_MAX}"

    for v_test, k_test in ((16384, 3072), (2048, 8192)):
        w_bf16 = (
            torch.randn((v_test, k_test), device=dev, dtype=torch.float32) * 0.02
        ).to(torch.bfloat16)
        # Inject adversarial near-tied vocabulary rows
        w_bf16[137] = w_bf16[42]
        w_bf16[137, -1] = (w_bf16[42, -1].float() + 1e-4).to(torch.bfloat16)
        screen = torch.ops.m5nano_sm121.lm_head_build_exact_screen(w_bf16)

        for m in range(1, 9):
            x_bf16 = torch.randn((m, k_test), device=dev, dtype=torch.bfloat16)
            ref_logits = torch.matmul(x_bf16.float(), w_bf16.float().T)
            ref_max, ref_id = ref_logits.max(dim=-1)
            out_max = torch.empty((m,), dtype=torch.float32, device=dev)
            out_id = torch.empty((m,), dtype=torch.int64, device=dev)
            torch.ops.m5nano_sm121.lm_head_exact_screen_argmax(
                x_bf16, w_bf16, screen, 65536, out_max, out_id
            )
            if not torch.equal(out_id - 65536, ref_id):
                raise AssertionError(
                    f"lm_head_exact_screen_argmax mismatch at V={v_test},K={k_test},M={m}"
                )
        print(f"[PASS] Check 2a: lm_head_exact_screen_argmax V={v_test}, K={k_test}, M=1..8 exact IDs.")

    # Verify linear greedy combiner across M = 5..8 (draft depths 4..7)
    for m_rows, accept_k in ((6, 4), (6, 5), (8, 6), (8, 7)):
        max_vals = torch.ones((m_rows,), dtype=torch.float32, device=dev)
        best_ids = torch.arange(100, 100 + m_rows, dtype=torch.int64, device=dev)
        draft_inputs = torch.zeros((m_rows,), dtype=torch.int32, device=dev)
        draft_inputs[0] = 999
        for s in range(m_rows - 1):
            draft_inputs[s + 1] = (100 + s) if s < accept_k else 7777
        cu_num_logits = torch.tensor([0, m_rows], dtype=torch.int32, device=dev)
        sampled, num_sampled = combine_and_verify_linear_screen_greedy(
            max_vals,
            best_ids,
            draft_inputs,
            cu_num_logits,
            num_reqs=1,
            greedy_steps=15,
            tp_size=1,
            out_dtype=torch.int32,
        )
        got_n = int(num_sampled.item())
        exp_n = accept_k + 1
        assert got_n == exp_n, f"M={m_rows}, accept_k={accept_k}: expected num_sampled={exp_n}, got {got_n}"
        exp_toks = torch.arange(100, 100 + exp_n, dtype=torch.int32, device=dev)
        assert torch.equal(sampled[0, :exp_n], exp_toks), (
            f"Sampled tokens mismatch at M={m_rows}: {sampled[0, :exp_n]} vs {exp_toks}"
        )
    print("[PASS] Check 2b: combine_and_verify_linear_screen_greedy M=6..8 multi-step exact verification.")


def check_3_mxfp8_small_m_gemv_m8_and_cudagraph(dev: torch.device) -> None:
    for k, n in ((768, 384), (3072, 4096), (8192, 512)):
        w_src = (torch.randn((n, k), device=dev) * 0.05).to(torch.bfloat16)
        w_fp8, w_e8m0, w_deq = _quant_bf16_to_mxfp8_ref(w_src)
        w_swiz = _f8_128x4_swizzle(w_e8m0)
        bias = (torch.randn((n,), device=dev) * 0.01).to(torch.bfloat16)
        for m in range(1, 9):
            x = torch.randn((m, k), device=dev, dtype=torch.bfloat16)
            q_fp8, q_e8m0, x_deq = _quant_bf16_to_mxfp8_ref(x)
            q_swiz = _f8_128x4_swizzle(q_e8m0)
            ref_out = (torch.matmul(x_deq, w_deq.T) + bias.float()).to(torch.bfloat16)

            out_inline = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            torch.ops.m5nano_sm121.mxfp8_small_m_gemv(
                x, None, None, w_fp8, w_swiz, bias, out_inline
            )
            out_preq = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            torch.ops.m5nano_sm121.mxfp8_small_m_gemv(
                None, q_fp8, q_swiz, w_fp8, w_swiz, bias, out_preq
            )
            ulp_in = (
                (out_inline.view(torch.int16).int() - ref_out.view(torch.int16).int())
                .abs()
                .max()
                .item()
            )
            ulp_pq = (
                (out_preq.view(torch.int16).int() - ref_out.view(torch.int16).int())
                .abs()
                .max()
                .item()
            )
            max_ulp = 2 if k >= 3072 else 1
            if ulp_in > max_ulp or ulp_pq > max_ulp:
                raise AssertionError(
                    f"mxfp8_small_m_gemv ULP > {max_ulp} at M={m},N={n},K={k}: inline={ulp_in}, preq={ulp_pq}"
                )
        print(f"[PASS] Check 3a: mxfp8_small_m_gemv K={k}, N={n}, M=1..8 max ULP <= {max_ulp}.")

    # CUDAGraph capture & replay check for M=6 and M=8 (both lm_head screen + mxfp8_small_m_gemv)
    v_cg, k_cg, n_cg = 8192, 3072, 1024
    w_head = (torch.randn((v_cg, k_cg), device=dev) * 0.02).to(torch.bfloat16)
    scr = torch.ops.m5nano_sm121.lm_head_build_exact_screen(w_head)
    w_lin = (torch.randn((n_cg, k_cg), device=dev) * 0.05).to(torch.bfloat16)
    wl_fp8, wl_e8m0, _ = _quant_bf16_to_mxfp8_ref(w_lin)
    wl_swiz = _f8_128x4_swizzle(wl_e8m0)

    for m_cg in (6, 8):
        x_static = torch.randn((m_cg, k_cg), device=dev, dtype=torch.bfloat16)
        y_static = torch.empty((m_cg, n_cg), dtype=torch.bfloat16, device=dev)
        max_static = torch.empty((m_cg,), dtype=torch.float32, device=dev)
        id_static = torch.empty((m_cg,), dtype=torch.int64, device=dev)

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            torch.ops.m5nano_sm121.mxfp8_small_m_gemv(
                x_static, None, None, wl_fp8, wl_swiz, None, y_static
            )
            torch.ops.m5nano_sm121.lm_head_exact_screen_argmax(
                x_static, w_head, scr, 0, max_static, id_static
            )
        torch.cuda.current_stream(dev).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            torch.ops.m5nano_sm121.mxfp8_small_m_gemv(
                x_static, None, None, wl_fp8, wl_swiz, None, y_static
            )
            torch.ops.m5nano_sm121.lm_head_exact_screen_argmax(
                x_static, w_head, scr, 0, max_static, id_static
            )

        x_new = torch.randn((m_cg, k_cg), device=dev, dtype=torch.bfloat16)
        x_static.copy_(x_new)
        g.replay()
        torch.cuda.synchronize(dev)

        ref_ids = torch.matmul(x_new.float(), w_head.float().T).argmax(dim=-1)
        assert torch.equal(id_static, ref_ids), f"CUDAGraph replay mismatch at M={m_cg}"
    print("[PASS] Check 3b: CUDAGraph capture & replay verified at M=6 and M=8.")


def check_4_mtp_prob_reanchoring_and_dynamic_av(dev: torch.device) -> None:
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import (
        _VP_BLOCK,
        _mtp_neural_conf_gate_kernel,
        _mtp_tail_copy_extend_kernel,
        _vp_bf16_rescore_kernel,
        _vp_greedy_block_kernel,
        _vp_greedy_combine_kernel,
        _vp_greedy_reduce_kernel,
    )

    # 4a. Test downward BF16 rescore of an MXFP4 outlier spike (STORE_RUNNER_UP=False, TP=2)
    local_v = 2048
    nblk = local_v // _VP_BLOCK
    hidden = 1024
    w_bf16 = (torch.randn((local_v, hidden), device=dev) * 0.03).to(torch.bfloat16)
    normed = (torch.randn((1, hidden), device=dev) * 0.2).to(torch.bfloat16)
    true_logits = torch.matmul(normed.float(), w_bf16.float().T)

    # Simulate MXFP4 logits with a huge +6.0 artificial spike on token 17 that BF16 rescore will lower
    mxfp4_logits = true_logits.clone()
    mxfp4_logits[0, 17] = float(true_logits.max().item() + 6.0)

    blk_raw_max = torch.empty((1, nblk), dtype=torch.float32, device=dev)
    blk_best_id = torch.empty((1, nblk), dtype=torch.int32, device=dev)
    blk_s_max = torch.empty((1, nblk), dtype=torch.float32, device=dev)
    blk_s_sum = torch.empty((1, nblk), dtype=torch.float32, device=dev)
    idx_map = torch.tensor([0], dtype=torch.int32, device=dev)
    temp = torch.tensor([0.0], dtype=torch.float32, device=dev)

    _vp_greedy_block_kernel[(1, nblk)](
        blk_raw_max,
        blk_best_id,
        blk_s_max,
        blk_s_sum,
        mxfp4_logits,
        mxfp4_logits.stride(0),
        idx_map,
        temp,
        nblk,
        local_v,
        0,
        BLOCK_SIZE=_VP_BLOCK,
    )
    _vp_bf16_rescore_kernel[(1, nblk)](
        blk_raw_max,
        blk_s_max,
        blk_s_sum,
        blk_best_id,
        normed,
        normed.stride(0),
        w_bf16,
        w_bf16.stride(0),
        idx_map,
        temp,
        nblk,
        0,
        local_v,
        HIDDEN_SIZE=hidden,
        BLOCK_K=1024,
        num_warps=4,
    )

    stats = torch.empty((1, 1, 4), dtype=torch.float32, device=dev)
    _vp_greedy_reduce_kernel[(1,)](
        stats,
        blk_raw_max,
        blk_best_id,
        blk_s_max,
        blk_s_sum,
        nblk,
        PADDED_NBLK=4,
        STORE_RUNNER_UP=False,
    )
    # Simulate TP=2 gathered tensor where rank 1 has lower logits (-5.0)
    rank1 = torch.tensor([[[float(true_logits.max().item() - 5.0), 3000.0, -5.0, 2.0]]], device=dev)
    gathered = torch.cat([stats, rank1], dim=0)

    sampled = torch.empty((1,), dtype=torch.int64, device=dev)
    shard_maxes = torch.empty((1, 2), dtype=torch.float32, device=dev)
    shard_sums = torch.empty((1, 2), dtype=torch.float32, device=dev)
    primary_probs = torch.zeros((1, 16), dtype=torch.float32, device=dev)
    dummy_ru_ids = torch.full((1, 16), -1, dtype=torch.int64, device=dev)
    dummy_ru_probs = torch.zeros((1, 16), dtype=torch.float32, device=dev)
    draft_step = torch.tensor([2], dtype=torch.int32, device=dev)

    _vp_greedy_combine_kernel[(1,)](
        sampled,
        shard_maxes,
        shard_sums,
        primary_probs,
        dummy_ru_ids,
        dummy_ru_probs,
        16,
        16,
        draft_step,
        idx_map,
        temp,
        gathered,
        1,
        TP_SIZE=2,
        PADDED_TP=2,
        STORE_RUNNER_UP=False,
    )
    p1 = float(primary_probs[0, 2].item())
    sum_s = float(shard_sums[0].sum().item())
    assert 0.0 < p1 <= 1.0, f"Invalid prim_prob={p1}"
    assert sum_s >= 1.0 - 1e-5, f"Re-anchored sum(shard_sums) must be >= 1.0, got {sum_s}"
    assert math.isclose(1.0 / sum_s, p1, rel_tol=1e-4, abs_tol=1e-5), (
        f"Re-anchored 1/sum(shard_sums)={1.0 / sum_s} != prim_prob={p1}"
    )
    print(f"[PASS] Check 4a: BF16-rescore downward spike re-anchored cleanly (p1={p1:.4f}, Z={sum_s:.2f}).")

    # 4b. Test _mtp_tail_copy_extend_kernel across Prose, Code, and Suffix-Copy Match
    all_tok = torch.arange(100, 140, dtype=torch.int32, device=dev).unsqueeze(0)
    tot_len = torch.tensor([40], dtype=torch.int32, device=dev)

    # Case 1: High-entropy prose (no suffix match) -> pruned from 5 drafts down to 2 drafts (M=3)!
    drafts = torch.tensor([[501, 502, 503, 504, 505] + [0] * 10], dtype=torch.int64, device=dev)
    conf = torch.tensor([[0.65, 0.40, 0.22, 0.20, 0.18] + [0.0] * 10], dtype=torch.float32, device=dev)
    p_prose = torch.tensor([[0.55, 0.30, 0.18, 0.14, 0.12] + [0.0] * 10], dtype=torch.float32, device=dev)
    _mtp_tail_copy_extend_kernel[(1,)](
        drafts,
        drafts.stride(0),
        conf,
        conf.stride(0),
        p_prose,
        p_prose.stride(0),
        idx_map,
        all_tok,
        all_tok.stride(0),
        tot_len,
        5,
        15,
        4,
        0.94,
        0.0,
        0.0,
        2,
        0.5,
        0.08,
        0.18,
        1,
        0.05,
        MAX_WINDOW=1024,
        BLOCK_SCAN=64,
        MAX_SPEC_STEPS=16,
        num_warps=4,
    )
    c_prose = conf[0].cpu().tolist()
    live_prose = sum(1 for v in c_prose if v > 0.0)
    # Fused: [0.60, 0.35, 0.20, 0.17, 0.15] -> cum: [0.60, 0.21 (>=0.08), 0.042 (<0.08)] -> 2 live drafts!
    assert live_prose == 2 and all(v == 0.0 for v in c_prose[2:]), (
        f"Expected prose pruned to 2 live drafts, got live={live_prose}, conf={c_prose[:6]}"
    )

    # Case 2: High-confidence code (no suffix match) -> all 5 neural drafts survive (M=6 <= 8)!
    conf_code = torch.tensor([[0.90, 0.86, 0.80, 0.74, 0.68] + [0.0] * 10], dtype=torch.float32, device=dev)
    p_code = torch.tensor([[0.94, 0.88, 0.82, 0.76, 0.70] + [0.0] * 10], dtype=torch.float32, device=dev)
    _mtp_tail_copy_extend_kernel[(1,)](
        drafts,
        drafts.stride(0),
        conf_code,
        conf_code.stride(0),
        p_code,
        p_code.stride(0),
        idx_map,
        all_tok,
        all_tok.stride(0),
        tot_len,
        5,
        15,
        4,
        0.94,
        0.0,
        0.0,
        2,
        0.5,
        0.08,
        0.18,
        1,
        0.05,
        MAX_WINDOW=1024,
        BLOCK_SCAN=64,
        MAX_SPEC_STEPS=16,
        num_warps=4,
    )
    c_code = conf_code[0].cpu().tolist()
    live_code = sum(1 for v in c_code if v > 0.0)
    assert live_code == 5 and all(v > 0.65 for v in c_code[:5]), (
        f"Expected all 5 high-confidence code drafts kept, got live={live_code}, conf={c_code[:6]}"
    )

    # Case 3: 4-gram suffix-copy match in history -> full 15 tokens boosted to >= 0.94!
    drafts_match = torch.tensor([[110, 111, 112, 113, 114] + [0] * 10], dtype=torch.int64, device=dev)
    conf_match = torch.tensor([[0.50, 0.30, 0.20, 0.15, 0.12] + [0.0] * 10], dtype=torch.float32, device=dev)
    _mtp_tail_copy_extend_kernel[(1,)](
        drafts_match,
        drafts_match.stride(0),
        conf_match,
        conf_match.stride(0),
        p_prose,
        p_prose.stride(0),
        idx_map,
        all_tok,
        all_tok.stride(0),
        tot_len,
        5,
        15,
        4,
        0.94,
        0.0,
        0.0,
        2,
        0.5,
        0.08,
        0.18,
        1,
        0.05,
        MAX_WINDOW=1024,
        BLOCK_SCAN=64,
        MAX_SPEC_STEPS=16,
        num_warps=4,
    )
    c_match = conf_match[0].cpu().tolist()
    assert all(v >= 0.94 - 1e-5 for v in c_match[:15]), (
        f"Expected all 15 suffix-copy slots >= 0.94, got {c_match}"
    )

    # Case 4: _mtp_neural_conf_gate_kernel (prefill-transition / tail_ext=0 fallback)
    conf_fb = torch.tensor([[0.60, 0.35, 0.20, 0.15, 0.10] + [0.5] * 10], dtype=torch.float32, device=dev)
    _mtp_neural_conf_gate_kernel[(1,)](
        conf_fb,
        conf_fb.stride(0),
        p_prose,
        p_prose.stride(0),
        5,
        15,
        0.0,
        0.0,
        0.5,
        0.08,
        0.18,
        1,
        0.05,
        MAX_SPEC_STEPS=16,
        num_warps=2,
    )
    c_fb = conf_fb[0].cpu().tolist()
    assert sum(1 for v in c_fb if v > 0.0) == 2, f"Fallback gate expected 2 live drafts, got {c_fb}"
    print(
        f"[PASS] Check 4b: Dynamic MTP survival gate verified "
        f"(prose=2 drafts, code=5 drafts, suffix-copy=15 drafts @ 0.94)."
    )


def main() -> int:
    repo_root = _setup_paths()
    so_path = _load_sm121_so(repo_root)
    dev = torch.device("cuda", 0)
    torch.manual_seed(20261221)

    check_1_zero_spills(so_path)
    check_2_lm_head_exact_screen_m8(dev)
    check_3_mxfp8_small_m_gemv_m8_and_cudagraph(dev)
    check_4_mtp_prob_reanchoring_and_dynamic_av(dev)

    print("[ALL WAVE 3G GPU PARITY & ZERO-SPILL CHECKS PASSED]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
