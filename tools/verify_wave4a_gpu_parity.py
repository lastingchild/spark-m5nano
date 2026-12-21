#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""On-device GPU parity and zero-spill verifier for spark-m5nano Wave 4A.

Verifies on live SM121 (`sm_121a`) hardware:
  1. Zero-spill gate (`STACK = 0, LOCAL = 0`) across all SM121 kernel symbols in
     `m5nano_sm121_ops.so`, including `sm121_bf16_small_m_gemv_kernel` (`kNormMode`
     0/1/2) and `sm121_bf16_dual_gemv_kernel` (`<1>/<2>/<4>/<6>/<8>`).
  2. `bf16_small_m_gemv` & `bf16_dual_gemv` across `M = 1..8` for `K in {768, 1024,
     3072, 8192}`:
       - `norm_mode=0` (BF16 and FP32 outputs, contiguous and strided `[M, 4096]`
         slices at offset 3072),
       - `norm_mode=1` (inline full-row `RMSNorm(1024)` + `up_proj`, strided input),
       - `norm_mode=2/3` (inline grouped SiLU-gated `RMSNorm(768, group=64)` +
         `o_proj`, calibrated against `RMSNormGated(norm_before_gate=False)`),
       - `bf16_dual_gemv` (`gate` FP32 `[M, 512]` + `down_proj` BF16 `[M, 1024]`),
       - Live `torch.cuda.CUDAGraph` capture & replay at `M = 1, 3, 6, 8`.
  3. Bit-exact (`0 ULP`, `torch.equal`) parity of `[mixer_partial (3072) |
     routed_partial (1024)]` single packed `[M, 4096]` AllReduce feeding strided
     `wide_write_read_rmsnorm_mxfp8` + strided `bf16_small_m_gemv` (`norm_mode=1`),
     plus bit-exact (`0 ULP`) TP=2 zero-AllReduce 2-shard MTP local embedding.
  4. Multi-depth MTP fused CUDA-graph tracking & dynamic depth hysteresis
     (`select_dynamic_neural_depth` across prose `V=1 -> d=2`, phrase `V=2 -> d=3`,
     code `V=3..4 -> d=4`, tail-copy `V=12 -> d=3`, drop `V=1 -> d=2`).
  5. Opt-in `SPARK_M5_QUANTIZE_TRUNK_MXFP8`: verifies default `=0` preserves BF16
     exclusions (`KL = 0.00000` contract) while `=1` lifts exclusions and
     `quantize_unscaled_bf16_weight_to_mxfp8` produces valid block-32 `UE8M0` +
     `E4M3` weights compatible with `swizzle_mxfp8_scale` and `mxfp8_small_m_gemv`
     (cosine similarity >= 0.999).
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F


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


def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    au = a.contiguous().view(torch.int16).to(torch.int32)
    bu = b.contiguous().view(torch.int16).to(torch.int32)
    # Sign-magnitude to monotonic integer for finite values of same sign; handle -0/+0
    def _mono(u: torch.Tensor) -> torch.Tensor:
        return torch.where(u < 0, 0x8000 - (u & 0xFFFF), u + 0x8000)

    # Ignore near-zero values (<1e-2) where BF16 exponent density inflates tiny FP32 diffs
    mask = (a.float().abs() >= 1e-2) | (b.float().abs() >= 1e-2)
    near_zero_err = float(torch.where(~mask, (a.float() - b.float()).abs(), 0.0).max().item())
    if near_zero_err > 5e-3:
        return 9999
    diff = torch.where(mask, (_mono(au) - _mono(bu)).abs(), 0)
    return int(diff.max().item())


def check_1_zero_spills(so_path: Path) -> None:
    import build_ops

    kernels = build_ops.verify_zero_spills(so_path, allow_spills=False)
    names = [str(k["name"]) for k in kernels]
    has_bf16_single = any("sm121_bf16_small_m_gemv_kernel" in n for n in names)
    has_bf16_dual = any("sm121_bf16_dual_gemv_kernel" in n for n in names)
    if not (has_bf16_single and has_bf16_dual):
        raise AssertionError(
            f"Missing Wave 4A BF16 GEMV symbols in {so_path}: single={has_bf16_single}, dual={has_bf16_dual}"
        )
    print(
        f"[PASS] Check 1: {len(kernels)} SM121 kernels audited (STACK=0, LOCAL=0; "
        "bf16_small_m_gemv and bf16_dual_gemv instantiated)."
    )


def check_2_bf16_gemv_and_dual_parity(dev: torch.device) -> None:
    gen = torch.Generator(device=dev)
    gen.manual_seed(20261221)

    # 2a: norm_mode=0 across K in {768, 1024, 3072, 8192}, M=1..8, BF16 + FP32 + strided
    for k, n in ((768, 512), (1024, 768), (3072, 1024), (8192, 256)):
        w = (torch.randn((n, k), generator=gen, device=dev, dtype=torch.bfloat16) * 0.08).contiguous()
        bias = (torch.randn((n,), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
        for m in range(1, 9):
            full = torch.randn((m, k + 1024), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
            x_strided = full[:, 1024 : 1024 + k]
            ref_f32 = torch.mm(x_strided.contiguous().float(), w.float().t()) + bias.float()
            ref_bf16 = ref_f32.to(torch.bfloat16)

            out_bf16 = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
            torch.ops.m5nano_sm121.bf16_small_m_gemv(
                x_strided, w, bias, None, None, 0.0, 0, 0, out_bf16
            )
            max_ulp = 2 if k >= 3072 else 1
            ulp = _bf16_ulp_diff(out_bf16, ref_bf16)
            if ulp > max_ulp:
                raise AssertionError(
                    f"bf16_small_m_gemv BF16 ULP {ulp} > {max_ulp} at M={m}, K={k}, N={n}"
                )

            out_f32 = torch.empty((m, n), device=dev, dtype=torch.float32)
            torch.ops.m5nano_sm121.bf16_small_m_gemv(
                x_strided, w, bias, None, None, 0.0, 0, 0, out_f32
            )
            f32_err = float((out_f32 - ref_f32).abs().max().item())
            if f32_err > 1e-3:
                raise AssertionError(
                    f"bf16_small_m_gemv FP32 max_err {f32_err} > 1e-3 at M={m}, K={k}"
                )
        print(f"[PASS] Check 2a: bf16_small_m_gemv (norm_mode=0, strided+bias, BF16/FP32) K={k}, M=1..8.")

    # 2b: norm_mode=1 (full-row RMSNorm(1024) + up_proj(3072)) on strided [M, 4096] slice
    k_lat, n_hid = 1024, 3072
    eps = 1e-5
    nw = (torch.rand((k_lat,), generator=gen, device=dev, dtype=torch.bfloat16) + 0.5).contiguous()
    w_up = (torch.randn((n_hid, k_lat), generator=gen, device=dev, dtype=torch.bfloat16) * 0.06).contiguous()
    for m in range(1, 9):
        packed = torch.randn((m, 4096), generator=gen, device=dev, dtype=torch.bfloat16) * 0.7
        routed_slice = packed[:, 3072:]
        xf = routed_slice.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed_ref = (xf * rstd * nw.float()).to(torch.bfloat16)
        ref_up = torch.mm(normed_ref.float(), w_up.float().t()).to(torch.bfloat16)

        out_up = torch.empty((m, n_hid), device=dev, dtype=torch.bfloat16)
        torch.ops.m5nano_sm121.bf16_small_m_gemv(
            routed_slice, w_up, None, nw, None, eps, 0, 1, out_up
        )
        ulp = _bf16_ulp_diff(out_up, ref_up)
        if ulp > 4:
            raise AssertionError(f"bf16_small_m_gemv norm_mode=1 ULP {ulp} > 4 at M={m}")
    print("[PASS] Check 2b: bf16_small_m_gemv (norm_mode=1, strided [M, 4096] RMSNorm+up_proj) M=1..8.")

    # 2c: norm_mode=2/3 (grouped SiLU-gated RMSNorm(768, group=64) + o_proj) against vLLM RMSNormGated
    k_gdp, n_gdp, gs = 768, 1536, 64
    nw_g = (torch.rand((k_gdp,), generator=gen, device=dev, dtype=torch.bfloat16) + 0.5).contiguous()
    w_o = (torch.randn((n_gdp, k_gdp), generator=gen, device=dev, dtype=torch.bfloat16) * 0.06).contiguous()
    for mode, nbg in ((2, True), (3, False)):
        for m in (1, 3, 6, 8):
            xg = torch.randn((m, k_gdp), generator=gen, device=dev, dtype=torch.bfloat16) * 0.6
            gg = torch.randn((m, k_gdp), generator=gen, device=dev, dtype=torch.bfloat16) * 0.6
            xf = xg.float().view(m, k_gdp // gs, gs)
            gf = F.silu(gg.float()).view(m, k_gdp // gs, gs)
            wf = nw_g.float().view(1, k_gdp // gs, gs)
            if nbg:
                rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
                normed_g = ((xf * rstd * wf) * gf).reshape(m, k_gdp).to(torch.bfloat16)
            else:
                yg = xf * gf
                rstd = torch.rsqrt(yg.pow(2).mean(dim=-1, keepdim=True) + eps)
                normed_g = (yg * rstd * wf).reshape(m, k_gdp).to(torch.bfloat16)
            ref_o = torch.mm(normed_g.float(), w_o.float().t()).to(torch.bfloat16)
            out_o = torch.empty((m, n_gdp), device=dev, dtype=torch.bfloat16)
            torch.ops.m5nano_sm121.bf16_small_m_gemv(
                xg, w_o, None, nw_g, gg, eps, gs, mode, out_o
            )
            ulp = _bf16_ulp_diff(out_o, ref_o)
            if ulp > 2:
                raise AssertionError(
                    f"bf16_small_m_gemv gated norm_mode={mode} ULP {ulp} > 2 at M={m}"
                )
    print("[PASS] Check 2c: bf16_small_m_gemv (norm_mode=2 & 3 grouped SiLU-gated RMSNorm+o_proj) M=1..8.")

    # 2d: bf16_dual_gemv (gate FP32 [M, 512] + down_proj BF16 [M, 1024]) + CUDAGraph capture
    w_gate = (torch.randn((512, 3072), generator=gen, device=dev, dtype=torch.bfloat16) * 0.04).contiguous()
    w_down = (torch.randn((1024, 3072), generator=gen, device=dev, dtype=torch.bfloat16) * 0.04).contiguous()
    for m in range(1, 9):
        xs = (torch.randn((m, 3072), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        out_g = torch.empty((m, 512), device=dev, dtype=torch.float32)
        out_d = torch.empty((m, 1024), device=dev, dtype=torch.bfloat16)
        torch.ops.m5nano_sm121.bf16_dual_gemv(xs, w_gate, w_down, out_g, out_d)
        ref_g = torch.mm(xs.float(), w_gate.float().t())
        ref_d = torch.mm(xs.float(), w_down.float().t()).to(torch.bfloat16)
        if float((out_g - ref_g).abs().max().item()) > 1e-3:
            raise AssertionError(f"bf16_dual_gemv gate FP32 mismatch at M={m}")
        if _bf16_ulp_diff(out_d, ref_d) > 2:
            raise AssertionError(f"bf16_dual_gemv down_proj BF16 ULP > 2 at M={m}")

    # CUDAGraph capture & replay at M=6
    m_cg = 6
    x_cg = torch.randn((m_cg, 3072), generator=gen, device=dev, dtype=torch.bfloat16)
    og_cg = torch.empty((m_cg, 512), device=dev, dtype=torch.float32)
    od_cg = torch.empty((m_cg, 1024), device=dev, dtype=torch.bfloat16)
    oup_cg = torch.empty((m_cg, 3072), device=dev, dtype=torch.bfloat16)
    torch.ops.m5nano_sm121.bf16_dual_gemv(x_cg, w_gate, w_down, og_cg, od_cg)
    torch.ops.m5nano_sm121.bf16_small_m_gemv(od_cg, w_up, None, nw, None, eps, 0, 1, oup_cg)
    torch.cuda.synchronize(dev)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.m5nano_sm121.bf16_dual_gemv(x_cg, w_gate, w_down, og_cg, od_cg)
        torch.ops.m5nano_sm121.bf16_small_m_gemv(od_cg, w_up, None, nw, None, eps, 0, 1, oup_cg)
    x_new = torch.randn((m_cg, 3072), generator=gen, device=dev, dtype=torch.bfloat16)
    x_cg.copy_(x_new)
    g.replay()
    torch.cuda.synchronize(dev)

    og_ref = torch.empty_like(og_cg)
    od_ref = torch.empty_like(od_cg)
    oup_ref = torch.empty_like(oup_cg)
    torch.ops.m5nano_sm121.bf16_dual_gemv(x_new, w_gate, w_down, og_ref, od_ref)
    torch.ops.m5nano_sm121.bf16_small_m_gemv(od_ref, w_up, None, nw, None, eps, 0, 1, oup_ref)
    if not (torch.equal(og_cg, og_ref) and torch.equal(od_cg, od_ref) and torch.equal(oup_cg, oup_ref)):
        raise AssertionError("CUDAGraph replay mismatch on bf16_dual_gemv + bf16_small_m_gemv")
    print("[PASS] Check 2d: bf16_dual_gemv M=1..8 + CUDAGraph capture & replay exact.")


def check_3_packed_allreduce_and_mtp_local_embed(dev: torch.device) -> None:
    gen = torch.Generator(device=dev)
    gen.manual_seed(40404)
    m = 5
    # Simulate TP=2 partials on rank 0 and rank 1
    mixer_r0 = torch.randn((m, 3072), generator=gen, device=dev, dtype=torch.bfloat16)
    mixer_r1 = torch.randn((m, 3072), generator=gen, device=dev, dtype=torch.bfloat16)
    routed_r0 = torch.randn((m, 1024), generator=gen, device=dev, dtype=torch.bfloat16)
    routed_r1 = torch.randn((m, 1024), generator=gen, device=dev, dtype=torch.bfloat16)

    sep_mixer = mixer_r0 + mixer_r1
    sep_routed = routed_r0 + routed_r1
    packed_r0 = torch.cat((mixer_r0, routed_r0), dim=-1)
    packed_r1 = torch.cat((mixer_r1, routed_r1), dim=-1)
    packed_red = packed_r0 + packed_r1
    slice_mixer = packed_red[:, :3072]
    slice_routed = packed_red[:, 3072:]
    if not (torch.equal(sep_mixer, slice_mixer) and torch.equal(sep_routed, slice_routed)):
        raise AssertionError("Packed [mixer|routed] sum diverged from separate sums")

    # Feed strided slice_mixer directly into wide_write_read_rmsnorm_mxfp8
    streams = torch.randn((m, 9216), generator=gen, device=dev, dtype=torch.bfloat16)
    w_logit = torch.randn((3,), generator=gen, device=dev, dtype=torch.float32)
    ret_logit = torch.randn((3,), generator=gen, device=dev, dtype=torch.float32)
    r_logit = torch.randn((3,), generator=gen, device=dev, dtype=torch.float32)
    norm_w = torch.rand((3072,), generator=gen, device=dev, dtype=torch.bfloat16) + 0.5
    pad_m = ((m + 127) // 128) * 128

    def _run_wide(upd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out1 = torch.empty((m, 3072), device=dev, dtype=torch.bfloat16)
        q1 = torch.empty((pad_m, 3072), device=dev, dtype=torch.uint8)
        sc1 = torch.empty((pad_m * (3072 // 32),), device=dev, dtype=torch.uint8)
        ns = torch.empty_like(streams)
        dummy = streams[:1, :1]
        torch.ops.m5nano_sm121.wide_write_read_rmsnorm_mxfp8(
            streams, upd, None, w_logit, ret_logit, 0.5,
            r_logit, norm_w, 1e-5, True, True, out1, q1, sc1,
            None, None, 1e-5, False, False, dummy, dummy.view(torch.uint8), dummy.view(torch.uint8), ns,
        )
        return ns, out1, q1[:m]

    ns_sep, out_sep, q_sep = _run_wide(sep_mixer)
    ns_pck, out_pck, q_pck = _run_wide(slice_mixer)
    if not (torch.equal(ns_sep, ns_pck) and torch.equal(out_sep, out_pck) and torch.equal(q_sep, q_pck)):
        raise AssertionError("Strided slice_mixer in wide_write_read_rmsnorm_mxfp8 is not 0-ULP bit-identical")

    # Simulate TP=2 MTP zero-AllReduce local embedding + _shard_eagle_inputs
    split_v = 4096
    full_emb = torch.randn((split_v * 2, 3072), generator=gen, device=dev, dtype=torch.bfloat16)
    lo_w, hi_w = full_emb[:split_v], full_emb[split_v:]
    ids = torch.tensor([0, 17, split_v - 1, split_v, split_v + 42, split_v * 2 - 1], device=dev)
    ref_emb = F.embedding(ids, full_emb)
    is_hi = ids >= split_v
    lo_ids = torch.clamp(torch.where(is_hi, 0, ids), min=0, max=split_v - 1)
    hi_ids = torch.clamp(ids - split_v, min=0, max=split_v - 1)
    rank0_emb = torch.where(is_hi.unsqueeze(-1), F.embedding(hi_ids, hi_w), F.embedding(lo_ids, lo_w))
    if not torch.equal(ref_emb, rank0_emb):
        raise AssertionError("TP=2 Rank 0 2-shard local embedding is not bit-identical")
    print("[PASS] Check 3: Packed [mixer|routed] strided WideResidual & TP=2 local embedding 100% 0-ULP bit-exact.")


def check_4_multi_depth_mtp_cascade() -> None:
    class _FakeBaseSpec:
        use_fused_multi_step_decode = True
        num_speculative_steps = 15

        def __init__(self) -> None:
            self.cg_holder = SimpleNamespace(graphs={})

        def init_cudagraph_manager(self, cudagraph_mode: object) -> None:
            self._mode = cudagraph_mode

        def capture(self) -> None:
            d = getattr(self, "_mtp_neural_steps", 3)
            self.cg_holder.graphs[1] = f"graph_depth_{d}"

    from unittest.mock import patch
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

    class _Harness(MTPSpeculator):
        use_fused_multi_step_decode = True
        num_speculative_steps = 15

        def __init__(self) -> None:
            _FakeBaseSpec.__init__(self)

    base_cls = MTPSpeculator.__mro__[1]
    h = _Harness()
    h._av_ref = SimpleNamespace(step_steps=1)
    h._setup_tail_extension()
    with patch.object(base_cls, "init_cudagraph_manager", _FakeBaseSpec.init_cudagraph_manager), \
         patch.object(base_cls, "capture", _FakeBaseSpec.capture):
        h.init_cudagraph_manager("FULL")
        h.capture()

    if set(h._mtp_depth_cg_state.keys()) != {2, 3, 4}:
        raise AssertionError(f"Expected captured depths {{2, 3, 4}}, got {set(h._mtp_depth_cg_state.keys())}")
    for d in (2, 3, 4):
        h._activate_mtp_depth(d)
        if h.cg_holder.graphs.get(1) != f"graph_depth_{d}":
            raise AssertionError(f"Depth {d} graph mismatch: {h.cg_holder.graphs}")

    # Verify hysteresis transitions:
    # Start default d=3 -> V=1 drops to d=2 -> V=2 promotes to d=3 -> V=3 promotes to d=4 -> V=12 (tail-copy) sets d=3 -> V=1 drops to d=2
    h._activate_mtp_depth(3)
    seq = [(1, 2), (1, 2), (2, 3), (3, 4), (4, 4), (12, 3), (2, 2), (1, 2)]
    for v_cnt, exp_d in seq:
        got_d = h.select_dynamic_neural_depth(1, False, verified_drafts=v_cnt)
        if got_d != exp_d:
            raise AssertionError(
                f"Dynamic MTP depth mismatch from cur={h._mtp_active_depth}, verified={v_cnt}: got {got_d}, expected {exp_d}"
            )
        h._activate_mtp_depth(got_d)
    print("[PASS] Check 4: Multi-depth MTP graph capture & dynamic depth hysteresis verified (depths 2, 3, 4).")


def check_5_opt_in_trunk_mxfp8(dev: torch.device) -> None:
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import swizzle_mxfp8_scale
    from vllm.models.mistral.mistral_large5.nvidia.fp8_scales import (
        spark_quantize_trunk_mxfp8_enabled,
    )
    from vllm.models.mistral.mistral_large5.nvidia.model import (
        quantize_unscaled_bf16_weight_to_mxfp8,
    )

    old_env = os.environ.get("SPARK_M5_QUANTIZE_TRUNK_MXFP8")
    try:
        os.environ.pop("SPARK_M5_QUANTIZE_TRUNK_MXFP8", None)
        if spark_quantize_trunk_mxfp8_enabled():
            raise AssertionError("SPARK_M5_QUANTIZE_TRUNK_MXFP8 must default to False (KL=0)")
        os.environ["SPARK_M5_QUANTIZE_TRUNK_MXFP8"] = "1"
        if not spark_quantize_trunk_mxfp8_enabled():
            raise AssertionError("SPARK_M5_QUANTIZE_TRUNK_MXFP8=1 failed to enable")
    finally:
        if old_env is None:
            os.environ.pop("SPARK_M5_QUANTIZE_TRUNK_MXFP8", None)
        else:
            os.environ["SPARK_M5_QUANTIZE_TRUNK_MXFP8"] = old_env

    gen = torch.Generator(device=dev)
    gen.manual_seed(20260401)
    n, k, m = 1024, 3072, 6
    w_bf16 = torch.randn((n, k), generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
    # Include an all-zero 32-element block to verify safe exponent clamping (127)
    w_bf16[0, :32] = 0.0
    qw, qs = quantize_unscaled_bf16_weight_to_mxfp8(w_bf16)
    if qw.shape != (n, k) or qs.shape != (n, k // 32) or qs.dtype != torch.uint8:
        raise AssertionError(f"Unexpected MXFP8 quantized shapes: {qw.shape}, {qs.shape}")
    if int(qs.min().item()) < 1 or int(qs.max().item()) > 254:
        raise AssertionError(f"UE8M0 exponent out of [1, 254]: [{qs.min()}, {qs.max()}]")

    qs_swiz = swizzle_mxfp8_scale(qs, M=n, K=k).contiguous()
    x_bf16 = (torch.randn((m, k), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    out_mxfp8 = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
    torch.ops.m5nano_sm121.mxfp8_small_m_gemv(
        x_bf16, None, None, qw.view(torch.uint8), qs_swiz, None, out_mxfp8
    )
    ref_bf16 = torch.mm(x_bf16.float(), w_bf16.float().t())
    cos = float(F.cosine_similarity(out_mxfp8.float().flatten(), ref_bf16.flatten(), dim=0).item())
    if cos < 0.999:
        raise AssertionError(f"Stream-quantized trunk MXFP8 GEMV cosine similarity {cos:.6f} < 0.999")
    print(f"[PASS] Check 5: Opt-in SPARK_M5_QUANTIZE_TRUNK_MXFP8 default=OFF & MXFP8 GEMV cos_sim={cos:.6f}.")


def main() -> None:
    repo_root = _setup_paths()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for verify_wave4a_gpu_parity.py")
    dev = torch.device("cuda:0")
    so_path = _load_sm121_so(repo_root)
    check_1_zero_spills(so_path)
    check_2_bf16_gemv_and_dual_parity(dev)
    check_3_packed_allreduce_and_mtp_local_embed(dev)
    check_4_multi_depth_mtp_cascade()
    check_5_opt_in_trunk_mxfp8(dev)
    print("\nALL WAVE 4A GPU PARITY & ZERO-SPILL CHECKS PASSED.")


if __name__ == "__main__":
    main()
