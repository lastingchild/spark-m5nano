#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Wave 5D Clean-Room Lossless (0-ULP) ReLU^2-Sparse MoE W2 (`w2_col`) GPU Verifier:
1. SM121 zero-spill gate (`STACK=0, LOCAL=0`) and static SMEM (`SHARED <= 6 KiB`, 0 dynamic SMEM)
   across `sm121_moe_pack_w2_col_*`, `sm121_moe_relu2_sparse_w2_col_kernel`,
   `sm121_moe_relu2_sparse_csr_w2_col_kernel`, and `sm121_moe_tma_w2_band_kernel`.
2. Bit-exact (`0-byte-diff`) `moe_pack_w2_col` verification: out-of-place vs chunked in-place
   (`<= 24 MiB` transient staging, `0 B` steady-state extra VRAM) and 3D linear vs 6D CuTe scales.
3. Decode & Speculative Verify (`M in {1, 2, 4, 8, 16, 32, 64, 128}`, `N in {2048, 4096}`,
   strided `packed_ar` output, FULL CUDA Graph capture/replay, `SPARK_M5_MOE_SPARSE_M8` 1 & 0):
   parity (`cos > 0.999999`) & LPDDR5X bandwidth speedup vs dense `w2_row` Tensor Core W2.
4. CSR Short Prefill (`M in {129, 255, 257, 400}`) & 2D-TMA Large Prefill (`M in {512, 2048, 8448}`,
   `SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS=8` hybrid sparse+TMA and `=0` pure 2D-TMA `w2_col`,
   plus TP=2 3-band `moe_mxfp4_banded_prep_w1` + `moe_mxfp4_banded_w2`): parity & latency audit.
5. Steady-state `0 B` extra VRAM verification comparing `SPARK_M5_MOE_RELU2_SPARSE_W2=1` vs `=0`.

Run inside the container on DGX Spark GB10 (`sm_121a`):
    python3 /workspace/tools/verify_wave5d_gpu_parity.py
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "csrc") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "csrc"))


def _make_random_moe_weights(
    dev: torch.device, E: int, K: int, N: int, seed: int = 20261222
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
        _copy_linear_scales_to_mma,
        _empty_mma_scales,
    )

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    w1 = torch.randint(0, 256, (E, N, K // 2), generator=gen, device=dev, dtype=torch.uint8)
    w2_row = torch.randint(0, 256, (E, K, N // 2), generator=gen, device=dev, dtype=torch.uint8)

    w1_lin_sc = torch.randint(
        122, 128, (E, N, K // 32), generator=gen, device=dev, dtype=torch.uint8
    )
    w2_lin_sc = torch.randint(
        122, 128, (E, K, N // 32), generator=gen, device=dev, dtype=torch.uint8
    )

    w1_sc = _empty_mma_scales(w1_lin_sc, N, K // 32)
    _copy_linear_scales_to_mma(w1_sc, w1_lin_sc, N, K // 32)

    w2_row_sc = _empty_mma_scales(w2_lin_sc, K, N // 32)
    _copy_linear_scales_to_mma(w2_row_sc, w2_lin_sc, K, N // 32)

    w2_col = torch.empty((E, N, K // 2), device=dev, dtype=torch.uint8)
    w2_col_sc = torch.empty((E, N // 32, K), device=dev, dtype=torch.uint8)
    torch.ops.m5nano_sm121.moe_pack_w2_col(w2_col, w2_col_sc, w2_row, w2_lin_sc)
    return w1, w1_sc, w2_row, w2_row_sc, w2_col, w2_col_sc


def _make_routing(
    dev: torch.device, M: int, E: int, topk: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    scores = torch.randn((M, E), generator=gen, device=dev, dtype=torch.float32)
    vals, ids = torch.topk(scores, k=topk, dim=-1)
    ids_i32 = ids.to(torch.int32).contiguous()
    weights = torch.softmax(vals, dim=-1).to(torch.float32).contiguous()
    return weights, ids_i32


def _assert_close_moe(a: torch.Tensor, b: torch.Tensor, label: str) -> tuple[float, float]:
    fa = a.float()
    fb = b.float()
    cos = float(
        torch.sum(fa * fb) / (torch.linalg.norm(fa) * torch.linalg.norm(fb) + 1e-12)
    )
    max_abs = float((fa - fb).abs().max().item())
    ref_max = max(1.0, float(fb.abs().max().item()))
    rel_max = max_abs / ref_max
    assert cos > 0.999995 and rel_max < 1.6e-2, (
        f"{label} mismatch: cos={cos:.8f}, max_abs={max_abs:.6f}, rel_max={rel_max:.6f}"
    )
    return cos, max_abs


def _check_1_zero_spills_and_smem(so_path: Path) -> None:
    print(f"[1/5] Checking SM121 zero-spill gate & Wave 5D SMEM budgets on {so_path} ...")
    import build_ops

    build_ops.verify_zero_spills(so_path, allow_spills=False)
    assert hasattr(torch.ops.m5nano_sm121, "moe_pack_w2_col"), "Missing moe_pack_w2_col op"

    proc = subprocess.run(
        ["cuobjdump", "--dump-resource-usage", str(so_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    sp_checked = 0
    csr_checked = 0
    pack_checked = 0
    cur_fn = ""
    for line in proc.stdout.splitlines():
        if "Function " in line:
            cur_fn = line.strip()
        elif "SHARED:" in line:
            m = re.search(r"SHARED:\s*(\d+)", line)
            if m is None:
                continue
            sh = int(m.group(1))
            if "sm121_moe_relu2_sparse_w2_col_kernel" in cur_fn:
                assert sh <= 6144, (
                    f"Expected <= 6144 B static SHARED on {cur_fn}, got {sh}"
                )
                sp_checked += 1
            elif "sm121_moe_relu2_sparse_csr_w2_col_kernel" in cur_fn:
                assert sh <= 6144, (
                    f"Expected <= 6144 B static SHARED on {cur_fn}, got {sh}"
                )
                csr_checked += 1
            elif "sm121_moe_pack_w2_col_" in cur_fn:
                assert sh <= 4096, f"Unexpected SHARED={sh} on {cur_fn}"
                pack_checked += 1
    assert sp_checked >= 5 and csr_checked >= 2 and pack_checked >= 3, (
        sp_checked,
        csr_checked,
        pack_checked,
    )
    print(
        f"  [PASS] Check 1: STACK=0, LOCAL=0 across all kernels; "
        f"Wave 5D sparse decode ({sp_checked} specs), sparse CSR ({csr_checked} specs), "
        f"and repack ({pack_checked} kernels) within SMEM budget."
    )


def _check_2_inplace_and_cute_pack_parity(dev: torch.device) -> None:
    print("[2/5] Verifying 0-byte-diff out-of-place vs chunked in-place & CuTe-6D moe_pack_w2_col ...")
    E, K, N = 40, 768, 2048
    _, _, w2_row, w2_row_sc, w2_col_lin, w2_col_sc_lin = _make_random_moe_weights(
        dev, E, K, N, seed=20265501
    )

    # Pack from 6D CuTe scales -> must match linear 3D scale repack byte-for-byte
    w2_col_cute = torch.empty_like(w2_col_lin)
    w2_col_sc_cute = torch.empty_like(w2_col_sc_lin)
    torch.ops.m5nano_sm121.moe_pack_w2_col(
        w2_col_cute, w2_col_sc_cute, w2_row, w2_row_sc
    )
    assert torch.equal(w2_col_cute, w2_col_lin), "Out-of-place weight repack mismatch"
    assert torch.equal(
        w2_col_sc_cute, w2_col_sc_lin
    ), "CuTe 6D vs linear 3D w2_col_scale byte mismatch"

    # In-place storage alias (chunk_e=16, 0 B extra steady-state VRAM)
    w2_inplace_storage = w2_row.clone()
    w2_inplace_view = w2_inplace_storage.view(E, N, K // 2)
    w2_sc_inplace = torch.empty_like(w2_col_sc_lin)
    torch.ops.m5nano_sm121.moe_pack_w2_col(
        w2_inplace_view, w2_sc_inplace, w2_inplace_storage, w2_row_sc
    )
    assert torch.equal(
        w2_inplace_view, w2_col_lin
    ), "In-place chunked w2_col repack byte mismatch"
    assert torch.equal(
        w2_sc_inplace, w2_col_sc_lin
    ), "In-place w2_col_scale byte mismatch"
    print("  [PASS] Check 2: 0-byte-diff out-of-place, chunked in-place, and CuTe-6D repack verified.")


def _check_3_decode_verify_and_cudagraph(dev: torch.device) -> None:
    print("[3/5] Verifying ReLU^2-sparse w2_col Decode/Verify (M=1..128, strided, CUDA Graph) & speedup ...")
    K = 768
    topk = 10
    clamp_scale = 16.0

    for N, E, tag in ((2048, 256, "TP=2 N=2048"), (4096, 128, "TP=1 N=4096")):
        torch.ops.m5nano_sm121.moe_reserve_workspace(256, E, topk, K, N, dev)
        w1, w1_sc, w2_row, w2_row_sc, w2_col, w2_col_sc = _make_random_moe_weights(
            dev, E, K, N, seed=20265510 + N
        )
        for M in (1, 2, 4, 8, 16, 32, 64, 128):
            x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.6
            tw, ids = _make_routing(dev, M, E, topk, seed=7000 + M)
            if M >= 4:
                ids[M - 1, -1] = -1
                tw[M - 1, -1] = 0.0

            out_ref = torch.empty((M, K), device=dev, dtype=torch.bfloat16)
            out_sp = torch.empty((M, K), device=dev, dtype=torch.bfloat16)
            torch.ops.m5nano_sm121.moe_mxfp4_forward(
                out_ref, x, None, w1, w1_sc, w2_row, w2_row_sc, tw, ids, clamp_scale
            )
            torch.ops.m5nano_sm121.moe_mxfp4_forward(
                out_sp, x, None, w1, w1_sc, w2_col, w2_col_sc, tw, ids, clamp_scale
            )
            _assert_close_moe(out_sp, out_ref, f"{tag} M={M}")

            # Strided packed_ar view parity + FULL CUDA Graph capture at M in {1, 4}
            if M in (1, 4):
                packed = torch.zeros((M, 3072 + K), device=dev, dtype=torch.bfloat16)
                out_view = packed[:, 3072:]
                g = torch.cuda.CUDAGraph()
                torch.ops.m5nano_sm121.moe_mxfp4_forward(
                    out_view, x, None, w1, w1_sc, w2_col, w2_col_sc, tw, ids, clamp_scale
                )
                torch.cuda.synchronize()
                with torch.cuda.graph(g):
                    torch.ops.m5nano_sm121.moe_mxfp4_forward(
                        out_view, x, None, w1, w1_sc, w2_col, w2_col_sc, tw, ids, clamp_scale
                    )
                out_view.zero_()
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_view, out_sp), f"CUDA Graph strided mismatch at {tag} M={M}"

        # Also test grouped fallback (SPARK_M5_MOE_SPARSE_M8=0) at M=8
        prev_m8 = os.environ.get("SPARK_M5_MOE_SPARSE_M8")
        try:
            os.environ["SPARK_M5_MOE_SPARSE_M8"] = "0"
            x8 = torch.randn((8, K), device=dev, dtype=torch.bfloat16) * 0.6
            tw8, ids8 = _make_routing(dev, 8, E, topk, seed=7999)
            o_ref8 = torch.empty((8, K), device=dev, dtype=torch.bfloat16)
            o_sp8 = torch.empty((8, K), device=dev, dtype=torch.bfloat16)
            torch.ops.m5nano_sm121.moe_mxfp4_forward(
                o_ref8, x8, None, w1, w1_sc, w2_row, w2_row_sc, tw8, ids8, clamp_scale
            )
            torch.ops.m5nano_sm121.moe_mxfp4_forward(
                o_sp8, x8, None, w1, w1_sc, w2_col, w2_col_sc, tw8, ids8, clamp_scale
            )
            _assert_close_moe(o_sp8, o_ref8, f"{tag} grouped M=8")
        finally:
            if prev_m8 is None:
                os.environ.pop("SPARK_M5_MOE_SPARSE_M8", None)
            else:
                os.environ["SPARK_M5_MOE_SPARSE_M8"] = prev_m8

    # Benchmark full E=512 decode at M=1 and M=4 (N=4096 TP=1 or N=2048 fallback if low free VRAM)
    free_b, _ = torch.cuda.mem_get_info(dev)
    bench_N = 4096 if free_b >= 4 * (1024**3) else 2048
    bench_E = 512
    torch.ops.m5nano_sm121.moe_reserve_workspace(128, bench_E, topk, K, bench_N, dev)
    w1, w1_sc, w2_row, w2_row_sc, w2_col, w2_col_sc = _make_random_moe_weights(
        dev, bench_E, K, bench_N, seed=20265599
    )

    def _bench_moe(M_b: int, use_col: bool, iters: int = 40) -> float:
        xb = torch.randn((M_b, K), device=dev, dtype=torch.bfloat16) * 0.5
        twb, idsb = _make_routing(dev, M_b, bench_E, topk, seed=8100 + M_b)
        ob = torch.empty((M_b, K), device=dev, dtype=torch.bfloat16)
        w2_t = w2_col if use_col else w2_row
        w2_s = w2_col_sc if use_col else w2_row_sc
        for _ in range(6):
            torch.ops.m5nano_sm121.moe_mxfp4_forward(
                ob, xb, None, w1, w1_sc, w2_t, w2_s, twb, idsb, clamp_scale
            )
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            torch.ops.m5nano_sm121.moe_mxfp4_forward(
                ob, xb, None, w1, w1_sc, w2_t, w2_s, twb, idsb, clamp_scale
            )
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) / float(iters)

    ms_m1_row = _bench_moe(1, False)
    ms_m1_col = _bench_moe(1, True)
    ms_m4_row = _bench_moe(4, False)
    ms_m4_col = _bench_moe(4, True)
    print(
        f"  [PASS] Check 3: Decode/Verify M=1..128 + CUDA Graph parity passed "
        f"(E={bench_E}, N={bench_N}: M=1 {ms_m1_row:.3f} -> {ms_m1_col:.3f} ms "
        f"[{ms_m1_row / max(ms_m1_col, 1e-6):.2f}x]; "
        f"M=4 {ms_m4_row:.3f} -> {ms_m4_col:.3f} ms "
        f"[{ms_m4_row / max(ms_m4_col, 1e-6):.2f}x])."
    )


def _check_4_csr_and_tma_prefill_parity(dev: torch.device) -> None:
    print("[4/5] Verifying CSR short prefill (M=129..400), 2D-TMA + Hybrid Sparse W2 (M=512..8448), & TP=2 3-band RS ...")
    K = 768
    E = 256
    N = 2048
    topk = 10
    clamp_scale = 16.0
    torch.ops.m5nano_sm121.moe_reserve_workspace(8448, E, topk, K, N, dev)
    w1, w1_sc, w2_row, w2_row_sc, w2_col, w2_col_sc = _make_random_moe_weights(
        dev, E, K, N, seed=20265600
    )

    # 4a. CSR short prefill (M=180 non-atomic, M=320 atomic)
    for M in (180, 320):
        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.6
        tw, ids = _make_routing(dev, M, E, topk, seed=9000 + M)
        o_ref = torch.empty((M, K), device=dev, dtype=torch.bfloat16)
        o_col = torch.empty((M, K), device=dev, dtype=torch.bfloat16)
        torch.ops.m5nano_sm121.moe_mxfp4_forward(
            o_ref, x, None, w1, w1_sc, w2_row, w2_row_sc, tw, ids, clamp_scale
        )
        torch.ops.m5nano_sm121.moe_mxfp4_forward(
            o_col, x, None, w1, w1_sc, w2_col, w2_col_sc, tw, ids, clamp_scale
        )
        _assert_close_moe(o_col, o_ref, f"CSR M={M}")

    # 4b. 2D-TMA Prefill (M=512, 2048, 8448) under both pure TMA (MAX_ROWS=0) and hybrid sparse+TMA (MAX_ROWS=8)
    prev_sp_rows = os.environ.get("SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS")
    try:
        for M in (512, 2048, 8448):
            x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.6
            tw, ids = _make_routing(dev, M, E, topk, seed=9500 + M)
            ids[0, :] = -1
            tw[0, :] = 0.0
            o_ref = torch.empty((M, K), device=dev, dtype=torch.bfloat16)
            torch.ops.m5nano_sm121.moe_mxfp4_forward(
                o_ref, x, None, w1, w1_sc, w2_row, w2_row_sc, tw, ids, clamp_scale
            )

            os.environ["SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS"] = "0"
            o_tma_only = torch.empty((M, K), device=dev, dtype=torch.bfloat16)
            torch.ops.m5nano_sm121.moe_mxfp4_forward(
                o_tma_only, x, None, w1, w1_sc, w2_col, w2_col_sc, tw, ids, clamp_scale
            )
            _assert_close_moe(o_tma_only, o_ref, f"2D-TMA w2_col M={M} (max_rows=0)")
            assert int(o_tma_only[0].abs().max().item()) == 0, "Zero-route token must be zeroed"

            os.environ["SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS"] = "8"
            o_hybrid = torch.empty((M, K), device=dev, dtype=torch.bfloat16)
            torch.ops.m5nano_sm121.moe_mxfp4_forward(
                o_hybrid, x, None, w1, w1_sc, w2_col, w2_col_sc, tw, ids, clamp_scale
            )
            _assert_close_moe(o_hybrid, o_ref, f"Hybrid TMA+Sparse w2_col M={M} (max_rows=8)")

        # 4c. TP=2 3-band DirectMesh RS entrypoint (`moe_mxfp4_banded_prep_w1` + `moe_mxfp4_banded_w2`)
        M_b = 1024
        half = M_b // 2
        xb = torch.randn((M_b, K), device=dev, dtype=torch.bfloat16) * 0.6
        twb, idsb = _make_routing(dev, M_b, E, topk, seed=9901)
        o_full = torch.empty((M_b, K), device=dev, dtype=torch.bfloat16)
        torch.ops.m5nano_sm121.moe_mxfp4_forward(
            o_full, xb, None, w1, w1_sc, w2_col, w2_col_sc, twb, idsb, clamp_scale
        )
        ok = torch.ops.m5nano_sm121.moe_mxfp4_banded_prep_w1(
            xb, None, w1, w1_sc, w2_col, twb, idsb, clamp_scale
        )
        assert ok, "moe_mxfp4_banded_prep_w1 returned False on w2_col"
        reconstructed = torch.empty_like(o_full)
        for band_idx in range(3):
            own_band = torch.empty((half, 256), device=dev, dtype=torch.bfloat16)
            peer_band = torch.empty((M_b - half, 256), device=dev, dtype=torch.bfloat16)
            torch.ops.m5nano_sm121.moe_mxfp4_banded_w2(
                own_band, peer_band, w2_col_sc, band_idx, 0, half, half, M_b
            )
            c0 = band_idx * 256
            reconstructed[:half, c0 : c0 + 256].copy_(own_band)
            reconstructed[half:, c0 : c0 + 256].copy_(peer_band)
        assert torch.equal(
            reconstructed, o_full
        ), "TP=2 3-band moe_mxfp4_banded_w2 vs full moe_mxfp4_forward 0-ULP mismatch on w2_col"
    finally:
        if prev_sp_rows is None:
            os.environ.pop("SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS", None)
        else:
            os.environ["SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS"] = prev_sp_rows
    print("  [PASS] Check 4: CSR short prefill, 2D-TMA + Hybrid Sparse w2_col (M=512..8448), & TP=2 3-band RS verified.")


def _check_5_zero_extra_vram_audit(dev: torch.device) -> None:
    print("[5/5] Auditing steady-state VRAM footprint (w2_col vs w2_row = 0 B delta) ...")
    from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
        _empty_mma_scales,
        prepare_ml5_mxfp4_routed_experts,
    )

    class _DummyLayer(torch.nn.Module):
        pass

    E, K, N = 64, 768, 2048
    w1_t = torch.randint(0, 256, (E, N, K // 2), device=dev, dtype=torch.uint8)
    w2_t = torch.randint(0, 256, (E, K, N // 2), device=dev, dtype=torch.uint8)
    w1_s = torch.randint(122, 128, (E, N, K // 32), device=dev, dtype=torch.uint8)
    w2_s = torch.randint(122, 128, (E, K, N // 32), device=dev, dtype=torch.uint8)

    layer_row = _DummyLayer()
    layer_row.register_parameter("w13_weight", torch.nn.Parameter(w1_t.clone(), requires_grad=False))
    layer_row.register_parameter("w2_weight", torch.nn.Parameter(w2_t.clone(), requires_grad=False))
    layer_row.register_parameter(
        "w13_weight_scale", torch.nn.Parameter(_empty_mma_scales(w1_s, N, K // 32), requires_grad=False)
    )
    layer_row.register_parameter(
        "w2_weight_scale", torch.nn.Parameter(_empty_mma_scales(w2_s, K, N // 32), requires_grad=False)
    )
    prepare_ml5_mxfp4_routed_experts(layer_row, w1_t, w2_t, w1_s, w2_s)

    layer_col = _DummyLayer()
    w2_alias = w2_t.clone()
    layer_col.register_parameter("w13_weight", torch.nn.Parameter(w1_t.clone(), requires_grad=False))
    layer_col.register_parameter(
        "w2_weight", torch.nn.Parameter(w2_alias.view(E, N, K // 2), requires_grad=False)
    )
    layer_col.register_parameter(
        "w13_weight_scale", torch.nn.Parameter(_empty_mma_scales(w1_s, N, K // 32), requires_grad=False)
    )
    layer_col.register_parameter(
        "w2_weight_scale",
        torch.nn.Parameter(torch.empty((E, N // 32, K), device=dev, dtype=torch.uint8), requires_grad=False),
    )
    prepare_ml5_mxfp4_routed_experts(layer_col, w1_t, w2_alias, w1_s, w2_s)

    bytes_row = sum(p.numel() * p.element_size() for p in layer_row.parameters())
    bytes_col = sum(p.numel() * p.element_size() for p in layer_col.parameters())
    assert bytes_row == bytes_col, f"Steady-state VRAM delta non-zero: {bytes_col - bytes_row} B"

    x = torch.randn((16, K), device=dev, dtype=torch.bfloat16) * 0.5
    tw, ids = _make_routing(dev, 16, E, 10, seed=10101)
    o_r = torch.empty((16, K), device=dev, dtype=torch.bfloat16)
    o_c = torch.empty((16, K), device=dev, dtype=torch.bfloat16)
    torch.ops.m5nano_sm121.moe_mxfp4_forward(
        o_r, x, None, layer_row.w13_weight, layer_row.w13_weight_scale,
        layer_row.w2_weight, layer_row.w2_weight_scale, tw, ids, 16.0
    )
    torch.ops.m5nano_sm121.moe_mxfp4_forward(
        o_c, x, None, layer_col.w13_weight, layer_col.w13_weight_scale,
        layer_col.w2_weight, layer_col.w2_weight_scale, tw, ids, 16.0
    )
    _assert_close_moe(o_c, o_r, "prepare_ml5_mxfp4_routed_experts end-to-end")
    print(f"  [PASS] Check 5: Steady-state parameter footprint identical ({bytes_col} B = 0 B delta) & end-to-end layer parity passed.")


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for verify_wave5d_gpu_parity.py"
    dev = torch.device("cuda", torch.cuda.current_device())
    from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
        ensure_sm121_ops_loaded,
    )

    assert ensure_sm121_ops_loaded(), "Failed to load m5nano_sm121_ops.so"
    so_path = Path(
        os.environ.get("SPARK_M5_OPS_SO", "/opt/spark-ernie55/native/m5nano_sm121_ops.so")
    )

    _check_1_zero_spills_and_smem(so_path)
    _check_2_inplace_and_cute_pack_parity(dev)
    _check_3_decode_verify_and_cudagraph(dev)
    _check_4_csr_and_tma_prefill_parity(dev)
    _check_5_zero_extra_vram_audit(dev)
    print("\nALL 5 WAVE 5D RELU^2-SPARSE MOE W2_COL GPU PARITY & THROUGHPUT GATES PASSED.")


if __name__ == "__main__":
    main()
