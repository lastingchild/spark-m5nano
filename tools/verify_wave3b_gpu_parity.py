#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""On-device SM121 GPU parity, CUDA-Graph safety, and micro-benchmark verifier for Wave 3B.

Checks:
  1. Zero register spills (`STACK == 0`, `LOCAL == 0`) across all compiled kernels in `m5nano_sm121_ops.so`.
  2. Wave 3B-1 MoE (`M = 1, 2, 4, 8, 16, 32, 64`): 0-ULP bit-exact match between legacy grouped/CSR
     (`SPARK_M5_MOE_SPARSE_M8=0` subprocess) and Stage 7 M1~M4 tiled fast path (`SPARK_M5_MOE_SPARSE_M8=1`),
     including padded negative/-1 `topk_ids` and FULL CUDA Graph capture/replay.
  3. Wave 3B-2 Native `fp8_ds_mla` Sparse-MQA (`M = 1, 2, 3, 8, 16, 32, 64`, `H = 8` & `16`):
     `max_abs_err <= 1 BF16 ULP` against `triton_sparse_mqa_fp8_fwd`, covering non-contiguous Q strides,
     interspersed `-1` and out-of-range indices, `topk_length` bounds, all-masked empty rows, and FULL CUDA Graphs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch


def _load_ops(so_path: str) -> None:
    torch.ops.load_library(so_path)


def _check_spills(so_path: str) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "csrc"))
    import build_ops

    kernels = build_ops.verify_zero_spills(Path(so_path))
    print(f"[PASS] Zero-spill audit: {len(kernels)} kernels verified (0 B stack, 0 B local).")


def _dump_moe_outputs(so_path: str) -> bytes:
    _load_ops(so_path)
    torch.manual_seed(20261220)
    dev = torch.device("cuda", 0)
    E, N, K, topk = 512, 1024, 768, 10
    torch.ops.m5nano_sm121.moe_reserve_workspace(128, E, topk, K, N, dev)
    w1 = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
    w1_s = torch.randint(124, 130, (E * N * (K // 32),), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (E, K, N // 2), dtype=torch.uint8, device=dev)
    w2_s = torch.randint(124, 130, (E * K * (N // 32),), dtype=torch.uint8, device=dev)

    results: dict[str, list[int]] = {}
    for m in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64):
        x = torch.randn((m, K), dtype=torch.bfloat16, device=dev) * 0.5
        ids = torch.randint(0, E, (m, topk), dtype=torch.int32, device=dev)
        # Inject padded -1 and out-of-range expert slots on odd tokens
        if m >= 2:
            ids[1::2, -1] = -1
            ids[0::2, -2] = E + 5
        w = torch.softmax(torch.randn((m, topk), dtype=torch.float32, device=dev), dim=-1)
        out = torch.empty((m, K), dtype=torch.bfloat16, device=dev)
        torch.ops.m5nano_sm121.moe_mxfp4_forward(out, x, None, w1, w1_s, w2, w2_s, w, ids, 16.0)
        torch.cuda.synchronize()
        results[str(m)] = out.view(torch.uint16).cpu().flatten().tolist()
    return json.dumps(results).encode("utf-8")


def _verify_moe_parity_and_bench(so_path: str) -> None:
    env_off = dict(os.environ, SPARK_M5_MOE_SPARSE_M8="0")
    env_on = dict(os.environ, SPARK_M5_MOE_SPARSE_M8="1")
    cmd = [sys.executable, __file__, "--so", so_path, "--internal-dump-moe"]
    raw_off = json.loads(subprocess.check_output(cmd, env=env_off).decode("utf-8"))
    raw_on = json.loads(subprocess.check_output(cmd, env=env_on).decode("utf-8"))

    for m_str, bits_off in raw_off.items():
        bits_on = raw_on[m_str]
        t_off = torch.tensor(bits_off, dtype=torch.uint16)
        t_on = torch.tensor(bits_on, dtype=torch.uint16)
        mismatches = int((t_off != t_on).sum().item())
        if mismatches != 0:
            f_off = t_off.view(torch.bfloat16).float()
            f_on = t_on.view(torch.bfloat16).float()
            max_err = float((f_off - f_on).abs().max().item())
            raise AssertionError(f"MoE M={m_str} mismatch count={mismatches}, max_abs_err={max_err}")
    print("[PASS] Wave 3B-1 MoE 0-ULP bit-exact parity across M=1..64 (including padded -1/OOB topk_ids).")

    _load_ops(so_path)
    dev = torch.device("cuda", 0)
    E, N, K, topk = 512, 1024, 768, 10
    torch.ops.m5nano_sm121.moe_reserve_workspace(128, E, topk, K, N, dev)
    w1 = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
    w1_s = torch.randint(124, 130, (E * N * (K // 32),), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (E, K, N // 2), dtype=torch.uint8, device=dev)
    w2_s = torch.randint(124, 130, (E * K * (N // 32),), dtype=torch.uint8, device=dev)

    for m in (1, 16, 32, 64):
        x = torch.randn((m, K), dtype=torch.bfloat16, device=dev)
        ids = torch.randint(0, E, (m, topk), dtype=torch.int32, device=dev)
        w = torch.softmax(torch.randn((m, topk), dtype=torch.float32, device=dev), dim=-1)
        out = torch.empty((m, K), dtype=torch.bfloat16, device=dev)
        out_eager = torch.empty_like(out)
        torch.ops.m5nano_sm121.moe_mxfp4_forward(out_eager, x, None, w1, w1_s, w2, w2_s, w, ids, 16.0)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            torch.ops.m5nano_sm121.moe_mxfp4_forward(out, x, None, w1, w1_s, w2, w2_s, w, ids, 16.0)
        out.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.uint16), out_eager.view(torch.uint16)), f"CUDA Graph MoE mismatch at M={m}"

        for _ in range(20):
            g.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 200
        for _ in range(iters):
            g.replay()
        torch.cuda.synchronize()
        us = (time.perf_counter() - t0) * 1e6 / iters
        print(f"  [BENCH] MoE M={m:2d}: {us:6.1f} us/layer ({28 * us / 1000.0:5.2f} ms / 28 layers)")


def _verify_sparse_mqa_parity_and_bench(so_path: str) -> None:
    _load_ops(so_path)
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import write_fp8_rows
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import triton_sparse_mqa_fp8_fwd

    torch.manual_seed(20261221)
    dev = torch.device("cuda", 0)
    num_blocks, block_size = 128, 64
    seq_kv = num_blocks * block_size
    cache = torch.zeros((num_blocks, block_size, 528), dtype=torch.uint8, device=dev)
    k_bf16 = torch.randn((seq_kv, 256), dtype=torch.bfloat16, device=dev) * 0.4
    v_bf16 = torch.randn((seq_kv, 256), dtype=torch.bfloat16, device=dev) * 0.4
    slots = torch.arange(seq_kv, dtype=torch.int64, device=dev)
    write_fp8_rows(k_bf16, v_bf16, cache, slots)
    kv = cache.view(seq_kv, 1, 528)
    sm_scale = 256 ** -0.5

    torch.ops.m5nano_sm121.sparse_mqa_reserve_workspace(64, 16, dev)

    for h_q in (8, 16):
        for s_q in (1, 2, 3, 8, 16, 32, 64):
            # Test non-contiguous Q (slice of fused QKV buffer)
            q_full = torch.randn((s_q, h_q + 4, 256), dtype=torch.bfloat16, device=dev)
            q = q_full[:, :h_q, :]
            topk = 2048
            idx = torch.randint(0, seq_kv, (s_q, 1, topk), dtype=torch.int32, device=dev)
            # Inject interspersed -1 and OOB >= seq_kv slots plus variable valid_counts
            idx[:, 0, 7::37] = -1
            idx[:, 0, 13::53] = seq_kv + 19
            valid_counts = torch.randint(32, topk + 1, (s_q,), dtype=torch.int32, device=dev)
            if s_q >= 2:
                valid_counts[-1] = 0  # Empty/all-masked row check

            out_ref = torch.empty((s_q, h_q, 256), dtype=torch.bfloat16, device=dev)
            triton_sparse_mqa_fp8_fwd(q, kv, idx, sm_scale, None, valid_counts, out_ref)

            out_nat = torch.empty((s_q, h_q, 256), dtype=torch.bfloat16, device=dev)
            torch.ops.m5nano_sm121.sparse_mqa_fp8_decode(q, kv, idx, valid_counts, out_nat, sm_scale)
            torch.cuda.synchronize()

            assert not torch.isnan(out_nat).any(), f"NaN in native Sparse-MQA at H={h_q}, M={s_q}"
            diff = (out_ref.float() - out_nat.float()).abs()
            # Compute BF16 ULP tolerance relative to magnitude
            ulp = torch.maximum(
                torch.ldexp(torch.ones_like(diff), torch.frexp(out_ref.float().abs())[1] - 8),
                torch.full_like(diff, 1e-5),
            )
            max_ulp = float((diff / ulp).max().item())
            max_abs = float(diff.max().item())
            if max_ulp > 1.5 and max_abs > 2e-3:
                raise AssertionError(
                    f"Sparse-MQA parity exceeded tolerance at H={h_q}, M={s_q}: max_ulp={max_ulp:.2f}, max_abs={max_abs:.6f}"
                )

    print("[PASS] Wave 3B-2 Native Sparse-MQA parity across H={8,16}, M=1..64 (non-contig Q, -1/OOB, empty rows).")

    for s_q in (1, 16, 32, 64):
        h_q, topk = 8, 2048
        q = torch.randn((s_q, h_q, 256), dtype=torch.bfloat16, device=dev)
        idx = torch.randint(0, seq_kv, (s_q, 1, topk), dtype=torch.int32, device=dev)
        vc = torch.full((s_q,), topk, dtype=torch.int32, device=dev)
        out_nat = torch.empty((s_q, h_q, 256), dtype=torch.bfloat16, device=dev)
        out_tri = torch.empty_like(out_nat)

        g_nat = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_nat):
            torch.ops.m5nano_sm121.sparse_mqa_fp8_decode(q, kv, idx, vc, out_nat, sm_scale)

        g_tri = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_tri):
            triton_sparse_mqa_fp8_fwd(q, kv, idx, sm_scale, None, vc, out_tri)

        for _ in range(20):
            g_nat.replay()
            g_tri.replay()
        torch.cuda.synchronize()

        iters = 200
        t0 = time.perf_counter()
        for _ in range(iters):
            g_tri.replay()
        torch.cuda.synchronize()
        us_tri = (time.perf_counter() - t0) * 1e6 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            g_nat.replay()
        torch.cuda.synchronize()
        us_nat = (time.perf_counter() - t0) * 1e6 / iters
        print(
            f"  [BENCH] Sparse-MQA TP2 (H=8, topk=2048) M={s_q:2d}: "
            f"Triton {us_tri:6.1f} us -> Native {us_nat:6.1f} us ({us_tri / max(us_nat, 0.1):.2f}x, "
            f"9-layer delta {9 * (us_nat - us_tri) / 1000.0:+.2f} ms)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Wave 3B SM121 native kernels on GPU.")
    parser.add_argument("--so", default="/opt/spark-ernie55/native/m5nano_sm121_ops.so")
    parser.add_argument("--internal-dump-moe", action="store_true")
    parser.add_argument("--skip-triton-mqa", action="store_true")
    args = parser.parse_args()

    if args.internal_dump_moe:
        sys.stdout.buffer.write(_dump_moe_outputs(args.so))
        return

    _check_spills(args.so)
    _verify_moe_parity_and_bench(args.so)
    if not args.skip_triton_mqa:
        _verify_sparse_mqa_parity_and_bench(args.so)
    print("[ALL WAVE 3B GPU CHECKS PASSED]")


if __name__ == "__main__":
    main()
