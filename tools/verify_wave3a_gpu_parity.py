#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""On-device SM121 GPU parity and micro-benchmark gate for Wave 3A prefill optimizations.

Verifies:
  1. Zero register/local spills (`STACK=0, LOCAL=0`) in `m5nano_sm121_ops.so`.
  2. `gdp_prefill_in_pool` WY-factorized Tensor Core path (`SPARK_M5_GDP_WY_PREFILL=1`)
     vs sequential FP32 recurrence (`SPARK_M5_GDP_WY_PREFILL=0`) across strided
     `mixed_qkv` views, varlen `cu_seqlens`, `has_initial_state`, `lower_bound`,
     and 16-token / arbitrary `checkpoint_offsets` snapshots, plus 4K/8K latency.
  3. Zero-copy 128-row-aligned `wide_reads_split_128` + `slice_quantized_activation_128`
     bit-for-bit (`torch.equal`) equivalence against monolithic `wide_reads`.
"""

import os
import subprocess
import sys
from pathlib import Path

import torch


def check_spills(so_path: str) -> None:
    repo_build_ops = Path(__file__).resolve().parents[1] / "csrc" / "build_ops.py"
    img_build_ops = Path("/opt/spark-m5nano/csrc/build_ops.py")
    script = repo_build_ops if repo_build_ops.is_file() else img_build_ops
    if script.is_file():
        subprocess.check_call([sys.executable, str(script), "--check-only", so_path])
    else:
        print(f"[WARN] build_ops.py not found at {repo_build_ops}; skipping cuobjdump CLI check")


def verify_gdp_wy_parity_and_speed() -> None:
    from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
        ensure_sm121_ops_loaded,
    )

    assert ensure_sm121_ops_loaded(), "SM121 custom ops failed to load"
    device = torch.device("cuda:0")
    torch.manual_seed(20261220)

    # 1. Varlen multi-sequence + aligned & unaligned checkpoint parity test
    cu_seqlens = torch.tensor([0, 300, 817, 2115], dtype=torch.int32, device=device)
    total_t = int(cu_seqlens[-1].item())
    for heads in (12, 24):
        q_dim = heads * 128
        k_dim = heads * 3 * 128
        v_dim = heads * 3 * 64
        mixed_qkv = torch.randn(
            (total_t, q_dim + k_dim + v_dim), dtype=torch.bfloat16, device=device
        ) * 0.8
        q, k, v = mixed_qkv.split([q_dim, k_dim, v_dim], dim=-1)
        q = q.view(total_t, heads, 128)
        k = k.view(total_t, heads, 3, 128)
        v = v.view(total_t, heads, 3, 64)

        decay = torch.empty((total_t, heads), dtype=torch.bfloat16, device=device).uniform_(
            -2.0, 1.0
        )
        beta_logits = torch.empty(
            (total_t, heads, 3), dtype=torch.bfloat16, device=device
        ).uniform_(-3.0, 1.5)
        a_log = torch.empty((heads,), dtype=torch.float32, device=device).uniform_(-2.5, 0.5)
        dt_bias = torch.empty((heads,), dtype=torch.float32, device=device).uniform_(
            -2.0, 1.0
        )

        pool_slots = 12
        init_pool = (
            torch.randn((pool_slots, heads, 64, 128), dtype=torch.float32, device=device)
            * 0.25
        )
        state_indices = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
        has_init = torch.tensor([True, False, True], dtype=torch.bool, device=device)
        ckpt_offsets = torch.tensor(
            [16, 64, 256, 300, 23, 256, 517, 64, 1024], dtype=torch.int32, device=device
        )
        ckpt_slots = torch.tensor(
            [3, 4, 5, 6, 7, 8, 9, 10, 11], dtype=torch.int32, device=device
        )
        ckpt_indptr = torch.tensor([0, 4, 7, 9], dtype=torch.int32, device=device)

        ssm_ref = init_pool.clone()
        out_ref = torch.empty((total_t, heads, 64), dtype=torch.bfloat16, device=device)
        os.environ["SPARK_M5_GDP_WY_PREFILL"] = "0"
        torch.ops.m5nano_sm121.gdp_prefill_in_pool(
            q,
            k,
            v,
            decay,
            beta_logits,
            a_log,
            dt_bias,
            ssm_ref,
            state_indices,
            has_init,
            cu_seqlens,
            out_ref,
            -5.0,
            True,
            ckpt_offsets,
            ckpt_slots,
            ckpt_indptr,
        )

        ssm_wy = init_pool.clone()
        out_wy = torch.empty((total_t, heads, 64), dtype=torch.bfloat16, device=device)
        os.environ["SPARK_M5_GDP_WY_PREFILL"] = "1"
        os.environ["SPARK_M5_GDP_WY_MIN_TOKENS"] = "64"
        torch.ops.m5nano_sm121.gdp_prefill_in_pool(
            q,
            k,
            v,
            decay,
            beta_logits,
            a_log,
            dt_bias,
            ssm_wy,
            state_indices,
            has_init,
            cu_seqlens,
            out_wy,
            -5.0,
            True,
            ckpt_offsets,
            ckpt_slots,
            ckpt_indptr,
        )
        torch.cuda.synchronize()

        out_diff = (out_ref.float() - out_wy.float()).abs()
        out_max = float(out_diff.max().item())
        out_rel = float(
            (out_diff.pow(2).sum() / out_ref.float().pow(2).sum().clamp_min(1e-12))
            .sqrt()
            .item()
        )
        ssm_diff = (ssm_ref - ssm_wy).abs()
        ssm_max = float(ssm_diff.max().item())
        ssm_rel = float(
            (ssm_diff.pow(2).sum() / ssm_ref.pow(2).sum().clamp_min(1e-12))
            .sqrt()
            .item()
        )
        print(
            f"[GDP WY Parity H={heads:2d} T={total_t}] "
            f"out_max={out_max:.3e} out_rel_rmse={out_rel:.3e} | "
            f"ssm_max={ssm_max:.3e} ssm_rel_rmse={ssm_rel:.3e}"
        )
        assert out_max < 2.5e-2 and out_rel < 3.0e-3, (out_max, out_rel)
        assert ssm_max < 1.5e-2 and ssm_rel < 3.0e-3, (ssm_max, ssm_rel)

    # 2. 4K & 8K TP=2 (H=12) micro-benchmark (32 layers equivalent projection)
    os.environ["SPARK_M5_GDP_WY_MIN_TOKENS"] = "256"
    heads = 12
    for n_tok in (4218, 8398):
        mixed = torch.randn(
            (n_tok, heads * (128 + 384 + 192)), dtype=torch.bfloat16, device=device
        ) * 0.5
        q, k, v = mixed.split([heads * 128, heads * 384, heads * 192], dim=-1)
        q = q.view(n_tok, heads, 128)
        k = k.view(n_tok, heads, 3, 128)
        v = v.view(n_tok, heads, 3, 64)
        decay = torch.randn((n_tok, heads), dtype=torch.bfloat16, device=device)
        beta = torch.randn((n_tok, heads, 3), dtype=torch.bfloat16, device=device)
        a_log = torch.full((heads,), -1.0, dtype=torch.float32, device=device)
        dt_bias = torch.zeros((heads,), dtype=torch.float32, device=device)
        n_ck = n_tok // 64
        ck_off = torch.arange(1, n_ck + 1, dtype=torch.int32, device=device) * 64
        ck_slots = torch.arange(1, n_ck + 1, dtype=torch.int32, device=device)
        ck_indptr = torch.tensor([0, n_ck], dtype=torch.int32, device=device)
        ssm = torch.zeros((n_ck + 2, heads, 64, 128), dtype=torch.float32, device=device)
        si = torch.tensor([0], dtype=torch.int32, device=device)
        hi = torch.tensor([False], dtype=torch.bool, device=device)
        cu = torch.tensor([0, n_tok], dtype=torch.int32, device=device)
        out = torch.empty((n_tok, heads, 64), dtype=torch.bfloat16, device=device)

        times: dict[str, float] = {}
        for mode, env_val in (("seq_fp32", "0"), ("wy_tc", "1")):
            os.environ["SPARK_M5_GDP_WY_PREFILL"] = env_val
            for _ in range(3):
                torch.ops.m5nano_sm121.gdp_prefill_in_pool(
                    q, k, v, decay, beta, a_log, dt_bias, ssm, si, hi, cu, out,
                    0.0, False, ck_off, ck_slots, ck_indptr,
                )
            torch.cuda.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            iters = 16
            ev0.record()
            for _ in range(iters):
                torch.ops.m5nano_sm121.gdp_prefill_in_pool(
                    q, k, v, decay, beta, a_log, dt_bias, ssm, si, hi, cu, out,
                    0.0, False, ck_off, ck_slots, ck_indptr,
                )
            ev1.record()
            torch.cuda.synchronize()
            per_layer_ms = ev0.elapsed_time(ev1) / iters
            times[mode] = per_layer_ms * 32.0
        os.environ["SPARK_M5_GDP_WY_PREFILL"] = "1"
        print(
            f"[GDP 32-Layer Prefill T={n_tok:5d}] "
            f"seq={times['seq_fp32']:6.2f} ms -> wy={times['wy_tc']:6.2f} ms "
            f"(saved {times['seq_fp32'] - times['wy_tc']:+6.2f} ms, "
            f"{times['seq_fp32'] / max(times['wy_tc'], 1e-6):.2f}x)"
        )


def verify_wide_reads_split_bit_exact() -> None:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
    from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
        WideRead,
        WideResidualConnection,
        WideResidualReadout,
        wide_reads,
        wide_reads_split_128,
    )

    class _DummyMxfp8Linear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.quant_method = type(
                "_QM",
                (),
                {"input_quant_key": staticmethod(lambda: kMxfp8Dynamic)},
            )()

    device = torch.device("cuda:0")
    torch.manual_seed(20261221)
    hidden = 3072
    n_streams = 3

    conn = WideResidualConnection(n_streams, max_forget=0.5).to(device)
    conn.write_logit.data.normal_(0.0, 0.5)
    conn.retention_logit.data.normal_(0.0, 0.5)
    conn.read_logit.data.normal_(0.0, 0.5)

    ro2 = WideResidualReadout(n_streams).to(device)
    ro2.read_logit.data.normal_(0.0, 0.5)

    with set_current_vllm_config(VllmConfig()):
        norm1 = RMSNorm(hidden, eps=1e-5).to(device=device, dtype=torch.bfloat16)
        norm2 = RMSNorm(hidden, eps=1e-5).to(device=device, dtype=torch.bfloat16)
    norm1.weight.data.uniform_(0.7, 1.3)
    norm2.weight.data.uniform_(0.7, 1.3)
    mxfp8_lin = _DummyMxfp8Linear()

    reads_2 = (
        WideRead(conn, norm1, mxfp8_lin, store_normed=True),
        WideRead(ro2, norm2, None, store_normed=True),
    )
    reads_1 = (WideRead(conn, norm1, mxfp8_lin, store_normed=False),)

    for n_tok in (1366, 4218, 8398):
        m0 = ((n_tok // 2 + 64) // 128) * 128
        base_streams = torch.randn(
            (n_tok, hidden * n_streams), dtype=torch.bfloat16, device=device
        )
        upd = torch.randn((n_tok, hidden), dtype=torch.bfloat16, device=device)
        ext = torch.randn((n_tok, hidden), dtype=torch.bfloat16, device=device)

        for label, reads in (("2-reads+quant", reads_2), ("1-read+quant", reads_1)):
            s_ref, r_ref = wide_reads(
                base_streams.clone(),
                reads,
                (conn, upd, ext),
                reduce_update=False,
            )
            cb_called = False

            def _cb(half0: tuple) -> None:
                nonlocal cb_called
                cb_called = True
                assert len(half0) == len(reads)

            s_sp, r_sp = wide_reads_split_128(
                base_streams.clone(),
                reads,
                m0,
                conn,
                upd[:m0],
                ext[:m0],
                _cb,
                lambda: ext[m0:],
                upd[m0:],
            )
            assert cb_called
            assert torch.equal(s_ref, s_sp), f"streams mismatch ({label}, M={n_tok})"
            for idx, ((n_a, l_a), (n_b, l_b)) in enumerate(
                zip(r_ref, r_sp, strict=True)
            ):
                if n_a is None:
                    assert n_b is None
                else:
                    assert n_b is not None and torch.equal(n_a, n_b), (label, idx)
                if isinstance(l_a, QuantizedActivation):
                    assert isinstance(l_b, QuantizedActivation)
                    assert torch.equal(l_a.data, l_b.data), f"q.data mismatch ({label})"
                    assert torch.equal(l_a.scale, l_b.scale), f"q.scale mismatch ({label})"
                else:
                    assert torch.equal(l_a, l_b)
        print(f"[wide_reads_split_128 M={n_tok:4d} m0={m0:4d}] 100% bit-exact (torch.equal) PASS")


if __name__ == "__main__":
    so = os.environ.get(
        "SPARK_M5_OPS_SO", "/opt/spark-ernie55/native/m5nano_sm121_ops.so"
    )
    check_spills(so)
    verify_gdp_wy_parity_and_speed()
    verify_wide_reads_split_bit_exact()
    print("WAVE 3A ON-DEVICE GPU PARITY & ZERO-SPILL SUITE PASSED!")
