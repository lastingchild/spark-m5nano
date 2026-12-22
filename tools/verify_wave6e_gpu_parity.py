#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Wave 6E Clean-Room 0-Byte-Diff Wave 6C Parity (2-CTA/SM 48KB Ozaki-2 Scan) & 1024-Thread 2-Scan DSA Top-K Verifier:
1. SM121 zero-spill gate (`STACK=0, LOCAL=0`) and 2-CTA/SM SMEM & launch-bounds verification across
   all 258 compiled SM121 kernels (`sm121_gdp_wy_prep_ozaki2_kernel` `48,640 B <= 49,152 B` [2 CTAs/SM],
   `sm121_gdp_wy_scan_v16_ozaki2_kernel` `__launch_bounds__(256, 2)` + `48,080 B` dynamic SMEM = `49,104 B <= 49,152 B`
   [2 CTAs/SM -> all 96 CTAs in 1 single wave on 48 SMs!], `sm121_dsa_indexer_topk_prefill_kernel`
   `__launch_bounds__(1024, 1)` `<= 36,864 B` [4x active threads at 128K]).
2. Wave 6E 1024-Thread 2-Scan Direct-SMEM-Emit `dsa_indexer_topk_prefill`:
   - Verifies literal `0/2048` index diff across all 9 stress regimes (including exact `above_12 + nz_in_zero_bin == topk`
     subnormal boundary, unaligned `ks`, `99.5%` zero plateau, `10,000`-way tie fallback, `NaN`/`-0.0f`, and `131,036` 128K)
     plus sub-chunk invariance (`sub_step=256 == sub_step=32`) and 131K row throughput.
3. Wave 6D/6E L2-Capped Router-Order 2D-TMA MoE (`M <= 1536` `0-ULP` CSR exact, `M = 8448` L2-resident `0-diff`).
4. Wave 6E 0-Byte-Diff Wave 6C-Exact Ozaki-2 GDP WY (Chained 256-Thread Exact Left-to-Right FP32 `48x48` Forward
   Substitution + `48,080 B` 2-CTA/SM 8-Warp Tile-Split Scan):
   - Verifies Wave 6C's exact signature (`seed=20261226, T=531`: `ssm_err < 2.0e-6` [~1.31e-6 vs Wave 6D's 2.26e-6],
     `0-ULP >= 99.95%` [~332 diffs], `max_ulp_sig <= 1`), 5-repeat `0`-byte-diff determinism across both
     `gdp_prefill_in_pool` and `gdp_conv_wy_prefill_in_pool`, and 16K 42-layer delta timing.
5. Clean-room hygiene, 7-bit ASCII, SPDX, zero-banned-token, and `tp1.sh`/`tp2.sh` defaults verification.

Run inside the container on DGX Spark GB10 (`sm_121a`):
    python3 /workspace/tools/verify_wave6e_gpu_parity.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

import verify_wave6d_gpu_parity as v6d  # noqa: E402

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def check_gate5_wave6e_cleanroom() -> None:
    v6d.check_gate5_host_cleanroom_and_scripts()
    p = REPO_ROOT / "tools/verify_wave6e_gpu_parity.py"
    txt = p.read_bytes().decode("ascii")
    assert "SPDX-License-Identifier:" in txt[:400]
    csrc = (REPO_ROOT / "csrc/m5nano_sm121_ops.cu").read_text(encoding="ascii")
    assert "__launch_bounds__(256, 2) sm121_gdp_wy_scan_v16_ozaki2_kernel" in csrc
    assert "__launch_bounds__(1024, 1) sm121_dsa_indexer_topk_prefill_kernel" in csrc
    assert "s_inv_tmp" not in csrc
    assert "s_p2_aux" not in csrc
    print("[PASS] Wave 6E Gate 5+: Verified 2-CTA/SM scan launch bounds, 1024-thread DSA top-k, and removal of 3-block inverse.")


def check_gate2b_dsa_subchunk_invariance(dev: object) -> None:
    assert torch is not None
    torch.manual_seed(20261231)
    topk = 2048
    m_tot = 128
    n_kv = 16384
    scores = torch.relu(torch.randn((m_tot, n_kv), device=dev, dtype=torch.float32) - 1.18).contiguous()
    ks = torch.zeros((m_tot,), device=dev, dtype=torch.int32)
    ks[64:] = 19
    ke = torch.arange(n_kv - m_tot + 1, n_kv + 1, device=dev, dtype=torch.int32)

    out_full = torch.empty((m_tot, topk), device=dev, dtype=torch.int32)
    torch.ops.m5nano_sm121.dsa_indexer_topk_prefill(scores, ks, ke, out_full, topk)

    out_32 = torch.empty((m_tot, topk), device=dev, dtype=torch.int32)
    for off in range(0, m_tot, 32):
        torch.ops.m5nano_sm121.dsa_indexer_topk_prefill(
            scores[off : off + 32], ks[off : off + 32], ke[off : off + 32], out_32[off : off + 32], topk
        )
    assert torch.equal(out_full, out_32), "1024-thread DSA Top-K sub-chunk invariance failed"
    print("[PASS] Gate 2+: 1024-thread DSA Top-K 128-row vs 32-row sub-chunk invariance verified (0 diffs).")


def main() -> None:
    v6d.check_gate1_cuobjdump_zero_spill_and_smem()
    check_gate5_wave6e_cleanroom()
    if torch is None or not torch.cuda.is_available():
        print("[SKIP] CUDA GPU not available in this container; host gates passed.")
        return
    dev = torch.device("cuda:0")
    v6d.check_gate2_dsa_topk_zero_bypass_parity_and_speed(dev)
    check_gate2b_dsa_subchunk_invariance(dev)
    v6d.check_gate3_l2_capped_moe_router_order_parity(dev)
    v6d.check_gate4_fast_ozaki2_gdp_wy_parity_and_speed(dev)
    print("ALL WAVE 6E GPU PARITY GATES PASSED.")


if __name__ == "__main__":
    main()
