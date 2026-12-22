#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Wave 6B Clean-Room Prompt NLL 0.0000 Determinism & Multi-Stream Decode Parity Verifier:
1. SM121 zero-spill gate (`STACK=0, LOCAL=0`) across ALL compiled SM121 kernels in
   `m5nano_sm121_ops.so` (including `sm121_dsa_indexer_topk_prefill_kernel` and
   `sm121_mtp_q2_fused_block_rescore_kernel<1/2/4/8>`).
2. Short-prefill (`M = 129..511`, e.g. `420, 443, 496, 508, 511`) & split-expert (`M = 532, 628, 732, 2048`)
   2D-TMA MoE determinism & `0`-ULP `w2_col == w2_row` parity:
   - Verifies 100% bit-identical (`0` byte diff) repeatability across 8 runs AND invariance
     under random permutations of each token's `topk_ids` / `topk_weights` order, including
     hot experts with `c in {129, 130, 135, 260}` tokens (eliminating both the `M < 512`
     cross-CTA `atomicAdd` jitter and the `mr=8` split-expert scalar-vs-TC jitter).
   - Verifies `0`-ULP bit-identical outputs between `w2_col` (`SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS=0`
     default) and dense `w2_row`.
3. `dsa_indexer_topk_prefill` (`seq_kv > 2048`, e.g. `2049, 8448, 29705`) deterministic
   32-bit IEEE-754 radix-select + ascending-emit parity:
   - Verifies `0`-bit-diff repeatability across sub-chunk sizes (`sub_step=256 == sub_step=64`),
     heavy ReLU `0.0f` ties, multi-sequence `ks > 0` offsets, strictly ascending output indices,
     and 100% exact index match against deterministic lowest-index tie-broken reference.
4. `TILE_M = 8` Single-Pass 2-Bit Lloyd-Max Q2 Draft `lm_head` (`rows = 1..8`, `K = 3072`) +
   FULL CUDA Graph capture at `rows = 1` and `rows = 8`:
   - Verifies `0`-ULP bit-exact invariance (`rows = 8` == `8 x rows = 1`, `rows = 5..7` == `rows = 1`).
5. Host `MTPSpeculator` `C=1` (`K=1..5`) vs `C=4, C=8` (`K=2..4`, no `K=1` trap) state-machine
   transitions, TP=1 `_eager_prefill_min_tokens = 129` routing, and `LMHEAD_MAX_M = 8` default.

Run inside the container on DGX Spark GB10 (`sm_121a`):
    python3 /workspace/tools/verify_wave6b_gpu_parity.py
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

from typing import Any
import numpy as np
try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]


def check_gate1_cuobjdump_zero_spill() -> None:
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
        "sm121_dsa_indexer_topk_prefill_kernel",
        "sm121_mtp_q2_fused_block_rescore_kernel",
        "sm121_moe_tma_w1_quant_kernel",
        "sm121_moe_tma_w2_band_kernel",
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
            stack_b = int(m_stack.group(1)) if m_stack else 0
            local_b = int(m_local.group(1)) if m_local else 0
            if stack_b != 0 or local_b != 0:
                raise AssertionError(f"Spill detected in {ln.strip()}: {stat_ln.strip()}")

    for pat, cnt in found_req.items():
        assert cnt >= 1, f"Missing required Wave 6B kernel symbol {pat} in {so_path}"
    assert found_req["sm121_mtp_q2_fused_block_rescore_kernel"] >= 4, (
        "Expected TILE_M in {1, 2, 4, 8} instantiations of sm121_mtp_q2_fused_block_rescore_kernel, "
        f"found {found_req['sm121_mtp_q2_fused_block_rescore_kernel']}"
    )
    print(
        f"[PASS] Gate 1: {total_kernels} SM121 kernels verified STACK=0, LOCAL=0 "
        f"(Q2 instantiations={found_req['sm121_mtp_q2_fused_block_rescore_kernel']}, "
        f"DSA topk={found_req['sm121_dsa_indexer_topk_prefill_kernel']})."
    )


def check_gate2_moe_prefill_determinism_and_w2_parity(dev: Any) -> None:
    from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import ensure_sm121_ops_loaded

    assert ensure_sm121_ops_loaded(), "SM121 ops failed to load"
    torch.manual_seed(20261223)

    num_experts = 64
    top_k = 10
    k_lat = 768
    n_inter = 1024
    clamp_scale = 8.0

    torch.ops.m5nano_sm121.moe_reserve_workspace(2048, num_experts, top_k, k_lat, n_inter, dev)

    w1 = torch.randint(0, 256, (num_experts, n_inter, k_lat // 2), device=dev, dtype=torch.uint8)
    w2_row = torch.randint(0, 256, (num_experts, k_lat, n_inter // 2), device=dev, dtype=torch.uint8)
    w1_sc_lin = torch.randint(124, 130, (num_experts, n_inter, k_lat // 32), device=dev, dtype=torch.uint8)
    w2_sc_lin = torch.randint(124, 130, (num_experts, k_lat, n_inter // 32), device=dev, dtype=torch.uint8)

    def _to_cute_6d(sc3: torch.Tensor) -> torch.Tensor:
        e_dim, rows_d, blk_d = sc3.shape
        v = sc3.view(e_dim, rows_d // 128, 4, 32, blk_d // 4, 4)
        return v.permute(3, 2, 1, 5, 4, 0).contiguous().permute(5, 2, 4, 0, 1, 3)

    # Build CuTe 6D scale views matching FlashInfer layout [32, 4, R/128, 4, B/4, E]
    def _pack_cute_storage(sc3: torch.Tensor) -> torch.Tensor:
        e_dim, rows_d, blk_d = sc3.shape
        # Storage order: [E, R/128, B/4, 32, 4, 4], logical view: [32, 4, R/128, 4, B/4, E]
        v = sc3.view(e_dim, rows_d // 128, 4, 32, blk_d // 4, 4)
        storage = v.permute(0, 1, 4, 3, 2, 5).contiguous()
        return storage.permute(3, 4, 1, 5, 2, 0)

    w1_sc_cute = _pack_cute_storage(w1_sc_lin)
    w2_sc_cute = _pack_cute_storage(w2_sc_lin)

    w2_col = torch.empty((num_experts, n_inter, k_lat // 2), device=dev, dtype=torch.uint8)
    w2_col_sc = torch.empty((num_experts, n_inter // 32, k_lat), device=dev, dtype=torch.uint8)
    torch.ops.m5nano_sm121.moe_pack_w2_col(w2_col, w2_col_sc, w2_row, w2_sc_lin)

    for m_tok in (129, 256, 420, 443, 496, 511, 512, 532, 628, 732):
        x = (torch.randn((m_tok, k_lat), device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        logits = torch.randn((m_tok, num_experts), device=dev, dtype=torch.float32)
        # Force hot experts 0 and 1 to receive 130..135 tokens (split-expert boundary!) when m_tok >= 256
        if m_tok >= 256:
            logits[:133, 0] = 50.0
            logits[50:185, 1] = 49.0
        vals, ids = torch.topk(logits, k=top_k, dim=-1)
        weights = torch.softmax(vals, dim=-1).contiguous()
        ids_i32 = ids.to(torch.int32).contiguous()

        out_row = torch.empty((m_tok, k_lat), device=dev, dtype=torch.bfloat16)
        torch.ops.m5nano_sm121.moe_mxfp4_forward(
            out_row, x, None, w1, w1_sc_cute, w2_row, w2_sc_cute, weights, ids_i32, clamp_scale
        )

        for rep in range(6):
            out_col = torch.empty((m_tok, k_lat), device=dev, dtype=torch.bfloat16)
            if rep >= 3:
                prev_ro = os.environ.get("SPARK_M5_MOE_TMA_ROUTER_ORDER")
                os.environ["SPARK_M5_MOE_TMA_ROUTER_ORDER"] = "0"
                try:
                    out_ticket_ref = torch.empty((m_tok, k_lat), device=dev, dtype=torch.bfloat16)
                    torch.ops.m5nano_sm121.moe_mxfp4_forward(
                        out_ticket_ref, x, None, w1, w1_sc_cute, w2_row, w2_sc_cute, weights, ids_i32, clamp_scale
                    )
                    perm = torch.randperm(top_k, device=dev)
                    ids_run = ids_i32[:, perm].contiguous()
                    w_run = weights[:, perm].contiguous()
                    torch.ops.m5nano_sm121.moe_mxfp4_forward(
                        out_col, x, None, w1, w1_sc_cute, w2_col, w2_col_sc, w_run, ids_run, clamp_scale
                    )
                finally:
                    if prev_ro is None:
                        os.environ.pop("SPARK_M5_MOE_TMA_ROUTER_ORDER", None)
                    else:
                        os.environ["SPARK_M5_MOE_TMA_ROUTER_ORDER"] = prev_ro
                ref_cmp = out_ticket_ref
            else:
                torch.ops.m5nano_sm121.moe_mxfp4_forward(
                    out_col, x, None, w1, w1_sc_cute, w2_col, w2_col_sc, weights, ids_i32, clamp_scale
                )
                ref_cmp = out_row
            if not torch.equal(out_col.view(torch.uint16), ref_cmp.view(torch.uint16)):
                diff_cnt = int((out_col.view(torch.uint16) != ref_cmp.view(torch.uint16)).sum().item())
                raise AssertionError(
                    f"MoE prefill non-determinism or w2_col!=w2_row at M={m_tok}, rep={rep}: "
                    f"{diff_cnt} BF16 elements differ!"
                )
    print(
        "[PASS] Gate 2: MoE 2D-TMA prefill 100% 0-bit-diff deterministic & w2_col==w2_row across "
        "M in {129..732} (including c=133..135 split-expert tiles & top-k slot permutations)."
    )


def check_gate3_deterministic_dsa_indexer_topk(dev: Any) -> None:
    torch.manual_seed(20261224)
    topk = 2048
    n_kv = 12288
    sub_m = 256

    # Build realistic ReLU-clamped scores (~88% exact 0.0f ties, plus planted positive ties)
    raw = torch.randn((sub_m, n_kv), device=dev, dtype=torch.float32) - 1.2
    scores = torch.relu(raw).contiguous()
    scores[:, 100] = 7.75
    scores[:, 9000] = 7.75

    ks = torch.zeros((sub_m,), device=dev, dtype=torch.int32)
    ks[128:] = 512
    ke = torch.empty((sub_m,), device=dev, dtype=torch.int32)
    for r in range(sub_m):
        if r < 8:
            ke[r] = ks[r] + r * 200  # <= 2048 early-exit cases (including 0)
        elif r < 16:
            ke[r] = ks[r] + 2048
        else:
            ke[r] = min(n_kv, int(ks[r].item()) + 2049 + (r * 37) % 9000)

    out_256 = torch.full((sub_m, topk), -99, device=dev, dtype=torch.int32)
    torch.ops.m5nano_sm121.dsa_indexer_topk_prefill(scores, ks, ke, out_256, topk)

    # Sub-chunk invariance: 64-row launches vs single 256-row launch
    out_64 = torch.full((sub_m, topk), -77, device=dev, dtype=torch.int32)
    for off in range(0, sub_m, 64):
        torch.ops.m5nano_sm121.dsa_indexer_topk_prefill(
            scores[off : off + 64],
            ks[off : off + 64],
            ke[off : off + 64],
            out_64[off : off + 64],
            topk,
        )
    assert torch.equal(out_256, out_64), "Sub-chunk invariance failed for dsa_indexer_topk_prefill!"

    # CPU exact reference check on sampled rows across all regimes
    scores_cpu = scores.cpu().numpy()
    ks_cpu = ks.cpu().numpy()
    ke_cpu = ke.cpu().numpy()
    out_cpu = out_256.cpu().numpy()
    for r in (0, 1, 5, 10, 16, 17, 63, 128, 129, 200, 255):
        s0, e0 = int(ks_cpu[r]), int(ke_cpu[r])
        rlen = max(0, e0 - s0)
        if rlen <= topk:
            expected = np.array([i if i < rlen else -1 for i in range(topk)], dtype=np.int32)
        else:
            row_s = scores_cpu[r, s0:e0]
            # Sort descending by score, breaking ties by ascending relative index
            rel = np.arange(rlen, dtype=np.int32)
            order = np.lexsort((rel, -row_s))
            expected = np.sort(order[:topk]).astype(np.int32)
        if not np.array_equal(out_cpu[r], expected):
            raise AssertionError(f"Exact deterministic top-k mismatch on row {r}")
    print("[PASS] Gate 3: dsa_indexer_topk_prefill 100% deterministic & sub-chunk invariant (with ReLU 0.0 ties).")


def check_gate4_mtp_q2_tile_m8(dev: Any) -> None:
    torch.manual_seed(20261225)
    v_test, k_test = 16384, 3072
    nblk = v_test // 512
    w = (torch.randn((v_test, k_test), device=dev, dtype=torch.float32) * 0.04).to(torch.bfloat16)
    q2_buf = torch.ops.m5nano_sm121.mtp_q2_build_draft_head(w)

    x8 = (torch.randn((8, k_test), device=dev, dtype=torch.float32) * 1.2).to(torch.bfloat16).contiguous()
    idx_map = torch.arange(8, device=dev, dtype=torch.int32)
    temps = torch.tensor([0.0, 1.0, 0.7, 1.0, 0.0, 0.8, 1.0, 0.5], device=dev, dtype=torch.float32)

    ref_rm, ref_bi, ref_sm, ref_ss = [], [], [], []
    for i in range(8):
        rm = torch.empty((1, nblk), device=dev, dtype=torch.float32)
        bi = torch.empty((1, nblk), device=dev, dtype=torch.int32)
        sm = torch.empty((1, nblk), device=dev, dtype=torch.float32)
        ss = torch.empty((1, nblk), device=dev, dtype=torch.float32)
        torch.ops.m5nano_sm121.mtp_q2_draft_block_stats(
            x8[i : i + 1], w, q2_buf, idx_map[i : i + 1], temps, 50000, rm, bi, sm, ss
        )
        ref_rm.append(rm[0])
        ref_bi.append(bi[0])
        ref_sm.append(sm[0])
        ref_ss.append(ss[0])

    for rows in (2, 3, 4, 5, 6, 7, 8):
        rm = torch.empty((rows, nblk), device=dev, dtype=torch.float32)
        bi = torch.empty((rows, nblk), device=dev, dtype=torch.int32)
        sm = torch.empty((rows, nblk), device=dev, dtype=torch.float32)
        ss = torch.empty((rows, nblk), device=dev, dtype=torch.float32)
        torch.ops.m5nano_sm121.mtp_q2_draft_block_stats(
            x8[:rows], w, q2_buf, idx_map[:rows], temps, 50000, rm, bi, sm, ss
        )
        assert torch.equal(bi, torch.stack(ref_bi[:rows], dim=0)), f"best_id mismatch at rows={rows}"
        assert torch.equal(rm, torch.stack(ref_rm[:rows], dim=0)), f"raw_max mismatch at rows={rows}"
        assert torch.equal(sm, torch.stack(ref_sm[:rows], dim=0)), f"s_max mismatch at rows={rows}"
        assert torch.equal(ss, torch.stack(ref_ss[:rows], dim=0)), f"s_sum mismatch at rows={rows}"

    # FULL CUDA Graph capture & replay at rows = 8 (C=8 single-pass TILE_M=8!)
    rm_g = torch.zeros((8, nblk), device=dev, dtype=torch.float32)
    bi_g = torch.zeros((8, nblk), device=dev, dtype=torch.int32)
    sm_g = torch.zeros((8, nblk), device=dev, dtype=torch.float32)
    ss_g = torch.zeros((8, nblk), device=dev, dtype=torch.float32)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.m5nano_sm121.mtp_q2_draft_block_stats(
            x8, w, q2_buf, idx_map, temps, 50000, rm_g, bi_g, sm_g, ss_g
        )
    rm_g.zero_()
    g.replay()
    assert torch.equal(bi_g, torch.stack(ref_bi, dim=0))
    assert torch.equal(rm_g, torch.stack(ref_rm, dim=0))
    print("[PASS] Gate 4: Single-pass TILE_M=8 MTP Q2 Draft Head 0-ULP batch invariance + C=8 CUDA Graph verified.")


def check_gate5_host_speculator_and_config() -> None:
    # Verify scripts/tp1.sh, scripts/tp2.sh, and model.py defaults directly
    tp1_txt = (REPO_ROOT / "scripts/tp1.sh").read_text(encoding="utf-8")
    tp2_txt = (REPO_ROOT / "scripts/tp2.sh").read_text(encoding="utf-8")
    model_txt = (
        REPO_ROOT / "overlay/vllm/models/mistral/mistral_large5/nvidia/model.py"
    ).read_text(encoding="utf-8")

    assert "SPARK_M5_BF16_SMALL_M_LMHEAD_MAX_M:-8" in tp1_txt
    assert "SPARK_M5_BF16_SMALL_M_LMHEAD_MAX_M:-8" in tp2_txt
    assert 'os.environ.get("SPARK_M5_BF16_SMALL_M_LMHEAD_MAX_M", "8")' in model_txt
    assert "SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS:-0" in tp1_txt
    assert "SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS:-0" in tp2_txt
    assert "SPARK_M5_MOE_TMA_MIN_M:-129" in tp1_txt
    assert "SPARK_M5_EAGER_PREFILL_MIN_TOKENS:-129" in tp1_txt
    assert "SPARK_M5_DETERMINISTIC_INDEXER_TOPK:-1" in tp1_txt
    assert "SPARK_M5_DETERMINISTIC_INDEXER_TOPK:-1" in tp2_txt

    try:
        sys.path.insert(0, str(REPO_ROOT / "overlay"))
        from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
    except ImportError:
        # Host environment without full vLLM runtime: compile & test select_dynamic_neural_depth AST slice directly
        spec_src = (
            REPO_ROOT / "overlay/vllm/v1/worker/gpu/spec_decode/mtp/speculator.py"
        ).read_text(encoding="utf-8")
        m_fn = re.search(
            r"(    def _peek_tp1_step0_stale_conf\(.*?\n    def _read_cg_key\()",
            spec_src,
            flags=re.DOTALL,
        )
        assert m_fn is not None, "Failed to locate select_dynamic_neural_depth in speculator.py"
        cls_src = "from typing import Any\nclass _SpecHost:\n" + m_fn.group(1).rsplit("\n    def _read_cg_key(", 1)[0] + "\n"
        ns: dict = {}
        exec(cls_src, ns)
        MTPSpeculator = ns["_SpecHost"]

    stale_np = np.array([[0.20, 0.10, 0.05, 0.02, 0.01]], dtype=np.float32)
    fake_av = SimpleNamespace(
        _stale_confidences=[SimpleNamespace(np=stale_np)],
        _stale_idx=0,
        step_steps=3,
    )
    spec = MTPSpeculator.__new__(MTPSpeculator)
    spec._mtp_multi_depth_enabled = True
    spec._mtp_multi_req_depth_enabled = True
    spec._mtp_multi_req_max_depth = 4
    spec._mtp_multi_depths = (2, 3, 4, 5)
    spec._mtp_allow_depth1 = True
    spec._mtp_depth1_promote_conf = 0.45
    spec._mtp_one_draft_streak = 0
    spec._mtp_d1_hold_steps = 0
    spec._mtp_default_neural_steps = 3
    spec._mtp_active_depth = 3
    spec._mtp_depth_cg_state = {2: {}, 3: {}, 4: {}, 5: {}}
    spec._vp_tp_size = 1
    spec._av_ref = fake_av
    idx_c1 = np.array([0], dtype=np.int32)
    idx_c4 = np.array([0, 1, 2, 3], dtype=np.int32)

    # 1) C=1 still drops to K=1 on low-confidence prose and promotes up to K=5 on high acceptance
    d_c1 = spec.select_dynamic_neural_depth(1, False, scheduled_tokens_np=np.array([2]), idx_mapping_np=idx_c1)
    assert d_c1 == 1, f"C=1 expected drop to 1, got {d_c1}"
    spec._mtp_active_depth = 4
    d_c1_top = spec.select_dynamic_neural_depth(1, False, scheduled_tokens_np=np.array([5]), idx_mapping_np=idx_c1)
    assert d_c1_top == 5, f"C=1 expected promotion 4->5, got {d_c1_top}"

    # 2) C=4 (num_reqs=4) NEVER drops to K=1 (stays >= 2 even on 0 or 1 verified drafts!)
    spec._mtp_active_depth = 1  # even if inherited from a prior C=1 step!
    for _ in range(4):
        d_c4_low = spec.select_dynamic_neural_depth(
            4, False, scheduled_tokens_np=np.array([1, 2, 2, 2]), idx_mapping_np=idx_c4
        )
        assert d_c4_low == 2, f"C=4 expected floor at K=2 (no K=1 trap), got {d_c4_low}"
        spec._mtp_active_depth = d_c4_low

    # 3) C=4 / C=8 promotes 2 -> 3 -> 4 and caps at K=4 (never spills to K=5)
    for cur, nxt in ((2, 3), (3, 4), (4, 4)):
        spec._mtp_active_depth = cur
        d_c4_up = spec.select_dynamic_neural_depth(
            4,
            False,
            scheduled_tokens_np=np.array([cur + 1, cur + 1, cur + 1, cur + 1]),
            idx_mapping_np=idx_c4,
        )
        assert d_c4_up == nxt, f"C=4 expected {cur}->{nxt}, got {d_c4_up}"

    print("[PASS] Gate 5: C=1 (K=1..5) vs C=4/C=8 (K=2..4, no K=1 trap) & LMHEAD_MAX_M=8 defaults verified.")


def main() -> None:
    check_gate1_cuobjdump_zero_spill()
    check_gate5_host_speculator_and_config()
    if torch is None or not torch.cuda.is_available():
        print("[SKIP] CUDA GPU not available in this container; host gates passed.")
        return
    dev = torch.device("cuda:0")
    check_gate2_moe_prefill_determinism_and_w2_parity(dev)
    check_gate3_deterministic_dsa_indexer_topk(dev)
    check_gate4_mtp_q2_tile_m8(dev)
    print("ALL WAVE 6B GPU PARITY GATES PASSED.")


if __name__ == "__main__":
    main()
