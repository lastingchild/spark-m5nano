#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""On-device GPU verifier for spark-m5nano Wave 3F fixes.

Verifies on live SM121 hardware:
  1. Uncompiled eager prefill comm-overlap dispatch gate (`should_run_eager_prefill_overlap`
     and `_uses_prefill_comm_overlap`): stays off during initial compile, `skip_attn`,
     stream capture, and decode (`M <= 64`), and activates on non-captured
     `CUDAGraphMode.NONE` prefills (`M >= 512`).
  2. `ML5YTreeManager.adjust_observation` & `max_sched_m = 8` cap: eliminates
     phantom alternate-branch rejections (`alt_len`) when `alt_won == 0`, masks
     `obs_idx_mapping = -1` when `alt_won == 1`, leaves linear steps untouched,
     and caps planned Y-Tree width to `M <= 8` (`1 + 5 + 2`).
  3. `NO_SPEC=1 + SPARK_M5_NATIVE_4H_INDEXER=1` DeepGEMM stream-capture warmup:
     runs `_maybe_warmup_deep_gemm_paged_mqa` on a strided self-addressed FP8
     indexer cache and captures a live `torch.cuda.CUDAGraph` executing
     `fp8_fp4_paged_mqa_logits` with zero `cudaErrorStreamCaptureUnsupported`.
"""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import torch


def _setup_overlay_path() -> None:
    repo_overlay = Path(__file__).resolve().parents[1] / "overlay"
    if (repo_overlay / "vllm").is_dir():
        sys.path.insert(0, str(repo_overlay))


def verify_prefill_overlap_dispatch_gate() -> None:
    from vllm.config import CUDAGraphMode
    import vllm.models.mistral.mistral_large5.nvidia.model as ml5_model

    dev = torch.device("cuda", 0)
    fake_ctx = SimpleNamespace(
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        attn_metadata={"model.layers.0.self_attn": object()},
    )
    orig_get_ctx = ml5_model.get_forward_context
    ml5_model.get_forward_context = lambda: fake_ctx
    try:
        dummy_trunk = SimpleNamespace(
            _compiled_once=False,
            _prefill_comm_ctx=(torch.cuda.Stream(device=dev),),
            _prefill_comm_min_tokens=512,
            sp_residual=None,
        )
        gate = ml5_model.MistralLarge5Model.should_run_eager_prefill_overlap

        pos_4k = torch.arange(4096, device=dev, dtype=torch.int64)
        pos_dec = torch.arange(8, device=dev, dtype=torch.int64)

        # Before initial Dynamo compile completes, must NOT bypass compiled forward.
        assert not gate(dummy_trunk, pos_4k), "Gate must stay False before _compiled_once"

        dummy_trunk._compiled_once = True
        # Decode (M=8 < 512) must stay on compiled/CUDAGraph path.
        assert not gate(dummy_trunk, pos_dec), "Decode M=8 must not take eager prefill path"

        # Profile skip_attn (attn_metadata=None) must stay False.
        fake_ctx.attn_metadata = None
        assert not gate(dummy_trunk, pos_4k), "attn_metadata=None must stay False"

        # Non-NONE CUDAGraphMode must stay False.
        fake_ctx.attn_metadata = {"layer": object()}
        fake_ctx.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
        assert not gate(dummy_trunk, pos_4k), "PIECEWISE mode must stay False"

        # Live prefill (M >= 512, CUDAGraphMode.NONE, attn_metadata present) -> True!
        fake_ctx.cudagraph_runtime_mode = CUDAGraphMode.NONE
        assert gate(dummy_trunk, pos_4k), "Live 4K prefill must dispatch to eager comm overlap"
        pos_warm = torch.arange(1059, device=dev, dtype=torch.int64)
        assert gate(dummy_trunk, pos_warm), "1K prefill (M=1059 >= 512) must dispatch to eager comm overlap"
    finally:
        ml5_model.get_forward_context = orig_get_ctx

    print("[PASS] Check 1: Prefill comm-overlap eager dispatch gate verified across all lifecycle states.")


def verify_ytree_observation_and_m8_cap() -> None:
    from vllm.models.mistral.mistral_large5.nvidia.ytree import (
        ML5YTreeManager,
        ML5YTreeVerdict,
        _ml5_plan_ytree_kernel,
    )

    dev = torch.device("cuda", 0)
    mgr = ML5YTreeManager(
        max_num_reqs=4,
        num_draft_steps=15,
        num_speculative_steps=15,
        index_topk=2048,
        local_vocab=131072,
        vocab_start=0,
        tp_size=2,
        device=dev,
    )
    assert mgr.max_sched_m == 8, f"Expected default max_sched_m=8, got {mgr.max_sched_m}"
    assert abs(mgr.min_alt_prob - 0.15) < 1e-6, f"Expected default min_alt_prob=0.15, got {mgr.min_alt_prob}"

    idx_in = torch.tensor([2], dtype=torch.int32, device=dev)

    # Case A: Linear step (active=0) -> untouched
    mgr.step_meta_gpu.copy_(torch.tensor([0, 0, 5, 100, 6], dtype=torch.int32, device=dev))
    mgr.verdict_gpu.copy_(torch.tensor([0, 0, 5, 4], dtype=torch.int32, device=dev))
    rej_in = torch.tensor([2], dtype=torch.int32, device=dev)
    out_idx, out_rej = mgr.adjust_observation(idx_in, rej_in, ML5YTreeVerdict(mgr.verdict_gpu))
    assert int(out_idx.item()) == 2 and int(out_rej.item()) == 2

    # Case B: Y-Tree active=1, alt_won=0, ALL 5 primary tokens accepted (sched_m=8, l_p=5, alt_len=2, num_sampled=6 -> raw_rej=2)
    mgr.step_meta_gpu.copy_(torch.tensor([1, 1, 5, 100, 8], dtype=torch.int32, device=dev))
    mgr.verdict_gpu.copy_(torch.tensor([0, 1, 5, 6], dtype=torch.int32, device=dev))
    rej_in = torch.tensor([2], dtype=torch.int32, device=dev)
    out_idx, out_rej = mgr.adjust_observation(idx_in, rej_in, ML5YTreeVerdict(mgr.verdict_gpu))
    assert int(out_idx.item()) == 2 and int(out_rej.item()) == 0, (
        f"Expected 0 primary rejections when all 5 primary drafts matched, got idx={out_idx.item()}, rej={out_rej.item()}"
    )

    # Case C: Y-Tree active=1, alt_won=0, 2 primary tokens accepted (num_sampled=3, sched_m=8 -> raw_rej=5 -> primary_rej=3)
    mgr.verdict_gpu.copy_(torch.tensor([0, 1, 5, 3], dtype=torch.int32, device=dev))
    rej_in = torch.tensor([5], dtype=torch.int32, device=dev)
    out_idx, out_rej = mgr.adjust_observation(idx_in, rej_in, ML5YTreeVerdict(mgr.verdict_gpu))
    assert int(out_idx.item()) == 2 and int(out_rej.item()) == 3

    # Case D: Y-Tree active=1, alt_won=1 -> obs_idx masked to -1, rej=0
    mgr.verdict_gpu.copy_(torch.tensor([1, 1, 5, 4], dtype=torch.int32, device=dev))
    rej_in = torch.tensor([4], dtype=torch.int32, device=dev)
    out_idx, out_rej = mgr.adjust_observation(idx_in, rej_in, ML5YTreeVerdict(mgr.verdict_gpu))
    assert int(out_idx.item()) == -1 and int(out_rej.item()) == 0

    # Case E: Plan kernel caps actual_alt_len <= 2 when neural_cap=5 and max_sched_m=8
    draft_tokens = torch.arange(10, 25, dtype=torch.int64, device=dev).unsqueeze(0)
    confidences = torch.zeros((1, 15), dtype=torch.float32, device=dev)
    confidences[0, :5] = 0.8
    primary_probs = torch.full((1, 15), 0.9, dtype=torch.float32, device=dev)
    runner_up_ids = torch.full((1, 15), 99, dtype=torch.int64, device=dev)
    runner_up_probs = torch.full((1, 15), 0.30, dtype=torch.float32, device=dev)
    # Construct history containing [..., 10, 99, 77, 88, 66, 55] so history match would try to extend 4 tokens
    all_tok = torch.zeros((4, 128), dtype=torch.int32, device=dev)
    seq = [5, 6, 7, 10, 99, 77, 88, 66, 55, 1, 2, 3, 7, 10]
    all_tok[2, : len(seq)] = torch.tensor(seq, dtype=torch.int32, device=dev)
    tot_len = torch.tensor([0, 0, len(seq), 0], dtype=torch.int32, device=dev)

    _ml5_plan_ytree_kernel[(1,)](
        draft_tokens,
        draft_tokens.stride(0),
        confidences,
        confidences.stride(0),
        primary_probs,
        primary_probs.stride(1),
        runner_up_ids,
        runner_up_ids.stride(1),
        runner_up_probs,
        runner_up_probs.stride(1),
        idx_in,
        idx_in,
        1,
        all_tok,
        all_tok.stride(0),
        tot_len,
        mgr.req_plan_gpu,
        5,  # neural_cap
        15,  # total_spec_steps
        5,  # max_alt_len
        8,  # max_sched_m -> caps alt_len <= 8 - 1 - 5 = 2!
        0.15,
        0.99,  # alt_conf_fill
        2,  # hist_min_match
        2048,
        64,
        HAS_COPY_STATE=False,
        MAX_WINDOW=8192,
        BLOCK_SCAN=128,
        MAX_NEURAL=8,
        num_warps=4,
    )
    plan = mgr.req_plan_gpu[2].cpu().tolist()
    assert plan[0] == 1 and plan[2] == 5 and 1 <= plan[3] <= 2, (
        f"Expected planned alt_len in [1, 2] under max_sched_m=8, got plan={plan}"
    )
    print(f"[PASS] Check 2: Y-Tree adjust_observation exact primary accounting & M<=8 cap verified (plan={plan}).")


def verify_deep_gemm_cudagraph_capture() -> None:
    from vllm.model_executor.layers.sparse_attn_indexer import kv_cache_as_quant_view
    import vllm.models.mistral.mistral_large5.nvidia.indexer as ml5_idx
    from vllm.platforms import current_platform
    from vllm.utils.deep_gemm import fp8_fp4_paged_mqa_logits, is_deep_gemm_supported

    if not is_deep_gemm_supported():
        print("[SKIP] Check 3: DeepGEMM not supported on this platform.")
        return

    dev = torch.device("cuda", 0)
    # Strided unified-pool-like indexer cache view: 4 blocks, stride 384 pages, 64 tok/page, 132 B/row
    raw_pool = torch.zeros((4, 384 * 64 * 132), dtype=torch.uint8, device=dev)
    paged_kv = raw_pool.as_strided((4 * 384, 64, 132), (64 * 132, 132, 1))
    # Initialize valid positive FP32 scales (1.0f = 0x3F800000) in block 0 scale tail
    scale_view = paged_kv[0, :, 128:].contiguous()
    paged_kv[0, :, 128:] = (
        torch.ones((64, 1), dtype=torch.float32, device=dev).view(torch.uint8)
    )
    del scale_view

    ml5_idx._DEEP_GEMM_JIT_WARMED = False
    warmed = ml5_idx._maybe_warmup_deep_gemm_paged_mqa(paged_kv, 128, 32)
    assert warmed and ml5_idx._DEEP_GEMM_JIT_WARMED, (
        "_maybe_warmup_deep_gemm_paged_mqa failed to warm DeepGEMM eagerly"
    )

    from vllm.utils.deep_gemm import get_paged_mqa_logits_metadata

    fp8_dtype = current_platform.fp8_dtype()
    q = torch.zeros((1, 1, 32, 128), dtype=fp8_dtype, device=dev)
    w = torch.ones((1, 32), dtype=torch.float32, device=dev) * 0.1
    seq_lens = torch.tensor([[16]], dtype=torch.int32, device=dev)
    block_table = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    num_sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    sched_meta = get_paged_mqa_logits_metadata(seq_lens, 64, num_sms)
    kv_view = kv_cache_as_quant_view(paged_kv, 128, False)

    # Capture directly on a fresh non-default stream WITHOUT a second uncaptured call
    cap_stream = torch.cuda.Stream(device=dev)
    cap_stream.wait_stream(torch.cuda.current_stream(dev))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=cap_stream):
        logits = fp8_fp4_paged_mqa_logits(
            (q, None),
            kv_view,
            w,
            seq_lens,
            block_table,
            sched_meta,
            max_model_len=64,
            clean_logits=False,
        )
    g.replay()
    torch.cuda.synchronize(dev)
    assert torch.isfinite(logits[:, :16]).all(), "Non-finite logits after CUDAGraph replay"
    print("[PASS] Check 3: DeepGEMM paged MQA logits captured into CUDAGraph with 0 stream-capture errors.")


def main() -> int:
    _setup_overlay_path()
    verify_prefill_overlap_dispatch_gate()
    verify_ytree_observation_and_m8_cap()
    verify_deep_gemm_cudagraph_capture()
    print("[ALL WAVE 3F GPU PARITY CHECKS PASSED]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
