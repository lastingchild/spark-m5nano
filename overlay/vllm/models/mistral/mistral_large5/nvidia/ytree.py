# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright 2026 Seoul Information Evaluation Co., Ltd.
"""C=1 1-Split Dynamic Y-Tree speculative verification, exact-screen small-M combiners,
and hybrid state compactor for Mistral Large 5 (`NemoChonk-Nano-95B-A7B-Preview`).

Packs an alternate branch rooted at the exact-BF16-rescored runner-up candidate `d_s^(2)`
into the unused rows of SM121's `m16` Tensor Core tile (`1 + L_p + L_a <= 16`) when `C == 1`
and `CopyDrafter` / suffix-tail extension have not already filled the tile.

Preserves strict `KL = 0.00000` across all 32 GDP layers (`conv1d` + `FP32 ssm_state`),
all 8 target DSA Sparse-MQA layers (`fp8_ds_mla` + `MistralIndexerCache`), and `MTPSpeculator`.
"""

from dataclasses import dataclass
import os
from typing import Any

import numpy as np
import torch

from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

ML5_YTREE_MAX_TOKENS = 16
ML5_SCREEN_SMALL_M_MAX = 8
_YTREE_BLOCK_VOCAB = 512

# Per-device static 5-int32 GPU control tensor:
#   [0] = active (0 or 1)
#   [1] = split_parent_w (0 .. L_p - 1, where 0 is last_sampled_token root)
#   [2] = primary_end_w (L_p, so alternate branch starts at w = L_p + 1)
#   [3] = past_len (committed prefix length H_past before this step's M tokens)
#   [4] = sched_m (actual unpadded scheduled query tokens for request 0)
_CTRL_BY_DEVICE: dict[int, torch.Tensor] = {}

_SMALL_M_SCRATCH_BY_DEVICE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def spark_m5_tree_verify_enabled() -> bool:
    return os.environ.get("SPARK_M5_TREE_VERIFY", "0") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def get_ml5_ytree_ctrl(device: torch.device | int) -> torch.Tensor:
    dev_idx = (
        device
        if isinstance(device, int)
        else (device.index if device.index is not None else torch.cuda.current_device())
    )
    ctrl = _CTRL_BY_DEVICE.get(dev_idx)
    if ctrl is None:
        ctrl = torch.zeros(
            (5,), dtype=torch.int32, device=torch.device("cuda", dev_idx)
        )
        _CTRL_BY_DEVICE[dev_idx] = ctrl
    return ctrl


def _get_small_m_scratch(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    pair = _SMALL_M_SCRATCH_BY_DEVICE.get(dev_idx)
    if pair is None:
        dev = torch.device("cuda", dev_idx)
        local_pairs = torch.empty(
            (1, ML5_SCREEN_SMALL_M_MAX, 2), dtype=torch.float32, device=dev
        )
        row_argmax = torch.empty(
            (ML5_SCREEN_SMALL_M_MAX,), dtype=torch.int32, device=dev
        )
        pair = (local_pairs, row_argmax)
        _SMALL_M_SCRATCH_BY_DEVICE[dev_idx] = pair
    return pair


@triton.jit
def _ml5_ytree_mask_and_compact_topk_kernel(
    topk_ptr,
    topk_stride,
    ctrl_ptr,
    topk_cols,
    BLOCK_K: tl.constexpr,
):
    """Mask unshared primary positions `(past_len + split_w, past_len + primary_end_w]`
    on request 0's alternate rows and compact surviving indices to `[0 .. valid_cnt)`
    with `-1` tail so downstream `valid_counts` never truncates alternate tokens."""
    active = tl.load(ctrl_ptr + 0)
    if active == 0:
        return
    alt_rel = tl.program_id(0).to(tl.int64)
    primary_end_w = tl.load(ctrl_ptr + 2).to(tl.int64)
    sched_m = tl.load(ctrl_ptr + 4).to(tl.int64)
    w = primary_end_w + 1 + alt_rel
    if w >= sched_m:
        return

    split_w = tl.load(ctrl_ptr + 1).to(tl.int64)
    past_len = tl.load(ctrl_ptr + 3).to(tl.int64)
    forbid_lo = past_len + split_w + 1
    forbid_hi = past_len + primary_end_w

    cols = tl.arange(0, BLOCK_K).to(tl.int64)
    in_bounds = cols < topk_cols
    row_base = topk_ptr + w * topk_stride
    idx = tl.load(row_base + cols, mask=in_bounds, other=-1)
    is_forbid = (idx >= forbid_lo) & (idx <= forbid_hi)
    keep = in_bounds & (idx >= 0) & (~is_forbid)
    keep_i32 = keep.to(tl.int32)
    dst_pos = (tl.cumsum(keep_i32, axis=0) - keep_i32).to(tl.int64)

    tl.store(row_base + cols, -1, mask=in_bounds)
    tl.debug_barrier()
    tl.store(row_base + dst_pos, idx, mask=keep)


def maybe_mask_ml5_ytree_indexer_topk(
    topk_indices_buffer: torch.Tensor,
    num_tokens: int,
) -> None:
    if num_tokens <= 1 or num_tokens > ML5_YTREE_MAX_TOKENS:
        return
    ctrl = get_ml5_ytree_ctrl(topk_indices_buffer.device)
    topk_cols = int(topk_indices_buffer.shape[1])
    if topk_cols <= 0 or topk_cols > 4096:
        return
    max_alt_rows = ML5_YTREE_MAX_TOKENS - 2
    block_k = max(64, triton.next_power_of_2(topk_cols))
    _ml5_ytree_mask_and_compact_topk_kernel[(max_alt_rows,)](
        topk_indices_buffer,
        topk_indices_buffer.stride(0),
        ctrl,
        topk_cols,
        BLOCK_K=block_k,
        num_warps=4,
    )


@triton.jit
def _load_prefix_tok(all_tok_base, draft_base, hist_len, virt_idx):
    in_draft = virt_idx >= hist_len
    in_hist = (virt_idx >= 0) & (~in_draft)
    d_off = tl.maximum(virt_idx - hist_len, 0)
    h_off = tl.maximum(virt_idx, 0)
    dv = tl.load(draft_base + d_off, mask=in_draft, other=-1).to(tl.int32)
    hv = tl.load(all_tok_base + h_off, mask=in_hist, other=-1).to(tl.int32)
    return tl.where(in_draft, dv, tl.where(in_hist, hv, -1))


@triton.jit
def _ml5_plan_ytree_kernel(
    draft_tokens_ptr,
    draft_stride,
    conf_ptr,
    conf_stride,
    primary_probs_ptr,
    primary_prob_stride,
    runner_up_ids_ptr,
    runner_up_stride,
    runner_up_probs_ptr,
    runner_up_prob_stride,
    idx_mapping_ptr,
    copy_int_state_ptr,
    copy_state_stride,
    all_token_ids_ptr,
    tok_stride,
    total_len_ptr,
    req_plan_ptr,
    neural_cap,
    total_spec_steps,
    max_alt_len,
    max_sched_m,
    min_alt_prob,
    alt_conf_fill,
    hist_min_match,
    index_topk,
    hybrid_block_size,
    HAS_COPY_STATE: tl.constexpr,
    MAX_WINDOW: tl.constexpr,
    BLOCK_SCAN: tl.constexpr,
    MAX_NEURAL: tl.constexpr,
):
    """Select optimal 1-split depth `s` and pack `[a_0, a_1, ...]` into `draft_tokens[0, neural_cap:]`."""
    slot = tl.load(idx_mapping_ptr + 0).to(tl.int64)
    if slot < 0:
        return

    plan_base = req_plan_ptr + slot * 4
    tl.store(plan_base + 0, 0)

    # Yield immediately if pre-step CopyDrafter or post-neural tail copy already filled the tail!
    if HAS_COPY_STATE:
        copy_len = tl.load(copy_int_state_ptr + slot * copy_state_stride)
        if copy_len > 0:
            return

    if neural_cap <= 0 or neural_cap >= total_spec_steps:
        return

    tail_c0 = tl.load(conf_ptr + neural_cap)
    if tail_c0 >= 0.5:
        return

    tot_len = tl.load(total_len_ptr + slot).to(tl.int64)
    h_past_next = tot_len - 1
    if h_past_next < 0:
        return
    # Guarantee 0 displaced top-k entries and 0 cache-block boundary straddling during Y-Tree forward!
    if (tot_len + 16) > index_topk:
        return
    if (h_past_next // hybrid_block_size) != ((h_past_next + 15) // hybrid_block_size):
        return

    # Evaluate path-weighted runner-up gain G(s) = (prod_{j < s} p1(j)) * p2(s) across s in [0, neural_cap)
    best_s = tl.full([], -1, dtype=tl.int32)
    best_gain = tl.full([], 0.0, dtype=tl.float32)
    best_alt_id = tl.full([], -1, dtype=tl.int64)
    prefix_surv = tl.full([], 1.0, dtype=tl.float32)

    for s in tl.static_range(MAX_NEURAL):
        if s < neural_cap:
            p1 = tl.load(primary_probs_ptr + s * primary_prob_stride).to(tl.float32)
            p2 = tl.load(runner_up_probs_ptr + s * runner_up_prob_stride).to(tl.float32)
            alt_id = tl.load(runner_up_ids_ptr + s * runner_up_stride).to(tl.int64)
            prim_id = tl.load(draft_tokens_ptr + s).to(tl.int64)
            gain = prefix_surv * p2
            valid_cand = (alt_id >= 0) & (alt_id != prim_id) & (gain >= min_alt_prob)
            if valid_cand & (gain > best_gain):
                best_gain = gain
                best_s = s
                best_alt_id = alt_id
            prefix_surv = prefix_surv * tl.minimum(tl.maximum(p1, 0.05), 1.0)

    if best_s < 0 or best_alt_id < 0:
        return

    max_tree_drafts = tl.minimum(15, tl.maximum(1, max_sched_m - 1))
    avail_tail = tl.minimum(total_spec_steps - neural_cap, max_tree_drafts - neural_cap)
    cap_alt = tl.minimum(max_alt_len, avail_tail)
    if cap_alt <= 0:
        return

    # Store primary alt root a_0 = d_{best_s}^(2) at draft_tokens[0, neural_cap]
    tl.store(draft_tokens_ptr + neural_cap, best_alt_id)
    tl.store(conf_ptr + neural_cap, alt_conf_fill)
    actual_alt_len = tl.full([], 1, dtype=tl.int32)

    # Zero-cost history suffix scan ending at [..., prefix_{best_s - 1}, a_0] to extend a_1 .. a_{cap_alt - 1}
    if (cap_alt > 1) & (tot_len > hist_min_match):
        all_tok_base = all_token_ids_ptr + slot * tok_stride
        virt_split_len = tot_len + best_s
        q0 = best_alt_id.to(tl.int32)
        q1 = _load_prefix_tok(all_tok_base, draft_tokens_ptr, tot_len, virt_split_len - 1)
        q2 = _load_prefix_tok(all_tok_base, draft_tokens_ptr, tot_len, virt_split_len - 2)
        q3 = _load_prefix_tok(all_tok_base, draft_tokens_ptr, tot_len, virt_split_len - 3)
        q4 = _load_prefix_tok(all_tok_base, draft_tokens_ptr, tot_len, virt_split_len - 4)

        end_pos = tot_len - 1
        start_pos = tl.maximum(hist_min_match - 1, end_pos - MAX_WINDOW)
        scan_lanes = tl.arange(0, BLOCK_SCAN).to(tl.int64)
        best_match = tl.full([], -1, dtype=tl.int32)

        for base_pos in range(start_pos, end_pos, BLOCK_SCAN):
            pos = base_pos + scan_lanes
            valid = pos < end_pos
            t0 = tl.load(all_tok_base + pos, mask=valid, other=-2).to(tl.int32)
            t1 = tl.load(
                all_tok_base + tl.maximum(pos - 1, 0),
                mask=valid & (pos >= 1),
                other=-2,
            ).to(tl.int32)
            m2 = valid & (t0 == q0) & (t1 == q1) & (q1 >= 0)
            if tl.sum(m2.to(tl.int32), axis=0) > 0:
                t2 = tl.load(
                    all_tok_base + tl.maximum(pos - 2, 0),
                    mask=m2 & (pos >= 2),
                    other=-2,
                ).to(tl.int32)
                c3 = m2 & (t2 == q2) & (q2 >= 0)
                t3 = tl.load(
                    all_tok_base + tl.maximum(pos - 3, 0),
                    mask=c3 & (pos >= 3),
                    other=-2,
                ).to(tl.int32)
                c4 = c3 & (t3 == q3) & (q3 >= 0)
                t4 = tl.load(
                    all_tok_base + tl.maximum(pos - 4, 0),
                    mask=c4 & (pos >= 4),
                    other=-2,
                ).to(tl.int32)
                c5 = c4 & (t4 == q4) & (q4 >= 0)
                mlen = (
                    tl.where(m2, 2, 0)
                    + c3.to(tl.int32)
                    + c4.to(tl.int32)
                    + c5.to(tl.int32)
                )
                ok = mlen >= hist_min_match
                score = tl.where(
                    ok, (mlen << 20) | (pos.to(tl.int32) & 0xFFFFF), -1
                )
                best_match = tl.maximum(best_match, tl.max(score, axis=0))

        if best_match >= 0:
            match_pos = (best_match & 0xFFFFF).to(tl.int64)
            avail_hist = tl.maximum(0, (tot_len - (match_pos + 1)).to(tl.int32))
            ext = tl.minimum(cap_alt - 1, avail_hist)
            for u in range(0, 8):
                if u < ext:
                    tok_u = tl.load(all_tok_base + match_pos + 1 + u).to(tl.int64)
                    tl.store(draft_tokens_ptr + neural_cap + 1 + u, tok_u)
                    tl.store(conf_ptr + neural_cap + 1 + u, alt_conf_fill)
            actual_alt_len = 1 + ext

    # Zero remaining tail confidences beyond neural_cap + actual_alt_len
    for k in range(0, 16):
        if (k >= neural_cap + actual_alt_len) & (k < total_spec_steps):
            tl.store(conf_ptr + k, 0.0)

    # Record request plan: [active=1, split_s, L_p=neural_cap, alt_len=actual_alt_len]
    tl.store(plan_base + 0, 1)
    tl.store(plan_base + 1, best_s)
    tl.store(plan_base + 2, neural_cap)
    tl.store(plan_base + 3, actual_alt_len)


@triton.jit
def _ml5_prepare_step_ctrl_kernel(
    ctrl_ptr,
    step_meta_ptr,
    req_plan_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    index_topk,
    hybrid_block_size,
):
    """Activate `ctrl_ptr` iff request 0's planned 1-split Y-Tree fits the scheduled step."""
    slot = tl.load(idx_mapping_ptr + 0).to(tl.int64)
    if slot < 0:
        tl.store(ctrl_ptr + 0, 0)
        tl.store(step_meta_ptr + 0, 0)
        return

    plan_base = req_plan_ptr + slot * 4
    planned = tl.load(plan_base + 0)
    split_s = tl.load(plan_base + 1)
    l_p = tl.load(plan_base + 2)
    l_a = tl.load(plan_base + 3)
    # Consume one-shot plan so stale plans never leak to later steps
    tl.store(plan_base + 0, 0)

    q0 = tl.load(query_start_loc_ptr + 0)
    q1 = tl.load(query_start_loc_ptr + 1)
    sched_m = q1 - q0
    seq_len = tl.load(seq_lens_ptr + 0)
    past_len = seq_len - sched_m

    ok = (
        (planned != 0)
        & (l_p >= 1)
        & (split_s >= 0)
        & (split_s < l_p)
        & (l_a >= 1)
        & (sched_m > (1 + l_p))
        & (sched_m <= 16)
        & (past_len >= 0)
        & (seq_len <= index_topk)
        & ((past_len // hybrid_block_size) == ((seq_len - 1) // hybrid_block_size))
    )
    if ok:
        tl.store(ctrl_ptr + 0, 1)
        tl.store(ctrl_ptr + 1, split_s)
        tl.store(ctrl_ptr + 2, l_p)
        tl.store(ctrl_ptr + 3, past_len)
        tl.store(ctrl_ptr + 4, sched_m)

        tl.store(step_meta_ptr + 0, 1)
        tl.store(step_meta_ptr + 1, split_s)
        tl.store(step_meta_ptr + 2, l_p)
        tl.store(step_meta_ptr + 3, past_len)
        tl.store(step_meta_ptr + 4, sched_m)
    else:
        tl.store(ctrl_ptr + 0, 0)
        tl.store(ctrl_ptr + 4, 0)
        tl.store(step_meta_ptr + 0, 0)
        tl.store(step_meta_ptr + 1, 0)
        tl.store(step_meta_ptr + 2, l_p)
        tl.store(step_meta_ptr + 3, past_len)
        tl.store(step_meta_ptr + 4, sched_m)


@triton.jit
def _ml5_clear_req_plans_kernel(req_plan_ptr, idx_mapping_ptr, num_reqs):
    r = tl.program_id(0)
    if r >= num_reqs:
        return
    slot = tl.load(idx_mapping_ptr + r).to(tl.int64)
    if slot >= 0:
        tl.store(req_plan_ptr + slot * 4, 0)


@triton.jit
def _ml5_pack_screen_pairs_kernel(
    out_pair_ptr,
    max_val_ptr,
    best_id_ptr,
    num_rows,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    val = tl.load(max_val_ptr + row)
    tid = tl.load(best_id_ptr + row).to(tl.float32)
    tl.store(out_pair_ptr + row * 2 + 0, val)
    tl.store(out_pair_ptr + row * 2 + 1, tid)


@triton.jit
def _ml5_local_argmax_block_kernel(
    blk_max_ptr,
    blk_id_ptr,
    logits_ptr,
    logits_stride,
    nblk,
    local_vocab,
    vocab_start,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    offs = b * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < local_vocab
    vals = tl.load(
        logits_ptr + row * logits_stride + offs, mask=mask, other=float("-inf")
    ).to(tl.float32)
    best_local = tl.argmax(vals, axis=0, tie_break_left=True)
    rmax = tl.max(vals, axis=0)
    gid = vocab_start + b * BLOCK_V + best_local.to(tl.int64)
    out_off = row * nblk + b
    tl.store(blk_max_ptr + out_off, rmax)
    tl.store(blk_id_ptr + out_off, gid.to(tl.int32))


@triton.jit
def _ml5_local_argmax_reduce_kernel(
    out_pair_ptr,
    blk_max_ptr,
    blk_id_ptr,
    nblk,
    PADDED_NBLK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, PADDED_NBLK)
    mask = offs < nblk
    base = row * nblk + offs
    vals = tl.load(blk_max_ptr + base, mask=mask, other=float("-inf"))
    ids = tl.load(blk_id_ptr + base, mask=mask, other=0)
    win = tl.argmax(vals, axis=0, tie_break_left=True)
    rmax = tl.max(vals, axis=0)
    wid = tl.sum(tl.where(offs == win, ids, 0), axis=0)
    tl.store(out_pair_ptr + row * 2 + 0, rmax)
    tl.store(out_pair_ptr + row * 2 + 1, wid.to(tl.float32))


@triton.jit
def _ml5_combine_tp_argmax_kernel(
    row_argmax_ptr,
    gathered_ptr,
    num_rows,
    TP_SIZE: tl.constexpr,
    PADDED_TP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    ranks = tl.arange(0, PADDED_TP)
    mask = ranks < TP_SIZE
    base = (ranks * num_rows + row) * 2
    vals = tl.load(gathered_ptr + base + 0, mask=mask, other=float("-inf"))
    ids = tl.load(gathered_ptr + base + 1, mask=mask, other=0.0)
    win_r = tl.argmax(vals, axis=0, tie_break_left=True)
    win_id = tl.sum(tl.where(ranks == win_r, ids, 0.0), axis=0).to(tl.int32)
    tl.store(row_argmax_ptr + row, win_id)


@triton.jit
def _ml5_linear_greedy_verify_small_m_kernel(
    sampled_out_ptr,
    sampled_stride,
    num_sampled_ptr,
    row_argmax_ptr,
    draft_inputs_ptr,
    cu_num_logits_ptr,
    max_spec_steps,
):
    """Exact multi-request linear T=0 greedy verifier for `1 <= M <= 8` screened rows."""
    req = tl.program_id(0).to(tl.int64)
    start = tl.load(cu_num_logits_ptr + req)
    end = tl.load(cu_num_logits_ptr + req + 1)
    m_rows = end - start
    out_row = sampled_out_ptr + req * sampled_stride
    if m_rows <= 0:
        tl.store(num_sampled_ptr + req, 0)
        return

    cap_drafts = tl.minimum(m_rows - 1, max_spec_steps)
    cur = 0
    keep_going = True
    for step in range(0, 8):
        if keep_going & (step < cap_drafts):
            pred = tl.load(row_argmax_ptr + start + step).to(tl.int64)
            draft_tok = tl.load(draft_inputs_ptr + start + step + 1).to(tl.int64)
            tl.store(out_row + step, pred)
            cur = step + 1
            if pred != draft_tok:
                keep_going = False
    if keep_going:
        bonus = tl.load(row_argmax_ptr + start + cap_drafts).to(tl.int64)
        tl.store(out_row + cap_drafts, bonus)
        cur = cap_drafts + 1
    tl.store(num_sampled_ptr + req, cur)


def combine_and_sample_screen_greedy(
    local_max_vals: torch.Tensor,
    local_best_ids: torch.Tensor,
    tp_size: int,
    out_dtype: torch.dtype,
    out_2d: bool,
) -> torch.Tensor:
    """Combine `1 <= M <= 8` shard-local exact-screen argmax pairs across TP ranks (<= 64 B RoCE)."""
    rows = int(local_max_vals.shape[0])
    assert 1 <= rows <= ML5_SCREEN_SMALL_M_MAX
    if tp_size <= 1:
        out = local_best_ids[:rows].to(out_dtype)
    else:
        local_pairs_buf, row_argmax_buf = _get_small_m_scratch(local_max_vals.device)
        pairs_slice = local_pairs_buf[:, :rows, :]
        _ml5_pack_screen_pairs_kernel[(rows,)](
            pairs_slice,
            local_max_vals,
            local_best_ids,
            rows,
            num_warps=1,
        )
        gathered = tensor_model_parallel_all_gather(pairs_slice, dim=0)
        padded_tp = max(2, triton.next_power_of_2(tp_size))
        _ml5_combine_tp_argmax_kernel[(rows,)](
            row_argmax_buf,
            gathered,
            rows,
            TP_SIZE=tp_size,
            PADDED_TP=padded_tp,
            num_warps=1,
        )
        out = row_argmax_buf[:rows].to(out_dtype)
    return out.view(-1, 1) if out_2d else out


def combine_and_verify_linear_screen_greedy(
    local_max_vals: torch.Tensor,
    local_best_ids: torch.Tensor,
    draft_inputs: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_reqs: int,
    greedy_steps: int,
    tp_size: int,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine `1 <= M <= 8` shard-local exact-screen argmax pairs and run linear greedy verification."""
    rows = int(local_max_vals.shape[0])
    assert 1 <= rows <= ML5_SCREEN_SMALL_M_MAX and num_reqs >= 1
    local_pairs_buf, row_argmax_buf = _get_small_m_scratch(local_max_vals.device)
    if tp_size <= 1:
        row_argmax = local_best_ids[:rows].to(torch.int32)
    else:
        pairs_slice = local_pairs_buf[:, :rows, :]
        _ml5_pack_screen_pairs_kernel[(rows,)](
            pairs_slice,
            local_max_vals,
            local_best_ids,
            rows,
            num_warps=1,
        )
        gathered = tensor_model_parallel_all_gather(pairs_slice, dim=0)
        padded_tp = max(2, triton.next_power_of_2(tp_size))
        _ml5_combine_tp_argmax_kernel[(rows,)](
            row_argmax_buf,
            gathered,
            rows,
            TP_SIZE=tp_size,
            PADDED_TP=padded_tp,
            num_warps=1,
        )
        row_argmax = row_argmax_buf[:rows]

    sampled = torch.empty(
        (num_reqs, int(greedy_steps) + 1),
        dtype=out_dtype,
        device=local_max_vals.device,
    )
    num_sampled = torch.empty(
        (num_reqs,), dtype=torch.int32, device=local_max_vals.device
    )
    _ml5_linear_greedy_verify_small_m_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        row_argmax,
        draft_inputs,
        cu_num_logits,
        int(greedy_steps),
        num_warps=1,
    )
    return sampled, num_sampled


@triton.jit
def _ml5_ytree_greedy_verify_kernel(
    sampled_out_ptr,
    sampled_stride,
    num_sampled_ptr,
    verdict_ptr,
    row_argmax_ptr,
    draft_inputs_ptr,
    cu_num_logits_ptr,
    step_meta_ptr,
    max_spec_steps,
):
    """Exact T=0 greedy verifier supporting both 1-split Y-Tree and linear fallback."""
    start = tl.load(cu_num_logits_ptr + 0)
    end = tl.load(cu_num_logits_ptr + 1)
    m_rows = end - start
    if m_rows <= 0:
        tl.store(num_sampled_ptr + 0, 0)
        tl.store(verdict_ptr + 0, 0)
        return

    active = tl.load(step_meta_ptr + 0)
    split_s = tl.load(step_meta_ptr + 1)
    l_p = tl.load(step_meta_ptr + 2)

    if active == 0:
        # Linear chain walk over rows [0 .. min(m_rows - 1, max_spec_steps)]
        cap_drafts = tl.minimum(m_rows - 1, max_spec_steps)
        cur = 0
        keep_going = True
        for step in range(0, 16):
            if keep_going & (step < cap_drafts):
                pred = tl.load(row_argmax_ptr + start + step).to(tl.int64)
                draft_tok = tl.load(draft_inputs_ptr + start + step + 1).to(tl.int64)
                tl.store(sampled_out_ptr + step, pred)
                cur = step + 1
                if pred != draft_tok:
                    keep_going = False
        if keep_going:
            bonus = tl.load(row_argmax_ptr + start + cap_drafts).to(tl.int64)
            tl.store(sampled_out_ptr + cap_drafts, bonus)
            cur = cap_drafts + 1
        tl.store(num_sampled_ptr + 0, cur)
        tl.store(verdict_ptr + 0, 0)
        tl.store(verdict_ptr + 1, 0)
        tl.store(verdict_ptr + 2, 0)
        tl.store(verdict_ptr + 3, cur)
        return

    # 1-Split Y-Tree walk:
    # 1) Shared prefix u = 0 .. split_s - 1
    cur = 0
    alive = True
    for u in range(0, 16):
        if alive & (u < split_s):
            pred = tl.load(row_argmax_ptr + start + u).to(tl.int64)
            prim_tok = tl.load(draft_inputs_ptr + start + u + 1).to(tl.int64)
            tl.store(sampled_out_ptr + u, pred)
            cur = u + 1
            if pred != prim_tok:
                alive = False

    if not alive:
        tl.store(num_sampled_ptr + 0, cur)
        tl.store(verdict_ptr + 0, 0)
        tl.store(verdict_ptr + 1, split_s)
        tl.store(verdict_ptr + 2, l_p)
        tl.store(verdict_ptr + 3, cur)
        return

    # 2) At split node u = split_s: test primary d_{split_s} (row split_s + 1) vs alt a_0 (row l_p + 1)
    pred_split = tl.load(row_argmax_ptr + start + split_s).to(tl.int64)
    prim_split_tok = tl.load(draft_inputs_ptr + start + split_s + 1).to(tl.int64)
    alt_root_row = l_p + 1
    alt_root_tok = tl.load(draft_inputs_ptr + start + alt_root_row).to(tl.int64)
    tl.store(sampled_out_ptr + split_s, pred_split)
    cur = split_s + 1

    if pred_split == prim_split_tok:
        # Primary branch won at split: continue walking primary suffix split_s + 1 .. l_p - 1
        p_alive = True
        last_p_row = split_s + 1
        for u in range(0, 16):
            if p_alive & (u > split_s) & (u < l_p):
                pred_u = tl.load(row_argmax_ptr + start + u).to(tl.int64)
                next_p_tok = tl.load(draft_inputs_ptr + start + u + 1).to(tl.int64)
                tl.store(sampled_out_ptr + u, pred_u)
                cur = u + 1
                if pred_u == next_p_tok:
                    last_p_row = u + 1
                else:
                    p_alive = False
        if p_alive:
            bonus_p = tl.load(row_argmax_ptr + start + last_p_row).to(tl.int64)
            tl.store(sampled_out_ptr + l_p, bonus_p)
            cur = l_p + 1
        tl.store(num_sampled_ptr + 0, cur)
        tl.store(verdict_ptr + 0, 0)
        tl.store(verdict_ptr + 1, split_s)
        tl.store(verdict_ptr + 2, l_p)
        tl.store(verdict_ptr + 3, cur)
        return

    if pred_split == alt_root_tok:
        # Alternate branch won! Walk alternate rows w = l_p + 1 .. m_rows - 1
        l_a = m_rows - (l_p + 1)
        a_alive = True
        k_a = 1
        for ua in range(0, 16):
            if a_alive & (ua + 1 < l_a):
                w_cur = l_p + 1 + ua
                pred_a = tl.load(row_argmax_ptr + start + w_cur).to(tl.int64)
                next_a_tok = tl.load(draft_inputs_ptr + start + w_cur + 1).to(tl.int64)
                tl.store(sampled_out_ptr + split_s + 1 + ua, pred_a)
                cur = split_s + 2 + ua
                if pred_a == next_a_tok:
                    k_a = ua + 2
                else:
                    a_alive = False
        if a_alive:
            last_alt_row = l_p + k_a
            bonus_a = tl.load(row_argmax_ptr + start + last_alt_row).to(tl.int64)
            tl.store(sampled_out_ptr + split_s + k_a, bonus_a)
            cur = split_s + 1 + k_a
        tl.store(num_sampled_ptr + 0, cur)
        tl.store(verdict_ptr + 0, 1)
        tl.store(verdict_ptr + 1, split_s)
        tl.store(verdict_ptr + 2, l_p)
        tl.store(verdict_ptr + 3, cur)
        return

    # Neither primary nor alternate matched at split_s
    tl.store(num_sampled_ptr + 0, cur)
    tl.store(verdict_ptr + 0, 0)
    tl.store(verdict_ptr + 1, split_s)
    tl.store(verdict_ptr + 2, l_p)
    tl.store(verdict_ptr + 3, cur)


@triton.jit
def _ml5_compact_dsa_caches_kernel(
    verdict_ptr,
    slot_mapping_ptr,
    mqa_ptrs_ptr,
    mqa_block_strides_ptr,
    mqa_block_sizes_ptr,
    idx_ptrs_ptr,
    idx_page_strides_ptr,
    idx_kstrides_ptr,
    num_mqa,
    num_idx,
):
    """Compact 528B SparseMQA KV rows and 132B planar 64-token Indexer K-cache rows when `alt_won == 1`."""
    alt_won = tl.load(verdict_ptr + 0)
    if alt_won == 0:
        return
    split_s = tl.load(verdict_ptr + 1)
    l_p = tl.load(verdict_ptr + 2)
    num_sampled = tl.load(verdict_ptr + 3)
    k_a = num_sampled - (split_s + 1)
    if k_a <= 0:
        return

    lid = tl.program_id(0)
    offs_mqa = tl.arange(0, 132).to(tl.int64)
    offs_idx = tl.arange(0, 32).to(tl.int64)

    if lid < num_mqa:
        base_addr = tl.load(mqa_ptrs_ptr + lid)
        cache_u32 = base_addr.to(tl.pointer_type(tl.uint32))
        blk_stride_u32 = tl.load(mqa_block_strides_ptr + lid) // 4
        blk_sz = tl.load(mqa_block_sizes_ptr + lid)
        # Forward memmove order u = 0 .. k_a - 1 (w_dst < w_src strictly!)
        for u in range(0, 16):
            if u < k_a:
                src_slot = tl.load(slot_mapping_ptr + l_p + 1 + u).to(tl.int64)
                dst_slot = tl.load(slot_mapping_ptr + split_s + 1 + u).to(tl.int64)
                if (src_slot >= 0) & (dst_slot >= 0):
                    src_off = (
                        (src_slot // blk_sz) * blk_stride_u32
                        + (src_slot % blk_sz) * 132
                    )
                    dst_off = (
                        (dst_slot // blk_sz) * blk_stride_u32
                        + (dst_slot % blk_sz) * 132
                    )
                    vals = tl.load(cache_u32 + src_off + offs_mqa)
                    tl.store(cache_u32 + dst_off + offs_mqa, vals)

    if lid < num_idx:
        idx_addr = tl.load(idx_ptrs_ptr + lid)
        paged_u32 = idx_addr.to(tl.pointer_type(tl.uint32))
        page_stride_u32 = tl.load(idx_page_strides_ptr + lid) // 4
        kstride = tl.load(idx_kstrides_ptr + lid)
        blk_sz = tl.load(mqa_block_sizes_ptr + 0)
        for u in range(0, 16):
            if u < k_a:
                src_slot = tl.load(slot_mapping_ptr + l_p + 1 + u).to(tl.int64)
                dst_slot = tl.load(slot_mapping_ptr + split_s + 1 + u).to(tl.int64)
                if (src_slot >= 0) & (dst_slot >= 0):
                    s_blk = src_slot // blk_sz
                    s_rem = src_slot % blk_sz
                    s_page = s_blk * kstride + (s_rem // 64)
                    s_poff = s_rem % 64

                    d_blk = dst_slot // blk_sz
                    d_rem = dst_slot % blk_sz
                    d_page = d_blk * kstride + (d_rem // 64)
                    d_poff = d_rem % 64

                    s_base = s_page * page_stride_u32
                    d_base = d_page * page_stride_u32
                    k_vec = tl.load(paged_u32 + s_base + s_poff * 32 + offs_idx)
                    tl.store(paged_u32 + d_base + d_poff * 32 + offs_idx, k_vec)
                    sc_val = tl.load(paged_u32 + s_base + 2048 + s_poff)
                    tl.store(paged_u32 + d_base + 2048 + d_poff, sc_val)


@triton.jit
def _ml5_compact_gdp_states_kernel(
    verdict_ptr,
    conv_ptrs_ptr,
    conv_stride_seq_ptr,
    conv_stride_dim_ptr,
    conv_stride_tok_ptr,
    conv_dims_ptr,
    ssm_ptrs_ptr,
    ssm_slot_elems_ptr,
    state_idx_ptrs_ptr,
    state_idx_col_strides_ptr,
    null_block_id,
    BLOCK_ELEM: tl.constexpr,
):
    """Compact all 32 GDP layers' `conv_state` and `FP32 ssm_state` slots when `alt_won == 1`."""
    alt_won = tl.load(verdict_ptr + 0)
    if alt_won == 0:
        return
    split_s = tl.load(verdict_ptr + 1)
    l_p = tl.load(verdict_ptr + 2)
    num_sampled = tl.load(verdict_ptr + 3)
    k_a = num_sampled - (split_s + 1)
    if k_a <= 0:
        return

    layer_id = tl.program_id(0).to(tl.int64)
    chunk_id = tl.program_id(1).to(tl.int64)
    offs = chunk_id * BLOCK_ELEM + tl.arange(0, BLOCK_ELEM).to(tl.int64)

    si_ptr = tl.load(state_idx_ptrs_ptr + layer_id).to(tl.pointer_type(tl.int32))
    si_cstride = tl.load(state_idx_col_strides_ptr + layer_id)

    # 1. Compact conv_state columns (2 + l_p + 1 + u -> 2 + split_s + 1 + u)
    conv_dim = tl.load(conv_dims_ptr + layer_id)
    conv_mask = offs < conv_dim
    if chunk_id * BLOCK_ELEM < conv_dim:
        conv_slot = tl.load(si_ptr + 0).to(tl.int64)
        if (conv_slot >= 0) & (conv_slot != null_block_id):
            c_ptr = tl.load(conv_ptrs_ptr + layer_id).to(tl.pointer_type(tl.uint16))
            st_seq = tl.load(conv_stride_seq_ptr + layer_id)
            st_dim = tl.load(conv_stride_dim_ptr + layer_id)
            st_tok = tl.load(conv_stride_tok_ptr + layer_id)
            c_base = c_ptr + conv_slot * st_seq + offs * st_dim
            for u in range(0, 16):
                if u < k_a:
                    c_src = 2 + l_p + 1 + u
                    c_dst = 2 + split_s + 1 + u
                    cv = tl.load(c_base + c_src * st_tok, mask=conv_mask, other=0)
                    tl.store(c_base + c_dst * st_tok, cv, mask=conv_mask)

    # 2. Compact FP32 ssm_state slots (state_indices[0, l_p + 1 + u] -> state_indices[0, split_s + 1 + u])
    ssm_elems = tl.load(ssm_slot_elems_ptr + layer_id)
    ssm_mask = offs < ssm_elems
    if chunk_id * BLOCK_ELEM < ssm_elems:
        s_ptr = tl.load(ssm_ptrs_ptr + layer_id).to(tl.pointer_type(tl.float32))
        for u in range(0, 16):
            if u < k_a:
                s_src = tl.load(si_ptr + (l_p + 1 + u) * si_cstride).to(tl.int64)
                s_dst = tl.load(si_ptr + (split_s + 1 + u) * si_cstride).to(tl.int64)
                if (
                    (s_src >= 0)
                    & (s_src != null_block_id)
                    & (s_dst >= 0)
                    & (s_dst != null_block_id)
                ):
                    sv = tl.load(
                        s_ptr + s_src * ssm_elems + offs, mask=ssm_mask, other=0.0
                    )
                    tl.store(s_ptr + s_dst * ssm_elems + offs, sv, mask=ssm_mask)


@triton.jit
def _ml5_compact_hidden_states_kernel(
    verdict_ptr,
    hidden_ptr,
    hidden_stride,
    hidden_size,
    BLOCK_H: tl.constexpr,
):
    alt_won = tl.load(verdict_ptr + 0)
    if alt_won == 0:
        return
    split_s = tl.load(verdict_ptr + 1)
    l_p = tl.load(verdict_ptr + 2)
    num_sampled = tl.load(verdict_ptr + 3)
    k_a = num_sampled - (split_s + 1)
    if k_a <= 0:
        return
    cols = tl.program_id(0).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask = cols < hidden_size
    for u in range(0, 16):
        if u < k_a:
            v = tl.load(hidden_ptr + (l_p + 1 + u) * hidden_stride + cols, mask=mask)
            tl.store(
                hidden_ptr + (split_s + 1 + u) * hidden_stride + cols, v, mask=mask
            )


@triton.jit
def _ml5_mask_obs_idx_kernel(out_idx_ptr, in_idx_ptr, verdict_ptr):
    alt_won = tl.load(verdict_ptr + 0)
    orig = tl.load(in_idx_ptr + 0)
    tl.store(out_idx_ptr + 0, tl.where(alt_won != 0, -1, orig))


@triton.jit
def _ml5_adjust_observation_kernel(
    out_idx_ptr,
    out_rej_ptr,
    in_idx_ptr,
    in_rej_ptr,
    step_meta_ptr,
    verdict_ptr,
):
    """Exclude unaccepted alternate-branch tokens (`alt_len`) from `observed_rejected`.

    When a 1-split Y-Tree was active (`step_meta[0] != 0`) and `alt_won == 0`,
    `get_num_sampled_and_rejected` counts all `sched_m - num_sampled` rollback
    rows (which include `alt_len = sched_m - (1 + l_p)` alternate-branch tokens).
    Subtracting `alt_len` gives the exact primary-branch rejection count so
    `AdaptiveVerification` never sees phantom rejections. When `alt_won != 0`,
    `obs_idx` is masked to `-1`.
    """
    active = tl.load(step_meta_ptr + 0)
    l_p = tl.load(step_meta_ptr + 2)
    sched_m = tl.load(step_meta_ptr + 4)
    alt_won = tl.load(verdict_ptr + 0)
    orig_idx = tl.load(in_idx_ptr + 0)
    orig_rej = tl.load(in_rej_ptr + 0)
    alt_len = tl.maximum(0, sched_m - (1 + l_p))
    out_idx = tl.where((active != 0) & (alt_won != 0), -1, orig_idx)
    adj_rej = tl.where(
        active == 0,
        orig_rej,
        tl.where(alt_won != 0, 0, tl.maximum(0, orig_rej - alt_len)),
    )
    tl.store(out_idx_ptr + 0, out_idx)
    tl.store(out_rej_ptr + 0, adj_rej)


@dataclass
class ML5YTreeVerdict:
    verdict_gpu: torch.Tensor  # int32[4]: [alt_won, split_s, l_p, num_sampled]


class ML5HybridTreeCompactor:
    """Zero-sync GPU compactor for ML5 SparseMQA, Indexer, GDP conv/ssm, and MTP hidden states."""

    def __init__(
        self,
        static_forward_context: dict[str, Any],
        draft_layer_names: set[str] | None,
        kv_cache_config: Any,
        device: torch.device,
    ) -> None:
        from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
        from vllm.models.mistral.mistral_large5.nvidia.indexer import (
            MistralIndexerCache,
        )
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

        self.device = device
        self.null_block_id = int(NULL_BLOCK_ID)
        draft_set = draft_layer_names or set()

        mqa_ptrs: list[int] = []
        mqa_bstrides: list[int] = []
        mqa_bsizes: list[int] = []
        self.mqa_layer_name: str | None = None
        self.mqa_group_id: int | None = None

        idx_ptrs: list[int] = []
        idx_pstrides: list[int] = []
        idx_kstrides: list[int] = []

        conv_ptrs: list[int] = []
        conv_s_seq: list[int] = []
        conv_s_dim: list[int] = []
        conv_s_tok: list[int] = []
        conv_dims: list[int] = []
        ssm_ptrs: list[int] = []
        ssm_elems: list[int] = []
        self.gdp_layer_names: list[str] = []

        for name, mod in static_forward_context.items():
            if name in draft_set or not name.startswith("model.layers."):
                continue
            if isinstance(mod, MistralIndexerCache):
                pkv = mod.paged_kv_cache
                if isinstance(pkv, torch.Tensor) and pkv.numel() > 0:
                    idx_ptrs.append(int(pkv.data_ptr()))
                    idx_pstrides.append(int(pkv.stride(0) * pkv.element_size()))
                    idx_kstrides.append(int(mod.kernel_block_stride))
            elif isinstance(mod, MistralGDPAttention):
                conv_st, _ = mod._conv_state_and_weight()
                ssm_st = mod.kv_cache[1]
                if (
                    isinstance(conv_st, torch.Tensor)
                    and conv_st.numel() > 0
                    and isinstance(ssm_st, torch.Tensor)
                    and ssm_st.numel() > 0
                    and conv_st.element_size() == 2
                    and ssm_st.dtype == torch.float32
                ):
                    conv_ptrs.append(int(conv_st.data_ptr()))
                    conv_s_seq.append(int(conv_st.stride(0)))
                    conv_s_dim.append(int(conv_st.stride(1)))
                    conv_s_tok.append(int(conv_st.stride(2)))
                    conv_dims.append(int(conv_st.shape[1]))
                    ssm_ptrs.append(int(ssm_st.data_ptr()))
                    ssm_elems.append(int(ssm_st.stride(0)))
                    self.gdp_layer_names.append(name)
            else:
                kvc_list = getattr(mod, "kv_cache", None)
                if isinstance(kvc_list, list) and kvc_list:
                    kvc = kvc_list[0]
                    if (
                        isinstance(kvc, torch.Tensor)
                        and kvc.numel() > 0
                        and kvc.dtype == torch.uint8
                        and kvc.ndim == 4
                        and int(kvc.shape[-1]) == 528
                    ):
                        view = kvc[:, 0]
                        mqa_ptrs.append(int(view.data_ptr()))
                        mqa_bstrides.append(int(view.stride(0)))
                        mqa_bsizes.append(int(view.shape[1]))
                        if self.mqa_layer_name is None:
                            self.mqa_layer_name = name

        if self.mqa_layer_name is not None and kv_cache_config is not None:
            for gid, group in enumerate(
                getattr(kv_cache_config, "kv_cache_groups", [])
            ):
                if self.mqa_layer_name in getattr(group, "layer_names", ()):
                    self.mqa_group_id = gid
                    break

        self.num_mqa = len(mqa_ptrs)
        self.num_idx = len(idx_ptrs)
        self.num_gdp = len(self.gdp_layer_names)
        self.hybrid_block_size = int(mqa_bsizes[0]) if mqa_bsizes else 64
        self.max_ssm_elems = max(ssm_elems, default=0)
        self.max_conv_dim = max(conv_dims, default=0)

        def _i64(vals: list[int]) -> torch.Tensor:
            return torch.tensor(vals or [0], dtype=torch.int64, device=device)

        self.mqa_ptrs_gpu = _i64(mqa_ptrs)
        self.mqa_bstrides_gpu = _i64(mqa_bstrides)
        self.mqa_bsizes_gpu = _i64(mqa_bsizes)
        self.idx_ptrs_gpu = _i64(idx_ptrs)
        self.idx_pstrides_gpu = _i64(idx_pstrides)
        self.idx_kstrides_gpu = _i64(idx_kstrides)

        self.conv_ptrs_gpu = _i64(conv_ptrs)
        self.conv_s_seq_gpu = _i64(conv_s_seq)
        self.conv_s_dim_gpu = _i64(conv_s_dim)
        self.conv_s_tok_gpu = _i64(conv_s_tok)
        self.conv_dims_gpu = _i64(conv_dims)
        self.ssm_ptrs_gpu = _i64(ssm_ptrs)
        self.ssm_elems_gpu = _i64(ssm_elems)

        self._cached_si_ptrs_key: tuple[int, ...] | None = None
        self._state_idx_ptrs_gpu: torch.Tensor | None = None
        self._state_idx_cstrides_gpu: torch.Tensor | None = None

        logger.info(
            "ML5HybridTreeCompactor ready: mqa_layers=%d, indexer_layers=%d, gdp_layers=%d, block_size=%d.",
            self.num_mqa,
            self.num_idx,
            self.num_gdp,
            self.hybrid_block_size,
        )

    def _ensure_gdp_state_ptrs(
        self, attn_metadata: dict[str, Any] | None
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.num_gdp == 0:
            return None
        if attn_metadata is None:
            if (
                self._state_idx_ptrs_gpu is not None
                and self._state_idx_cstrides_gpu is not None
            ):
                return self._state_idx_ptrs_gpu, self._state_idx_cstrides_gpu
            return None
        ptrs: list[int] = []
        cstrides: list[int] = []
        for lname in self.gdp_layer_names:
            meta = attn_metadata.get(lname)
            si = getattr(meta, "spec_state_indices_tensor", None)
            if not isinstance(si, torch.Tensor) or si.dtype != torch.int32:
                return None
            ptrs.append(int(si.data_ptr()))
            cstrides.append(int(si.stride(1)))
        key = tuple(ptrs)
        if key != self._cached_si_ptrs_key or self._state_idx_ptrs_gpu is None:
            self._cached_si_ptrs_key = key
            self._state_idx_ptrs_gpu = torch.tensor(
                ptrs, dtype=torch.int64, device=self.device
            )
            self._state_idx_cstrides_gpu = torch.tensor(
                cstrides, dtype=torch.int64, device=self.device
            )
        assert self._state_idx_cstrides_gpu is not None
        return self._state_idx_ptrs_gpu, self._state_idx_cstrides_gpu

    def _resolve_mqa_slot_mapping(
        self,
        slot_mappings_by_layer: dict[str, torch.Tensor] | None,
        fallback_slot_mappings: torch.Tensor | list[torch.Tensor] | None,
    ) -> torch.Tensor | None:
        if (
            self.mqa_layer_name is not None
            and slot_mappings_by_layer is not None
            and self.mqa_layer_name in slot_mappings_by_layer
        ):
            return slot_mappings_by_layer[self.mqa_layer_name]
        if self.mqa_group_id is not None and fallback_slot_mappings is not None:
            if isinstance(fallback_slot_mappings, torch.Tensor):
                if fallback_slot_mappings.ndim == 2 and self.mqa_group_id < int(
                    fallback_slot_mappings.shape[0]
                ):
                    return fallback_slot_mappings[self.mqa_group_id]
            elif isinstance(
                fallback_slot_mappings, (list, tuple)
            ) and self.mqa_group_id < len(fallback_slot_mappings):
                return fallback_slot_mappings[self.mqa_group_id]
        return None

    def compact_if_alt_won(
        self,
        verdict: ML5YTreeVerdict,
        slot_mappings_by_layer: dict[str, torch.Tensor] | None,
        attn_metadata: dict[str, Any] | None,
        draft_hidden_states: torch.Tensor | None,
        fallback_slot_mappings: torch.Tensor | list[torch.Tensor] | None = None,
    ) -> None:
        v_gpu = verdict.verdict_gpu
        slot_map = self._resolve_mqa_slot_mapping(
            slot_mappings_by_layer, fallback_slot_mappings
        )
        if slot_map is not None and max(self.num_mqa, self.num_idx) > 0:
            _ml5_compact_dsa_caches_kernel[(max(self.num_mqa, self.num_idx),)](
                v_gpu,
                slot_map,
                self.mqa_ptrs_gpu,
                self.mqa_bstrides_gpu,
                self.mqa_bsizes_gpu,
                self.idx_ptrs_gpu,
                self.idx_pstrides_gpu,
                self.idx_kstrides_gpu,
                self.num_mqa,
                self.num_idx,
                num_warps=4,
            )

        if self.num_gdp > 0:
            si_pair = self._ensure_gdp_state_ptrs(attn_metadata)
            if si_pair is not None:
                si_ptrs_gpu, si_cstrides_gpu = si_pair
                block_elem = 1024
                max_elems = max(self.max_ssm_elems, self.max_conv_dim, 1)
                n_chunks = triton.cdiv(max_elems, block_elem)
                _ml5_compact_gdp_states_kernel[(self.num_gdp, n_chunks)](
                    v_gpu,
                    self.conv_ptrs_gpu,
                    self.conv_s_seq_gpu,
                    self.conv_s_dim_gpu,
                    self.conv_s_tok_gpu,
                    self.conv_dims_gpu,
                    self.ssm_ptrs_gpu,
                    self.ssm_elems_gpu,
                    si_ptrs_gpu,
                    si_cstrides_gpu,
                    self.null_block_id,
                    BLOCK_ELEM=block_elem,
                    num_warps=4,
                )

        if draft_hidden_states is not None and draft_hidden_states.ndim == 2:
            h_dim = int(draft_hidden_states.shape[1])
            block_h = 512
            _ml5_compact_hidden_states_kernel[(triton.cdiv(h_dim, block_h),)](
                v_gpu,
                draft_hidden_states,
                draft_hidden_states.stride(0),
                h_dim,
                BLOCK_H=block_h,
                num_warps=4,
            )


class ML5YTreeManager:
    """Manages C=1 1-Split Dynamic Y-Tree planning, forward gating, and T=0 greedy verification."""

    def __init__(
        self,
        max_num_reqs: int,
        num_draft_steps: int,
        num_speculative_steps: int,
        index_topk: int,
        local_vocab: int,
        vocab_start: int,
        tp_size: int,
        device: torch.device,
    ) -> None:
        self.max_num_reqs = max(int(max_num_reqs), 16)
        self.num_draft_steps = int(num_draft_steps)
        self.num_speculative_steps = int(num_speculative_steps)
        self.sampled_width = (
            self.num_draft_steps + 1
            if self.num_draft_steps > 0
            else max(1, self.num_speculative_steps + 1)
        )
        self.index_topk = int(index_topk)
        self.local_vocab = int(local_vocab)
        self.vocab_start = int(vocab_start)
        self.tp_size = int(tp_size)
        self.device = device

        self.min_alt_prob = float(os.environ.get("SPARK_M5_TREE_MIN_ALT_PROB", "0.15"))
        self.max_alt_len = max(
            1, min(int(os.environ.get("SPARK_M5_TREE_MAX_ALT_LEN", "5")), 8)
        )
        self.max_sched_m = max(
            3,
            min(
                int(os.environ.get("SPARK_M5_TREE_MAX_SCHED_M", "8")),
                ML5_YTREE_MAX_TOKENS,
            ),
        )
        self.alt_conf_fill = float(os.environ.get("SPARK_M5_TREE_ALT_CONF", "0.85"))
        self.hist_min_match = max(
            2, int(os.environ.get("SPARK_M5_TREE_HIST_MIN_MATCH", "3"))
        )
        self.hybrid_block_size = 64

        self.ctrl_gpu = get_ml5_ytree_ctrl(device)
        # Per-request planned tree: [active, split_s, L_p, alt_len]
        self.req_plan_gpu = torch.zeros(
            (self.max_num_reqs, 4), dtype=torch.int32, device=device
        )
        # Current step's latched forward metadata: [active, split_s, L_p, past_len, sched_m]
        self.step_meta_gpu = torch.zeros((5,), dtype=torch.int32, device=device)
        # Current step's verification verdict: [alt_won, split_s, L_p, num_sampled]
        self.verdict_gpu = torch.zeros((4,), dtype=torch.int32, device=device)
        self.obs_idx_buf = torch.empty((1,), dtype=torch.int32, device=device)
        self.obs_rej_buf = torch.empty((1,), dtype=torch.int32, device=device)

        self._nblk = triton.cdiv(self.local_vocab, _YTREE_BLOCK_VOCAB)
        self._padded_nblk = triton.next_power_of_2(self._nblk)
        self._padded_tp = max(2, triton.next_power_of_2(self.tp_size))
        self._blk_max = torch.empty(
            (ML5_YTREE_MAX_TOKENS, self._nblk), dtype=torch.float32, device=device
        )
        self._blk_id = torch.empty(
            (ML5_YTREE_MAX_TOKENS, self._nblk), dtype=torch.int32, device=device
        )
        self._local_pairs = torch.empty(
            (1, ML5_YTREE_MAX_TOKENS, 2), dtype=torch.float32, device=device
        )
        self._row_argmax = torch.empty(
            (ML5_YTREE_MAX_TOKENS,), dtype=torch.int32, device=device
        )
        self._sampled_out_i32 = torch.empty(
            (1, self.sampled_width), dtype=torch.int32, device=device
        )
        self._sampled_out_i64 = torch.empty(
            (1, self.sampled_width), dtype=torch.int64, device=device
        )
        self._num_sampled_out = torch.empty((1,), dtype=torch.int32, device=device)
        self._step_armed = False

    def bind_hybrid_block_size(self, block_size: int) -> None:
        if block_size > 0:
            self.hybrid_block_size = int(block_size)

    def clear_requests(self, idx_mapping: torch.Tensor) -> None:
        n = int(idx_mapping.shape[0])
        if n > 0:
            _ml5_clear_req_plans_kernel[(n,)](self.req_plan_gpu, idx_mapping, n)

    def is_eligible_c1_greedy(
        self,
        idx_mapping_np: np.ndarray,
        num_reqs: int,
        has_structured_output: bool,
        sampler: Any,
    ) -> bool:
        if (
            not spark_m5_tree_verify_enabled()
            or num_reqs != 1
            or has_structured_output
            or sampler is None
        ):
            return False
        states = sampler.sampling_states
        return bool(
            np.all(states.temperature.np[idx_mapping_np] == 0.0)
            and not np.any(sampler.needs_logits_processing[idx_mapping_np])
            and sampler.get_logprobs_dims(idx_mapping_np) is None
        )

    def prepare_step_ctrl(
        self,
        input_batch: Any,
        sampler: Any,
        has_sink_rejection: bool,
    ) -> bool:
        """Arm `ml5_ytree_ctrl` before `self.model(...)` when step is eligible C=1 T=0 decode."""
        self._step_armed = False
        if (
            not spark_m5_tree_verify_enabled()
            or input_batch.num_reqs != 1
            or input_batch.has_prefill
            or input_batch.num_draft_tokens <= 0
            or input_batch.num_tokens > ML5_YTREE_MAX_TOKENS
            or has_sink_rejection
            or not self.is_eligible_c1_greedy(
                input_batch.idx_mapping_np,
                input_batch.num_reqs,
                input_batch.has_structured_output_reqs,
                sampler,
            )
        ):
            self.ctrl_gpu.zero_()
            if input_batch.num_reqs > 0:
                self.clear_requests(input_batch.idx_mapping)
            return False

        _ml5_prepare_step_ctrl_kernel[(1,)](
            self.ctrl_gpu,
            self.step_meta_gpu,
            self.req_plan_gpu,
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.seq_lens,
            self.index_topk,
            self.hybrid_block_size,
            num_warps=1,
        )
        self._step_armed = True
        return True

    def reset_step_ctrl(self) -> None:
        """Clear `ml5_ytree_ctrl` right after `self.model(...)` so MTP draft forward never sees active=1."""
        if self._step_armed:
            self.ctrl_gpu.zero_()

    def disarm_step(self) -> None:
        self._step_armed = False
        self.ctrl_gpu.zero_()

    def consume_step_armed(self) -> bool:
        armed = self._step_armed
        self._step_armed = False
        return armed

    def _run_ytree_verify_from_row_argmax(
        self,
        row_argmax: torch.Tensor,
        draft_inputs: torch.Tensor,
        cu_num_logits: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, ML5YTreeVerdict]:
        sampled_buf = (
            self._sampled_out_i64
            if out_dtype == torch.int64
            else self._sampled_out_i32
        )
        max_steps = self.sampled_width - 1
        _ml5_ytree_greedy_verify_kernel[(1,)](
            sampled_buf,
            sampled_buf.stride(0),
            self._num_sampled_out,
            self.verdict_gpu,
            row_argmax,
            draft_inputs,
            cu_num_logits,
            self.step_meta_gpu,
            int(max_steps),
            num_warps=1,
        )
        return sampled_buf, self._num_sampled_out, ML5YTreeVerdict(self.verdict_gpu)

    def verify_greedy_from_screen_local(
        self,
        local_max_vals: torch.Tensor,
        local_best_ids: torch.Tensor,
        draft_inputs: torch.Tensor,
        cu_num_logits: torch.Tensor,
        out_dtype: torch.dtype = torch.int32,
    ) -> tuple[torch.Tensor, torch.Tensor, ML5YTreeVerdict]:
        rows = int(local_max_vals.shape[0])
        assert 1 <= rows <= ML5_SCREEN_SMALL_M_MAX
        if self.tp_size <= 1:
            row_argmax = local_best_ids[:rows].to(torch.int32)
        else:
            pairs_slice = self._local_pairs[:, :rows, :]
            _ml5_pack_screen_pairs_kernel[(rows,)](
                pairs_slice,
                local_max_vals,
                local_best_ids,
                rows,
                num_warps=1,
            )
            gathered = tensor_model_parallel_all_gather(pairs_slice, dim=0)
            _ml5_combine_tp_argmax_kernel[(rows,)](
                self._row_argmax,
                gathered,
                rows,
                TP_SIZE=self.tp_size,
                PADDED_TP=self._padded_tp,
                num_warps=1,
            )
            row_argmax = self._row_argmax
        return self._run_ytree_verify_from_row_argmax(
            row_argmax, draft_inputs, cu_num_logits, out_dtype
        )

    def verify_greedy_from_local_logits(
        self,
        local_logits: torch.Tensor,
        draft_inputs: torch.Tensor,
        cu_num_logits: torch.Tensor,
        out_dtype: torch.dtype = torch.int32,
    ) -> tuple[torch.Tensor, torch.Tensor, ML5YTreeVerdict]:
        rows = int(local_logits.shape[0])
        assert 1 <= rows <= ML5_YTREE_MAX_TOKENS
        _ml5_local_argmax_block_kernel[(rows, self._nblk)](
            self._blk_max,
            self._blk_id,
            local_logits,
            local_logits.stride(0),
            self._nblk,
            self.local_vocab,
            self.vocab_start,
            BLOCK_V=_YTREE_BLOCK_VOCAB,
            num_warps=4,
        )
        pairs_slice = self._local_pairs[:, :rows, :]
        _ml5_local_argmax_reduce_kernel[(rows,)](
            pairs_slice,
            self._blk_max,
            self._blk_id,
            self._nblk,
            PADDED_NBLK=self._padded_nblk,
            num_warps=4,
        )
        gathered = (
            pairs_slice
            if self.tp_size == 1
            else tensor_model_parallel_all_gather(pairs_slice, dim=0)
        )
        _ml5_combine_tp_argmax_kernel[(rows,)](
            self._row_argmax,
            gathered,
            rows,
            TP_SIZE=self.tp_size,
            PADDED_TP=self._padded_tp,
            num_warps=1,
        )
        return self._run_ytree_verify_from_row_argmax(
            self._row_argmax, draft_inputs, cu_num_logits, out_dtype
        )

    def mask_obs_idx_mapping(
        self, idx_mapping: torch.Tensor, verdict: ML5YTreeVerdict
    ) -> torch.Tensor:
        if int(idx_mapping.shape[0]) != 1:
            return idx_mapping
        _ml5_mask_obs_idx_kernel[(1,)](
            self.obs_idx_buf,
            idx_mapping,
            verdict.verdict_gpu,
            num_warps=1,
        )
        return self.obs_idx_buf.to(idx_mapping.dtype)

    def adjust_observation(
        self,
        idx_mapping: torch.Tensor,
        observed_rejected: torch.Tensor,
        verdict: ML5YTreeVerdict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if int(idx_mapping.shape[0]) != 1 or int(observed_rejected.shape[0]) != 1:
            return idx_mapping, observed_rejected
        _ml5_adjust_observation_kernel[(1,)](
            self.obs_idx_buf,
            self.obs_rej_buf,
            idx_mapping,
            observed_rejected,
            self.step_meta_gpu,
            verdict.verdict_gpu,
            num_warps=1,
        )
        out_idx = (
            self.obs_idx_buf
            if idx_mapping.dtype == torch.int32
            else self.obs_idx_buf.to(idx_mapping.dtype)
        )
        out_rej = (
            self.obs_rej_buf
            if observed_rejected.dtype == torch.int32
            else self.obs_rej_buf.to(observed_rejected.dtype)
        )
        return out_idx, out_rej

    def plan_draft_tree(
        self,
        input_batch: Any,
        sampler: Any,
        speculator: Any,
        draft_tokens: torch.Tensor,
        confidences: torch.Tensor,
        req_states: Any,
        copy_drafter: Any | None,
    ) -> None:
        if not self.is_eligible_c1_greedy(
            input_batch.idx_mapping_np,
            input_batch.num_reqs,
            input_batch.has_structured_output_reqs,
            sampler,
        ):
            if input_batch.num_reqs > 0:
                self.clear_requests(input_batch.idx_mapping)
            return

        if input_batch.has_prefill:
            comp = (
                input_batch.num_computed_prefill_tokens_np
                + input_batch.num_scheduled_tokens
            )
            if bool((comp < input_batch.prefill_len_np).any()):
                self.clear_requests(input_batch.idx_mapping)
                return

        runner_up_ids = getattr(speculator, "_vp_runner_up_tokens", None)
        runner_up_probs = getattr(speculator, "_vp_runner_up_probs", None)
        primary_probs = getattr(speculator, "_vp_primary_probs", None)
        if primary_probs is None:
            primary_probs = confidences
        neural_cap = int(getattr(speculator, "_mtp_neural_steps", 0))
        total_spec_steps = int(draft_tokens.shape[1])
        if (
            runner_up_ids is None
            or runner_up_probs is None
            or neural_cap <= 0
            or neural_cap >= total_spec_steps
            or total_spec_steps < 2
        ):
            return

        copy_state = (
            getattr(copy_drafter, "int_state", None)
            if copy_drafter is not None
            else None
        )
        has_copy = isinstance(copy_state, torch.Tensor)
        copy_ptr = copy_state if has_copy else input_batch.idx_mapping
        copy_stride = (
            int(copy_state.stride(0))
            if has_copy and copy_state.ndim >= 2
            else 1
        )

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
            input_batch.idx_mapping,
            copy_ptr,
            copy_stride,
            req_states.all_token_ids.gpu,
            req_states.all_token_ids.gpu.stride(0),
            req_states.total_len.gpu,
            self.req_plan_gpu,
            neural_cap,
            total_spec_steps,
            self.max_alt_len,
            self.max_sched_m,
            self.min_alt_prob,
            self.alt_conf_fill,
            self.hist_min_match,
            self.index_topk,
            self.hybrid_block_size,
            HAS_COPY_STATE=has_copy,
            MAX_WINDOW=8192,
            BLOCK_SCAN=128,
            MAX_NEURAL=8,
            num_warps=4,
        )
