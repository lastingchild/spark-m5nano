# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import os
from typing import Any

import torch
import torch.nn as nn

from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    AutoRegressiveSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model

logger = init_logger(__name__)

_VP_BLOCK = 512


@triton.jit
def _vp_greedy_block_kernel(
    blk_raw_max_ptr,
    blk_best_id_ptr,
    blk_scaled_max_ptr,
    blk_scaled_sum_ptr,
    logits_ptr,
    logits_stride,
    idx_mapping_ptr,
    temp_ptr,
    nblk,
    local_vocab,
    vocab_start,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    offs = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < local_vocab

    raw = tl.load(
        logits_ptr + row * logits_stride + offs, mask=mask, other=float("-inf")
    ).to(tl.float32)

    best_local = tl.argmax(raw, axis=0, tie_break_left=True)
    raw_max = tl.max(raw, axis=0)
    best_id = vocab_start + b * BLOCK_SIZE + best_local.to(tl.int64)

    req = tl.load(idx_mapping_ptr + row).to(tl.int64)
    temp = tl.load(temp_ptr + req, mask=req >= 0, other=0.0).to(tl.float32)
    temp = tl.where(temp > 0.0, temp, 1.0)
    scaled = tl.where(mask, raw / temp, float("-inf"))
    s_max = tl.max(scaled, axis=0)
    s_sum = tl.where(s_max > float("-inf"), tl.sum(tl.exp(scaled - s_max), axis=0), 0.0)

    out_off = row * nblk + b
    tl.store(blk_raw_max_ptr + out_off, raw_max)
    tl.store(blk_best_id_ptr + out_off, best_id.to(tl.int32))
    tl.store(blk_scaled_max_ptr + out_off, s_max)
    tl.store(blk_scaled_sum_ptr + out_off, s_sum)


@triton.jit
def _vp_bf16_rescore_kernel(
    blk_raw_max_ptr,
    blk_scaled_max_ptr,
    blk_scaled_sum_ptr,
    blk_best_id_ptr,
    normed_ptr,
    normed_stride,
    w_bf16_ptr,
    w_stride,
    idx_mapping_ptr,
    temp_ptr,
    nblk,
    vocab_start,
    local_vocab,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Rescore each block-winning MXFP4 candidate using target's exact BF16 lm_head."""
    row = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    out_off = row * nblk + b
    best_id = tl.load(blk_best_id_ptr + out_off).to(tl.int64)
    local_id = best_id - vocab_start
    if local_id < 0 or local_id >= local_vocab:
        return

    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    h_base = normed_ptr + row * normed_stride
    w_base = w_bf16_ptr + local_id * w_stride
    for k0 in range(0, HIDDEN_SIZE, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        mask = cols < HIDDEN_SIZE
        h = tl.load(h_base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_base + cols, mask=mask, other=0.0).to(tl.float32)
        acc += h * w
    exact_logit = tl.sum(acc, axis=0)

    old_raw = tl.load(blk_raw_max_ptr + out_off)
    tl.store(blk_raw_max_ptr + out_off, exact_logit)

    req = tl.load(idx_mapping_ptr + row).to(tl.int64)
    temp = tl.load(temp_ptr + req, mask=req >= 0, other=0.0).to(tl.float32)
    temp = tl.where(temp > 0.0, temp, 1.0)
    old_scaled = old_raw / temp
    new_scaled = exact_logit / temp
    old_s_max = tl.load(blk_scaled_max_ptr + out_off)
    old_s_sum = tl.load(blk_scaled_sum_ptr + out_off)
    new_s_max = tl.maximum(old_s_max, new_scaled)
    rem_sum = tl.maximum(old_s_sum - tl.exp(old_scaled - old_s_max), 0.0) * tl.exp(
        old_s_max - new_s_max
    )
    new_s_sum = rem_sum + tl.exp(new_scaled - new_s_max)
    tl.store(blk_scaled_max_ptr + out_off, new_s_max)
    tl.store(blk_scaled_sum_ptr + out_off, new_s_sum)


@triton.jit
def _vp_greedy_reduce_kernel(
    stats_ptr,
    blk_raw_max_ptr,
    blk_best_id_ptr,
    blk_scaled_max_ptr,
    blk_scaled_sum_ptr,
    nblk,
    PADDED_NBLK: tl.constexpr,
    STORE_RUNNER_UP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, PADDED_NBLK)
    mask = offs < nblk
    base = row * nblk + offs

    raw_maxes = tl.load(blk_raw_max_ptr + base, mask=mask, other=float("-inf"))
    ids = tl.load(blk_best_id_ptr + base, mask=mask, other=0)
    win_blk = tl.argmax(raw_maxes, axis=0, tie_break_left=True)
    row_raw_max = tl.max(raw_maxes, axis=0)
    win_id = tl.sum(tl.where(offs == win_blk, ids, 0), axis=0)

    s_maxes = tl.load(blk_scaled_max_ptr + base, mask=mask, other=float("-inf"))
    s_sums = tl.load(blk_scaled_sum_ptr + base, mask=mask, other=0.0)
    row_s_max = tl.max(s_maxes, axis=0)
    row_s_sum = tl.where(
        row_s_max > float("-inf"),
        tl.sum(tl.where(mask, s_sums * tl.exp(s_maxes - row_s_max), 0.0), axis=0),
        0.0,
    )

    if STORE_RUNNER_UP:
        sec_raws = tl.where(offs == win_blk, float("-inf"), raw_maxes)
        sec_blk = tl.argmax(sec_raws, axis=0, tie_break_left=True)
        row_raw_sec = tl.max(sec_raws, axis=0)
        sec_id = tl.sum(tl.where(offs == sec_blk, ids, 0), axis=0)
        out_base = row * 6
        tl.store(stats_ptr + out_base + 0, row_raw_max)
        tl.store(stats_ptr + out_base + 1, win_id.to(tl.float32))
        tl.store(stats_ptr + out_base + 2, row_raw_sec)
        tl.store(stats_ptr + out_base + 3, sec_id.to(tl.float32))
        tl.store(stats_ptr + out_base + 4, row_s_max)
        tl.store(stats_ptr + out_base + 5, row_s_sum)
    else:
        out_base = row * 4
        tl.store(stats_ptr + out_base + 0, row_raw_max)
        tl.store(stats_ptr + out_base + 1, win_id.to(tl.float32))
        tl.store(stats_ptr + out_base + 2, row_s_max)
        tl.store(stats_ptr + out_base + 3, row_s_sum)


@triton.jit
def _vp_greedy_combine_kernel(
    sampled_ptr,
    shard_maxes_ptr,
    shard_sums_ptr,
    primary_probs_ptr,
    runner_up_ids_ptr,
    runner_up_probs_ptr,
    runner_up_stride,
    max_runner_steps,
    draft_step_ptr,
    idx_mapping_ptr,
    temp_ptr,
    gathered_ptr,
    rows,
    TP_SIZE: tl.constexpr,
    PADDED_TP: tl.constexpr,
    STORE_RUNNER_UP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    ranks = tl.arange(0, PADDED_TP)
    mask = ranks < TP_SIZE
    if STORE_RUNNER_UP:
        base = (ranks * rows + row) * 6
        r_max1 = tl.load(gathered_ptr + base + 0, mask=mask, other=float("-inf"))
        r_id1 = tl.load(gathered_ptr + base + 1, mask=mask, other=0.0)
        r_max2 = tl.load(gathered_ptr + base + 2, mask=mask, other=float("-inf"))
        r_id2 = tl.load(gathered_ptr + base + 3, mask=mask, other=0.0)
        s_max = tl.load(gathered_ptr + base + 4, mask=mask, other=float("-inf"))
        s_sum = tl.load(gathered_ptr + base + 5, mask=mask, other=0.0)
    else:
        base = (ranks * rows + row) * 4
        r_max1 = tl.load(gathered_ptr + base + 0, mask=mask, other=float("-inf"))
        r_id1 = tl.load(gathered_ptr + base + 1, mask=mask, other=0.0)
        s_max = tl.load(gathered_ptr + base + 2, mask=mask, other=float("-inf"))
        s_sum = tl.load(gathered_ptr + base + 3, mask=mask, other=0.0)

    win_rank = tl.argmax(r_max1, axis=0, tie_break_left=True)
    win_val = tl.max(r_max1, axis=0)
    win_id = tl.sum(tl.where(ranks == win_rank, r_id1, 0.0), axis=0).to(tl.int64)
    tl.store(sampled_ptr + row, win_id)

    req = tl.load(idx_mapping_ptr + row).to(tl.int64)
    temp = tl.load(temp_ptr + req, mask=req >= 0, other=0.0).to(tl.float32)
    temp = tl.where(temp > 0.0, temp, 1.0)
    win_scaled = tl.where(win_val > float("-inf"), win_val / temp, float("-inf"))
    raw_glob_max = tl.max(s_max, axis=0)
    glob_s_max = tl.maximum(raw_glob_max, win_scaled)
    part_terms = tl.where(
        mask & (glob_s_max > float("-inf")),
        s_sum * tl.exp(s_max - glob_s_max),
        0.0,
    )
    glob_s_sum = tl.sum(part_terms, axis=0)
    win_exp = tl.where(
        (glob_s_max > float("-inf")) & (win_scaled > float("-inf")),
        tl.exp(win_scaled - glob_s_max),
        0.0,
    )
    eff_glob_sum = tl.maximum(glob_s_sum, win_exp)
    prim_prob = tl.where(
        (eff_glob_sum > 0.0) & (win_exp > 0.0),
        win_exp / eff_glob_sum,
        0.0,
    )

    # Re-anchor shard stats at post-BF16-rescore win_scaled so predict_from_stats never
    # sees s_sum < 1.0 (fake p_top1 > 1.0) when BF16 rescore lowers an MXFP4 outlier spike.
    inv_prim = tl.where(prim_prob > 1e-12, 1.0 / prim_prob, 1.0)
    part_share = tl.where(
        glob_s_sum > 0.0,
        part_terms / glob_s_sum,
        1.0 / TP_SIZE,
    )
    anch_max = tl.where(win_scaled > float("-inf"), win_scaled, 0.0)
    anch_sum = tl.where(mask, part_share * inv_prim, 0.0)
    tl.store(shard_maxes_ptr + row * TP_SIZE + ranks, anch_max, mask=mask)
    tl.store(shard_sums_ptr + row * TP_SIZE + ranks, anch_sum, mask=mask)

    step_idx = tl.load(draft_step_ptr).to(tl.int64)
    if (step_idx >= 0) & (step_idx < max_runner_steps):
        r_off = row * runner_up_stride + step_idx
        tl.store(primary_probs_ptr + r_off, prim_prob)
        if STORE_RUNNER_UP:
            cand2_val = tl.where(ranks == win_rank, r_max2, r_max1)
            cand2_id = tl.where(ranks == win_rank, r_id2, r_id1)
            sec_rank = tl.argmax(cand2_val, axis=0, tie_break_left=True)
            sec_val = tl.max(cand2_val, axis=0)
            sec_id = tl.sum(tl.where(ranks == sec_rank, cand2_id, 0.0), axis=0).to(tl.int64)
            sec_prob = tl.where(
                (eff_glob_sum > 0.0) & (sec_val > float("-inf")),
                tl.minimum(1.0, tl.exp(sec_val / temp - glob_s_max) / eff_glob_sum),
                0.0,
            )
            tl.store(runner_up_ids_ptr + r_off, sec_id)
            tl.store(runner_up_probs_ptr + r_off, sec_prob)


@triton.jit
def _load_virt_tok(all_tok_base, draft_row_base, hist_len, idx):
    in_draft = idx >= hist_len
    in_hist = (idx >= 0) & (~in_draft)
    d_off = tl.maximum(idx - hist_len, 0)
    h_off = tl.maximum(idx, 0)
    d_val = tl.load(draft_row_base + d_off, mask=in_draft, other=-1).to(tl.int32)
    h_val = tl.load(all_tok_base + h_off, mask=in_hist, other=-1).to(tl.int32)
    return tl.where(in_draft, d_val, tl.where(in_hist, h_val, -1))


@triton.jit
def _mtp_fuse_and_gate_neural_conf(
    fused_n_conf,
    s_offs,
    in_neural,
    neural_cum_tau,
    neural_step_tau,
    min_neural_drafts,
    min_keep_conf,
):
    safe_c = tl.where(in_neural, tl.maximum(fused_n_conf, 1e-9), 1.0)
    cum_prob = tl.exp(tl.cumsum(tl.log(safe_c), axis=0))
    step_ok = (fused_n_conf >= neural_step_tau) & (cum_prob >= neural_cum_tau)
    fail_i32 = tl.where(
        in_neural & (s_offs >= min_neural_drafts) & (~step_ok), 1, 0
    )
    any_prior_fail = tl.cumsum(fail_i32, axis=0) > 0
    kept = tl.where(
        s_offs < min_neural_drafts,
        tl.maximum(fused_n_conf, min_keep_conf),
        fused_n_conf,
    )
    return tl.where(any_prior_fail, 0.0, kept)


@triton.jit
def _mtp_neural_conf_gate_kernel(
    conf_ptr,
    conf_stride,
    primary_probs_ptr,
    primary_prob_stride,
    neural_steps,
    total_steps,
    idle_conf,
    min_neural_conf,
    mtp_prob_weight,
    neural_cum_tau,
    neural_step_tau,
    min_neural_drafts,
    min_keep_conf,
    MAX_SPEC_STEPS: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    conf_row_base = conf_ptr + r * conf_stride
    prob_row_base = primary_probs_ptr + r * primary_prob_stride
    s_offs = tl.arange(0, MAX_SPEC_STEPS).to(tl.int64)
    eff_neural = tl.minimum(neural_steps, total_steps)
    in_neural = s_offs < eff_neural
    in_tail = (s_offs >= eff_neural) & (s_offs < total_steps)

    est_n_conf = tl.load(conf_row_base + s_offs, mask=in_neural, other=0.0)
    p1_n_conf = tl.load(prob_row_base + s_offs, mask=in_neural, other=0.0)
    fused_n_conf = tl.where(
        mtp_prob_weight >= 1.0,
        p1_n_conf,
        tl.where(
            mtp_prob_weight <= 0.0,
            est_n_conf,
            (1.0 - mtp_prob_weight) * est_n_conf + mtp_prob_weight * p1_n_conf,
        ),
    )
    fused_n_conf = tl.minimum(1.0, tl.maximum(fused_n_conf, min_neural_conf))
    enable_gate = (neural_cum_tau > 0.0) | (neural_step_tau > 0.0)
    cand_gated = _mtp_fuse_and_gate_neural_conf(
        fused_n_conf,
        s_offs,
        in_neural,
        neural_cum_tau,
        neural_step_tau,
        min_neural_drafts,
        min_keep_conf,
    )
    gated_n_conf = tl.where(enable_gate, cand_gated, fused_n_conf)
    tl.store(conf_row_base + s_offs, gated_n_conf, mask=in_neural)
    tl.store(conf_row_base + s_offs, idle_conf, mask=in_tail)


@triton.jit
def _mtp_tail_copy_extend_kernel(
    draft_tokens_ptr,
    draft_stride,
    conf_ptr,
    conf_stride,
    primary_probs_ptr,
    primary_prob_stride,
    idx_mapping_ptr,
    all_token_ids_ptr,
    tok_stride,
    total_len_ptr,
    neural_steps,
    total_steps,
    min_match,
    match_conf,
    idle_conf,
    min_neural_conf,
    fallback_anchor,
    mtp_prob_weight,
    neural_cum_tau,
    neural_step_tau,
    min_neural_drafts,
    min_keep_conf,
    stoch_has_q_ptr,
    stoch_has_q_stride,
    HAS_STOCH_Q: tl.constexpr,
    MAX_WINDOW: tl.constexpr,
    BLOCK_SCAN: tl.constexpr,
    MAX_SPEC_STEPS: tl.constexpr,
):
    """Two-pass post-neural suffix-copy tail extension up to `total_steps`.

    Pass 0 (`anchor = neural_steps`, `req_match = min_match`) leaves all neural MTP
    tokens `[0, neural_steps)` untouched and fills `[neural_steps, total_steps)`.
    When Pass 0 misses and `fallback_anchor > 0`, Pass 1 (`anchor = fallback_anchor`,
    `req_match = max(min_match + 1, 5)`) recovers mid-chain neural divergence by
    extending from `[0, fallback_anchor)` into `[fallback_anchor, total_steps)`.
    Set `SPARK_M5_TAIL_EXT_FALLBACK_ANCHOR=0` to disable Pass 1 and strictly
    preserve `[0, neural_steps)`.
    """
    r = tl.program_id(0).to(tl.int64)
    slot = tl.load(idx_mapping_ptr + r).to(tl.int64)
    draft_row_base = draft_tokens_ptr + r * draft_stride
    conf_row_base = conf_ptr + r * conf_stride
    prob_row_base = primary_probs_ptr + r * primary_prob_stride

    s_offs = tl.arange(0, MAX_SPEC_STEPS).to(tl.int64)
    in_neural = s_offs < neural_steps
    in_tail = (s_offs >= neural_steps) & (s_offs < total_steps)

    est_n_conf = tl.load(conf_row_base + s_offs, mask=in_neural, other=0.0)
    p1_n_conf = tl.load(prob_row_base + s_offs, mask=in_neural, other=0.0)
    fused_n_conf = tl.where(
        mtp_prob_weight >= 1.0,
        p1_n_conf,
        tl.where(
            mtp_prob_weight <= 0.0,
            est_n_conf,
            (1.0 - mtp_prob_weight) * est_n_conf + mtp_prob_weight * p1_n_conf,
        ),
    )
    fused_n_conf = tl.minimum(1.0, tl.maximum(fused_n_conf, min_neural_conf))
    enable_gate = (neural_cum_tau > 0.0) | (neural_step_tau > 0.0)
    cand_gated = _mtp_fuse_and_gate_neural_conf(
        fused_n_conf,
        s_offs,
        in_neural,
        neural_cum_tau,
        neural_step_tau,
        min_neural_drafts,
        min_keep_conf,
    )
    gated_n_conf = tl.where(enable_gate, cand_gated, fused_n_conf)

    last_neural_tok = tl.load(
        draft_row_base + tl.maximum(neural_steps - 1, 0),
        mask=neural_steps > 0,
        other=0,
    )

    if slot < 0:
        tl.store(conf_row_base + s_offs, gated_n_conf, mask=in_neural)
        tl.store(draft_row_base + s_offs, last_neural_tok, mask=in_tail)
        tl.store(conf_row_base + s_offs, idle_conf, mask=in_tail)
        return

    hist_len = tl.load(total_len_ptr + slot).to(tl.int64)
    virt_len = hist_len + neural_steps
    if hist_len <= min_match or virt_len < min_match + 1:
        tl.store(conf_row_base + s_offs, gated_n_conf, mask=in_neural)
        tl.store(draft_row_base + s_offs, last_neural_tok, mask=in_tail)
        tl.store(conf_row_base + s_offs, idle_conf, mask=in_tail)
        return

    all_tok_base = all_token_ids_ptr + slot * tok_stride
    end_pos = hist_len - 1
    scan_lanes = tl.arange(0, BLOCK_SCAN).to(tl.int64)

    best_score = tl.full([], -1, dtype=tl.int32)
    best_anchor = neural_steps

    eff_fb_anchor = fallback_anchor
    if HAS_STOCH_Q:
        slot_has_q0 = tl.load(stoch_has_q_ptr + slot * stoch_has_q_stride).to(tl.int32)
        eff_fb_anchor = tl.where(slot_has_q0 != 0, 0, fallback_anchor)

    for anchor_pass in tl.static_range(2):
        cur_anchor = neural_steps if anchor_pass == 0 else eff_fb_anchor
        req_match = min_match if anchor_pass == 0 else tl.maximum(min_match + 1, 5)
        can_run = (best_score < 0) & (
            (anchor_pass == 0)
            | (
                (eff_fb_anchor > 0)
                & (neural_steps > eff_fb_anchor)
                & (hist_len > req_match)
            )
        )
        if can_run:
            cur_virt_len = hist_len + cur_anchor
            q0 = _load_virt_tok(all_tok_base, draft_row_base, hist_len, cur_virt_len - 1)
            q1 = _load_virt_tok(all_tok_base, draft_row_base, hist_len, cur_virt_len - 2)
            q2 = _load_virt_tok(all_tok_base, draft_row_base, hist_len, cur_virt_len - 3)
            q3 = _load_virt_tok(all_tok_base, draft_row_base, hist_len, cur_virt_len - 4)
            q4 = _load_virt_tok(all_tok_base, draft_row_base, hist_len, cur_virt_len - 5)
            q5 = _load_virt_tok(all_tok_base, draft_row_base, hist_len, cur_virt_len - 6)
            q6 = _load_virt_tok(all_tok_base, draft_row_base, hist_len, cur_virt_len - 7)
            q7 = _load_virt_tok(all_tok_base, draft_row_base, hist_len, cur_virt_len - 8)

            start_pos = tl.maximum(req_match - 1, end_pos - MAX_WINDOW)
            pass_best = tl.full([], -1, dtype=tl.int32)
            for base_pos in range(start_pos, end_pos, BLOCK_SCAN):
                pos = base_pos + scan_lanes
                valid = pos < end_pos
                t0 = tl.load(all_tok_base + pos, mask=valid, other=-2)
                t1 = tl.load(
                    all_tok_base + tl.maximum(pos - 1, 0),
                    mask=valid & (pos >= 1),
                    other=-2,
                )
                m2 = valid & (t0 == q0) & (t1 == q1) & (q1 >= 0)
                if tl.sum(m2.to(tl.int32), axis=0) > 0:
                    t2 = tl.load(
                        all_tok_base + tl.maximum(pos - 2, 0),
                        mask=m2 & (pos >= 2),
                        other=-2,
                    )
                    c3 = m2 & (t2 == q2) & (q2 >= 0)
                    t3 = tl.load(
                        all_tok_base + tl.maximum(pos - 3, 0),
                        mask=c3 & (pos >= 3),
                        other=-2,
                    )
                    c4 = c3 & (t3 == q3) & (q3 >= 0)
                    t4 = tl.load(
                        all_tok_base + tl.maximum(pos - 4, 0),
                        mask=c4 & (pos >= 4),
                        other=-2,
                    )
                    c5 = c4 & (t4 == q4) & (q4 >= 0)
                    t5 = tl.load(
                        all_tok_base + tl.maximum(pos - 5, 0),
                        mask=c5 & (pos >= 5),
                        other=-2,
                    )
                    c6 = c5 & (t5 == q5) & (q5 >= 0)
                    t6 = tl.load(
                        all_tok_base + tl.maximum(pos - 6, 0),
                        mask=c6 & (pos >= 6),
                        other=-2,
                    )
                    c7 = c6 & (t6 == q6) & (q6 >= 0)
                    t7 = tl.load(
                        all_tok_base + tl.maximum(pos - 7, 0),
                        mask=c7 & (pos >= 7),
                        other=-2,
                    )
                    c8 = c7 & (t7 == q7) & (q7 >= 0)

                    mlen = (
                        tl.where(m2, 2, 0)
                        + c3.to(tl.int32)
                        + c4.to(tl.int32)
                        + c5.to(tl.int32)
                        + c6.to(tl.int32)
                        + c7.to(tl.int32)
                        + c8.to(tl.int32)
                    )
                    ok = mlen >= req_match
                    cand_score = tl.where(
                        ok, (mlen << 20) | (pos.to(tl.int32) & 0xFFFFF), -1
                    )
                    chunk_best = tl.max(cand_score, axis=0)
                    pass_best = tl.maximum(pass_best, chunk_best)
            if pass_best >= 0:
                best_score = pass_best
                best_anchor = cur_anchor

    if best_score >= 0:
        best_pos = (best_score & 0xFFFFF).to(tl.int64)
        in_kept = s_offs < best_anchor
        in_fill = (s_offs >= best_anchor) & (s_offs < total_steps)
        src_idx = best_pos + 1 + (s_offs - best_anchor)
        has_src = in_fill & (src_idx < hist_len)
        safe_src = tl.minimum(
            tl.maximum(src_idx, 0), tl.maximum(hist_len - 1, 0)
        )
        copied = tl.load(
            all_tok_base + safe_src, mask=has_src, other=last_neural_tok
        ).to(tl.int64)
        tl.store(
            draft_row_base + s_offs,
            tl.where(has_src, copied, last_neural_tok),
            mask=in_fill,
        )
        tl.store(
            conf_row_base + s_offs,
            tl.maximum(fused_n_conf, match_conf),
            mask=in_kept,
        )
        tl.store(
            conf_row_base + s_offs,
            tl.where(has_src, match_conf, idle_conf),
            mask=in_fill,
        )
    else:
        tl.store(conf_row_base + s_offs, gated_n_conf, mask=in_neural)
        tl.store(draft_row_base + s_offs, last_neural_tok, mask=in_tail)
        tl.store(conf_row_base + s_offs, idle_conf, mask=in_tail)


class MTPSpeculator(AutoRegressiveSpeculator):
    # Replicated Shortcut-Latent-MoE branches (Track A M>8 cuBLASLt BF16 GEMM)
    # and multi-request AcceptanceEstimator atomicAdd updates can drift by 1 ULP
    # across TP ranks; force record_confidences() to broadcast rank 0's snapshot
    # so host draft_budget / row_split never diverge across SparkNet's 2048 B
    # SINGLE_LANE vs DUAL_LANE threshold.
    tp_invariant_confidence: bool = False
    share_mtp_topk_indices: bool = False
    rollback_qsa_interval_starts: bool = False
    boundary_checkpoint_capture = None
    _vp_greedy_stats: bool = False
    _vp_bf16_weight: torch.Tensor | None = None
    _q2_draft_buf: torch.Tensor | None = None
    _req_states: Any = None
    _sampling_states: Any = None
    _stoch_mtp_active: bool = False
    _stoch_has_q: torch.Tensor | None = None
    _stoch_draft_tok: torch.Tensor | None = None
    _stoch_q_drawn: torch.Tensor | None = None
    _stoch_q_ids: torch.Tensor | None = None
    _stoch_q_probs: torch.Tensor | None = None
    _stoch_eligible_gpu: torch.Tensor | None = None

    def bind_req_states(self, req_states: Any) -> None:
        self._req_states = req_states

    def bind_sampling_states(self, sampling_states: Any, max_spec_steps: int | None = None) -> None:
        from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
            ensure_sm121_ops_loaded,
            spark_safeprefix_topp_enabled,
            spark_stoch_mtp_draft_enabled,
        )

        self._sampling_states = sampling_states
        if (
            sampling_states is None
            or not self._vp_greedy_stats
            or int(self._vp_nblk) > 512
            or not spark_stoch_mtp_draft_enabled()
            or not spark_safeprefix_topp_enabled()
            or not ensure_sm121_ops_loaded()
            or not hasattr(torch.ops.m5nano_sm121, "mtp_stoch_draft_reduce")
            or not hasattr(torch.ops.m5nano_sm121, "mtp_stoch_draft_combine")
        ):
            self._stoch_mtp_active = False
            return

        max_states = max(int(getattr(sampling_states, "max_num_reqs", self.max_num_reqs)), int(self.max_num_reqs), 128)
        spec_steps_cap = max(
            int(max_spec_steps or self.num_speculative_steps),
            int(self.num_speculative_steps),
            32,
        )
        dev = self.device
        self._stoch_has_q = torch.zeros((max_states, spec_steps_cap), dtype=torch.uint8, device=dev)
        self._stoch_draft_tok = torch.full((max_states, spec_steps_cap), -1, dtype=torch.int32, device=dev)
        self._stoch_q_drawn = torch.ones((max_states, spec_steps_cap), dtype=torch.float32, device=dev)
        self._stoch_q_ids = torch.full((max_states, spec_steps_cap, 32), -1, dtype=torch.int32, device=dev)
        self._stoch_q_probs = torch.zeros((max_states, spec_steps_cap, 32), dtype=torch.float32, device=dev)
        self._stoch_eligible_gpu = torch.zeros((max_states,), dtype=torch.uint8, device=dev)
        self._stoch_mtp_active = True
        logger.info_once(
            "MTP lossless Top-32 BF16-rescored stochastic drafting enabled (states=%d, steps=%d, tp=%d).",
            max_states,
            spec_steps_cap,
            self._vp_tp_size,
        )

    def clear_stoch_from_step(self, idx_mapping: torch.Tensor, from_step: int = 0) -> None:
        if not self._stoch_mtp_active or self._stoch_has_q is None or idx_mapping.numel() == 0:
            return
        torch.ops.m5nano_sm121.mtp_stoch_clear_mask(
            self._stoch_has_q,
            idx_mapping,
            None,
            1,
            int(from_step),
            False,
        )

    def clear_stoch_on_copy_override(
        self, idx_mapping: torch.Tensor, copy_int_state: torch.Tensor | None
    ) -> None:
        if (
            not self._stoch_mtp_active
            or self._stoch_has_q is None
            or copy_int_state is None
            or idx_mapping.numel() == 0
        ):
            return
        stride = int(copy_int_state.stride(0)) if copy_int_state.ndim >= 2 else 1
        torch.ops.m5nano_sm121.mtp_stoch_clear_mask(
            self._stoch_has_q,
            idx_mapping,
            copy_int_state,
            stride,
            0,
            True,
        )

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        draft_model = load_eagle_model(target_model, self.vllm_config)
        spec_config = self.vllm_config.speculative_config
        draft_hf_config = (
            spec_config.draft_model_config.hf_text_config
            if spec_config is not None
            else None
        )
        # Detect index_share_for_mtp_iteration. When True, the proposer
        # toggles skip_topk so step 0 computes MTP's own indices and
        # steps 1+ reuse them.
        self.share_mtp_topk_indices = (
            self.vllm_config.parallel_config.prefill_context_parallel_size == 1
            and getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
            and hasattr(draft_model.model, "set_skip_topk")
            and hasattr(draft_model.model, "compact_topk_indices")
        )
        self.rollback_qsa_interval_starts = hasattr(
            draft_model.model, "snapshot_qsa_interval_starts"
        ) and hasattr(draft_model.model, "restore_qsa_interval_starts")
        self.prefill_outputs_are_compact = hasattr(
            draft_model.model, "set_prefill_output_indices"
        ) and getattr(draft_model.model, "supports_mtp_prefill_compaction", True)

        if hasattr(draft_model.model, "setup_tp2_local_embedding"):
            draft_model.model.setup_tp2_local_embedding()

        target_head = getattr(target_model, "lm_head", None)
        if target_head is None and hasattr(target_model, "language_model"):
            target_head = getattr(target_model.language_model, "lm_head", None)
        self._setup_vocab_parallel_greedy(draft_model, target_head)
        self._setup_tail_extension()
        return draft_model

    def _setup_tail_extension(self) -> None:
        raw_neural = int(os.environ.get("SPARK_M5_MTP_NEURAL_STEPS", "3"))
        self._mtp_neural_steps = (
            raw_neural
            if 0 < raw_neural < self.num_speculative_steps
            else self.num_speculative_steps
        )
        self._mtp_default_neural_steps = self._mtp_neural_steps
        self._av_ref: Any = getattr(self, "_av_ref", None)
        self._mtp_multi_depth_enabled = (
            os.environ.get("SPARK_M5_MTP_MULTI_DEPTH", "1")
            not in ("0", "false", "False", "off", "OFF")
            and self.num_speculative_steps >= 3
        )
        raw_depths = os.environ.get("SPARK_M5_MTP_MULTI_DEPTHS", "1,2,3,4,5")
        parsed_cg_depths: list[int] = []
        allow_depth1 = False
        for tok in raw_depths.split(","):
            tok = tok.strip()
            if not tok:
                continue
            d = int(tok)
            if d == 1:
                allow_depth1 = True
            elif 2 <= d <= self.num_speculative_steps and d not in parsed_cg_depths:
                parsed_cg_depths.append(d)
        if self._mtp_default_neural_steps >= 2 and (
            self._mtp_default_neural_steps not in parsed_cg_depths
        ):
            parsed_cg_depths.append(self._mtp_default_neural_steps)
        parsed_cg_depths.sort()
        self._mtp_multi_depths: tuple[int, ...] = tuple(parsed_cg_depths)
        self._mtp_allow_depth1: bool = allow_depth1
        self._mtp_depth1_promote_conf: float = max(
            0.0,
            min(
                1.0,
                float(os.environ.get("SPARK_M5_MTP_DEPTH1_PROMOTE_CONF", "0.45")),
            ),
        )
        self._mtp_one_draft_streak: int = 0
        self._mtp_d1_hold_steps: int = 0
        if len(self._mtp_multi_depths) < 2 and not (
            allow_depth1 and len(self._mtp_multi_depths) >= 1
        ):
            self._mtp_multi_depth_enabled = False
        self._mtp_cg_init_mode: Any = None
        self._mtp_cg_init_attrs: tuple[str, ...] = ()
        self._mtp_cg_tracked_keys: tuple[str | tuple[str, str], ...] = ()
        self._mtp_depth_cg_state: dict[int, dict[str | tuple[str, str], Any]] = {}
        self._mtp_active_depth: int = self._mtp_default_neural_steps
        self._tail_ext_enabled = (
            os.environ.get("SPARK_M5_TAIL_EXT", "1") != "0"
            and self._mtp_neural_steps < self.num_speculative_steps
        )
        self._tail_ext_min_match = max(
            2, int(os.environ.get("SPARK_M5_TAIL_EXT_MIN_MATCH", "4"))
        )
        raw_fb_anchor = int(os.environ.get("SPARK_M5_TAIL_EXT_FALLBACK_ANCHOR", "2"))
        self._tail_ext_fallback_anchor = (
            raw_fb_anchor if 0 < raw_fb_anchor < self._mtp_neural_steps else 0
        )
        self._tail_ext_match_conf = float(
            os.environ.get("SPARK_M5_TAIL_EXT_MATCH_CONF", "0.94")
        )
        self._tail_idle_conf_c1 = float(
            os.environ.get("SPARK_M5_TAIL_IDLE_CONF_C1", "0.0")
        )
        self._tail_idle_conf_multi = float(
            os.environ.get("SPARK_M5_TAIL_IDLE_CONF_MULTI", "0.0")
        )
        self._min_neural_conf_c1 = float(
            os.environ.get("SPARK_M5_MIN_NEURAL_CONF_C1", "0.0")
        )
        self._av_mtp_prob_weight = min(
            1.0,
            max(0.0, float(os.environ.get("SPARK_M5_AV_MTP_PROB_WEIGHT", "0.5"))),
        )
        self._neural_cum_tau_c1 = max(
            0.0, float(os.environ.get("SPARK_M5_NEURAL_CUM_TAU_C1", "0.08"))
        )
        self._neural_step_tau_c1 = max(
            0.0, float(os.environ.get("SPARK_M5_NEURAL_STEP_TAU_C1", "0.18"))
        )
        self._min_neural_drafts_c1 = max(
            1, int(os.environ.get("SPARK_M5_MIN_NEURAL_DRAFTS_C1", "1"))
        )
        self._min_keep_conf_c1 = max(
            0.0, float(os.environ.get("SPARK_M5_MIN_KEEP_CONF_C1", "0.05"))
        )
        self._multi_req_conf_gate_enabled = os.environ.get(
            "SPARK_M5_MULTI_REQ_CONF_GATE", "1"
        ) not in ("0", "false", "False", "off", "OFF")
        self._min_neural_conf_multi = float(
            os.environ.get("SPARK_M5_MIN_NEURAL_CONF_MULTI", "0.0")
        )
        self._neural_cum_tau_multi = max(
            0.0, float(os.environ.get("SPARK_M5_NEURAL_CUM_TAU_MULTI", "0.08"))
        )
        self._neural_step_tau_multi = max(
            0.0, float(os.environ.get("SPARK_M5_NEURAL_STEP_TAU_MULTI", "0.18"))
        )
        self._min_neural_drafts_multi = max(
            1, int(os.environ.get("SPARK_M5_MIN_NEURAL_DRAFTS_MULTI", "1"))
        )
        self._min_keep_conf_multi = max(
            0.0, float(os.environ.get("SPARK_M5_MIN_KEEP_CONF_MULTI", "0.05"))
        )
        self._mtp_multi_req_depth_enabled = os.environ.get(
            "SPARK_M5_MTP_MULTI_REQ_DEPTH", "1"
        ) not in ("0", "false", "False", "off", "OFF")
        self._mtp_multi_req_max_depth = max(
            2, int(os.environ.get("SPARK_M5_MTP_MULTI_REQ_MAX_DEPTH", "4"))
        )
        self._max_spec_steps_pow2 = max(
            16, triton.next_power_of_2(max(int(self.num_speculative_steps), 1))
        )
        if self._tail_ext_enabled:
            logger.info_once(
                "MTP neural-draft + suffix-copy tail extension enabled: "
                "neural_steps=%d, total_spec_steps=%d, min_match=%d, fallback_anchor=%d.",
                self._mtp_neural_steps,
                self.num_speculative_steps,
                self._tail_ext_min_match,
                self._tail_ext_fallback_anchor,
            )

    def _setup_vocab_parallel_greedy(
        self, draft_model: nn.Module, target_head: nn.Module | None = None
    ) -> None:
        self._vp_greedy_stats = False
        self._vp_bf16_weight = None
        self._vp_fp8_weight = None
        self._vp_fp8_scale = None
        self._vp_fp8_row_scale = None
        self._q2_draft_buf = None
        if os.environ.get("SPARK_M5_VP_DRAFT_GREEDY", "1") == "0":
            return
        tp = get_tensor_model_parallel_world_size()
        head = getattr(draft_model, "lm_head", None)
        si = getattr(head, "shard_indices", None)
        processor = getattr(draft_model, "logits_processor", None)
        if (
            tp < 1
            or si is None
            or not hasattr(draft_model, "compute_logits_local")
            or si.num_org_vocab_padding != 0
            or si.num_added_elements != 0
            or si.num_org_elements * tp != self.vocab_size
            or self.vocab_size > (1 << 24)
            or (
                processor is not None
                and (processor.soft_cap is not None or processor.scale != 1.0)
            )
        ):
            return

        self._vp_tp_size = tp
        self._vp_vocab_start = int(si.org_vocab_start_index)
        self._vp_local_vocab = int(si.num_org_elements)
        self._vp_nblk = triton.cdiv(self._vp_local_vocab, _VP_BLOCK)
        self._vp_padded_nblk = triton.next_power_of_2(self._vp_nblk)
        self._vp_padded_tp = max(2, triton.next_power_of_2(tp))
        self._vp_store_runner_up = os.environ.get("SPARK_M5_TREE_VERIFY", "0") not in (
            "0",
            "false",
            "False",
            "off",
            "OFF",
        )
        self._vp_cap_rows = 0
        self._ensure_vp_scratch(max(int(self.max_num_reqs), 128))
        self._vp_greedy_stats = True

        target_w = getattr(target_head, "weight", None)
        target_ws = getattr(target_head, "weight_scale", None)
        target_rs = getattr(target_head, "row_scale", None)
        target_si = getattr(target_head, "shard_indices", None)
        if (
            os.environ.get("SPARK_M5_VP_BF16_RESCORE", "1") != "0"
            and isinstance(target_w, torch.Tensor)
            and target_w.dtype == torch.float8_e4m3fn
            and isinstance(target_ws, torch.Tensor)
            and target_ws.dtype == torch.uint8
            and isinstance(target_rs, torch.Tensor)
            and target_rs.dtype == torch.float32
            and target_w.ndim == 2
            and int(target_w.shape[0]) >= self._vp_local_vocab
            and int(target_w.shape[1]) == int(self.hidden_size)
            and (
                target_si is None
                or int(target_si.org_vocab_start_index) == self._vp_vocab_start
            )
        ):
            from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
                ensure_sm121_ops_loaded,
            )

            self._vp_hidden_size = int(self.hidden_size)
            if (
                os.environ.get("SPARK_M5_Q2_DRAFT_LM_HEAD", "1")
                not in ("0", "false", "False", "off", "OFF")
                and target_w.is_cuda
                and target_w.is_contiguous()
                and target_ws.is_cuda
                and target_ws.is_contiguous()
                and target_rs.is_cuda
                and target_rs.is_contiguous()
                and 128 <= self._vp_hidden_size <= 8192
                and (self._vp_hidden_size % 128) == 0
                and hasattr(draft_model, "_norm_for_head")
                and ensure_sm121_ops_loaded()
                and hasattr(torch.ops.m5nano_sm121, "mtp_q2_build_draft_head_fp8")
                and hasattr(torch.ops.m5nano_sm121, "mtp_q2_draft_block_stats_fp8")
            ):
                self._vp_fp8_weight = target_w
                self._vp_fp8_scale = target_ws
                self._vp_fp8_row_scale = target_rs
                self._q2_draft_buf = torch.ops.m5nano_sm121.mtp_q2_build_draft_head_fp8(
                    target_w[: self._vp_local_vocab],
                    target_ws,
                    target_rs[: self._vp_local_vocab],
                )
                logger.info_once(
                    "Wave 6F SM121 2-bit Lloyd-Max Q2 draft lm_head + Top-4 Row-Scaled-MXFP8 rescore ready "
                    "(shard [%d, %d), %.1f MiB Q2 buffer, 0 extra target head copy).",
                    self._vp_vocab_start,
                    self._vp_vocab_start + self._vp_local_vocab,
                    float(self._q2_draft_buf.numel()) / (1024.0 * 1024.0),
                )
        elif (
            os.environ.get("SPARK_M5_VP_BF16_RESCORE", "1") != "0"
            and isinstance(target_w, torch.Tensor)
            and target_w.dtype == torch.bfloat16
            and target_w.ndim == 2
            and int(target_w.shape[0]) >= self._vp_local_vocab
            and int(target_w.shape[1]) == int(self.hidden_size)
            and hasattr(draft_model, "compute_logits_local_with_normed")
            and (
                target_si is None
                or int(target_si.org_vocab_start_index) == self._vp_vocab_start
            )
        ):
            # Non-owning reference to target_model's already-loaded BF16 lm_head shard (0 extra bytes).
            self._vp_bf16_weight = target_w
            self._vp_hidden_size = int(self.hidden_size)
            logger.info_once(
                "MTP exact BF16 candidate rescoring enabled (%d candidates/shard x %d cols, 0 extra MiB).",
                self._vp_nblk,
                self._vp_hidden_size,
            )
            from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
                ensure_sm121_ops_loaded,
            )

            if (
                os.environ.get("SPARK_M5_Q2_DRAFT_LM_HEAD", "1")
                not in ("0", "false", "False", "off", "OFF")
                and target_w.is_cuda
                and target_w.is_contiguous()
                and 128 <= self._vp_hidden_size <= 8192
                and (self._vp_hidden_size % 128) == 0
                and hasattr(draft_model, "_norm_for_head")
                and ensure_sm121_ops_loaded()
                and hasattr(torch.ops.m5nano_sm121, "mtp_q2_build_draft_head")
                and hasattr(torch.ops.m5nano_sm121, "mtp_q2_draft_block_stats")
            ):
                self._q2_draft_buf = torch.ops.m5nano_sm121.mtp_q2_build_draft_head(
                    target_w[: self._vp_local_vocab]
                )
                logger.info_once(
                    "Wave 6A SM121 2-bit Lloyd-Max Q2 draft lm_head + Top-4 BF16 rescore ready "
                    "(shard [%d, %d), %.1f MiB Q2 buffer, 0 local_logits buffer, KL=0).",
                    self._vp_vocab_start,
                    self._vp_vocab_start + self._vp_local_vocab,
                    float(self._q2_draft_buf.numel()) / (1024.0 * 1024.0),
                )

        logger.info_once(
            "MTP block-reduced greedy drafting enabled (tp=%d): shard [%d, %d) of %d "
            "(%s).",
            tp,
            si.org_vocab_start_index,
            si.org_vocab_end_index,
            self.vocab_size,
            "local 512-block reduction without TP all-gather"
            if tp == 1
            else "16-byte all-gather instead of full-vocab logits",
        )

    def _ensure_vp_scratch(self, min_rows: int) -> None:
        if min_rows <= self._vp_cap_rows:
            return
        cap = max(min_rows, 128)
        nblk = self._vp_nblk
        tp = self._vp_tp_size
        dev = self.device
        self._vp_blk_raw_max = torch.empty((cap, nblk), dtype=torch.float32, device=dev)
        self._vp_blk_best_id = torch.empty((cap, nblk), dtype=torch.int32, device=dev)
        self._vp_blk_s_max = torch.empty((cap, nblk), dtype=torch.float32, device=dev)
        self._vp_blk_s_sum = torch.empty((cap, nblk), dtype=torch.float32, device=dev)
        max_steps = max(int(self.num_speculative_steps), 8)
        self._vp_max_runner_steps = max_steps
        stats_cols = 6 if getattr(self, "_vp_store_runner_up", False) else 4
        self._vp_stats = torch.empty(
            (1, cap, stats_cols), dtype=torch.float32, device=dev
        )
        self._vp_shard_maxes = torch.empty((cap, tp), dtype=torch.float32, device=dev)
        self._vp_shard_sums = torch.empty((cap, tp), dtype=torch.float32, device=dev)
        self._vp_primary_probs = torch.zeros(
            (cap, max_steps), dtype=torch.float32, device=dev
        )
        self._vp_runner_up_tokens = torch.full(
            (cap, max_steps), -1, dtype=torch.int64, device=dev
        )
        self._vp_runner_up_probs = torch.zeros(
            (cap, max_steps), dtype=torch.float32, device=dev
        )
        self._vp_stoch_stats = torch.empty((1, cap, 68), dtype=torch.float32, device=dev)
        self._vp_sampled = torch.empty((cap,), dtype=torch.int64, device=dev)
        self._vp_cap_rows = cap

    def sample_draft(
        self,
        hidden_states: torch.Tensor,
        sample_src_positions: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_step: torch.Tensor,
        draft_logits: torch.Tensor | None,
    ) -> torch.Tensor:
        if (
            draft_logits is not None
            or (
                self.use_local_argmax_reduction
                and self._vp_bf16_weight is None
                and self._vp_fp8_weight is None
            )
            or not self._vp_greedy_stats
        ):
            return super().sample_draft(
                hidden_states,
                sample_src_positions,
                idx_mapping,
                temperature,
                seeds,
                draft_step,
                draft_logits,
            )

        w_bf16 = self._vp_bf16_weight
        w_fp8 = self._vp_fp8_weight
        q2_buf = self._q2_draft_buf
        nblk = self._vp_nblk
        if q2_buf is not None and w_fp8 is not None:
            assert self._vp_fp8_scale is not None and self._vp_fp8_row_scale is not None
            normed = self.model._norm_for_head(hidden_states)
            normed_2d = normed.reshape(-1, self._vp_hidden_size)
            rows = int(normed_2d.shape[0])
            if rows == 0:
                return self._vp_sampled[:0]
            if rows > self._vp_cap_rows:
                self._ensure_vp_scratch(rows)
            if normed_2d.dtype != torch.bfloat16:
                normed_2d = normed_2d.to(torch.bfloat16)
            if normed_2d.stride(-1) != 1:
                normed_2d = normed_2d.contiguous()
            torch.ops.m5nano_sm121.mtp_q2_draft_block_stats_fp8(
                normed_2d,
                w_fp8[: self._vp_local_vocab],
                self._vp_fp8_scale,
                self._vp_fp8_row_scale[: self._vp_local_vocab],
                q2_buf,
                idx_mapping,
                temperature,
                self._vp_vocab_start,
                self._vp_blk_raw_max[:rows],
                self._vp_blk_best_id[:rows],
                self._vp_blk_s_max[:rows],
                self._vp_blk_s_sum[:rows],
            )
        elif q2_buf is not None and w_bf16 is not None:
            normed = self.model._norm_for_head(hidden_states)
            normed_2d = normed.reshape(-1, self._vp_hidden_size)
            rows = int(normed_2d.shape[0])
            if rows == 0:
                return self._vp_sampled[:0]
            if rows > self._vp_cap_rows:
                self._ensure_vp_scratch(rows)
            if normed_2d.dtype != torch.bfloat16:
                normed_2d = normed_2d.to(torch.bfloat16)
            if normed_2d.stride(-1) != 1:
                normed_2d = normed_2d.contiguous()
            torch.ops.m5nano_sm121.mtp_q2_draft_block_stats(
                normed_2d,
                w_bf16[: self._vp_local_vocab],
                q2_buf,
                idx_mapping,
                temperature,
                self._vp_vocab_start,
                self._vp_blk_raw_max[:rows],
                self._vp_blk_best_id[:rows],
                self._vp_blk_s_max[:rows],
                self._vp_blk_s_sum[:rows],
            )
        else:
            normed = None
            if w_bf16 is not None:
                local_logits, normed = self.model.compute_logits_local_with_normed(
                    hidden_states
                )
            else:
                local_logits = self.model.compute_logits_local(hidden_states)

            rows = int(local_logits.shape[0])
            if rows == 0:
                return self._vp_sampled[:0]
            if rows > self._vp_cap_rows:
                self._ensure_vp_scratch(rows)

            _vp_greedy_block_kernel[(rows, nblk)](
                self._vp_blk_raw_max,
                self._vp_blk_best_id,
                self._vp_blk_s_max,
                self._vp_blk_s_sum,
                local_logits,
                local_logits.stride(0),
                idx_mapping,
                temperature,
                nblk,
                self._vp_local_vocab,
                self._vp_vocab_start,
                BLOCK_SIZE=_VP_BLOCK,
            )
            if w_bf16 is not None and normed is not None:
                normed_2d = normed.reshape(rows, self._vp_hidden_size)
                _vp_bf16_rescore_kernel[(rows, nblk)](
                    self._vp_blk_raw_max,
                    self._vp_blk_s_max,
                    self._vp_blk_s_sum,
                    self._vp_blk_best_id,
                    normed_2d,
                    normed_2d.stride(0),
                    w_bf16,
                    w_bf16.stride(0),
                    idx_mapping,
                    temperature,
                    nblk,
                    self._vp_vocab_start,
                    self._vp_local_vocab,
                    HIDDEN_SIZE=self._vp_hidden_size,
                    BLOCK_K=1024,
                    num_warps=4,
                )
        store_runner_up = bool(getattr(self, "_vp_store_runner_up", False))
        sampled = self._vp_sampled[:rows]
        shard_maxes = self._vp_shard_maxes[:rows]
        shard_sums = self._vp_shard_sums[:rows]
        if (
            self._stoch_mtp_active
            and self._sampling_states is not None
            and self._stoch_has_q is not None
            and self._stoch_draft_tok is not None
            and self._stoch_q_drawn is not None
            and self._stoch_q_ids is not None
            and self._stoch_q_probs is not None
        ):
            stoch_slice = self._vp_stoch_stats[:, :rows, :]
            torch.ops.m5nano_sm121.mtp_stoch_draft_reduce(
                self._vp_blk_raw_max[:rows],
                self._vp_blk_best_id[:rows],
                self._vp_blk_s_max[:rows],
                self._vp_blk_s_sum[:rows],
                stoch_slice,
            )
            gathered_stoch = (
                stoch_slice
                if self._vp_tp_size == 1
                else tensor_model_parallel_all_gather(stoch_slice, dim=0)
            )
            ss = self._sampling_states
            torch.ops.m5nano_sm121.mtp_stoch_draft_combine(
                sampled,
                shard_maxes,
                shard_sums,
                self._vp_primary_probs,
                self._vp_runner_up_tokens,
                self._vp_runner_up_probs,
                self._stoch_has_q,
                self._stoch_draft_tok,
                self._stoch_q_drawn,
                self._stoch_q_ids,
                self._stoch_q_probs,
                gathered_stoch,
                sample_src_positions,
                idx_mapping,
                draft_step,
                temperature,
                ss.top_p.gpu,
                ss.top_k.gpu,
                ss.min_p.gpu,
                seeds,
                self._stoch_eligible_gpu,
                int(self.vocab_size),
                True,
                store_runner_up,
            )
        else:
            stats_slice = self._vp_stats[:, :rows, :]
            _vp_greedy_reduce_kernel[(rows,)](
                stats_slice,
                self._vp_blk_raw_max,
                self._vp_blk_best_id,
                self._vp_blk_s_max,
                self._vp_blk_s_sum,
                nblk,
                PADDED_NBLK=self._vp_padded_nblk,
                STORE_RUNNER_UP=store_runner_up,
            )
            gathered = (
                stats_slice
                if self._vp_tp_size == 1
                else tensor_model_parallel_all_gather(stats_slice, dim=0)
            )
            _vp_greedy_combine_kernel[(rows,)](
                sampled,
                shard_maxes,
                shard_sums,
                self._vp_primary_probs,
                self._vp_runner_up_tokens,
                self._vp_runner_up_probs,
                self._vp_runner_up_tokens.stride(0),
                self._vp_max_runner_steps,
                draft_step,
                idx_mapping,
                temperature,
                gathered,
                rows,
                TP_SIZE=self._vp_tp_size,
                PADDED_TP=self._vp_padded_tp,
                STORE_RUNNER_UP=store_runner_up,
            )
        if self.acceptance_estimator is not None:
            # shard_maxes and shard_sums are re-anchored at post-BF16-rescore win_scaled
            # for both TP=1 and TP>=2 inside _vp_greedy_combine_kernel.
            self.acceptance_estimator.predict_from_stats(
                shard_maxes,
                shard_sums,
                idx_mapping,
                draft_step,
                self.draft_token_confidence_probs,
            )
        return sampled

    def _generate_fused_drafts(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: Any = None,
    ) -> None:
        from vllm.config.compilation import CUDAGraphMode

        if cudagraph_runtime_mode is None:
            cudagraph_runtime_mode = CUDAGraphMode.NONE
        neural_cap = getattr(self, "_mtp_neural_steps", self.num_speculative_steps)
        idx_mapping = self.idx_mapping[:num_reqs]
        positions = self.input_buffers.positions[:num_reqs]
        query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]
        attn_groups = (
            [group for groups in self.attn_groups for group in groups]
            if attn_metadata is not None
            else []
        )

        for step in range(1, neural_cap):
            self.current_draft_step.fill_(step)
            self._generate_draft(
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
            if (
                step < neural_cap - 1
                and attn_metadata is not None
                and self.advance_draft_positions
            ):
                self.block_tables.compute_slot_mappings(
                    idx_mapping,
                    query_start_loc,
                    positions,
                    num_tokens_padded,
                )
                for attn_group in attn_groups:
                    attn_group.update_draft_decode_metadata(attn_metadata)

    def init_cudagraph_manager(self, cudagraph_mode: Any) -> None:
        self._mtp_cg_init_mode = cudagraph_mode
        self._mtp_depth_cg_state.clear()
        self._mtp_active_depth = self._mtp_default_neural_steps
        self._mtp_neural_steps = self._mtp_default_neural_steps
        before_ids = {k: id(v) for k, v in self.__dict__.items()}
        super().init_cudagraph_manager(cudagraph_mode)
        changed = [
            k
            for k, v in self.__dict__.items()
            if not k.startswith("_mtp_")
            and k != "_av_ref"
            and v is not None
            and not isinstance(v, (bool, int, float, str, tuple, frozenset))
            and before_ids.get(k) != id(v)
        ]
        self._mtp_cg_init_attrs = tuple(changed)

    def _activate_mtp_depth(self, depth: int) -> None:
        self._mtp_neural_steps = depth
        self._mtp_active_depth = depth
        state = self._mtp_depth_cg_state.get(depth)
        if state is not None:
            for key, val in state.items():
                if isinstance(key, tuple):
                    parent_obj = getattr(self, key[0], None)
                    if parent_obj is not None:
                        setattr(parent_obj, key[1], val)
                else:
                    setattr(self, key, val)

    def _peek_tp1_step0_stale_conf(self, idx_mapping_np: Any, num_reqs: int) -> float | None:
        if getattr(self, "_vp_tp_size", 1) != 1 or num_reqs != 1 or idx_mapping_np is None:
            return None
        av = getattr(self, "_av_ref", None)
        stale_bufs = getattr(av, "_stale_confidences", None) if av is not None else None
        stale_idx = getattr(av, "_stale_idx", None) if av is not None else None
        if stale_bufs is None or stale_idx is None:
            return None
        try:
            slot = int(idx_mapping_np[0])
            arr = stale_bufs[int(stale_idx)].np
            if 0 <= slot < int(arr.shape[0]) and int(arr.shape[1]) > 0:
                return float(arr[slot, 0])
        except Exception:
            return None
        return None

    def select_dynamic_neural_depth(
        self,
        num_reqs: int,
        has_prefill: bool,
        verified_drafts: int | None = None,
        scheduled_tokens_np: Any = None,
        idx_mapping_np: Any = None,
    ) -> int:
        if (
            not self._mtp_multi_depth_enabled
            or not self._mtp_depth_cg_state
            or has_prefill
            or num_reqs <= 0
        ):
            return self._mtp_default_neural_steps
        if num_reqs > 1 and not getattr(self, "_mtp_multi_req_depth_enabled", True):
            return self._mtp_default_neural_steps

        all_depths = self._mtp_multi_depths
        if num_reqs > 1:
            multi_max_d = max(2, int(getattr(self, "_mtp_multi_req_max_depth", 4)))
            depths = tuple(d for d in all_depths if 2 <= d <= multi_max_d) or all_depths
            allow_d1 = False
        else:
            depths = all_depths
            allow_d1 = bool(getattr(self, "_mtp_allow_depth1", False))
        min_cg_d = depths[0]
        max_d = depths[-1]

        if verified_drafts is None:
            if scheduled_tokens_np is not None:
                drafts_per_req = [
                    max(0, int(x) - 1) for x in scheduled_tokens_np[:num_reqs]
                ]
                if not drafts_per_req:
                    return self._mtp_default_neural_steps
                non_copy = sorted(d for d in drafts_per_req if d <= max_d + 1)
                if non_copy:
                    n_nc = len(non_copy)
                    p75_idx = min(n_nc - 1, (3 * (n_nc - 1) + 2) // 4)
                    verified_drafts = non_copy[p75_idx]
                else:
                    verified_drafts = max_d + 2
            else:
                av = getattr(self, "_av_ref", None)
                if av is None or not hasattr(av, "step_steps"):
                    return self._mtp_default_neural_steps
                verified_drafts = int(av.step_steps)

        mid_d = self._mtp_default_neural_steps
        if mid_d not in self._mtp_depth_cg_state:
            mid_d = depths[len(depths) // 2]

        cur_d = self._mtp_active_depth
        if cur_d == 1 and allow_d1:
            if verified_drafts >= 2:
                self._mtp_one_draft_streak = 0
                self._mtp_d1_hold_steps = 0
                target_d = mid_d if verified_drafts > max_d + 1 else min_cg_d
            elif verified_drafts <= 0:
                self._mtp_d1_hold_steps = 0
                return 1
            else:
                c0 = self._peek_tp1_step0_stale_conf(idx_mapping_np, num_reqs)
                self._mtp_d1_hold_steps += 1
                promote_conf = float(getattr(self, "_mtp_depth1_promote_conf", 0.45))
                if (c0 is not None and c0 >= promote_conf) or self._mtp_d1_hold_steps >= 3:
                    self._mtp_one_draft_streak = 0
                    self._mtp_d1_hold_steps = 0
                    target_d = min_cg_d
                else:
                    return 1
        elif verified_drafts <= 0:
            self._mtp_one_draft_streak += 1
            self._mtp_d1_hold_steps = 0
            if allow_d1:
                return 1
            target_d = min_cg_d
        elif verified_drafts == 1:
            self._mtp_one_draft_streak += 1
            c0 = self._peek_tp1_step0_stale_conf(idx_mapping_np, num_reqs)
            promote_conf = float(getattr(self, "_mtp_depth1_promote_conf", 0.45))
            if allow_d1 and (
                self._mtp_one_draft_streak >= 2
                or (c0 is not None and c0 < promote_conf)
            ):
                self._mtp_d1_hold_steps = 0
                return 1
            target_d = min_cg_d
        elif verified_drafts > max_d + 1:
            # Suffix-copy / CopyDrafter streak active: anchor=mid_d (3) + fallback=2 covers full tail
            self._mtp_one_draft_streak = 0
            target_d = mid_d
        elif verified_drafts >= cur_d:
            # All proposed neural drafts survived the confidence budget: promote one rung
            self._mtp_one_draft_streak = 0
            higher = [d for d in depths if d > cur_d]
            target_d = higher[0] if higher else max_d
        else:
            # Partial survival (e.g., 2 of 3 or 2 of 4): match the surviving neural count
            self._mtp_one_draft_streak = 0
            cands = [d for d in depths if d >= verified_drafts]
            target_d = cands[0] if cands else min_cg_d

        return target_d if target_d in self._mtp_depth_cg_state else self._mtp_default_neural_steps

    def _read_cg_key(self, key: str | tuple[str, str]) -> Any:
        if isinstance(key, tuple):
            return getattr(getattr(self, key[0]), key[1])
        return getattr(self, key)

    def capture(self) -> None:
        self._mtp_depth_cg_state.clear()
        if not (
            self._mtp_multi_depth_enabled
            and bool(getattr(self, "use_fused_multi_step_decode", False))
            and (
                len(self._mtp_multi_depths) >= 2
                or (
                    bool(getattr(self, "_mtp_allow_depth1", False))
                    and len(self._mtp_multi_depths) >= 1
                )
            )
        ):
            self._mtp_neural_steps = self._mtp_default_neural_steps
            super().capture()
            if self._stoch_has_q is not None:
                self._stoch_has_q.zero_()
            return

        pre_containers = {
            k: copy.copy(v)
            for k, v in self.__dict__.items()
            if not k.startswith("_mtp_")
            and isinstance(v, (dict, list))
        }
        pre_lens = {k: len(v) for k, v in pre_containers.items()}
        pre_ids = {k: id(v) for k, v in self.__dict__.items() if not k.startswith("_mtp_")}

        child_pre_containers: dict[tuple[str, str], Any] = {}
        child_pre_lens: dict[tuple[str, str], int] = {}
        for k, obj in self.__dict__.items():
            if (
                k.startswith("_mtp_")
                or k in ("model", "_av_ref", "_req_states")
                or k in self._mtp_cg_init_attrs
            ):
                continue
            obj_dict = getattr(obj, "__dict__", None)
            if isinstance(obj_dict, dict) and (
                "graph" in k.lower() or "cg" in k.lower()
            ):
                for ck, cv in obj_dict.items():
                    if isinstance(cv, (dict, list)):
                        child_pre_containers[(k, ck)] = copy.copy(cv)
                        child_pre_lens[(k, ck)] = len(cv)

        d0 = self._mtp_multi_depths[0]
        self._mtp_neural_steps = d0
        super().capture()

        tracked: list[str | tuple[str, str]] = list(self._mtp_cg_init_attrs)
        for k, v in self.__dict__.items():
            if k.startswith("_mtp_") or k == "_av_ref" or k in tracked:
                continue
            if isinstance(v, (dict, list)) and pre_lens.get(k) != len(v):
                tracked.append(k)
            elif (
                not isinstance(v, (bool, int, float, str, tuple, frozenset))
                and pre_ids.get(k) != id(v)
            ):
                tracked.append(k)
        for (pk, ck), old_len in child_pre_lens.items():
            if pk in tracked:
                continue
            cur_v = getattr(getattr(self, pk, None), ck, None)
            if isinstance(cur_v, (dict, list)) and len(cur_v) != old_len:
                tracked.append((pk, ck))

        if not tracked:
            # Could not isolate graph holder; re-capture default depth cleanly.
            self._mtp_multi_depth_enabled = False
            self._mtp_neural_steps = self._mtp_default_neural_steps
            super().capture()
            return

        self._mtp_cg_tracked_keys = tuple(tracked)
        self._mtp_depth_cg_state[d0] = {k: self._read_cg_key(k) for k in tracked}

        for d in self._mtp_multi_depths[1:]:
            for key in tracked:
                if isinstance(key, tuple) and key in child_pre_containers:
                    setattr(
                        getattr(self, key[0]),
                        key[1],
                        copy.copy(child_pre_containers[key]),
                    )
                elif isinstance(key, str) and key in pre_containers:
                    setattr(self, key, copy.copy(pre_containers[key]))
            if self._mtp_cg_init_attrs and self._mtp_cg_init_mode is not None:
                super().init_cudagraph_manager(self._mtp_cg_init_mode)
            self._mtp_neural_steps = d
            super().capture()
            self._mtp_depth_cg_state[d] = {k: self._read_cg_key(k) for k in tracked}

        self._activate_mtp_depth(self._mtp_default_neural_steps)
        if self._stoch_has_q is not None:
            self._stoch_has_q.zero_()
        logger.info_once(
            "MTP multi-depth fused decode CUDA graphs captured: depths=%s, default=%d, attrs=%s.",
            self._mtp_multi_depths,
            self._mtp_default_neural_steps,
            self._mtp_cg_tracked_keys,
        )

    @torch.inference_mode()
    def propose(
        self,
        input_batch: Any,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync: Any = None,
        num_speculative_tokens: int | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
    ) -> torch.Tensor:
        target_steps = (
            self.num_speculative_steps
            if num_speculative_tokens is None
            else num_speculative_tokens
        )
        neural_cap = getattr(self, "_mtp_neural_steps", self.num_speculative_steps)
        if not dummy_run and not is_profile and int(input_batch.num_reqs) > 0:
            self.clear_stoch_from_step(
                input_batch.idx_mapping[: int(input_batch.num_reqs)], 0
            )
        if target_steps <= 1:
            out1 = super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync=dp_sync,
                num_speculative_tokens=target_steps,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
            )
            if (dummy_run or is_profile) and self._stoch_has_q is not None:
                self._stoch_has_q.zero_()
            return out1

        if dummy_run or is_profile:
            neural_cap = getattr(
                self, "_mtp_default_neural_steps", self._mtp_neural_steps
            )
            if self._mtp_depth_cg_state:
                self._activate_mtp_depth(neural_cap)
            inner_steps = (
                self.num_speculative_steps
                if self.use_fused_multi_step_decode
                else min(target_steps, neural_cap)
            )
            out = super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync=dp_sync,
                num_speculative_tokens=inner_steps,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
            )
            if self._stoch_has_q is not None:
                self._stoch_has_q.zero_()
            return out[:, :target_steps]

        dyn_depth = self.select_dynamic_neural_depth(
            int(input_batch.num_reqs),
            bool(input_batch.has_prefill),
            scheduled_tokens_np=getattr(input_batch, "num_scheduled_tokens", None),
            idx_mapping_np=getattr(input_batch, "idx_mapping_np", None),
        )
        if dyn_depth == 1:
            self._mtp_active_depth = 1
            neural_cap = 1
            inner_steps = 1
        else:
            if self._mtp_depth_cg_state:
                self._activate_mtp_depth(dyn_depth)
            neural_cap = getattr(self, "_mtp_neural_steps", self.num_speculative_steps)
            inner_steps = (
                self.num_speculative_steps
                if self.use_fused_multi_step_decode
                else min(target_steps, neural_cap)
            )

        super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync=dp_sync,
            num_speculative_tokens=inner_steps,
            dummy_run=False,
            skip_attn_for_dummy_run=False,
            mm_inputs=mm_inputs,
            is_profile=False,
        )
        num_reqs = int(input_batch.num_reqs)
        if num_reqs <= 0:
            return self.draft_tokens[:0, :target_steps]

        idle_conf = (
            self._tail_idle_conf_c1 if num_reqs == 1 else self._tail_idle_conf_multi
        )
        if num_reqs == 1:
            min_neural_conf = self._min_neural_conf_c1
            neural_cum_tau = self._neural_cum_tau_c1
            neural_step_tau = self._neural_step_tau_c1
            min_neural_drafts = self._min_neural_drafts_c1
            min_keep_conf = self._min_keep_conf_c1
        elif getattr(self, "_multi_req_conf_gate_enabled", True):
            min_neural_conf = self._min_neural_conf_multi
            neural_cum_tau = self._neural_cum_tau_multi
            neural_step_tau = self._neural_step_tau_multi
            min_neural_drafts = self._min_neural_drafts_multi
            min_keep_conf = self._min_keep_conf_multi
        else:
            min_neural_conf = 0.0
            neural_cum_tau = 0.0
            neural_step_tau = 0.0
            min_neural_drafts = 1
            min_keep_conf = 0.0
        if self._vp_greedy_stats:
            prob_buf = self._vp_primary_probs
            prob_stride = self._vp_primary_probs.stride(0)
            eff_prob_weight = (
                1.0 if self.acceptance_estimator is None else self._av_mtp_prob_weight
            )
        else:
            prob_buf = self.draft_token_confidence_probs
            prob_stride = self.draft_token_confidence_probs.stride(0)
            eff_prob_weight = 0.0

        if (
            not input_batch.has_prefill
            and self._tail_ext_enabled
            and target_steps > neural_cap
            and self._req_states is not None
        ):
            all_tok = self._req_states.all_token_ids.gpu
            tot_len = self._req_states.total_len.gpu
            _mtp_tail_copy_extend_kernel[(num_reqs,)](
                self.draft_tokens,
                self.draft_tokens.stride(0),
                self.draft_token_confidence_probs,
                self.draft_token_confidence_probs.stride(0),
                prob_buf,
                prob_stride,
                input_batch.idx_mapping,
                all_tok,
                all_tok.stride(0),
                tot_len,
                neural_cap,
                target_steps,
                self._tail_ext_min_match,
                self._tail_ext_match_conf,
                idle_conf,
                min_neural_conf,
                self._tail_ext_fallback_anchor,
                eff_prob_weight,
                neural_cum_tau,
                neural_step_tau,
                min_neural_drafts,
                min_keep_conf,
                self._stoch_has_q if self._stoch_has_q is not None else self.draft_tokens,
                self._stoch_has_q.stride(0) if self._stoch_has_q is not None else 1,
                HAS_STOCH_Q=bool(self._stoch_mtp_active and self._stoch_has_q is not None),
                MAX_WINDOW=16384,
                BLOCK_SCAN=128,
                MAX_SPEC_STEPS=self._max_spec_steps_pow2,
                num_warps=4,
            )
        else:
            if target_steps > neural_cap:
                self.draft_tokens[:num_reqs, neural_cap:target_steps] = (
                    self.draft_tokens[:num_reqs, neural_cap - 1 : neural_cap]
                )
            _mtp_neural_conf_gate_kernel[(num_reqs,)](
                self.draft_token_confidence_probs,
                self.draft_token_confidence_probs.stride(0),
                prob_buf,
                prob_stride,
                neural_cap,
                target_steps,
                idle_conf,
                min_neural_conf,
                eff_prob_weight,
                neural_cum_tau,
                neural_step_tau,
                min_neural_drafts,
                min_keep_conf,
                MAX_SPEC_STEPS=self._max_spec_steps_pow2,
                num_warps=2,
            )
        return self.draft_tokens[:num_reqs, :target_steps]

    def on_prefill_begin(self, num_reqs: int) -> None:
        # Step 0 computes its own top-k. Unconditional, so a step that died
        # midway cannot leave reuse mode on.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)
        if self.prefill_outputs_are_compact:
            self.model.model.set_prefill_output_indices(
                self.last_token_indices[:num_reqs]
            )

    def on_prefill_end(self, num_reqs: int) -> None:
        if self.boundary_checkpoint_capture is not None:
            state, idx_mapping, capture = self.boundary_checkpoint_capture
            state.capture_draft(idx_mapping, capture)
        # Step 0 (prefill) wrote topk indices for every query token in the
        # multi-token batch. Compact them down to each request's last token so
        # steps 1+ can reuse them from the shared buffer.
        if self.share_mtp_topk_indices and self.num_speculative_steps > 1:
            self.model.model.compact_topk_indices(self.last_token_indices[:num_reqs])
        if self.prefill_outputs_are_compact:
            self.model.model.set_prefill_output_indices(None)

    def on_multi_step_decode_begin(self, num_reqs: int) -> None:
        if self.rollback_qsa_interval_starts:
            self.model.model.snapshot_qsa_interval_starts()
        # Switch to reuse mode so draft steps 1+ skip the indexer op and read
        # the indices that step 0 wrote into the shared buffer.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(True)

    def on_multi_step_decode_end(self, num_reqs: int) -> None:
        if self.rollback_qsa_interval_starts:
            self.model.model.restore_qsa_interval_starts()
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)
