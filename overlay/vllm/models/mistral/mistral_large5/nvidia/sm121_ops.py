# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright 2026 Seoul Information Evaluation Co., Ltd.
"""SM121 (DGX Spark GB10, sm_121a) native CUDA custom op loader and wrappers."""

import os
from pathlib import Path

import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_DEFAULT_OPS_SO = "/opt/spark-ernie55/native/m5nano_sm121_ops.so"
_LOADED: bool | None = None


def _align256(n: int) -> int:
    return (n + 255) & ~255


def lm_head_exact_screen_bytes(vocab_rows: int, hidden_size: int) -> int:
    v = int(vocab_rows)
    k = int(hidden_size)
    return (
        _align256(v * (k // 2))
        + _align256(v * (k // 4))
        + _align256(v * (k // 32) * 2)
        + _align256(v * (k // 128) * 4)
        + _align256(v * (k // 128) * 2)
    )


def mtp_q2_draft_head_bytes(vocab_rows: int, hidden_size: int) -> int:
    v = int(vocab_rows)
    k = int(hidden_size)
    return (
        _align256(v * (k // 4))
        + _align256(v * (k // 32))
        + _align256(v * 4)
    )


def ensure_sm121_ops_loaded() -> bool:
    """Load `m5nano_sm121_ops.so` once on SM12x CUDA GPUs."""
    global _LOADED
    if _LOADED is not None:
        return _LOADED
    if not current_platform.is_cuda() or not current_platform.is_device_capability_family(
        120
    ):
        _LOADED = False
        return False
    if os.environ.get("SPARK_M5_DISABLE_SM121_OPS", "0") == "1":
        logger.info("SM121 native ops disabled via SPARK_M5_DISABLE_SM121_OPS=1.")
        _LOADED = False
        return False

    so_path = os.environ.get("SPARK_M5_OPS_SO", _DEFAULT_OPS_SO)
    if not Path(so_path).is_file():
        logger.warning(
            "SM121 native ops library not found at %s; falling back to generic ops.",
            so_path,
        )
        _LOADED = False
        return False

    torch.ops.load_library(so_path)

    @torch.library.register_fake("m5nano_sm121::moe_mxfp4_forward")
    def _moe_fake(
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        a1q_scale: torch.Tensor | None,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        clamp_scale: float,
    ) -> None:
        return None

    @torch.library.register_fake("m5nano_sm121::cake_gdp_mtp")
    def _cake_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ssm_state: torch.Tensor,
        read_slots: torch.Tensor,
        a_log: torch.Tensor,
        decay: torch.Tensor,
        dt_bias: torch.Tensor,
        beta_updates: torch.Tensor,
        snapshot_slots: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        output: torch.Tensor,
        lower_bound: float,
        has_lower_bound: bool,
        ytree_ctrl: torch.Tensor | None = None,
    ) -> None:
        return None

    @torch.library.register_fake("m5nano_sm121::sparse_mqa_fp8_prefill")
    def _sparse_mqa_prefill_fake(
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        topk_length: torch.Tensor | None,
        out: torch.Tensor,
        sm_scale: float,
    ) -> None:
        return None

    @torch.library.register_fake("m5nano_sm121::gdp_conv_wy_prefill_in_pool")
    def _gdp_conv_wy_prefill_fake(
        raw_mixed_qkv: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        decay: torch.Tensor,
        beta_logits: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        out: torch.Tensor,
        lower_bound: float,
        has_lower_bound: bool,
        null_state_idx: int,
        checkpoint_offsets: torch.Tensor | None = None,
        checkpoint_state_indices: torch.Tensor | None = None,
        checkpoint_indptr: torch.Tensor | None = None,
        checkpoint_query_indices: torch.Tensor | None = None,
    ) -> None:
        return None

    @torch.library.register_fake("m5nano_sm121::gdp_prefill_in_pool")
    def _gdp_prefill_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        decay: torch.Tensor,
        beta_logits: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        out: torch.Tensor,
        lower_bound: float,
        has_lower_bound: bool,
        checkpoint_offsets: torch.Tensor | None = None,
        checkpoint_state_indices: torch.Tensor | None = None,
        checkpoint_indptr: torch.Tensor | None = None,
    ) -> None:
        return None

    @torch.library.register_fake("m5nano_sm121::mxfp4_linear")
    def _mxfp4_linear_fake(
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        return None

    @torch.library.register_fake("m5nano_sm121::wide_write_read_rmsnorm_mxfp8")
    def _wide_res_fake(
        streams: torch.Tensor,
        update: torch.Tensor | None,
        extra_update: torch.Tensor | None,
        write_logit: torch.Tensor | None,
        retention_logit: torch.Tensor | None,
        max_forget: float,
        read_logit1: torch.Tensor,
        weight1: torch.Tensor,
        eps1: float,
        store_normed1: bool,
        quantize1: bool,
        out1: torch.Tensor,
        q1: torch.Tensor,
        scale1: torch.Tensor,
        read_logit2: torch.Tensor | None,
        weight2: torch.Tensor | None,
        eps2: float,
        store_normed2: bool,
        quantize2: bool,
        out2: torch.Tensor,
        q2: torch.Tensor,
        scale2: torch.Tensor,
        new_streams: torch.Tensor,
    ) -> None:
        return None

    @torch.library.register_fake("m5nano_sm121::sparse_mqa_fp8_decode")
    def _sparse_mqa_fp8_decode_fake(
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        topk_length: torch.Tensor | None,
        out: torch.Tensor,
        sm_scale: float,
    ) -> None:
        return None

    @torch.library.register_fake("m5nano_sm121::lm_head_build_exact_screen")
    def _lm_head_build_screen_fake(weight_bf16: torch.Tensor) -> torch.Tensor:
        total = lm_head_exact_screen_bytes(
            int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
        )
        return torch.empty((total,), dtype=torch.uint8, device=weight_bf16.device)

    @torch.library.register_fake("m5nano_sm121::lm_head_exact_screen_argmax")
    def _lm_head_screen_argmax_fake(
        x_bf16: torch.Tensor,
        weight_bf16: torch.Tensor,
        screen_buf: torch.Tensor,
        vocab_start: int,
        out_max_logit: torch.Tensor,
        out_best_id: torch.Tensor,
    ) -> None:
        return None

    @torch.library.register_fake("m5nano_sm121::mxfp8_small_m_gemv")
    def _mxfp8_small_m_gemv_fake(
        x_bf16: torch.Tensor | None,
        q_fp8: torch.Tensor | None,
        q_scale: torch.Tensor | None,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
        output: torch.Tensor,
    ) -> None:
        return None

    @torch.library.register_fake("m5nano_sm121::dsa_indexer_score_4h_prefill")
    def _dsa_indexer_score_4h_prefill_fake(
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        k_quant: torch.Tensor,
        k_scale: torch.Tensor,
        cu_seqlen_ks: torch.Tensor,
        cu_seqlen_ke: torch.Tensor,
    ) -> torch.Tensor:
        del weights, k_scale, cu_seqlen_ks, cu_seqlen_ke
        return torch.empty(
            (q_fp8.shape[0], k_quant.shape[0]),
            dtype=torch.float32,
            device=q_fp8.device,
        )

    if hasattr(torch.ops.m5nano_sm121, "bf16_small_m_gemv"):
        @torch.library.register_fake("m5nano_sm121::bf16_small_m_gemv")
        def _bf16_small_m_gemv_fake(
            x_bf16: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None,
            norm_weight: torch.Tensor | None,
            gate: torch.Tensor | None,
            eps: float,
            group_size: int,
            norm_mode: int,
            output: torch.Tensor,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "bf16_dual_gemv"):
        @torch.library.register_fake("m5nano_sm121::bf16_dual_gemv")
        def _bf16_dual_gemv_fake(
            x_bf16: torch.Tensor,
            w0: torch.Tensor,
            w1: torch.Tensor,
            out0: torch.Tensor,
            out1: torch.Tensor,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "strided_rmsnorm_bf16"):
        @torch.library.register_fake("m5nano_sm121::strided_rmsnorm_bf16")
        def _strided_rmsnorm_bf16_fake(
            out: torch.Tensor,
            input: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "strided_fused_add_rmsnorm_bf16"):
        @torch.library.register_fake("m5nano_sm121::strided_fused_add_rmsnorm_bf16")
        def _strided_fused_add_rmsnorm_bf16_fake(
            out: torch.Tensor,
            input: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
        ) -> None:
            return None

    logger.info("Loaded SM121 native CUDA ops from %s", so_path)
    if hasattr(torch.ops.m5nano_sm121, "mtp_stoch_draft_reduce"):
        @torch.library.register_fake("m5nano_sm121::mtp_stoch_draft_reduce")
        def _mtp_stoch_draft_reduce_fake(
            blk_raw_max: torch.Tensor,
            blk_best_id: torch.Tensor,
            blk_s_max: torch.Tensor,
            blk_s_sum: torch.Tensor,
            stats_out: torch.Tensor,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "mtp_stoch_draft_combine"):
        @torch.library.register_fake("m5nano_sm121::mtp_stoch_draft_combine")
        def _mtp_stoch_draft_combine_fake(
            sampled_out: torch.Tensor,
            shard_maxes: torch.Tensor,
            shard_sums: torch.Tensor,
            primary_probs: torch.Tensor,
            runner_up_ids: torch.Tensor,
            runner_up_probs: torch.Tensor,
            stoch_has_q: torch.Tensor,
            stoch_draft_tok: torch.Tensor,
            stoch_q_drawn: torch.Tensor,
            stoch_q_ids: torch.Tensor,
            stoch_q_probs: torch.Tensor,
            gathered_stats: torch.Tensor,
            sample_src_positions: torch.Tensor,
            idx_mapping: torch.Tensor,
            draft_step: torch.Tensor,
            temperature: torch.Tensor,
            top_p: torch.Tensor,
            top_k: torch.Tensor,
            min_p: torch.Tensor,
            seeds: torch.Tensor,
            stoch_eligible: torch.Tensor | None,
            vocab_size: int,
            enable_stoch: bool,
            store_runner_up: bool,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "mtp_stoch_clear_mask"):
        @torch.library.register_fake("m5nano_sm121::mtp_stoch_clear_mask")
        def _mtp_stoch_clear_mask_fake(
            stoch_has_q: torch.Tensor,
            idx_mapping: torch.Tensor,
            copy_int_state: torch.Tensor | None,
            copy_state_stride: int,
            clear_from_step: int,
            copy_only: bool,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "safeprefix_topp_pack"):
        @torch.library.register_fake("m5nano_sm121::safeprefix_topp_pack")
        def _safeprefix_topp_pack_fake(
            local_logits: torch.Tensor,
            draft_sampled: torch.Tensor | None,
            expanded_idx_mapping: torch.Tensor,
            temperature: torch.Tensor,
            vocab_start: int,
            local_vocab: int,
            packed_out: torch.Tensor,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "safeprefix_topp_verify_merge"):
        @torch.library.register_fake("m5nano_sm121::safeprefix_topp_verify_merge")
        def _safeprefix_topp_verify_merge_fake(
            sampled_out: torch.Tensor,
            num_sampled_out: torch.Tensor,
            gathered_packed: torch.Tensor,
            draft_sampled: torch.Tensor | None,
            cu_num_logits: torch.Tensor,
            pos: torch.Tensor,
            idx_mapping: torch.Tensor,
            dead_row_cut: torch.Tensor | None,
            temperature: torch.Tensor,
            top_p: torch.Tensor,
            top_k: torch.Tensor,
            min_p: torch.Tensor,
            seeds: torch.Tensor,
            stoch_has_q: torch.Tensor | None,
            stoch_draft_tok: torch.Tensor | None,
            stoch_q_drawn: torch.Tensor | None,
            stoch_q_ids: torch.Tensor | None,
            stoch_q_probs: torch.Tensor | None,
            vocab_size: int,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "safeprefix_tail_radix_hist"):
        @torch.library.register_fake("m5nano_sm121::safeprefix_tail_radix_hist")
        def _safeprefix_tail_radix_hist_fake(
            local_logits: torch.Tensor,
            draft_sampled: torch.Tensor | None,
            expanded_idx_mapping: torch.Tensor,
            temperature: torch.Tensor,
            top_k: torch.Tensor,
            vocab_start: int,
            local_vocab: int,
            vocab_size: int,
            pass_kind: int,
            round_idx: int,
            hist_out: torch.Tensor,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "safeprefix_tail_radix_update"):
        @torch.library.register_fake("m5nano_sm121::safeprefix_tail_radix_update")
        def _safeprefix_tail_radix_update_fake(
            gathered_hist: torch.Tensor,
            expanded_idx_mapping: torch.Tensor,
            top_p: torch.Tensor,
            top_k: torch.Tensor,
            min_p: torch.Tensor,
            vocab_size: int,
            my_tp_rank: int,
            pass_kind: int,
            round_idx: int,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "safeprefix_tail_draft_prob"):
        @torch.library.register_fake("m5nano_sm121::safeprefix_tail_draft_prob")
        def _safeprefix_tail_draft_prob_fake(
            local_logits: torch.Tensor,
            draft_sampled: torch.Tensor | None,
            expanded_idx_mapping: torch.Tensor,
            temperature: torch.Tensor,
            top_k: torch.Tensor,
            vocab_start: int,
            local_vocab: int,
            vocab_size: int,
            draft_p_local: torch.Tensor,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "safeprefix_tail_verify_gumbel"):
        @torch.library.register_fake("m5nano_sm121::safeprefix_tail_verify_gumbel")
        def _safeprefix_tail_verify_gumbel_fake(
            sampled_out: torch.Tensor,
            num_sampled_out: torch.Tensor,
            gumbel_pair_out: torch.Tensor,
            gathered_draft_p: torch.Tensor,
            local_logits: torch.Tensor,
            draft_sampled: torch.Tensor | None,
            cu_num_logits: torch.Tensor,
            pos: torch.Tensor,
            idx_mapping: torch.Tensor,
            dead_row_cut: torch.Tensor | None,
            temperature: torch.Tensor,
            top_k: torch.Tensor,
            seeds: torch.Tensor,
            stoch_has_q: torch.Tensor | None,
            stoch_draft_tok: torch.Tensor | None,
            stoch_q_drawn: torch.Tensor | None,
            stoch_q_ids: torch.Tensor | None,
            stoch_q_probs: torch.Tensor | None,
            vocab_start: int,
            local_vocab: int,
            vocab_size: int,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "safeprefix_tail_commit"):
        @torch.library.register_fake("m5nano_sm121::safeprefix_tail_commit")
        def _safeprefix_tail_commit_fake(
            sampled_out: torch.Tensor,
            num_sampled_out: torch.Tensor,
            gathered_gumbel: torch.Tensor,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "vocab_embed_masked_bf16"):
        @torch.library.register_fake("m5nano_sm121::vocab_embed_masked_bf16")
        def _vocab_embed_masked_bf16_fake(
            input_ids: torch.Tensor,
            weight: torch.Tensor,
            dst: torch.Tensor,
            vocab_start: int,
            vocab_end: int,
            valid_rows: int,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "tp2_rank_order_sum_bf16"):
        @torch.library.register_fake("m5nano_sm121::tp2_rank_order_sum_bf16")
        def _tp2_rank_order_sum_bf16_fake(
            src0: torch.Tensor,
            src1: torch.Tensor,
            dst: torch.Tensor,
            repeat_streams: int = 1,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "moe_mxfp4_banded_prep_w1"):
        @torch.library.register_fake("m5nano_sm121::moe_mxfp4_banded_prep_w1")
        def _moe_mxfp4_banded_prep_w1_fake(
            hidden_states: torch.Tensor,
            a1q_scale: torch.Tensor | None,
            w1: torch.Tensor,
            w1_scale: torch.Tensor,
            w2: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            clamp_scale: float,
        ) -> bool:
            del (
                hidden_states,
                a1q_scale,
                w1,
                w1_scale,
                w2,
                topk_weights,
                topk_ids,
                clamp_scale,
            )
            return False

    if hasattr(torch.ops.m5nano_sm121, "moe_mxfp4_banded_w2"):
        @torch.library.register_fake("m5nano_sm121::moe_mxfp4_banded_w2")
        def _moe_mxfp4_banded_w2_fake(
            own_band: torch.Tensor,
            peer_band: torch.Tensor,
            w2_scale: torch.Tensor,
            band_idx: int,
            own_start: int,
            own_end: int,
            peer_start: int,
            peer_end: int,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "moe_pack_w2_col"):
        @torch.library.register_fake("m5nano_sm121::moe_pack_w2_col")
        def _moe_pack_w2_col_fake(
            dst_w2_col: torch.Tensor,
            dst_w2_col_scale: torch.Tensor,
            src_w2_row: torch.Tensor,
            src_w2_scale: torch.Tensor,
        ) -> None:
            del dst_w2_col, dst_w2_col_scale, src_w2_row, src_w2_scale
            return None

    if hasattr(torch.ops.m5nano_sm121, "tp2_3band_sum_rmsnorm_bf16"):
        @torch.library.register_fake("m5nano_sm121::tp2_3band_sum_rmsnorm_bf16")
        def _tp2_3band_sum_rmsnorm_bf16_fake(
            s0_b0: torch.Tensor,
            s0_b1: torch.Tensor,
            s0_b2: torch.Tensor,
            s1_b0: torch.Tensor,
            s1_b1: torch.Tensor,
            s1_b2: torch.Tensor,
            norm_weight: torch.Tensor,
            dst: torch.Tensor,
            eps: float,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "write_fp8_kv_rows"):
        @torch.library.register_fake("m5nano_sm121::write_fp8_kv_rows")
        def _write_fp8_kv_rows_fake(
            key: torch.Tensor,
            value: torch.Tensor,
            cache: torch.Tensor,
            slot_mapping: torch.Tensor,
            scale_floor: float = 0.0,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "gdp_rmsnorm_gated_mxfp8"):
        @torch.library.register_fake("m5nano_sm121::gdp_rmsnorm_gated_mxfp8")
        def _gdp_rmsnorm_gated_mxfp8_fake(
            x: torch.Tensor,
            gate: torch.Tensor,
            weight: torch.Tensor,
            out_bf16: torch.Tensor | None,
            out_fp8: torch.Tensor | None,
            out_scale: torch.Tensor | None,
            eps: float,
            group_size: int,
            norm_before_gate: bool,
            quantize: bool,
        ) -> None:
            del x, gate, weight, out_bf16, out_fp8, out_scale, eps, group_size
            del norm_before_gate, quantize
            return None

    if hasattr(torch.ops.m5nano_sm121, "clamped_relu2_mxfp8"):
        @torch.library.register_fake("m5nano_sm121::clamped_relu2_mxfp8")
        def _clamped_relu2_mxfp8_fake(
            x: torch.Tensor,
            out_fp8: torch.Tensor,
            out_scale: torch.Tensor,
            clamp_scale: float,
        ) -> None:
            del x, out_fp8, out_scale, clamp_scale
            return None

    if hasattr(torch.ops.m5nano_sm121, "mtp_dual_rmsnorm_cat_mxfp8"):
        @torch.library.register_fake("m5nano_sm121::mtp_dual_rmsnorm_cat_mxfp8")
        def _mtp_dual_rmsnorm_cat_mxfp8_fake(
            inputs_embeds: torch.Tensor,
            hidden_states: torch.Tensor,
            norm_e_weight: torch.Tensor | None,
            norm_h_weight: torch.Tensor | None,
            out_bf16: torch.Tensor | None,
            out_fp8: torch.Tensor | None,
            out_scale: torch.Tensor | None,
            eps: float,
            quantize: bool,
        ) -> None:
            del inputs_embeds, hidden_states, norm_e_weight, norm_h_weight
            del out_bf16, out_fp8, out_scale, eps, quantize
            return None

    if hasattr(torch.ops.m5nano_sm121, "mtp_q2_build_draft_head"):
        @torch.library.register_fake("m5nano_sm121::mtp_q2_build_draft_head")
        def _mtp_q2_build_draft_head_fake(weight_bf16: torch.Tensor) -> torch.Tensor:
            total = mtp_q2_draft_head_bytes(
                int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
            )
            return torch.empty((total,), dtype=torch.uint8, device=weight_bf16.device)

    if hasattr(torch.ops.m5nano_sm121, "mtp_q2_draft_block_stats"):
        @torch.library.register_fake("m5nano_sm121::mtp_q2_draft_block_stats")
        def _mtp_q2_draft_block_stats_fake(
            x_bf16: torch.Tensor,
            weight_bf16: torch.Tensor,
            q2_buf: torch.Tensor,
            idx_mapping: torch.Tensor,
            temperature: torch.Tensor,
            vocab_start: int,
            blk_raw_max: torch.Tensor,
            blk_best_id: torch.Tensor,
            blk_s_max: torch.Tensor,
            blk_s_sum: torch.Tensor,
        ) -> None:
            del x_bf16, weight_bf16, q2_buf, idx_mapping, temperature, vocab_start
            del blk_raw_max, blk_best_id, blk_s_max, blk_s_sum
            return None

    if hasattr(torch.ops.m5nano_sm121, "mxfp8_w8a16_small_m_gemv"):
        @torch.library.register_fake("m5nano_sm121::mxfp8_w8a16_small_m_gemv")
        def _mxfp8_w8a16_small_m_gemv_fake(
            x_bf16: torch.Tensor,
            weight: torch.Tensor,
            weight_scale: torch.Tensor,
            row_scale: torch.Tensor | None,
            bias: torch.Tensor | None,
            norm_weight: torch.Tensor | None,
            gate: torch.Tensor | None,
            eps: float,
            group_size: int,
            norm_mode: int,
            output: torch.Tensor,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "bf16_mxfp8_dual_gemv"):
        @torch.library.register_fake("m5nano_sm121::bf16_mxfp8_dual_gemv")
        def _bf16_mxfp8_dual_gemv_fake(
            x_bf16: torch.Tensor,
            w0_bf16: torch.Tensor,
            w1_fp8: torch.Tensor,
            w1_scale: torch.Tensor,
            out0: torch.Tensor,
            out1: torch.Tensor,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "scale_cols_bf16_inplace"):
        @torch.library.register_fake("m5nano_sm121::scale_cols_bf16_inplace")
        def _scale_cols_bf16_inplace_fake(
            out_bf16: torch.Tensor,
            col_scale_f32: torch.Tensor,
            bias_bf16: torch.Tensor | None,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "lm_head_build_exact_screen_fp8"):
        @torch.library.register_fake("m5nano_sm121::lm_head_build_exact_screen_fp8")
        def _lm_head_build_exact_screen_fp8_fake(
            w_fp8: torch.Tensor,
            w_scale_swiz: torch.Tensor,
            row_scale_f32: torch.Tensor,
        ) -> torch.Tensor:
            total = lm_head_exact_screen_bytes(int(w_fp8.shape[0]), int(w_fp8.shape[1]))
            return torch.empty((total,), dtype=torch.uint8, device=w_fp8.device)

    if hasattr(torch.ops.m5nano_sm121, "lm_head_exact_screen_argmax_fp8"):
        @torch.library.register_fake("m5nano_sm121::lm_head_exact_screen_argmax_fp8")
        def _lm_head_exact_screen_argmax_fp8_fake(
            x_bf16: torch.Tensor,
            w_fp8: torch.Tensor,
            w_scale_swiz: torch.Tensor,
            row_scale_f32: torch.Tensor,
            screen_buf: torch.Tensor,
            vocab_start: int,
            out_max_logit: torch.Tensor,
            out_best_id: torch.Tensor,
        ) -> None:
            return None

    if hasattr(torch.ops.m5nano_sm121, "mtp_q2_build_draft_head_fp8"):
        @torch.library.register_fake("m5nano_sm121::mtp_q2_build_draft_head_fp8")
        def _mtp_q2_build_draft_head_fp8_fake(
            w_fp8: torch.Tensor,
            w_scale_swiz: torch.Tensor,
            row_scale_f32: torch.Tensor,
        ) -> torch.Tensor:
            total = mtp_q2_draft_head_bytes(int(w_fp8.shape[0]), int(w_fp8.shape[1]))
            return torch.empty((total,), dtype=torch.uint8, device=w_fp8.device)

    if hasattr(torch.ops.m5nano_sm121, "mtp_q2_draft_block_stats_fp8"):
        @torch.library.register_fake("m5nano_sm121::mtp_q2_draft_block_stats_fp8")
        def _mtp_q2_draft_block_stats_fp8_fake(
            x_bf16: torch.Tensor,
            w_fp8: torch.Tensor,
            w_scale_swiz: torch.Tensor,
            row_scale_f32: torch.Tensor,
            q2_buf: torch.Tensor,
            idx_mapping: torch.Tensor,
            temperature: torch.Tensor,
            vocab_start: int,
            blk_raw_max: torch.Tensor,
            blk_best_id: torch.Tensor,
            blk_s_max: torch.Tensor,
            blk_s_sum: torch.Tensor,
        ) -> None:
            return None

    _LOADED = True
    return True


def quantize_mxfp4_linear_weight(
    w_bf16: torch.Tensor, *, chunk_rows: int = 8192
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 `[N, K]` weight into SM121 MXFP4 `(packed_u8, sf_u32)`."""
    n, k = map(int, w_bf16.shape)
    if k % 128 != 0:
        raise ValueError(f"MXFP4 linear weight requires K divisible by 128, got {k}")
    dev = w_bf16.device
    packed = torch.empty((n, k // 2), dtype=torch.uint8, device=dev)
    sf_packed = torch.empty((n, k // 128), dtype=torch.uint32, device=dev)
    e2m1_levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=dev
    )
    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        rows = r1 - r0
        wf = w_bf16[r0:r1].float().view(rows, k // 32, 32)
        amax = wf.abs().amax(dim=-1).clamp_min(1e-12)
        bits = (amax * (1.0 / 6.0)).view(torch.int32)
        exp = (((bits - 1) >> 23) + 1).clamp(1, 254).to(torch.uint8)
        scale = torch.ldexp(torch.ones_like(amax), exp.to(torch.int32) - 127)
        q = wf / scale.unsqueeze(-1)
        sgn = (q < 0).to(torch.uint8) << 3
        idx = (q.abs().unsqueeze(-1) - e2m1_levels).abs().argmin(dim=-1).to(torch.uint8)
        nib = (sgn | idx).view(rows, k // 2, 2)
        packed[r0:r1] = nib[..., 0] | (nib[..., 1] << 4)
        sf4 = exp.view(rows, k // 128, 4)
        sf_packed[r0:r1] = (
            sf4[..., 0].to(torch.int64)
            | (sf4[..., 1].to(torch.int64) << 8)
            | (sf4[..., 2].to(torch.int64) << 16)
            | (sf4[..., 3].to(torch.int64) << 24)
        ).to(torch.uint32)
    return packed, sf_packed


_BF16_SMALL_M_MAX_K = 8192


def sm121_bf16_small_m_max_tokens() -> int:
    if os.environ.get("SPARK_M5_BF16_SMALL_M_GEMV", "1") in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    ):
        return 0
    if not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    ):
        return 0
    if not (
        ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "bf16_small_m_gemv")
    ):
        return 0
    raw = int(os.environ.get("SPARK_M5_BF16_SMALL_M_MAX_M", "8"))
    return max(0, min(raw, 16))


def sm121_bf16_effective_max_m(k: int, norm_mode: int, max_small_m: int) -> int:
    """Shape-aware BF16 small-M threshold:
    - Narrow K (K <= 1536, e.g., K=1024 routed_expert_up_proj with fused strided
      RMSNorm): 16 * K * 2 + 64 <= 48 KiB default SMEM (100% 1-pass, >= 2 CTAs/SM),
      so allow up to SPARK_M5_BF16_SMALL_M_NARROW_MAX_M (default 16) even when
      SPARK_M5_BF16_SMALL_M_MAX_M=8.
    - Wide K (K >= 2048, e.g., K=2048/3072/4096): cap at min(max_small_m, 8) so M>=9
      hands off to cuBLASLt m16n8k16 Tensor Core GEMM (override with
      SPARK_M5_BF16_SMALL_M_FORCE_WIDE=1 to force M=9..16 onto 99 KiB 1-pass GEMV).
    """
    if max_small_m <= 0 or k <= 0:
        return 0
    extra = 64 if norm_mode == 1 else 0
    if 16 * 2 * k + extra <= 49152:
        narrow_cap = int(os.environ.get("SPARK_M5_BF16_SMALL_M_NARROW_MAX_M", "16"))
        return max(0, min(max(max_small_m, narrow_cap), 16))
    if os.environ.get("SPARK_M5_BF16_SMALL_M_FORCE_WIDE", "0") == "1":
        return max(0, min(max_small_m, 16))
    return max(0, min(max_small_m, 8))


def spark_zerocopy_packed_ar_enabled() -> bool:
    return os.environ.get("SPARK_M5_ZEROCOPY_PACKED_AR", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def _sm121_bf16_gemv_dispatch(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out_fp32: bool,
    max_small_m: int,
) -> torch.Tensor:
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    out_dtype = torch.float32 if out_fp32 else torch.bfloat16
    if m == 0:
        return torch.empty((0, n), dtype=out_dtype, device=weight.device)
    eff_max_m = sm121_bf16_effective_max_m(k, 0, max_small_m)
    if (
        1 <= m <= eff_max_m
        and 128 <= k <= _BF16_SMALL_M_MAX_K
        and (k % 128) == 0
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and weight.is_cuda
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and (
            bias is None
            or (
                bias.is_cuda
                and bias.dtype == torch.bfloat16
                and bias.is_contiguous()
                and bias.numel() == n
            )
        )
    ):
        out = torch.empty((m, n), dtype=out_dtype, device=weight.device)
        torch.ops.m5nano_sm121.bf16_small_m_gemv(
            x, weight, bias, None, None, 0.0, 0, 0, out
        )
        return out

    x_c = x if x.is_contiguous() else x.contiguous()
    if out_fp32:
        if x_c.is_cuda:
            res = torch.mm(x_c, weight.t(), out_dtype=torch.float32)
        else:
            res = torch.mm(x_c.float(), weight.float().t())
        if bias is not None:
            res = res + bias.float()
        return res
    return F.linear(x_c, weight, bias)


def _sm121_bf16_gemv_dispatch_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out_fp32: bool,
    max_small_m: int,
) -> torch.Tensor:
    del bias, max_small_m
    out_dtype = torch.float32 if out_fp32 else torch.bfloat16
    return torch.empty((x.shape[0], weight.shape[0]), dtype=out_dtype, device=weight.device)


def _sm121_bf16_dual_gemv_dispatch(
    x: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    out0_fp32: bool,
    max_small_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = int(x.shape[0]), int(x.shape[1])
    n0, n1 = int(w0.shape[0]), int(w1.shape[0])
    dt0 = torch.float32 if out0_fp32 else torch.bfloat16
    if m == 0:
        return (
            torch.empty((0, n0), dtype=dt0, device=w0.device),
            torch.empty((0, n1), dtype=torch.bfloat16, device=w1.device),
        )
    eff_max_m = sm121_bf16_effective_max_m(k, 0, max_small_m)
    if (
        1 <= m <= eff_max_m
        and 128 <= k <= _BF16_SMALL_M_MAX_K
        and (k % 128) == 0
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and w0.is_cuda
        and w1.is_cuda
        and w0.dtype == torch.bfloat16
        and w1.dtype == torch.bfloat16
        and w0.is_contiguous()
        and w1.is_contiguous()
        and hasattr(torch.ops.m5nano_sm121, "bf16_dual_gemv")
    ):
        out0 = torch.empty((m, n0), dtype=dt0, device=w0.device)
        out1 = torch.empty((m, n1), dtype=torch.bfloat16, device=w1.device)
        torch.ops.m5nano_sm121.bf16_dual_gemv(x, w0, w1, out0, out1)
        return out0, out1

    x_c = x if x.is_contiguous() else x.contiguous()
    if out0_fp32:
        out0 = (
            torch.mm(x_c, w0.t(), out_dtype=torch.float32)
            if x_c.is_cuda
            else torch.mm(x_c.float(), w0.float().t())
        )
    else:
        out0 = torch.mm(x_c, w0.t())
    out1 = torch.mm(x_c, w1.t())
    return out0, out1


def _sm121_bf16_dual_gemv_dispatch_fake(
    x: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    out0_fp32: bool,
    max_small_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del max_small_m
    dt0 = torch.float32 if out0_fp32 else torch.bfloat16
    return (
        torch.empty((x.shape[0], w0.shape[0]), dtype=dt0, device=w0.device),
        torch.empty((x.shape[0], w1.shape[0]), dtype=torch.bfloat16, device=w1.device),
    )


def _sm121_bf16_rmsnorm_gemv_dispatch(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    max_small_m: int,
) -> torch.Tensor:
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    if m == 0:
        return torch.empty((0, n), dtype=torch.bfloat16, device=weight.device)
    eff_max_m = sm121_bf16_effective_max_m(k, 1, max_small_m)
    if (
        1 <= m <= eff_max_m
        and 128 <= k <= _BF16_SMALL_M_MAX_K
        and (k % 128) == 0
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and norm_weight.is_cuda
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.is_contiguous()
        and weight.is_cuda
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
    ):
        out = torch.empty((m, n), dtype=torch.bfloat16, device=weight.device)
        torch.ops.m5nano_sm121.bf16_small_m_gemv(
            x, weight, None, norm_weight, None, eps, 0, 1, out
        )
        return out

    x_c = x if x.is_contiguous() else x.contiguous()
    if x_c.is_cuda and hasattr(torch.ops, "_C") and hasattr(torch.ops._C, "rms_norm"):
        normed = torch.empty_like(x_c)
        torch.ops._C.rms_norm(normed, x_c, norm_weight, eps)
    else:
        xf = x_c.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = (xf * rstd * norm_weight.float()).to(x_c.dtype)
    return torch.mm(normed, weight.t())


def _sm121_bf16_rmsnorm_gemv_dispatch_fake(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    max_small_m: int,
) -> torch.Tensor:
    del norm_weight, eps, max_small_m
    return torch.empty(
        (x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=weight.device
    )


direct_register_custom_op(
    op_name="sm121_bf16_gemv_dispatch",
    op_func=_sm121_bf16_gemv_dispatch,
    fake_impl=_sm121_bf16_gemv_dispatch_fake,
)

direct_register_custom_op(
    op_name="sm121_bf16_dual_gemv_dispatch",
    op_func=_sm121_bf16_dual_gemv_dispatch,
    fake_impl=_sm121_bf16_dual_gemv_dispatch_fake,
)

direct_register_custom_op(
    op_name="sm121_bf16_rmsnorm_gemv_dispatch",
    op_func=_sm121_bf16_rmsnorm_gemv_dispatch,
    fake_impl=_sm121_bf16_rmsnorm_gemv_dispatch_fake,
)


def _sm121_bf16_gemv_into_packed(
    packed_buf: torch.Tensor,
    col_offset: int,
    num_cols: int,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    max_small_m: int,
) -> None:
    m, k = int(x.shape[0]), int(x.shape[1])
    if m == 0 or num_cols == 0:
        return
    out_view = packed_buf.narrow(1, col_offset, num_cols)
    eff_max_m = sm121_bf16_effective_max_m(k, 0, max_small_m)
    if (
        1 <= m <= eff_max_m
        and 128 <= k <= _BF16_SMALL_M_MAX_K
        and (k % 128) == 0
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and weight.is_cuda
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and out_view.is_cuda
        and out_view.dtype == torch.bfloat16
        and out_view.stride(1) == 1
        and ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "bf16_small_m_gemv")
        and (
            bias is None
            or (
                bias.is_cuda
                and bias.dtype == torch.bfloat16
                and bias.is_contiguous()
                and bias.numel() == num_cols
            )
        )
    ):
        torch.ops.m5nano_sm121.bf16_small_m_gemv(
            x, weight, bias, None, None, 0.0, 0, 0, out_view
        )
        return

    x_c = x if x.is_contiguous() else x.contiguous()
    if bias is None and out_view.stride(1) == 1:
        torch.mm(x_c, weight.t(), out=out_view)
    else:
        out_view.copy_(F.linear(x_c, weight, bias))


def _sm121_bf16_gemv_into_packed_fake(
    packed_buf: torch.Tensor,
    col_offset: int,
    num_cols: int,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    max_small_m: int,
) -> None:
    del packed_buf, col_offset, num_cols, x, weight, bias, max_small_m
    return None


def _sm121_strided_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    m, d = int(x.shape[0]), int(x.shape[1])
    out = torch.empty((m, d), dtype=x.dtype, device=x.device)
    if m == 0 or d == 0:
        return out
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and weight.is_cuda
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "strided_rmsnorm_bf16")
    ):
        torch.ops.m5nano_sm121.strided_rmsnorm_bf16(out, x, weight, eps)
        return out
    x_c = x if x.is_contiguous() else x.contiguous()
    if x_c.is_cuda and hasattr(torch.ops, "_C") and hasattr(torch.ops._C, "rms_norm"):
        torch.ops._C.rms_norm(out, x_c, weight, eps)
        return out
    xf = x_c.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out.copy_((xf * rstd * weight.float()).to(x.dtype))
    return out


def _sm121_strided_rmsnorm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    del weight, eps
    return torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)


def _sm121_strided_add_rmsnorm_from_packed(
    packed_buf: torch.Tensor,
    col_offset: int,
    num_cols: int,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    m = int(packed_buf.shape[0])
    out = torch.empty((m, num_cols), dtype=packed_buf.dtype, device=packed_buf.device)
    if m == 0 or num_cols == 0:
        return out
    x_view = packed_buf.narrow(1, col_offset, num_cols)
    if (
        x_view.is_cuda
        and x_view.dtype == torch.bfloat16
        and x_view.stride(1) == 1
        and residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.stride(1) == 1
        and weight.is_cuda
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "strided_fused_add_rmsnorm_bf16")
    ):
        torch.ops.m5nano_sm121.strided_fused_add_rmsnorm_bf16(
            out, x_view, residual, weight, eps
        )
        return out
    z = (x_view.float() + residual.float()).to(residual.dtype)
    residual.copy_(z)
    zf = z.float()
    rstd = torch.rsqrt(zf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out.copy_((zf * rstd * weight.float()).to(packed_buf.dtype))
    return out


def _sm121_strided_add_rmsnorm_from_packed_fake(
    packed_buf: torch.Tensor,
    col_offset: int,
    num_cols: int,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    del col_offset, residual, weight, eps
    return torch.empty(
        (packed_buf.shape[0], num_cols),
        dtype=packed_buf.dtype,
        device=packed_buf.device,
    )


direct_register_custom_op(
    op_name="sm121_bf16_gemv_into_packed",
    op_func=_sm121_bf16_gemv_into_packed,
    mutates_args=["packed_buf"],
    fake_impl=_sm121_bf16_gemv_into_packed_fake,
)

direct_register_custom_op(
    op_name="sm121_strided_rmsnorm",
    op_func=_sm121_strided_rmsnorm,
    fake_impl=_sm121_strided_rmsnorm_fake,
)

direct_register_custom_op(
    op_name="sm121_strided_add_rmsnorm_from_packed",
    op_func=_sm121_strided_add_rmsnorm_from_packed,
    mutates_args=["residual"],
    fake_impl=_sm121_strided_add_rmsnorm_from_packed_fake,
)


def spark_stoch_mtp_draft_enabled() -> bool:
    return os.environ.get("SPARK_M5_STOCH_MTP_DRAFT", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def spark_safeprefix_topp_enabled() -> bool:
    return os.environ.get("SPARK_M5_SAFE_PREFIX_TOPP", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def spark_safeprefix_sync_tier2_enabled() -> bool:
    return os.environ.get("SPARK_M5_SAFE_PREFIX_SYNC_TIER2", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def sm121_vocab_embed_masked_bf16(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    dst: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
    valid_rows: int | None = None,
) -> torch.Tensor:
    """Single-launch masked vocab embedding into ``dst`` (zeros non-owned & pad rows)."""
    v_rows = int(input_ids.shape[0]) if valid_rows is None else int(valid_rows)
    if (
        ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "vocab_embed_masked_bf16")
        and input_ids.is_cuda
        and weight.dtype == torch.bfloat16
        and dst.dtype == torch.bfloat16
        and (weight.shape[1] & 7) == 0
    ):
        ids_1d = input_ids.reshape(-1)
        if not ids_1d.is_contiguous():
            ids_1d = ids_1d.contiguous()
        torch.ops.m5nano_sm121.vocab_embed_masked_bf16(
            ids_1d, weight, dst, int(vocab_start), int(vocab_end), v_rows
        )
        return dst

    out_rows = int(dst.shape[0])
    if v_rows <= 0:
        dst.zero_()
        return dst
    ids = input_ids.reshape(-1)[:v_rows]
    mask = (ids < int(vocab_start)) | (ids >= int(vocab_end))
    local_ids = (ids - int(vocab_start)).masked_fill(mask, 0)
    emb = F.embedding(local_ids, weight)
    emb.masked_fill_(mask.unsqueeze(-1), 0)
    dst[:v_rows].copy_(emb)
    if v_rows < out_rows:
        dst[v_rows:].zero_()
    return dst


def sm121_tp2_rank_order_sum_bf16(
    src0: torch.Tensor,
    src1: torch.Tensor,
    dst: torch.Tensor | None = None,
    *,
    repeat_streams: int = 1,
) -> torch.Tensor:
    """Single-launch strict rank-order FP32 sum ``bf16(float(src0) + float(src1))``."""
    if repeat_streams not in (1, 3):
        raise ValueError(f"repeat_streams must be 1 or 3, got {repeat_streams}")
    rows, cols = int(src0.shape[0]), int(src0.shape[1])
    if dst is None:
        dst = torch.empty(
            (rows, cols * repeat_streams), dtype=torch.bfloat16, device=src0.device
        )
    if (
        ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "tp2_rank_order_sum_bf16")
        and src0.is_cuda
        and src1.is_cuda
        and dst.is_cuda
        and src0.dtype == torch.bfloat16
        and src1.dtype == torch.bfloat16
        and dst.dtype == torch.bfloat16
        and src0.dim() == 2
        and src1.dim() == 2
        and dst.dim() == 2
        and src0.stride(1) == 1
        and src1.stride(1) == 1
        and dst.stride(1) == 1
    ):
        torch.ops.m5nano_sm121.tp2_rank_order_sum_bf16(
            src0, src1, dst, int(repeat_streams)
        )
        return dst

    summed = (src0.to(torch.float32) + src1.to(torch.float32)).to(torch.bfloat16)
    if repeat_streams == 1:
        dst.copy_(summed)
    else:
        dst[:, :cols].copy_(summed)
        dst[:, cols : 2 * cols].copy_(summed)
        dst[:, 2 * cols : 3 * cols].copy_(summed)
    return dst

def spark_moe_tma_prefill_enabled() -> bool:
    return os.environ.get("SPARK_M5_MOE_TMA_PREFILL", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def spark_prefill_banded_moe_rs_enabled() -> bool:
    return os.environ.get("SPARK_M5_PREFILL_BANDED_MOE_RS", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def spark_native_kv_fp8_write_enabled() -> bool:
    return os.environ.get("SPARK_M5_NATIVE_KV_FP8_WRITE", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def spark_moe_relu2_sparse_w2_enabled() -> bool:
    """Return True when Wave 5D ReLU^2-sparse column-major MoE W2 (`w2_col`) is enabled."""
    val = os.environ.get("SPARK_M5_MOE_RELU2_SPARSE_W2", "1").strip().lower()
    return val not in ("0", "off", "false", "no")


def sm121_moe_banded_prep_w1(
    hidden_states: torch.Tensor,
    a1q_scale: torch.Tensor | None,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    clamp_scale: float,
) -> bool:
    """Run Wave 5B TMA 128x256 MoE prep + W1 on ``main_stream``, staging 3-band W2."""
    if not (
        spark_moe_tma_prefill_enabled()
        and spark_prefill_banded_moe_rs_enabled()
        and ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "moe_mxfp4_banded_prep_w1")
        and hasattr(torch.ops.m5nano_sm121, "moe_mxfp4_banded_w2")
        and hidden_states.is_cuda
        and not torch.cuda.is_current_stream_capturing()
        and not torch.compiler.is_compiling()
    ):
        return False
    if (
        hidden_states.dim() != 2
        or int(hidden_states.shape[0]) < 512
        or int(hidden_states.shape[1]) != 768
        or w1.dim() != 3
        or (int(w1.shape[1]) % 256) != 0
    ):
        return False
    hs = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    tw = (
        topk_weights
        if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(torch.float32).contiguous()
    )
    ti = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
    if ti.dtype not in (torch.int32, torch.int64):
        ti = ti.to(torch.int32)
    return bool(
        torch.ops.m5nano_sm121.moe_mxfp4_banded_prep_w1(
            hs, a1q_scale, w1, w1_scale, w2, tw, ti, float(clamp_scale)
        )
    )


def sm121_moe_banded_w2(
    own_band: torch.Tensor,
    peer_band: torch.Tensor,
    w2_scale: torch.Tensor,
    band_idx: int,
    own_start: int,
    own_end: int,
    peer_start: int,
    peer_end: int,
) -> None:
    """Execute one 256-col L2-resident FP32 ticket-combined W2 band into ``(own, peer)``."""
    torch.ops.m5nano_sm121.moe_mxfp4_banded_w2(
        own_band,
        peer_band,
        w2_scale,
        int(band_idx),
        int(own_start),
        int(own_end),
        int(peer_start),
        int(peer_end),
    )


def sm121_tp2_3band_sum_rmsnorm_bf16(
    s0_bands: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    s1_bands: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    norm_weight: torch.Tensor,
    eps: float,
    dst: torch.Tensor | None = None,
) -> torch.Tensor:
    """1-launch strict rank-order BF16 sum across 3x256 bands + exact RMSNorm(768)."""
    rows = int(s0_bands[0].shape[0])
    if dst is None:
        dst = torch.empty((rows, 768), dtype=torch.bfloat16, device=norm_weight.device)
    if rows == 0:
        return dst
    if (
        ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "tp2_3band_sum_rmsnorm_bf16")
        and dst.is_cuda
        and dst.dtype == torch.bfloat16
        and dst.dim() == 2
        and int(dst.shape[1]) == 768
        and dst.stride(1) == 1
        and norm_weight.is_cuda
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.is_contiguous()
        and norm_weight.numel() == 768
        and all(
            b.is_cuda
            and b.dtype == torch.bfloat16
            and b.dim() == 2
            and int(b.shape[0]) == rows
            and int(b.shape[1]) == 256
            and b.stride(1) == 1
            for b in (*s0_bands, *s1_bands)
        )
    ):
        torch.ops.m5nano_sm121.tp2_3band_sum_rmsnorm_bf16(
            s0_bands[0],
            s0_bands[1],
            s0_bands[2],
            s1_bands[0],
            s1_bands[1],
            s1_bands[2],
            norm_weight,
            dst,
            float(eps),
        )
        return dst

    summed = torch.empty((rows, 768), dtype=torch.bfloat16, device=norm_weight.device)
    for b_idx in range(3):
        c0 = b_idx * 256
        summed[:, c0 : c0 + 256].copy_(
            (s0_bands[b_idx].to(torch.float32) + s1_bands[b_idx].to(torch.float32)).to(
                torch.bfloat16
            )
        )
    if (
        summed.is_cuda
        and dst.is_contiguous()
        and hasattr(torch.ops, "_C")
        and hasattr(torch.ops._C, "rms_norm")
    ):
        torch.ops._C.rms_norm(dst, summed, norm_weight, float(eps))
        return dst
    xf = summed.to(torch.float32)
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    dst.copy_((xf * rstd * norm_weight.to(torch.float32)).to(torch.bfloat16))
    return dst


def sm121_write_fp8_kv_rows(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> bool:
    """Dispatch 4-warp/token SM121 native 528-byte ``fp8_ds_mla`` KV cache writer."""
    if not (
        spark_native_kv_fp8_write_enabled()
        and ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "write_fp8_kv_rows")
        and key.is_cuda
        and value.is_cuda
        and cache.is_cuda
        and slot_mapping.is_cuda
        and key.dtype in (torch.bfloat16, torch.float16)
        and key.dtype == value.dtype
        and cache.dtype == torch.uint8
        and cache.dim() == 3
        and slot_mapping.dim() == 1
        and slot_mapping.dtype in (torch.int32, torch.int64)
    ):
        return False
    sm = slot_mapping if slot_mapping.is_contiguous() else slot_mapping.contiguous()
    torch.ops.m5nano_sm121.write_fp8_kv_rows(
        key, value, cache, sm, float(scale_floor)
    )
    return True


def spark_fuse_gdp_onorm_prefill_enabled() -> bool:
    return os.environ.get("SPARK_M5_FUSE_GDP_ONORM_PREFILL", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def spark_fuse_clamped_relu2_mxfp8_enabled() -> bool:
    return os.environ.get("SPARK_M5_FUSE_CLAMPED_RELU2_MXFP8", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def spark_prefill_moe_peer_first_mixer_enabled() -> bool:
    return os.environ.get("SPARK_M5_PREFILL_MOE_PEER_FIRST_MIXER", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def spark_prefill_zerocopy_p2p_tx_enabled() -> bool:
    return os.environ.get("SPARK_M5_PREFILL_ZEROCOPY_P2P_TX", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def spark_fuse_mtp_dual_norm_cat_enabled() -> bool:
    return os.environ.get("SPARK_M5_FUSE_MTP_DUAL_NORM_CAT", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def sm121_gdp_rmsnorm_gated_mxfp8(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
    norm_before_gate: bool = False,
    *,
    quantize: bool = False,
) -> torch.Tensor | QuantizedActivation | None:
    """Zero-SMEM fused strided GDP gated-RMSNorm (+ optional F8_128x4 MXFP8 quant)."""
    if not (
        spark_fuse_gdp_onorm_prefill_enabled()
        and ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "gdp_rmsnorm_gated_mxfp8")
        and x.is_cuda
        and gate.is_cuda
        and weight.is_cuda
        and x.dim() == 2
        and gate.dim() == 2
        and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and x.stride(1) == 1
        and gate.stride(1) == 1
    ):
        return None
    cols = int(x.shape[1])
    gs = int(group_size)
    if (
        int(gate.shape[1]) != cols
        or cols < 128
        or (cols % 128) != 0
        or int(weight.numel()) != cols
        or gs not in (64, 128)
    ):
        return None
    rows = x.shape[0]

    if quantize:
        num_scales = ((rows + 127) // 128) * 128 * (cols // 32)
        out_fp8 = x.new_empty((rows, cols), dtype=torch.float8_e4m3fn)
        out_scale = x.new_empty((num_scales,), dtype=torch.uint8)
        torch.ops.m5nano_sm121.gdp_rmsnorm_gated_mxfp8(
            x,
            gate,
            weight,
            None,
            out_fp8,
            out_scale,
            float(eps),
            gs,
            bool(norm_before_gate),
            True,
        )
        return QuantizedActivation(
            data=out_fp8,
            scale=out_scale,
            orig_dtype=torch.bfloat16,
            orig_shape=(rows, cols),
            quant_key=kMxfp8Dynamic,
        )

    out_bf16 = x.new_empty((rows, cols), dtype=torch.bfloat16)
    torch.ops.m5nano_sm121.gdp_rmsnorm_gated_mxfp8(
        x,
        gate,
        weight,
        out_bf16,
        None,
        None,
        float(eps),
        gs,
        bool(norm_before_gate),
        False,
    )
    return out_bf16


def sm121_clamped_relu2_mxfp8(
    x: torch.Tensor,
    clamp_scale: float,
) -> QuantizedActivation | None:
    """Zero-SMEM fused FFN ``clamped_relu2`` + F8_128x4 swizzled MXFP8 quantize."""
    if not (
        spark_fuse_clamped_relu2_mxfp8_enabled()
        and ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "clamped_relu2_mxfp8")
        and x.is_cuda
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and float(clamp_scale) > 0.0
    ):
        return None
    cols = int(x.shape[1])
    if cols < 128 or (cols % 128) != 0:
        return None
    rows = x.shape[0]
    num_scales = ((rows + 127) // 128) * 128 * (cols // 32)
    out_fp8 = x.new_empty((rows, cols), dtype=torch.float8_e4m3fn)
    out_scale = x.new_empty((num_scales,), dtype=torch.uint8)
    torch.ops.m5nano_sm121.clamped_relu2_mxfp8(
        x, out_fp8, out_scale, float(clamp_scale)
    )
    return QuantizedActivation(
        data=out_fp8,
        scale=out_scale,
        orig_dtype=torch.bfloat16,
        orig_shape=(rows, cols),
        quant_key=kMxfp8Dynamic,
    )


def sm121_mtp_dual_rmsnorm_cat_mxfp8(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    norm_e_weight: torch.Tensor | None,
    norm_h_weight: torch.Tensor | None,
    eps: float,
    *,
    quantize: bool = False,
) -> torch.Tensor | QuantizedActivation | None:
    """Fused TP=1 MTP ``[norm_e(inputs_embeds), norm_h(hidden_states)]`` (+ MXFP8 quant)."""
    if not (
        spark_fuse_mtp_dual_norm_cat_enabled()
        and ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "mtp_dual_rmsnorm_cat_mxfp8")
        and inputs_embeds.is_cuda
        and hidden_states.is_cuda
        and inputs_embeds.dim() == 2
        and hidden_states.dim() == 2
        and inputs_embeds.dtype == torch.bfloat16
        and hidden_states.dtype == torch.bfloat16
        and inputs_embeds.stride(1) == 1
        and hidden_states.stride(1) == 1
    ):
        return None
    half_cols = int(inputs_embeds.shape[1])
    out_cols = half_cols * 2
    if (
        int(hidden_states.shape[1]) != half_cols
        or half_cols < 64
        or (half_cols % 64) != 0
        or (out_cols % 128) != 0
    ):
        return None
    has_e = norm_e_weight is not None
    has_h = norm_h_weight is not None
    if has_e != has_h:
        return None
    if has_e:
        assert norm_e_weight is not None and norm_h_weight is not None
        if not (
            norm_e_weight.is_cuda
            and norm_h_weight.is_cuda
            and norm_e_weight.is_contiguous()
            and norm_h_weight.is_contiguous()
            and norm_e_weight.dtype == torch.bfloat16
            and norm_h_weight.dtype == torch.bfloat16
            and int(norm_e_weight.numel()) == half_cols
            and int(norm_h_weight.numel()) == half_cols
        ):
            return None

    rows = inputs_embeds.shape[0]
    if quantize:
        num_scales = ((rows + 127) // 128) * 128 * (out_cols // 32)
        out_fp8 = inputs_embeds.new_empty((rows, out_cols), dtype=torch.float8_e4m3fn)
        out_scale = inputs_embeds.new_empty((num_scales,), dtype=torch.uint8)
        torch.ops.m5nano_sm121.mtp_dual_rmsnorm_cat_mxfp8(
            inputs_embeds,
            hidden_states,
            norm_e_weight,
            norm_h_weight,
            None,
            out_fp8,
            out_scale,
            float(eps),
            True,
        )
        return QuantizedActivation(
            data=out_fp8,
            scale=out_scale,
            orig_dtype=torch.bfloat16,
            orig_shape=(rows, out_cols),
            quant_key=kMxfp8Dynamic,
        )

    out_bf16 = inputs_embeds.new_empty((rows, out_cols), dtype=torch.bfloat16)
    torch.ops.m5nano_sm121.mtp_dual_rmsnorm_cat_mxfp8(
        inputs_embeds,
        hidden_states,
        norm_e_weight,
        norm_h_weight,
        out_bf16,
        None,
        None,
        float(eps),
        False,
    )
    return out_bf16


def spark_mxfp8_gemv_w8a16_enabled() -> bool:
    return os.environ.get("SPARK_M5_MXFP8_GEMV_W8A16", "1") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def spark_fast_fp8_lmhead_enabled() -> bool:
    return os.environ.get("SPARK_M5_FAST_FP8_LMHEAD", "0") not in (
        "0",
        "false",
        "False",
        "off",
        "OFF",
    )


def sm121_mxfp8_effective_max_m(k: int, norm_mode: int, max_small_m: int) -> int:
    if max_small_m <= 0 or k <= 0:
        return 0
    extra = 64 if norm_mode == 1 else 0
    if 16 * 2 * k + extra <= 49152:
        narrow_cap = int(os.environ.get("SPARK_M5_SMALL_M_MXFP8_NARROW_MAX_M", "16"))
        return max(0, min(max(max_small_m, narrow_cap), 16))
    return max(0, min(max_small_m, 8))


def _sm121_bf16_mxfp8_dual_gemv_dispatch(
    x_bf16: torch.Tensor,
    q_fp8: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    w0_bf16: torch.Tensor,
    w1_fp8: torch.Tensor,
    w1_scale: torch.Tensor,
    out0_fp32: bool,
    max_small_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        _sm121_mxfp8_linear_dispatch,
    )

    m, k = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    n0, n1 = int(w0_bf16.shape[0]), int(w1_fp8.shape[0])
    dt0 = torch.float32 if out0_fp32 else torch.bfloat16
    if m == 0:
        return (
            torch.empty((0, n0), dtype=dt0, device=w0_bf16.device),
            torch.empty((0, n1), dtype=torch.bfloat16, device=w1_fp8.device),
        )
    eff_max_m = sm121_mxfp8_effective_max_m(k, 0, max_small_m)
    pad_n1 = ((n1 + 127) // 128) * 128
    if (
        1 <= m <= eff_max_m
        and 128 <= k <= _BF16_SMALL_M_MAX_K
        and (k % 128) == 0
        and spark_mxfp8_gemv_w8a16_enabled()
        and x_bf16.is_cuda
        and x_bf16.dtype == torch.bfloat16
        and x_bf16.stride(1) == 1
        and w0_bf16.is_cuda
        and w0_bf16.dtype == torch.bfloat16
        and w0_bf16.is_contiguous()
        and w1_fp8.is_cuda
        and w1_fp8.is_contiguous()
        and w1_scale.is_cuda
        and w1_scale.is_contiguous()
        and w1_scale.dtype == torch.uint8
        and w1_scale.numel() >= pad_n1 * (k // 32)
        and ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "bf16_mxfp8_dual_gemv")
    ):
        out0 = torch.empty((m, n0), dtype=dt0, device=w0_bf16.device)
        out1 = torch.empty((m, n1), dtype=torch.bfloat16, device=w1_fp8.device)
        torch.ops.m5nano_sm121.bf16_mxfp8_dual_gemv(
            x_bf16, w0_bf16, w1_fp8, w1_scale, out0, out1
        )
        return out0, out1

    out0 = _sm121_bf16_gemv_dispatch(x_bf16, w0_bf16, None, out0_fp32, max_small_m)
    out1 = _sm121_mxfp8_linear_dispatch(
        x_bf16, q_fp8, q_scale, w1_fp8, w1_scale, None, max_small_m
    )
    return out0, out1


def _sm121_bf16_mxfp8_dual_gemv_dispatch_fake(
    x_bf16: torch.Tensor,
    q_fp8: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    w0_bf16: torch.Tensor,
    w1_fp8: torch.Tensor,
    w1_scale: torch.Tensor,
    out0_fp32: bool,
    max_small_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del q_fp8, q_scale, w1_scale, max_small_m
    dt0 = torch.float32 if out0_fp32 else torch.bfloat16
    return (
        torch.empty((x_bf16.shape[0], w0_bf16.shape[0]), dtype=dt0, device=w0_bf16.device),
        torch.empty((x_bf16.shape[0], w1_fp8.shape[0]), dtype=torch.bfloat16, device=w1_fp8.device),
    )


def _sm121_mxfp8_rmsnorm_gemv_dispatch(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    eps: float,
    max_small_m: int,
) -> torch.Tensor:
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        _sm121_mxfp8_linear_dispatch,
    )

    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    if m == 0:
        return torch.empty((0, n), dtype=torch.bfloat16, device=weight.device)
    eff_max_m = sm121_mxfp8_effective_max_m(k, 1, max_small_m)
    pad_n = ((n + 127) // 128) * 128
    if (
        1 <= m <= eff_max_m
        and 128 <= k <= _BF16_SMALL_M_MAX_K
        and (k % 128) == 0
        and spark_mxfp8_gemv_w8a16_enabled()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and norm_weight.is_cuda
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.is_contiguous()
        and weight.is_cuda
        and weight.is_contiguous()
        and weight_scale.is_cuda
        and weight_scale.is_contiguous()
        and weight_scale.dtype == torch.uint8
        and weight_scale.numel() >= pad_n * (k // 32)
        and ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "mxfp8_w8a16_small_m_gemv")
    ):
        out = torch.empty((m, n), dtype=torch.bfloat16, device=weight.device)
        torch.ops.m5nano_sm121.mxfp8_w8a16_small_m_gemv(
            x, weight, weight_scale, None, None, norm_weight, None, float(eps), 0, 1, out
        )
        return out

    if x.is_cuda and x.stride(1) == 1 and not x.is_contiguous():
        normed = _sm121_strided_rmsnorm(x, norm_weight, float(eps))
    else:
        x_c = x if x.is_contiguous() else x.contiguous()
        if x_c.is_cuda and hasattr(torch.ops, "_C") and hasattr(torch.ops._C, "rms_norm"):
            normed = torch.empty_like(x_c)
            torch.ops._C.rms_norm(normed, x_c, norm_weight, float(eps))
        else:
            xf = x_c.float()
            rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
            normed = (xf * rstd * norm_weight.float()).to(x_c.dtype)
    return _sm121_mxfp8_linear_dispatch(normed, None, None, weight, weight_scale, None, 0)


def _sm121_mxfp8_rmsnorm_gemv_dispatch_fake(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    eps: float,
    max_small_m: int,
) -> torch.Tensor:
    del norm_weight, weight_scale, eps, max_small_m
    return torch.empty(
        (x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=weight.device
    )


direct_register_custom_op(
    op_name="sm121_bf16_mxfp8_dual_gemv_dispatch",
    op_func=_sm121_bf16_mxfp8_dual_gemv_dispatch,
    fake_impl=_sm121_bf16_mxfp8_dual_gemv_dispatch_fake,
)

direct_register_custom_op(
    op_name="sm121_mxfp8_rmsnorm_gemv_dispatch",
    op_func=_sm121_mxfp8_rmsnorm_gemv_dispatch,
    fake_impl=_sm121_mxfp8_rmsnorm_gemv_dispatch_fake,
)
