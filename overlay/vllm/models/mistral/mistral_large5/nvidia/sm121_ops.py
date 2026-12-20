# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM121 (DGX Spark GB10, sm_121a) native CUDA custom op loader and wrappers."""

import os
from pathlib import Path

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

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

    logger.info("Loaded SM121 native CUDA ops from %s", so_path)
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
