# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral's Gated DeltaProduct (GDP) layer with native SM121 decode & prefill kernels."""

import os
from dataclasses import replace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, CUDAGraphMode, VllmConfig
from vllm.config.model import ModelDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
    is_available as is_ll_bf16_gemm_available,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.mistral.mistral_large5.nvidia.gdp_decode_prep import (
    MAX_NUM_LOGITS,
    gdn_decode_prep,
    get_gdn_decode_prep_semaphores,
)
from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import ensure_sm121_ops_loaded
from vllm.models.mistral.mistral_large5.nvidia.ytree import get_ml5_ytree_ctrl
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
    sm121_bf16_effective_max_m,
    sm121_bf16_small_m_max_tokens,
)
from vllm.models.mistral.mistral_large5.nvidia.sp_residual import (
    _active_sp,
    call_row_parallel,
)
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import (
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
)
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
    _LAYER_NORM_FWD_KERNEL,
)
from vllm.third_party.flash_linear_attention.ops.utils import tensor_cache
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

logger = init_logger(__name__)


@triton.jit
def _store_gdp_conv_checkpoints_kernel(
    x_ptr,
    conv_state_ptr,
    query_start_loc_ptr,
    checkpoint_offsets_ptr,
    checkpoint_state_indices_ptr,
    checkpoint_query_indices_ptr,
    x_stride_0: tl.constexpr,
    x_stride_1: tl.constexpr,
    state_stride_0,
    state_stride_1,
    state_stride_2,
    STATE_LEN: tl.constexpr,
    WIDTH: tl.constexpr,
    NULL_STATE_IDX: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_QUERY_INDICES: tl.constexpr,
):
    ckpt_idx = tl.program_id(0).to(tl.int64)
    cols = (tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)
    state_idx = tl.load(checkpoint_state_indices_ptr + ckpt_idx).to(tl.int64)
    ckpt_offset = tl.load(checkpoint_offsets_ptr + ckpt_idx).to(tl.int64)
    valid = (
        (cols < WIDTH * STATE_LEN)
        & (state_idx != NULL_STATE_IDX)
        & (ckpt_offset >= STATE_LEN)
    )
    width_idx = cols // STATE_LEN
    history_idx = cols % STATE_LEN
    query_idx = (
        tl.load(checkpoint_query_indices_ptr + ckpt_idx).to(tl.int64)
        if HAS_QUERY_INDICES
        else ckpt_idx
    )
    ckpt_end = tl.load(query_start_loc_ptr + query_idx).to(tl.int64) + ckpt_offset
    tok_idx = ckpt_end - STATE_LEN + history_idx
    vals = tl.load(
        x_ptr + tok_idx * x_stride_0 + width_idx * x_stride_1,
        mask=valid,
        other=0.0,
    )
    tl.store(
        conv_state_ptr
        + state_idx * state_stride_0
        + width_idx * state_stride_1
        + history_idx * state_stride_2,
        vals,
        mask=valid,
    )

LL_BF16_DISPATCH_MAX_TOKENS = 32


def _expand_householder_updates(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens, _, num_householder, _ = k.shape
    expanded_q = q.new_zeros(num_tokens, num_householder, *q.shape[1:])
    expanded_q[:, -1] = q
    expanded_g = g.new_zeros(num_tokens, num_householder, g.shape[1])
    expanded_g[:, 0] = g
    return (
        expanded_q.flatten(0, 1).unsqueeze(0),
        k.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        v.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        expanded_g.flatten(0, 1).unsqueeze(0),
        beta.transpose(1, 2).flatten(0, 1).unsqueeze(0),
    )


@tensor_cache
def _householder_step_offsets(
    cu_seqlens: torch.Tensor, num_householder: int
) -> torch.Tensor:
    return cu_seqlens * num_householder


def gated_delta_net_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_householder = k.shape[2]
    q, k, v, g, beta = _expand_householder_updates(q, k, v, g, beta)
    output, final_state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=_householder_step_offsets(cu_seqlens, num_householder),
        use_qk_l2norm_in_kernel=True,
    )
    assert final_state is not None, "GDN kernel did not return its final state"
    return output[0].unflatten(0, (-1, num_householder))[:, -1], final_state


def gated_delta_net_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    num_householder = k.shape[2]
    q, k, v, g, beta = _expand_householder_updates(q, k, v, g, beta)
    output, _ = fused_recurrent_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=ssm_state,
        inplace_final_state=True,
        cu_seqlens=query_start_loc * num_householder,
        ssm_state_indices=state_indices.repeat_interleave(num_householder, dim=1),
        num_accepted_tokens=(
            None
            if num_accepted_tokens is None
            else num_accepted_tokens * num_householder
        ),
        use_qk_l2norm_in_kernel=True,
    )
    return output[0].unflatten(0, (-1, num_householder))[:, -1]


def cake_window_slots(
    state_indices: torch.Tensor, num_accepted_tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cake's snapshot slots and read slots of [windows, width] `state_indices`."""
    snapshot_slots = state_indices.to(torch.int32).masked_fill(
        state_indices == NULL_BLOCK_ID, -1
    )
    last_accepted = (
        (num_accepted_tokens.long()[:, None] - 1)
        .clamp_(0, max(0, snapshot_slots.shape[1] - 1))
    )
    return snapshot_slots, snapshot_slots.gather(1, last_accepted)[:, 0]


_GroupWindowSlots = tuple[
    torch.Tensor, torch.Tensor, int, tuple[torch.Tensor, torch.Tensor]
]
_WINDOW_SLOTS: tuple[object, list[_GroupWindowSlots]] | None = None
_GroupNonSpecSlots = tuple[torch.Tensor, int, torch.Tensor]
_NON_SPEC_READ_SLOTS: tuple[object, list[_GroupNonSpecSlots]] | None = None


def group_window_slots(
    metadata: GDNAttentionMetadata,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `cake_window_slots` once per KV-cache group per forward."""
    global _WINDOW_SLOTS
    context = get_forward_context()
    if _WINDOW_SLOTS is None or _WINDOW_SLOTS[0] is not context:
        _WINDOW_SLOTS = (context, [])
    group_indices = metadata.spec_state_indices_tensor
    accepted = metadata.num_accepted_tokens
    assert group_indices is not None and accepted is not None
    num_windows = state_indices.shape[0]
    for key_indices, key_accepted, key_windows, slots in _WINDOW_SLOTS[1]:
        if (
            key_indices is group_indices
            and key_accepted is accepted
            and key_windows == num_windows
        ):
            return slots
    slots = cake_window_slots(state_indices, num_accepted_tokens)
    _WINDOW_SLOTS[1].append((group_indices, accepted, num_windows, slots))
    return slots


def group_non_spec_read_slots(
    metadata: GDNAttentionMetadata | None,
    slots_1d: torch.Tensor,
) -> torch.Tensor:
    """Build `max_width == 1` `read_slots` once per KV-cache group per forward."""
    global _NON_SPEC_READ_SLOTS
    num_seqs = int(slots_1d.shape[0])
    group_slots = (
        metadata.non_spec_state_indices_tensor
        if metadata is not None and metadata.non_spec_state_indices_tensor is not None
        else slots_1d
    )
    context = get_forward_context()
    if _NON_SPEC_READ_SLOTS is None or _NON_SPEC_READ_SLOTS[0] is not context:
        _NON_SPEC_READ_SLOTS = (context, [])
    for key_slots, key_seqs, cached in _NON_SPEC_READ_SLOTS[1]:
        if key_slots is group_slots and key_seqs == num_seqs:
            return cached
    s_i32 = slots_1d if slots_1d.dtype == torch.int32 else slots_1d.to(torch.int32)
    read_slots = torch.where(s_i32 == NULL_BLOCK_ID, -1, s_i32)
    _NON_SPEC_READ_SLOTS[1].append((group_slots, num_seqs, read_slots))
    return read_slots


def _zero_copy_beta_updates_4d(
    beta_logits: torch.Tensor, batch: int, width: int
) -> torch.Tensor:
    """Return a zero-copy 4D `[batch, width, J, H]` view for `cake_gdp_mtp`.

    `sm121_cake_gdp_mtp_kernel` indexes `beta_updates` with explicit 4D strides
    `(bet_sb, bet_sw, bet_sj, bet_sh)`, so splitting dim 0 via `unflatten(0, (B, W))`
    before `.transpose(2, 3)` eliminates all 32 per-step `.contiguous()` copy kernels
    even when `beta_logits` is a strided `.split()` view (`stride(0) == 48 > 36`).
    """
    return beta_logits.unflatten(0, (batch, width)).transpose(2, 3)


def gated_delta_net_decode_fp32_state_sm121(
    q: torch.Tensor,
    k_updates: torch.Tensor,
    v_updates: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    decay_lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor | None,
    num_accepted_tokens: torch.Tensor | None,
    output: torch.Tensor,
    window_slots: tuple[torch.Tensor, torch.Tensor] | None = None,
    non_spec_read_slots: torch.Tensor | None = None,
) -> None:
    """Native SM121 register-resident Cake GDP decode / MTP / ragged CopyVerify."""
    num_tokens, num_heads, key_dim = q.shape
    num_householder, value_dim = v_updates.shape[1], v_updates.shape[3]
    batch, max_width = state_indices.shape

    has_lb = decay_lower_bound is not None
    lb_val = float(decay_lower_bound) if has_lb else 0.0

    if max_width == 1 and num_tokens == batch:
        read_slots = (
            non_spec_read_slots
            if non_spec_read_slots is not None
            else torch.where(
                state_indices[:, 0] == NULL_BLOCK_ID,
                -1,
                state_indices[:, 0].to(torch.int32),
            )
        )
        torch.ops.m5nano_sm121.cake_gdp_mtp(
            q.reshape(batch, 1, num_heads, key_dim),
            k_updates.reshape(batch, 1, num_householder, num_heads, key_dim),
            v_updates.reshape(batch, 1, num_householder, num_heads, value_dim),
            ssm_state,
            read_slots,
            a_log,
            decay.reshape(batch, 1, num_heads),
            dt_bias,
            _zero_copy_beta_updates_4d(beta_logits, batch, 1),
            None,
            None,
            output.view(batch, 1, num_heads, value_dim),
            lb_val,
            has_lb,
        )
        return

    if window_slots is not None:
        snapshot_slots, read_slots = window_slots
    else:
        assert num_accepted_tokens is not None, "Windows need their accepted counts"
        snapshot_slots, read_slots = cake_window_slots(
            state_indices, num_accepted_tokens
        )

    ytree_ctrl = get_ml5_ytree_ctrl(q.device) if batch == 1 else None
    if query_start_loc is None and (batch == 1 or num_tokens == batch * max_width):
        width = num_tokens // batch
        if num_tokens == batch * width and width <= max_width:
            torch.ops.m5nano_sm121.cake_gdp_mtp(
                q.reshape(batch, width, num_heads, key_dim),
                k_updates.reshape(batch, width, num_householder, num_heads, key_dim),
                v_updates.reshape(batch, width, num_householder, num_heads, value_dim),
                ssm_state,
                read_slots,
                a_log,
                decay.reshape(batch, width, num_heads),
                dt_bias,
                _zero_copy_beta_updates_4d(beta_logits, batch, width),
                snapshot_slots[:, :width],
                None,
                output.view(batch, width, num_heads, value_dim),
                lb_val,
                has_lb,
                ytree_ctrl,
            )
            return

    # Ragged multi-request speculative/adaptive-verification batch:
    assert query_start_loc is not None, "Ragged GDP windows require query_start_loc"
    qsl_i32 = (
        query_start_loc
        if query_start_loc.dtype == torch.int32 and query_start_loc.is_contiguous()
        else query_start_loc.to(torch.int32).contiguous()
    )
    torch.ops.m5nano_sm121.cake_gdp_mtp(
        q.reshape(1, num_tokens, num_heads, key_dim),
        k_updates.reshape(1, num_tokens, num_householder, num_heads, key_dim),
        v_updates.reshape(1, num_tokens, num_householder, num_heads, value_dim),
        ssm_state,
        read_slots,
        a_log,
        decay.reshape(1, num_tokens, num_heads),
        dt_bias,
        _zero_copy_beta_updates_4d(beta_logits, 1, num_tokens),
        snapshot_slots,
        qsl_i32,
        output.view(1, num_tokens, num_heads, value_dim),
        lb_val,
        has_lb,
        ytree_ctrl,
    )


def compute_log_decay(
    a_log: torch.Tensor,
    decay: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
) -> torch.Tensor:
    log_decay = -a_log.float().exp() * F.softplus(decay.float() + dt_bias)
    if lower_bound is not None:
        log_decay = log_decay.clamp_min(lower_bound)
    return log_decay


class MistralGDPAttention(GatedDeltaNetAttention):
    """Gated DeltaNet with Householder products (Gated DeltaProduct)."""

    def __init__(
        self, *, vllm_config: VllmConfig, prefix: str, reduce_results: bool = True
    ) -> None:
        config = vllm_config.model_config.hf_text_config
        super().__init__(config, vllm_config, prefix)
        self.config = config
        self.num_spec = vllm_config.num_verification_tokens
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.num_householder = config.linear_num_householder
        self.decay_lower_bound = config.linear_decay_lower_bound
        self.max_num_seqs = vllm_config.scheduler_config.max_num_seqs

        tp_size = get_tensor_model_parallel_world_size()
        self.local_k_heads = self.num_k_heads // tp_size
        self.local_v_heads = self.num_v_heads // tp_size
        _, ssm_dtype = self.get_state_dtype()
        self.sm121_native = (
            ensure_sm121_ops_loaded()
            and ssm_dtype == torch.float32
            and self.head_k_dim == 128
            and self.head_v_dim == 64
            and self.num_householder <= 4
            and self.local_k_heads == self.local_v_heads
        )
        self.prefills_in_sm121 = (
            self.sm121_native
            and self.num_householder == 3
            and os.environ.get("SPARK_M5_GDP_PREFILL_FLA", "0") != "1"
        )
        self.cake_windows: set[int] = (
            set(range(1, 2 + self.num_spec)) if self.sm121_native else set()
        )
        self.vllm_config = vllm_config
        self.q_dim = self.num_k_heads * self.head_k_dim
        self.k_dim = self.num_k_heads * self.num_householder * self.head_k_dim
        self.v_dim = self.num_v_heads * self.num_householder * self.head_v_dim
        self.output_dim = self.num_v_heads * self.head_v_dim
        hidden_size = config.hidden_size
        quant_config = vllm_config.quant_config

        self.wqkv_gate = MergedColumnParallelLinear(
            hidden_size,
            [self.q_dim, self.k_dim, self.v_dim, self.output_dim],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wqkv_gate",
        )
        self.w_decay_beta = MergedColumnParallelLinear(
            hidden_size,
            [self.num_v_heads, self.num_v_heads * self.num_householder],
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.w_decay_beta",
        )
        self.ll_bf16_decay_beta = (
            LL_BF16_DISPATCH_MAX_TOKENS > 0
            and not envs.VLLM_BATCH_INVARIANT
            and current_platform.is_cuda()
            and (
                current_platform.is_device_capability((9, 0))
                or current_platform.is_device_capability_family(100)
            )
            and is_ll_bf16_gemm_available()
            and self.w_decay_beta.weight.dtype == torch.bfloat16
            and hidden_size % 8 == 0
        )
        self.verify_glue = os.environ.get(
            "VLLM_MISTRAL_GDN_VERIFY_GLUE", "1" if self.sm121_native else "0"
        ).lower() in ("1", "true")
        self.o_proj = RowParallelLinear(
            self.output_dim,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.conv1d = MergedColumnParallelLinear(
            self.conv_kernel_size,
            [self.q_dim, self.k_dim, self.v_dim],
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.conv1d",
        )
        self.dt_bias = nn.Parameter(
            torch.empty(self.local_v_heads, dtype=torch.float32)
        )
        self.A_log = nn.Parameter(torch.empty(self.local_v_heads, dtype=torch.float32))
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})
        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(0)})
        self.o_norm = RMSNormGated(
            self.output_dim // tp_size,
            eps=config.rms_norm_eps,
            group_size=self.head_v_dim,
            norm_before_gate=False,
            activation="silu",
        )
        self._sm121_onorm_mode: int | None = None
        object.__setattr__(self, "_tp2_full_decay_beta_weight", None)
        set_weight_attrs(
            self.o_norm.weight, {"weight_loader": sharded_weight_loader(0)}
        )

        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self
        if vllm_config.device_config.device.type == "cuda":
            get_gdn_decode_prep_semaphores(vllm_config.device_config.device)
        if vllm_config.kernel_config.enable_jit_warmup:
            self._register_jit_warmup(vllm_config)

    def _register_jit_warmup(self, vllm_config: VllmConfig) -> None:
        _LAYER_NORM_FWD_KERNEL.register_warmup(
            max_num_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
            rows_per_token=self.local_v_heads,
            group_size=self.head_v_dim,
            x_dtype=vllm_config.model_config.dtype,
            weight_dtype=self.o_norm.weight.dtype,
            device=vllm_config.device_config.device,
            norm_before_gate=False,
            is_rms_norm=True,
            activation="silu",
        )

    @classmethod
    def state_shape(
        cls, config: PreTrainedConfig, tp_size: int, num_spec: int
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        value_dim = config.linear_num_value_heads * config.linear_value_head_dim
        conv_dim = key_dim + config.linear_num_householder * (key_dim + value_dim)
        conv_len = config.linear_conv_kernel_dim - 1 + num_spec
        if is_conv_state_dim_first():
            conv_shape = (conv_dim // tp_size, conv_len)
        else:
            conv_shape = (conv_len, conv_dim // tp_size)
        recurrent_shape = (
            config.linear_num_value_heads // tp_size,
            config.linear_value_head_dim,
            config.linear_key_head_dim,
        )
        return conv_shape, recurrent_shape

    @classmethod
    def state_dtype(
        cls, model_dtype: ModelDType | torch.dtype, cache_config: CacheConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        ssm_cache_dtype = cache_config.mamba_ssm_cache_dtype
        conv_dtype, ssm_dtype = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            model_dtype,
            cache_config.mamba_cache_dtype,
            "float32" if ssm_cache_dtype == "auto" else ssm_cache_dtype,
        )
        return conv_dtype, ssm_dtype

    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return self.state_shape(self.config, self.tp_size, self.num_spec)

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return self.state_dtype(self.model_config.dtype, self.cache_config)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        spec = super().get_kv_cache_spec(vllm_config)
        assert isinstance(spec, MambaSpec)
        if (
            self.prefills_in_sm121
            and not vllm_config.use_request_boundary_checkpoints
            and os.environ.get("SPARK_M5_GDP_PACKED_CHECKPOINTS", "1") != "0"
        ):
            max_tokens = max(
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.scheduler_config.max_num_scheduled_tokens or 0,
            )
            capacity = max(2, (max_tokens - 1) // spec.block_size)
            return replace(
                spec,
                num_prefill_checkpoint_blocks=capacity,
                prefill_checkpoint_alignment=16,
            )
        return spec

    def _gates(
        self, decay: torch.Tensor, beta_logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = compute_log_decay(self.A_log, decay, self.dt_bias, self.decay_lower_bound)
        return g, beta_logits.float().sigmoid()

    def _split_qkv(
        self, mixed_qkv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_tokens = mixed_qkv.shape[0]
        q, k, v = mixed_qkv.split(
            [
                self.q_dim // self.tp_size,
                self.k_dim // self.tp_size,
                self.v_dim // self.tp_size,
            ],
            dim=-1,
        )
        return (
            q.view(num_tokens, self.local_k_heads, self.head_k_dim),
            k.view(
                num_tokens, self.local_k_heads, self.num_householder, self.head_k_dim
            ),
            v.view(
                num_tokens, self.local_v_heads, self.num_householder, self.head_v_dim
            ),
        )

    def _beta_logits(self, beta: torch.Tensor) -> torch.Tensor:
        return beta.unflatten(-1, (self.local_v_heads, self.num_householder))

    def _warm_up_ll_bf16_decay_beta(self) -> None:
        if not self.ll_bf16_decay_beta:
            return
        from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
            ll_bf16_gemm_c1_pdl_kernel,
            ll_bf16_gemm_kernel,
        )

        weight = self.w_decay_beta.weight
        assert isinstance(weight, torch.Tensor)
        n, k = weight.shape
        if ll_bf16_gemm_kernel.dispatch(M=17, K=k, N=n).backend != "splitk":
            return
        ll_bf16_gemm_c1_pdl_kernel.warmup(
            shapes=((k, n),), m_values=(1,), output_dtype=torch.bfloat16
        )
        ll_bf16_gemm_kernel.warmup(
            shapes=((k, n),),
            m_values=range(2, LL_BF16_DISPATCH_MAX_TOKENS + 1),
            output_dtype=torch.bfloat16,
        )

    def _metadata(self) -> GDNAttentionMetadata | None:
        metadata_map = get_forward_context().attn_metadata
        if metadata_map is None:
            return None
        assert isinstance(metadata_map, dict)
        if self.prefix not in metadata_map:
            return None
        metadata = metadata_map[self.prefix]
        assert isinstance(metadata, GDNAttentionMetadata), (
            f"Expected GDN metadata for {self.prefix}, got {type(metadata)}"
        )
        return metadata

    def _use_fused_decode_prep(
        self, metadata: GDNAttentionMetadata | None = None
    ) -> bool:
        if get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
            return False
        metadata = self._metadata() if metadata is None else metadata
        if (
            metadata is None
            or metadata.num_prefills
            or bool(metadata.num_spec_decodes) != bool(self.num_spec)
            or not (metadata.num_decodes or metadata.num_spec_decodes)
        ):
            return False
        return (
            self.conv_kernel_size == 4
            and self.sm121_native
            and self.local_v_heads * (1 + self.num_householder) <= MAX_NUM_LOGITS
            and not isinstance(self.w_decay_beta, BaseLayerWithLoRA)
            and not envs.VLLM_BATCH_INVARIANT
        )

    def _decay_beta(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._use_fused_decode_prep():
            return hidden_states.new_empty(
                hidden_states.shape[0],
                self.local_v_heads * (1 + self.num_householder),
            )
        if (
            self.ll_bf16_decay_beta
            and hidden_states.dtype == torch.bfloat16
            and not isinstance(self.w_decay_beta, BaseLayerWithLoRA)
        ):
            weight = self.w_decay_beta.weight
            assert isinstance(weight, torch.Tensor)
            return _ll_bf16_linear(hidden_states, weight, LL_BF16_DISPATCH_MAX_TOKENS)
        max_small_m = sm121_bf16_small_m_max_tokens()
        db_w = getattr(self.w_decay_beta, "weight", None)
        if (
            max_small_m > 0
            and hidden_states.ndim == 2
            and hidden_states.dtype == torch.bfloat16
            and not isinstance(self.w_decay_beta, BaseLayerWithLoRA)
            and isinstance(self.w_decay_beta.quant_method, UnquantizedLinearMethod)
            and getattr(self.w_decay_beta, "bias", None) is None
            and isinstance(db_w, torch.Tensor)
            and db_w.dtype == torch.bfloat16
        ):
            return torch.ops.vllm.sm121_bf16_gemv_dispatch(
                hidden_states, db_w, None, False, max_small_m
            )
        decay_beta, _ = self.w_decay_beta(hidden_states)
        return decay_beta

    def _forward_fused_decodes(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        is_full_cg = (
            get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
        )
        if metadata.num_spec_decodes:
            state_indices = metadata.spec_state_indices_tensor
            query_start_loc = metadata.spec_query_start_loc
            num_accepted = metadata.num_accepted_tokens
            assert (
                state_indices is not None
                and query_start_loc is not None
                and num_accepted is not None
            ), "Speculative windows need their slots, offsets and accepted counts"
            num_seqs = (
                state_indices.shape[0] if is_full_cg else metadata.num_spec_decodes
            )
            num_tokens = (
                metadata.num_actual_tokens
                if is_full_cg
                else metadata.num_spec_decode_tokens
            )
            state_indices = state_indices[:num_seqs]
            conv_slots = state_indices[:, 0]
            query_start_loc = query_start_loc[: num_seqs + 1]
            num_accepted = num_accepted[:num_seqs]
            conv_qsl: torch.Tensor | None = query_start_loc
        else:
            slots = metadata.non_spec_state_indices_tensor
            query_start_loc = metadata.non_spec_query_start_loc
            assert slots is not None and query_start_loc is not None
            num_seqs = num_tokens = (
                slots.shape[0] if is_full_cg else metadata.num_decodes
            )
            conv_slots = slots[:num_seqs]
            state_indices = conv_slots[:, None]
            query_start_loc = query_start_loc[: num_seqs + 1]
            num_accepted = conv_qsl = None

        mixed_qkv = mixed_qkv[:num_tokens]
        conv_state, conv_weight = self._conv_state_and_weight()
        weight = self.w_decay_beta.weight
        assert isinstance(weight, torch.Tensor)
        kv_out = window_slots = non_spec_read_slots = None
        if num_accepted is not None and self.verify_glue:
            k_out = mixed_qkv.new_empty(
                num_tokens, self.num_householder, self.local_k_heads, self.head_k_dim
            )
            v_out = mixed_qkv.new_empty(
                num_tokens, self.num_householder, self.local_v_heads, self.head_v_dim
            )
            kv_out = (k_out, v_out)
            window_slots = group_window_slots(metadata, state_indices, num_accepted)
        elif num_accepted is None and self.sm121_native:
            non_spec_read_slots = group_non_spec_read_slots(metadata, conv_slots)
        decay, beta_logits = gdn_decode_prep(
            mixed_qkv,
            conv_state,
            conv_weight,
            conv_slots,
            hidden_states[:num_tokens],
            weight,
            self.local_v_heads,
            self.num_householder,
            NULL_BLOCK_ID,
            query_start_loc=conv_qsl,
            num_accepted_tokens=num_accepted,
            kv_out=kv_out,
        )
        self._decode(
            mixed_qkv,
            decay,
            beta_logits,
            state_indices,
            query_start_loc,
            num_accepted,
            output[:num_tokens],
            kv_out,
            window_slots,
            non_spec_read_slots,
        )

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        if get_forward_context().attn_metadata is None:
            self._warm_up_ll_bf16_decay_beta()
            output.zero_()
            return
        metadata = self._metadata()
        if metadata is None:
            output.zero_()
            return

        num_tokens = metadata.num_actual_tokens
        mixed_qkv = mixed_qkv[:num_tokens]
        core_output = output[:num_tokens].unflatten(
            -1, (self.local_v_heads, self.head_v_dim)
        )
        num_written = (
            metadata.num_prefill_tokens
            + metadata.num_decode_tokens
            + metadata.num_spec_decode_tokens
        )
        if self._use_fused_decode_prep(metadata):
            self._forward_fused_decodes(metadata, mixed_qkv, hidden_states, core_output)
        else:
            decay, beta = decay[:num_tokens], beta[:num_tokens]
            has_non_spec = bool(metadata.num_prefills or metadata.num_decodes)
            if not metadata.num_spec_decodes:
                if has_non_spec:
                    self._forward_non_spec(
                        metadata, mixed_qkv, decay, beta, core_output
                    )
            else:
                spec_rows = (
                    metadata.spec_token_indx
                    if has_non_spec
                    else slice(metadata.num_spec_decode_tokens)
                )
                assert spec_rows is not None, "A mixed batch needs its token indices"
                core_output[spec_rows] = self._forward_spec(
                    metadata, mixed_qkv[spec_rows], decay[spec_rows], beta[spec_rows]
                )
                if has_non_spec:
                    rows = metadata.non_spec_token_indx
                    assert rows is not None, "A mixed batch needs its token indices"
                    non_spec_output = core_output.new_empty(core_output[rows].shape)
                    self._forward_non_spec(
                        metadata,
                        mixed_qkv[rows],
                        decay[rows],
                        beta[rows],
                        non_spec_output,
                    )
                    core_output[rows] = non_spec_output
        if num_written < output.shape[0]:
            output[num_written:].zero_()

    def _conv_state_and_weight(self) -> tuple[torch.Tensor, torch.Tensor]:
        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        conv_weight = self.conv1d.weight
        assert isinstance(conv_weight, torch.Tensor)
        return conv_state, conv_weight

    def _forward_spec(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        state_indices = metadata.spec_state_indices_tensor
        query_start_loc = metadata.spec_query_start_loc
        num_accepted_tokens = metadata.num_accepted_tokens
        assert (
            state_indices is not None
            and query_start_loc is not None
            and num_accepted_tokens is not None
        )
        num_windows = metadata.num_spec_decodes
        state_indices = state_indices[:num_windows]
        query_start_loc = query_start_loc[: num_windows + 1]
        num_accepted_tokens = num_accepted_tokens[:num_windows]

        conv_state, conv_weight = self._conv_state_and_weight()
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weight,
            None,
            "silu",
            conv_state_indices=state_indices[:, 0],
            num_accepted_tokens=num_accepted_tokens,
            query_start_loc=query_start_loc,
            max_query_len=state_indices.shape[1],
            validate_data=False,
        )
        output = mixed_qkv.new_empty(
            mixed_qkv.shape[0], self.local_v_heads, self.head_v_dim
        )
        self._decode(
            mixed_qkv,
            decay,
            self._beta_logits(beta),
            state_indices,
            query_start_loc,
            num_accepted_tokens,
            output,
        )
        return output

    def _decode(
        self,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta_logits: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_accepted_tokens: torch.Tensor | None,
        output: torch.Tensor,
        kv_out: tuple[torch.Tensor, torch.Tensor] | None = None,
        window_slots: tuple[torch.Tensor, torch.Tensor] | None = None,
        non_spec_read_slots: torch.Tensor | None = None,
    ) -> None:
        q, k, v = self._split_qkv(mixed_qkv)
        ssm_state = self.kv_cache[1]
        if self.sm121_native:
            if kv_out is not None:
                k_updates, v_updates = kv_out
            else:
                k_updates, v_updates = k.transpose(1, 2), v.transpose(1, 2)
            gated_delta_net_decode_fp32_state_sm121(
                q,
                k_updates,
                v_updates,
                decay,
                beta_logits,
                self.A_log,
                self.dt_bias,
                self.decay_lower_bound,
                ssm_state,
                state_indices,
                query_start_loc,
                num_accepted_tokens,
                output,
                window_slots,
                non_spec_read_slots,
            )
            return

        if kv_out is not None:
            k, v = kv_out[0].transpose(1, 2), kv_out[1].transpose(1, 2)
        g, beta = self._gates(decay, beta_logits)
        output.copy_(
            gated_delta_net_decode(
                q,
                k,
                v,
                g,
                beta,
                ssm_state,
                state_indices,
                query_start_loc,
                num_accepted_tokens,
            )
        )

    def _forward_non_spec(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        num_tokens = mixed_qkv.shape[0]
        conv_state, conv_weight = self._conv_state_and_weight()
        ssm_state = self.kv_cache[1]
        state_indices = metadata.non_spec_state_indices_tensor
        query_start_loc = metadata.non_spec_query_start_loc
        assert state_indices is not None and query_start_loc is not None

        if (
            metadata.num_prefills
            and metadata.num_decode_tokens == 0
            and self.prefills_in_sm121
            and self.conv_kernel_size == 4
            and self.head_k_dim == 128
            and self.head_v_dim == 64
            and self.num_householder == 3
            and self.local_k_heads == self.local_v_heads
            and 0 < self.local_v_heads <= 32
            and 0 < metadata.num_prefills <= 16
            and os.environ.get("SPARK_M5_GDP_FUSED_CONV_WY", "1") != "0"
            and os.environ.get("SPARK_M5_GDP_WY_PREFILL", "1")
            not in ("0", "false", "False")
            and num_tokens
            >= metadata.num_prefills
            * max(16, int(os.environ.get("SPARK_M5_GDP_WY_MIN_TOKENS", "256")))
            and hasattr(torch.ops.m5nano_sm121, "gdp_conv_wy_prefill_in_pool")
        ):
            prefill_indices = metadata.prefill_state_indices
            prefill_has_state = metadata.prefill_has_initial_state
            prefill_starts = metadata.prefill_query_start_loc
            assert (
                prefill_indices is not None
                and prefill_has_state is not None
                and prefill_starts is not None
            )
            has_lb = self.decay_lower_bound is not None
            lb_val = float(self.decay_lower_bound) if has_lb else 0.0
            ckpt = metadata.prefill_checkpoint
            raw_qkv = (
                mixed_qkv
                if mixed_qkv.stride(-1) == 1
                else mixed_qkv.contiguous()
            )
            torch.ops.m5nano_sm121.gdp_conv_wy_prefill_in_pool(
                raw_qkv,
                conv_weight,
                conv_state,
                decay,
                self._beta_logits(beta),
                self.A_log,
                self.dt_bias,
                ssm_state,
                prefill_indices,
                prefill_has_state,
                prefill_starts.contiguous(),
                output,
                lb_val,
                has_lb,
                int(NULL_BLOCK_ID),
                None if ckpt is None else ckpt.checkpoint_offsets,
                None if ckpt is None else ckpt.state_indices,
                None if ckpt is None else ckpt.checkpoint_indptr,
                None if ckpt is None else ckpt.checkpoint_query_indices,
            )
            return

        if metadata.num_prefills:
            ckpt = metadata.prefill_checkpoint
            if ckpt is not None and metadata.prefill_query_start_loc is not None:
                raw_prefill_qkv = mixed_qkv[metadata.num_decode_tokens :]
                state_len = self.conv_kernel_size - 1
                width = raw_prefill_qkv.shape[-1]
                block_sz = 256
                has_q_idx = ckpt.checkpoint_query_indices is not None
                _store_gdp_conv_checkpoints_kernel[
                    (
                        ckpt.checkpoint_offsets.numel(),
                        triton.cdiv(width * state_len, block_sz),
                    )
                ](
                    raw_prefill_qkv,
                    conv_state,
                    metadata.prefill_query_start_loc,
                    ckpt.checkpoint_offsets,
                    ckpt.state_indices,
                    ckpt.checkpoint_query_indices
                    if has_q_idx
                    else ckpt.checkpoint_offsets,
                    raw_prefill_qkv.stride(0),
                    raw_prefill_qkv.stride(1),
                    conv_state.stride(0),
                    conv_state.stride(1),
                    conv_state.stride(2),
                    STATE_LEN=state_len,
                    WIDTH=width,
                    NULL_STATE_IDX=NULL_BLOCK_ID,
                    BLOCK_SIZE=block_sz,
                    HAS_QUERY_INDICES=has_q_idx,
                )
            mixed_qkv = causal_conv1d_fn(
                mixed_qkv.transpose(0, 1),
                conv_weight,
                None,
                activation="silu",
                conv_states=conv_state,
                has_initial_state=metadata.has_initial_state,
                cache_indices=state_indices,
                query_start_loc=query_start_loc,
                metadata=metadata,
            ).transpose(0, 1)
        else:
            mixed_qkv = causal_conv1d_update(
                mixed_qkv,
                conv_state,
                conv_weight,
                None,
                "silu",
                conv_state_indices=state_indices[:num_tokens],
                validate_data=True,
            )

        num_decode_tokens = metadata.num_decode_tokens
        if num_decode_tokens:
            num_decodes = metadata.num_decodes
            assert num_decode_tokens == num_decodes
            non_spec_slots = (
                group_non_spec_read_slots(metadata, state_indices[:num_decodes])
                if self.sm121_native
                else None
            )
            self._decode(
                mixed_qkv[:num_decodes],
                decay[:num_decodes],
                self._beta_logits(beta[:num_decodes]),
                state_indices[:num_decodes, None],
                query_start_loc[: num_decodes + 1],
                None,
                output[:num_decodes],
                non_spec_read_slots=non_spec_slots,
            )
        if metadata.num_prefills:
            prefill_indices = metadata.prefill_state_indices
            prefill_has_state = metadata.prefill_has_initial_state
            prefill_starts = metadata.prefill_query_start_loc
            assert (
                prefill_indices is not None
                and prefill_has_state is not None
                and prefill_starts is not None
            )
            q, k, v = self._split_qkv(mixed_qkv)
            beta_logits = self._beta_logits(beta)
            if self.prefills_in_sm121:
                has_lb = self.decay_lower_bound is not None
                lb_val = float(self.decay_lower_bound) if has_lb else 0.0
                ckpt = metadata.prefill_checkpoint
                torch.ops.m5nano_sm121.gdp_prefill_in_pool(
                    q[num_decode_tokens:],
                    k[num_decode_tokens:],
                    v[num_decode_tokens:],
                    decay[num_decode_tokens:],
                    beta_logits[num_decode_tokens:],
                    self.A_log,
                    self.dt_bias,
                    ssm_state,
                    prefill_indices,
                    prefill_has_state,
                    prefill_starts.contiguous(),
                    output[num_decode_tokens:],
                    lb_val,
                    has_lb,
                    None if ckpt is None else ckpt.checkpoint_offsets,
                    None if ckpt is None else ckpt.state_indices,
                    None if ckpt is None else ckpt.checkpoint_indptr,
                )
                return

            initial_state = ssm_state[prefill_indices]
            initial_state[~prefill_has_state] = 0
            g, beta_sig = self._gates(
                decay[num_decode_tokens:], beta_logits[num_decode_tokens:]
            )
            prefill_output, final_state = gated_delta_net_prefill(
                q[num_decode_tokens:],
                k[num_decode_tokens:],
                v[num_decode_tokens:],
                g,
                beta_sig,
                initial_state,
                prefill_starts,
            )
            output[num_decode_tokens:] = prefill_output
            ssm_state[prefill_indices] = final_state.to(ssm_state.dtype)

    def ensure_tp2_full_decay_beta_weight(self, pynccl: Any) -> torch.Tensor | None:
        """Lazily gather `[w_db_rank0; w_db_rank1]` (`[96, 3072]` BF16 = 576 KiB/layer)."""
        cached = getattr(self, "_tp2_full_decay_beta_weight", None)
        if isinstance(cached, torch.Tensor):
            return cached
        weight = getattr(self.w_decay_beta, "weight", None)
        if (
            self.tp_size != 2
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
            or isinstance(self.w_decay_beta, BaseLayerWithLoRA)
            or not isinstance(self.w_decay_beta.quant_method, UnquantizedLinearMethod)
            or getattr(self.w_decay_beta, "bias", None) is not None
            or not isinstance(weight, torch.Tensor)
            or not weight.is_cuda
            or weight.dtype != torch.bfloat16
        ):
            return None
        w_local = weight.detach().contiguous()
        w_full = torch.empty(
            (2 * int(w_local.shape[0]), int(w_local.shape[1])),
            dtype=w_local.dtype,
            device=w_local.device,
        )
        if hasattr(pynccl, "all_gather_into"):
            pynccl.all_gather_into(w_full, w_local)
        elif hasattr(pynccl, "direct_mesh") and pynccl.direct_mesh is not None:
            pynccl.direct_mesh.all_gather_into(w_full, w_local)
        else:
            pynccl.all_gather(w_full, w_local)
        object.__setattr__(self, "_tp2_full_decay_beta_weight", w_full)
        return w_full

    def can_direct_mm_decay_beta(self, hidden_states: torch.Tensor) -> bool:
        weight = getattr(self.w_decay_beta, "weight", None)
        return (
            not torch.compiler.is_compiling()
            and not self._use_fused_decode_prep()
            and not self.ll_bf16_decay_beta
            and not isinstance(self.w_decay_beta, BaseLayerWithLoRA)
            and isinstance(self.w_decay_beta.quant_method, UnquantizedLinearMethod)
            and getattr(self.w_decay_beta, "bias", None) is None
            and isinstance(weight, torch.Tensor)
            and hidden_states.ndim == 2
            and hidden_states.dtype == weight.dtype
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        qkv_gate_input: torch.Tensor | QuantizedActivation,
        *,
        precomputed_decay_beta: torch.Tensor | None = None,
        out_packed: tuple[torch.Tensor, int] | None = None,
    ) -> torch.Tensor:
        del positions
        max_small_m = sm121_bf16_small_m_max_tokens()
        layer_name = _encode_layer_name(self.prefix)
        wqkv_w = getattr(self.wqkv_gate, "weight", None)
        wqkv_ws = getattr(self.wqkv_gate, "weight_scale", None)
        db_w = getattr(self.w_decay_beta, "weight", None)
        fused_mxfp8_qkv_db = False
        if (
            max_small_m > 0
            and precomputed_decay_beta is None
            and hidden_states.ndim == 2
            and hidden_states.dtype == torch.bfloat16
            and not isinstance(self.wqkv_gate, BaseLayerWithLoRA)
            and getattr(self.wqkv_gate, "bias", None) is None
            and isinstance(wqkv_w, torch.Tensor)
            and wqkv_w.dtype == torch.float8_e4m3fn
            and isinstance(wqkv_ws, torch.Tensor)
            and wqkv_ws.dtype == torch.uint8
            and not isinstance(self.w_decay_beta, BaseLayerWithLoRA)
            and isinstance(self.w_decay_beta.quant_method, UnquantizedLinearMethod)
            and getattr(self.w_decay_beta, "bias", None) is None
            and isinstance(db_w, torch.Tensor)
            and db_w.dtype == torch.bfloat16
            and hasattr(torch.ops.vllm, "mistral_large5_gdp_mxfp8_qkv_decay_beta")
        ):
            q_data = (
                qkv_gate_input.data
                if isinstance(qkv_gate_input, QuantizedActivation)
                else None
            )
            q_scale = (
                qkv_gate_input.scale
                if isinstance(qkv_gate_input, QuantizedActivation)
                else None
            )
            qkv_gate, decay_beta = torch.ops.vllm.mistral_large5_gdp_mxfp8_qkv_decay_beta(
                hidden_states,
                q_data,
                q_scale,
                layer_name=layer_name,
                qkv_outputs=int(wqkv_w.shape[0]),
                db_outputs=self.local_v_heads * (1 + self.num_householder),
                max_small_m=max_small_m,
            )
            fused_mxfp8_qkv_db = True
        elif (
            max_small_m > 0
            and isinstance(qkv_gate_input, torch.Tensor)
            and qkv_gate_input.ndim == 2
            and qkv_gate_input.dtype == torch.bfloat16
            and not isinstance(self.wqkv_gate, BaseLayerWithLoRA)
            and isinstance(self.wqkv_gate.quant_method, UnquantizedLinearMethod)
            and getattr(self.wqkv_gate, "bias", None) is None
            and isinstance(wqkv_w, torch.Tensor)
            and wqkv_w.dtype == torch.bfloat16
        ):
            qkv_gate = torch.ops.vllm.sm121_bf16_gemv_dispatch(
                qkv_gate_input, wqkv_w, None, False, max_small_m
            )
        else:
            qkv_gate, _ = self.wqkv_gate(qkv_gate_input)
        mixed_qkv, gate = qkv_gate.split(
            [
                (self.q_dim + self.k_dim + self.v_dim) // self.tp_size,
                self.output_dim // self.tp_size,
            ],
            dim=-1,
        )
        if not fused_mxfp8_qkv_db:
            if precomputed_decay_beta is not None:
                decay_beta = precomputed_decay_beta
            elif torch.compiler.is_compiling():
                decay_beta = torch.ops.vllm.mistral_large5_gdp_decay_beta(
                    hidden_states,
                    layer_name=layer_name,
                    num_outputs=self.local_v_heads * (1 + self.num_householder),
                )
            else:
                decay_beta = self._decay_beta(hidden_states)
        decay, beta = decay_beta.split(
            [self.local_v_heads, self.local_v_heads * self.num_householder], dim=-1
        )
        output = hidden_states.new_empty(
            hidden_states.shape[0], self.output_dim // self.tp_size
        )
        torch.ops.vllm.mistral_large5_gdp_attention(
            mixed_qkv,
            decay,
            beta,
            hidden_states,
            output,
            layer_name=layer_name,
        )
        o_w = getattr(self.o_proj, "weight", None)
        if out_packed is not None and not self.o_proj.reduce_results and _active_sp.get() is None:
            packed_buf, col_offset = out_packed
            if (
                output.ndim == 2
                and output.dtype == torch.bfloat16
                and not isinstance(self.o_proj, BaseLayerWithLoRA)
                and isinstance(self.o_proj.quant_method, UnquantizedLinearMethod)
                and getattr(self.o_proj, "bias", None) is None
                and isinstance(o_w, torch.Tensor)
                and o_w.dtype == torch.bfloat16
                and os.environ.get("SPARK_M5_FUSE_GDP_ONORM", "1") != "0"
            ):
                num_out = int(o_w.shape[0])
                torch.ops.vllm.mistral_large5_gdp_o_norm_proj_into_packed(
                    packed_buf,
                    col_offset,
                    num_out,
                    output,
                    gate,
                    layer_name=layer_name,
                    max_small_m=max_small_m,
                )
                return packed_buf.narrow(1, col_offset, num_out)
            o_ws = getattr(self.o_proj, "weight_scale", None)
            if (
                output.ndim == 2
                and output.dtype == torch.bfloat16
                and not isinstance(self.o_proj, BaseLayerWithLoRA)
                and isinstance(o_w, torch.Tensor)
                and o_w.dtype == torch.float8_e4m3fn
                and isinstance(o_ws, torch.Tensor)
                and o_ws.dtype == torch.uint8
                and hasattr(torch.ops.vllm, "mistral_large5_gdp_o_norm_mxfp8_proj_into_packed")
            ):
                num_out = int(o_w.shape[0])
                torch.ops.vllm.mistral_large5_gdp_o_norm_mxfp8_proj_into_packed(
                    packed_buf,
                    col_offset,
                    num_out,
                    output,
                    gate,
                    layer_name=layer_name,
                    max_small_m=max_small_m,
                )
                return packed_buf.narrow(1, col_offset, num_out)

        if (
            max_small_m > 0
            and _active_sp.get() is None
            and output.ndim == 2
            and output.dtype == torch.bfloat16
            and not isinstance(self.o_proj, BaseLayerWithLoRA)
            and isinstance(self.o_proj.quant_method, UnquantizedLinearMethod)
            and getattr(self.o_proj, "bias", None) is None
            and isinstance(o_w, torch.Tensor)
            and o_w.dtype == torch.bfloat16
            and os.environ.get("SPARK_M5_FUSE_GDP_ONORM", "1") != "0"
        ):
            output = torch.ops.vllm.mistral_large5_gdp_o_norm_proj(
                output,
                gate,
                layer_name=layer_name,
                num_outputs=int(o_w.shape[0]),
                max_small_m=max_small_m,
            )
            if self.o_proj.reduce_results and self.tp_size > 1:
                output = tensor_model_parallel_all_reduce(output)
            return output
        o_ws_standalone = getattr(self.o_proj, "weight_scale", None)
        if (
            max_small_m > 0
            and _active_sp.get() is None
            and output.ndim == 2
            and output.dtype == torch.bfloat16
            and not isinstance(self.o_proj, BaseLayerWithLoRA)
            and isinstance(o_w, torch.Tensor)
            and o_w.dtype == torch.float8_e4m3fn
            and isinstance(o_ws_standalone, torch.Tensor)
            and o_ws_standalone.dtype == torch.uint8
            and os.environ.get("SPARK_M5_FUSE_GDP_ONORM", "1") != "0"
            and hasattr(torch.ops.vllm, "mistral_large5_gdp_o_norm_mxfp8_proj")
        ):
            output = torch.ops.vllm.mistral_large5_gdp_o_norm_mxfp8_proj(
                output,
                gate,
                layer_name=layer_name,
                num_outputs=int(o_w.shape[0]),
                max_small_m=max_small_m,
            )
            if self.o_proj.reduce_results and self.tp_size > 1:
                output = tensor_model_parallel_all_reduce(output)
            if out_packed is not None:
                packed_buf, col_offset = out_packed
                dst = packed_buf.narrow(1, col_offset, int(output.shape[1]))
                dst.copy_(output)
                return dst
            return output
        output, _ = call_row_parallel(
            self.o_proj, self._apply_prefill_o_norm(output, gate, max_small_m)
        )
        if out_packed is not None:
            packed_buf, col_offset = out_packed
            dst = packed_buf.narrow(1, col_offset, int(output.shape[1]))
            dst.copy_(output)
            return dst
        return output

    def forward_pre_oproj(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        qkv_gate_input: torch.Tensor | QuantizedActivation,
        *,
        precomputed_decay_beta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run GDP projections and state recurrence up to `(core_output, gate)`."""
        del positions
        qkv_gate, _ = self.wqkv_gate(qkv_gate_input)
        mixed_qkv, gate = qkv_gate.split(
            [
                (self.q_dim + self.k_dim + self.v_dim) // self.tp_size,
                self.output_dim // self.tp_size,
            ],
            dim=-1,
        )
        layer_name = _encode_layer_name(self.prefix)
        if precomputed_decay_beta is not None:
            decay_beta = precomputed_decay_beta
        else:
            decay_beta = self._decay_beta(hidden_states)
        decay, beta = decay_beta.split(
            [self.local_v_heads, self.local_v_heads * self.num_householder], dim=-1
        )
        output = hidden_states.new_empty(
            hidden_states.shape[0], self.output_dim // self.tp_size
        )
        torch.ops.vllm.mistral_large5_gdp_attention(
            mixed_qkv,
            decay,
            beta,
            hidden_states,
            output,
            layer_name=layer_name,
        )
        return output, gate

    def _apply_prefill_o_norm(
        self,
        output_slice: torch.Tensor,
        gate_slice: torch.Tensor,
        max_small_m: int | None = None,
    ) -> torch.Tensor | QuantizedActivation:
        """Run Wave 5C zero-SMEM fused strided GDP ``o_norm`` (+ Track B MXFP8)."""
        from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
            linear_uses_mxfp8_dynamic_input,
        )

        use_mxfp8 = linear_uses_mxfp8_dynamic_input(self.o_proj)
        small_m = (
            sm121_bf16_small_m_max_tokens() if max_small_m is None else int(max_small_m)
        )
        if use_mxfp8 or (
            not torch.compiler.is_compiling()
            and int(output_slice.shape[0]) > max(8, small_m)
        ):
            from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
                sm121_gdp_rmsnorm_gated_mxfp8,
            )

            act = getattr(self.o_norm, "activation", "silu")
            norm_w = getattr(self.o_norm, "weight", None)
            if act in ("silu", "swish") and isinstance(norm_w, torch.Tensor):
                eps = float(
                    getattr(
                        self.o_norm,
                        "variance_epsilon",
                        getattr(self.o_norm, "eps", 1e-5),
                    )
                )
                gs = int(getattr(self.o_norm, "group_size", None) or self.head_v_dim)
                nbg = bool(getattr(self.o_norm, "norm_before_gate", False))
                fused = sm121_gdp_rmsnorm_gated_mxfp8(
                    output_slice,
                    gate_slice,
                    norm_w,
                    eps,
                    gs,
                    nbg,
                    quantize=use_mxfp8,
                )
                if fused is not None:
                    return fused
        return self.o_norm(output_slice, gate_slice)

    def oproj_output_cols(self) -> int:
        from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
            row_parallel_output_cols,
        )

        return row_parallel_output_cols(self.o_proj)

    def can_write_oproj_into(self, min_rows: int) -> bool:
        from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
            can_apply_row_parallel_into,
        )

        return can_apply_row_parallel_into(self.o_proj, min_rows)

    def apply_oproj_slice(
        self,
        output: torch.Tensor,
        gate: torch.Tensor,
        start: int,
        end: int,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply gated `o_norm` + `o_proj` on token slice `[start:end]`."""
        normed = self._apply_prefill_o_norm(output[start:end], gate[start:end])
        if out is not None:
            from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
                try_apply_row_parallel_into,
            )

            if try_apply_row_parallel_into(self.o_proj, normed, out):
                return out
        proj, _ = call_row_parallel(self.o_proj, normed)
        if out is not None:
            out.copy_(proj)
            return out
        return proj


def mistral_large5_gdp_decay_beta(
    hidden_states: torch.Tensor, layer_name: LayerNameType, num_outputs: int
) -> torch.Tensor:
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    decay_beta = layer._decay_beta(hidden_states)
    assert decay_beta.shape == (hidden_states.shape[0], num_outputs)
    return decay_beta


def _mistral_large5_gdp_decay_beta_fake(
    hidden_states: torch.Tensor, layer_name: LayerNameType, num_outputs: int
) -> torch.Tensor:
    del layer_name
    return hidden_states.new_empty(hidden_states.shape[0], num_outputs)


direct_register_custom_op(
    op_name="mistral_large5_gdp_decay_beta",
    op_func=mistral_large5_gdp_decay_beta,
    fake_impl=_mistral_large5_gdp_decay_beta_fake,
)


def _calibrate_sm121_onorm_mode(layer: MistralGDPAttention) -> int:
    if layer._sm121_onorm_mode is not None:
        return layer._sm121_onorm_mode
    if (
        torch.cuda.is_current_stream_capturing()
        or layer.head_v_dim not in (64, 128)
        or not hasattr(torch.ops.m5nano_sm121, "bf16_small_m_gemv")
    ):
        return 0
    k = int(layer.o_proj.weight.shape[1])
    if k < 128 or k > 8192 or (k % 128) != 0:
        layer._sm121_onorm_mode = 0
        return 0
    dev = layer.o_proj.weight.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(20261221)
    px = torch.randn((1, k), generator=gen, device=dev, dtype=torch.bfloat16)
    pg = torch.randn((1, k), generator=gen, device=dev, dtype=torch.bfloat16)
    ref_normed = layer.o_norm(px, pg)
    ref_out = torch.mm(ref_normed, layer.o_proj.weight.t())
    best_mode = 0
    best_err = 1e9
    for cand_mode in (3, 2):
        cand_out = torch.empty_like(ref_out)
        torch.ops.m5nano_sm121.bf16_small_m_gemv(
            px,
            layer.o_proj.weight,
            None,
            layer.o_norm.weight,
            pg,
            float(getattr(layer.o_norm, "variance_epsilon", getattr(layer.o_norm, "eps", 1e-5))),
            int(layer.head_v_dim),
            cand_mode,
            cand_out,
        )
        err = float((cand_out.float() - ref_out.float()).abs().max().item())
        if err < best_err:
            best_err = err
            best_mode = cand_mode
    rel_tol = max(2e-2, 5e-3 * float(ref_out.float().abs().max().item() + 1.0))
    layer._sm121_onorm_mode = best_mode if best_err <= rel_tol else 0
    return layer._sm121_onorm_mode


def mistral_large5_gdp_o_norm_proj(
    output: torch.Tensor,
    gate: torch.Tensor,
    layer_name: LayerNameType,
    num_outputs: int,
    max_small_m: int,
) -> torch.Tensor:
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    m, k = int(output.shape[0]), int(output.shape[1])
    w = layer.o_proj.weight
    if m == 0:
        return output.new_empty((0, num_outputs))
    eff_max_m = sm121_bf16_effective_max_m(k, 2, max_small_m)
    if (
        1 <= m <= eff_max_m
        and 128 <= k <= 8192
        and (k % 128) == 0
        and output.is_cuda
        and gate.is_cuda
        and output.stride(1) == 1
        and gate.stride(1) == 1
        and w.is_contiguous()
        and layer.o_norm.weight.is_contiguous()
    ):
        mode = _calibrate_sm121_onorm_mode(layer)
        if mode in (2, 3):
            proj_out = output.new_empty((m, num_outputs))
            torch.ops.m5nano_sm121.bf16_small_m_gemv(
                output,
                w,
                None,
                layer.o_norm.weight,
                gate,
                float(getattr(layer.o_norm, "variance_epsilon", getattr(layer.o_norm, "eps", 1e-5))),
                int(layer.head_v_dim),
                mode,
                proj_out,
            )
            return proj_out
        normed = layer.o_norm(output, gate)
        if normed.stride(1) != 1:
            normed = normed.contiguous()
        proj_out = output.new_empty((m, num_outputs))
        torch.ops.m5nano_sm121.bf16_small_m_gemv(
            normed, w, None, None, None, 0.0, 0, 0, proj_out
        )
        return proj_out
    normed_any = layer._apply_prefill_o_norm(output, gate, max_small_m)
    assert isinstance(normed_any, torch.Tensor)
    return torch.mm(normed_any, w.t())


def _mistral_large5_gdp_o_norm_proj_fake(
    output: torch.Tensor,
    gate: torch.Tensor,
    layer_name: LayerNameType,
    num_outputs: int,
    max_small_m: int,
) -> torch.Tensor:
    del gate, layer_name, max_small_m
    return output.new_empty((output.shape[0], num_outputs))


direct_register_custom_op(
    op_name="mistral_large5_gdp_o_norm_proj",
    op_func=mistral_large5_gdp_o_norm_proj,
    fake_impl=_mistral_large5_gdp_o_norm_proj_fake,
)


def mistral_large5_gdp_o_norm_proj_into_packed(
    packed_buf: torch.Tensor,
    col_offset: int,
    num_outputs: int,
    output: torch.Tensor,
    gate: torch.Tensor,
    layer_name: LayerNameType,
    max_small_m: int,
) -> None:
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    m, k = int(output.shape[0]), int(output.shape[1])
    if m == 0 or num_outputs == 0:
        return
    w = layer.o_proj.weight
    out_view = packed_buf.narrow(1, col_offset, num_outputs)
    eff_max_m = sm121_bf16_effective_max_m(k, 2, max_small_m)
    if (
        1 <= m <= eff_max_m
        and 128 <= k <= 8192
        and (k % 128) == 0
        and output.is_cuda
        and gate.is_cuda
        and output.stride(1) == 1
        and gate.stride(1) == 1
        and w.is_contiguous()
        and layer.o_norm.weight.is_contiguous()
        and out_view.is_cuda
        and out_view.dtype == torch.bfloat16
        and out_view.stride(1) == 1
    ):
        mode = _calibrate_sm121_onorm_mode(layer)
        if mode in (2, 3):
            torch.ops.m5nano_sm121.bf16_small_m_gemv(
                output,
                w,
                None,
                layer.o_norm.weight,
                gate,
                float(
                    getattr(
                        layer.o_norm,
                        "variance_epsilon",
                        getattr(layer.o_norm, "eps", 1e-5),
                    )
                ),
                int(layer.head_v_dim),
                mode,
                out_view,
            )
            return
        normed = layer.o_norm(output, gate)
        if normed.stride(1) != 1:
            normed = normed.contiguous()
        torch.ops.m5nano_sm121.bf16_small_m_gemv(
            normed, w, None, None, None, 0.0, 0, 0, out_view
        )
        return
    normed_any = layer._apply_prefill_o_norm(output, gate, max_small_m)
    assert isinstance(normed_any, torch.Tensor)
    if out_view.stride(1) == 1:
        torch.mm(normed_any, w.t(), out=out_view)
    else:
        out_view.copy_(torch.mm(normed_any, w.t()))


def _mistral_large5_gdp_o_norm_proj_into_packed_fake(
    packed_buf: torch.Tensor,
    col_offset: int,
    num_outputs: int,
    output: torch.Tensor,
    gate: torch.Tensor,
    layer_name: LayerNameType,
    max_small_m: int,
) -> None:
    del packed_buf, col_offset, num_outputs, output, gate, layer_name, max_small_m
    return None


direct_register_custom_op(
    op_name="mistral_large5_gdp_o_norm_proj_into_packed",
    op_func=mistral_large5_gdp_o_norm_proj_into_packed,
    mutates_args=["packed_buf"],
    fake_impl=_mistral_large5_gdp_o_norm_proj_into_packed_fake,
)




def _gdp_mxfp8_onorm_mode(layer: MistralGDPAttention) -> int:
    act = getattr(layer.o_norm, "activation", "silu")
    if act not in ("silu", "swish") or layer.head_v_dim not in (64, 128):
        return 0
    return 2 if bool(getattr(layer.o_norm, "norm_before_gate", False)) else 3


def mistral_large5_gdp_mxfp8_qkv_decay_beta(
    hidden_states: torch.Tensor,
    q_fp8: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    layer_name: LayerNameType,
    qkv_outputs: int,
    db_outputs: int,
    max_small_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        _sm121_mxfp8_linear_dispatch,
        _sm121_small_m_gemv_max_tokens,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
        sm121_mxfp8_effective_max_m,
        spark_mxfp8_gemv_w8a16_enabled,
    )

    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    m, k = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    if m == 0:
        return (
            hidden_states.new_empty((0, qkv_outputs)),
            hidden_states.new_empty((0, db_outputs)),
        )
    wq = layer.wqkv_gate.weight
    wqs = layer.wqkv_gate.weight_scale
    wdb = layer.w_decay_beta.weight
    mxfp8_m = _sm121_small_m_gemv_max_tokens()
    eff_m = sm121_mxfp8_effective_max_m(k, 0, min(max_small_m, mxfp8_m))
    use_fused_prep = layer._use_fused_decode_prep()

    if (
        1 <= m <= eff_m
        and 128 <= k <= 8192
        and (k % 128) == 0
        and spark_mxfp8_gemv_w8a16_enabled()
        and hidden_states.is_cuda
        and hidden_states.stride(1) == 1
        and wq.is_contiguous()
        and wqs.is_contiguous()
        and wdb.is_contiguous()
        and ensure_sm121_ops_loaded()
    ):
        if use_fused_prep and hasattr(torch.ops.m5nano_sm121, "mxfp8_w8a16_small_m_gemv"):
            qkv_out = hidden_states.new_empty((m, qkv_outputs))
            db_out = hidden_states.new_empty((m, db_outputs))
            torch.ops.m5nano_sm121.mxfp8_w8a16_small_m_gemv(
                hidden_states, wq, wqs, None, None, None, None, 0.0, 0, 0, qkv_out
            )
            return qkv_out, db_out
        if not use_fused_prep and hasattr(torch.ops.m5nano_sm121, "bf16_mxfp8_dual_gemv"):
            db_out = hidden_states.new_empty((m, db_outputs))
            qkv_out = hidden_states.new_empty((m, qkv_outputs))
            torch.ops.m5nano_sm121.bf16_mxfp8_dual_gemv(
                hidden_states, wdb, wq, wqs, db_out, qkv_out
            )
            return qkv_out, db_out

    qkv_out = _sm121_mxfp8_linear_dispatch(
        hidden_states, q_fp8, q_scale, wq, wqs, None, mxfp8_m
    )
    db_out = layer._decay_beta(hidden_states)
    return qkv_out, db_out


def _mistral_large5_gdp_mxfp8_qkv_decay_beta_fake(
    hidden_states: torch.Tensor,
    q_fp8: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    layer_name: LayerNameType,
    qkv_outputs: int,
    db_outputs: int,
    max_small_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del q_fp8, q_scale, layer_name, max_small_m
    return (
        hidden_states.new_empty((hidden_states.shape[0], qkv_outputs)),
        hidden_states.new_empty((hidden_states.shape[0], db_outputs)),
    )


direct_register_custom_op(
    op_name="mistral_large5_gdp_mxfp8_qkv_decay_beta",
    op_func=mistral_large5_gdp_mxfp8_qkv_decay_beta,
    fake_impl=_mistral_large5_gdp_mxfp8_qkv_decay_beta_fake,
)


def mistral_large5_gdp_o_norm_mxfp8_proj(
    output: torch.Tensor,
    gate: torch.Tensor,
    layer_name: LayerNameType,
    num_outputs: int,
    max_small_m: int,
) -> torch.Tensor:
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        _sm121_mxfp8_linear_dispatch,
        _sm121_small_m_gemv_max_tokens,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
        sm121_mxfp8_effective_max_m,
        spark_mxfp8_gemv_w8a16_enabled,
    )

    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    m, k = int(output.shape[0]), int(output.shape[1])
    if m == 0:
        return output.new_empty((0, num_outputs))
    w = layer.o_proj.weight
    ws = layer.o_proj.weight_scale
    bias = getattr(layer.o_proj, "bias", None)
    mxfp8_m = _sm121_small_m_gemv_max_tokens()
    eff_max_m = sm121_mxfp8_effective_max_m(k, 2, mxfp8_m)
    mode = _gdp_mxfp8_onorm_mode(layer)
    if (
        mode in (2, 3)
        and 1 <= m <= eff_max_m
        and 128 <= k <= 8192
        and (k % 128) == 0
        and os.environ.get("SPARK_M5_FUSE_GDP_ONORM", "1") != "0"
        and spark_mxfp8_gemv_w8a16_enabled()
        and output.is_cuda
        and gate.is_cuda
        and output.stride(1) == 1
        and gate.stride(1) == 1
        and w.is_contiguous()
        and ws.is_contiguous()
        and layer.o_norm.weight.is_contiguous()
        and ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "mxfp8_w8a16_small_m_gemv")
    ):
        proj_out = output.new_empty((m, num_outputs))
        eps = float(
            getattr(
                layer.o_norm,
                "variance_epsilon",
                getattr(layer.o_norm, "eps", 1e-5),
            )
        )
        gs = int(getattr(layer.o_norm, "group_size", None) or layer.head_v_dim)
        torch.ops.m5nano_sm121.mxfp8_w8a16_small_m_gemv(
            output, w, ws, None, bias, layer.o_norm.weight, gate, eps, gs, mode, proj_out
        )
        return proj_out

    normed_any = layer._apply_prefill_o_norm(output, gate, max_small_m)
    if isinstance(normed_any, QuantizedActivation):
        return _sm121_mxfp8_linear_dispatch(
            None, normed_any.data, normed_any.scale, w, ws, bias, mxfp8_m
        )
    return _sm121_mxfp8_linear_dispatch(normed_any, None, None, w, ws, bias, mxfp8_m)


def _mistral_large5_gdp_o_norm_mxfp8_proj_fake(
    output: torch.Tensor,
    gate: torch.Tensor,
    layer_name: LayerNameType,
    num_outputs: int,
    max_small_m: int,
) -> torch.Tensor:
    del gate, layer_name, max_small_m
    return output.new_empty((output.shape[0], num_outputs))


direct_register_custom_op(
    op_name="mistral_large5_gdp_o_norm_mxfp8_proj",
    op_func=mistral_large5_gdp_o_norm_mxfp8_proj,
    fake_impl=_mistral_large5_gdp_o_norm_mxfp8_proj_fake,
)


def mistral_large5_gdp_o_norm_mxfp8_proj_into_packed(
    packed_buf: torch.Tensor,
    col_offset: int,
    num_outputs: int,
    output: torch.Tensor,
    gate: torch.Tensor,
    layer_name: LayerNameType,
    max_small_m: int,
) -> None:
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        _sm121_mxfp8_linear_into_packed,
        _sm121_small_m_gemv_max_tokens,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
        sm121_mxfp8_effective_max_m,
        spark_mxfp8_gemv_w8a16_enabled,
    )

    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    m, k = int(output.shape[0]), int(output.shape[1])
    if m == 0 or num_outputs == 0:
        return
    w = layer.o_proj.weight
    ws = layer.o_proj.weight_scale
    bias = getattr(layer.o_proj, "bias", None)
    out_view = packed_buf.narrow(1, col_offset, num_outputs)
    mxfp8_m = _sm121_small_m_gemv_max_tokens()
    eff_max_m = sm121_mxfp8_effective_max_m(k, 2, mxfp8_m)
    mode = _gdp_mxfp8_onorm_mode(layer)
    if (
        mode in (2, 3)
        and 1 <= m <= eff_max_m
        and 128 <= k <= 8192
        and (k % 128) == 0
        and os.environ.get("SPARK_M5_FUSE_GDP_ONORM", "1") != "0"
        and spark_mxfp8_gemv_w8a16_enabled()
        and output.is_cuda
        and gate.is_cuda
        and output.stride(1) == 1
        and gate.stride(1) == 1
        and w.is_contiguous()
        and ws.is_contiguous()
        and layer.o_norm.weight.is_contiguous()
        and out_view.is_cuda
        and out_view.dtype == torch.bfloat16
        and out_view.stride(1) == 1
        and ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "mxfp8_w8a16_small_m_gemv")
    ):
        eps = float(
            getattr(
                layer.o_norm,
                "variance_epsilon",
                getattr(layer.o_norm, "eps", 1e-5),
            )
        )
        gs = int(getattr(layer.o_norm, "group_size", None) or layer.head_v_dim)
        torch.ops.m5nano_sm121.mxfp8_w8a16_small_m_gemv(
            output, w, ws, None, bias, layer.o_norm.weight, gate, eps, gs, mode, out_view
        )
        return

    normed_any = layer._apply_prefill_o_norm(output, gate, max_small_m)
    if isinstance(normed_any, QuantizedActivation):
        _sm121_mxfp8_linear_into_packed(
            packed_buf,
            col_offset,
            num_outputs,
            None,
            normed_any.data,
            normed_any.scale,
            w,
            ws,
            bias,
            mxfp8_m,
        )
        return
    _sm121_mxfp8_linear_into_packed(
        packed_buf,
        col_offset,
        num_outputs,
        normed_any,
        None,
        None,
        w,
        ws,
        bias,
        mxfp8_m,
    )


def _mistral_large5_gdp_o_norm_mxfp8_proj_into_packed_fake(
    packed_buf: torch.Tensor,
    col_offset: int,
    num_outputs: int,
    output: torch.Tensor,
    gate: torch.Tensor,
    layer_name: LayerNameType,
    max_small_m: int,
) -> None:
    del packed_buf, col_offset, num_outputs, output, gate, layer_name, max_small_m
    return None


direct_register_custom_op(
    op_name="mistral_large5_gdp_o_norm_mxfp8_proj_into_packed",
    op_func=mistral_large5_gdp_o_norm_mxfp8_proj_into_packed,
    mutates_args=["packed_buf"],
    fake_impl=_mistral_large5_gdp_o_norm_mxfp8_proj_into_packed_fake,
)


@eager_break_during_capture
def mistral_large5_gdp_attention(
    mixed_qkv: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    layer._forward_core(mixed_qkv, decay, beta, hidden_states, output)


direct_register_custom_op(
    op_name="mistral_large5_gdp_attention",
    op_func=mistral_large5_gdp_attention,
    mutates_args=["output"],
)


def _ll_bf16_linear(
    x: torch.Tensor, weight: torch.Tensor, max_tokens: int
) -> torch.Tensor:
    m = x.shape[0]
    if 0 < m <= max_tokens:
        from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm

        return ll_bf16_gemm(x.contiguous(), weight, torch.bfloat16)
    return torch.mm(x, weight.T)
