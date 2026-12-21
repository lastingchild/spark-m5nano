# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wide residual streams for ML5: fused write + read + RMSNorm (+ MXFP8 quant)."""

import os
from collections.abc import Callable
from typing import NamedTuple, Protocol

import torch
from torch import nn

import vllm.envs as envs
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import ensure_sm121_ops_loaded
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.torch_utils import direct_register_custom_op


class IntermediateTensorsFactory(Protocol):
    def __call__(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors: ...


def make_empty_wide_residual_intermediate_tensors_factory(
    hidden_size: int,
    num_residuals: int,
    residual_in_fp32: bool,
) -> IntermediateTensorsFactory:
    """Allocate the wide residual streams passed between pipeline stages."""

    def make_empty_intermediate_tensors(
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, hidden_size * num_residuals),
                    dtype=torch.float32 if residual_in_fp32 else dtype,
                    device=device,
                )
            }
        )

    return make_empty_intermediate_tensors


@triton.jit
def _rms_norm_store(
    mix: tl.tensor,
    weight_ptr: tl.tensor,
    out_ptr: tl.tensor,
    q_ptr: tl.tensor,
    scale_ptr: tl.tensor,
    row: tl.tensor,
    cols: tl.tensor,
    mask: tl.tensor,
    valid: tl.tensor,
    out_row_stride: tl.tensor,
    eps: tl.tensor,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    STORE_NORMED: tl.constexpr,
    QUANTIZE: tl.constexpr,
) -> None:
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    x = mix.to(w.dtype).to(tl.float32)
    variance = tldevice.div_rn(
        tl.sum(x * x, axis=0), tl.full([], HIDDEN_SIZE, tl.float32)
    )
    out = (x * tldevice.rsqrt(variance + eps) * w.to(tl.float32)).to(w.dtype)
    if STORE_NORMED:
        tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)
    if QUANTIZE:
        groups = tl.arange(0, BLOCK_SIZE // 32)
        offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
        y = tl.reshape(out.to(tl.float32), (BLOCK_SIZE // 32, 32))
        bits = (tl.max(tl.abs(y), axis=1) * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        exponent = (bits >> 23) & 0xFF
        mantissa = bits & 0x7FFFFF
        round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
        e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
        inv_scale = tl.where(
            e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True)
        )
        q = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
        tl.store(
            q_ptr + row * HIDDEN_SIZE + offs,
            q.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
            mask=(offs < HIDDEN_SIZE) & valid,
        )
        sf_offs = (
            (groups % 4)
            + (groups // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + (row // 128) * 128 * (HIDDEN_SIZE // 32)
        )
        e8m0 = tl.where(valid, e8m0, 0)
        tl.store(
            scale_ptr + sf_offs, e8m0.to(tl.uint8), mask=groups < HIDDEN_SIZE // 32
        )


@triton.jit(do_not_specialize=["num_tokens"])
def _fused_wide_read_rms_norm_kernel(
    streams_ptr: tl.tensor,
    read_logit_ptr: tl.tensor,
    weight_ptr: tl.tensor,
    out_ptr: tl.tensor,
    q_ptr: tl.tensor,
    scale_ptr: tl.tensor,
    read_logit2_ptr: tl.tensor,
    weight2_ptr: tl.tensor,
    out2_ptr: tl.tensor,
    q2_ptr: tl.tensor,
    scale2_ptr: tl.tensor,
    update_ptr: tl.tensor,
    extra_update_ptr: tl.tensor,
    write_logit_ptr: tl.tensor,
    retention_logit_ptr: tl.tensor,
    new_streams_ptr: tl.tensor,
    num_tokens: tl.tensor,
    streams_row_stride: tl.tensor,
    out_row_stride: tl.tensor,
    out2_row_stride: tl.tensor,
    update_row_stride: tl.tensor,
    extra_update_row_stride: tl.tensor,
    eps: tl.tensor,
    eps2: tl.tensor,
    max_forget: tl.tensor,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    STORE_NORMED: tl.constexpr,
    QUANTIZE: tl.constexpr,
    READ2: tl.constexpr,
    STORE_NORMED2: tl.constexpr,
    QUANTIZE2: tl.constexpr,
    WRITE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    valid = row < num_tokens
    if QUANTIZE or QUANTIZE2:
        mask = mask & valid
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row_ptr = streams_ptr + row * streams_row_stride
    if WRITE:
        update = tl.load(
            update_ptr + row * update_row_stride + cols, mask=mask, other=0.0
        ).to(tl.float32)
        if EXTRA_UPDATE:
            update += tl.load(
                extra_update_ptr + row * extra_update_row_stride + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
    mix = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    mix2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(row_ptr + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
        if WRITE:
            write = tl.sigmoid(tl.load(write_logit_ptr + s)) * 2.0
            retention = tl.fma(
                tl.sigmoid(-tl.load(retention_logit_ptr + s)), -max_forget, 1.0
            )
            x = tl.fma(update, write, x.to(tl.float32) * retention).to(x.dtype)
            tl.store(
                new_streams_ptr
                + row * HIDDEN_SIZE * NUM_STREAMS
                + s * HIDDEN_SIZE
                + cols,
                x,
                mask=mask,
            )
        logit = tl.load(read_logit_ptr + s).to(tl.float32)
        factor = tldevice.div_rn(
            tl.full([], 1.0, tl.float32), 1.0 + tldevice.exp(-logit)
        )
        mix = tl.fma(factor.to(x.dtype).to(tl.float32), x.to(tl.float32), mix)
        if READ2:
            logit2 = tl.load(read_logit2_ptr + s).to(tl.float32)
            factor2 = tldevice.div_rn(
                tl.full([], 1.0, tl.float32), 1.0 + tldevice.exp(-logit2)
            )
            mix2 = tl.fma(factor2.to(x.dtype).to(tl.float32), x.to(tl.float32), mix2)
    _rms_norm_store(
        mix,
        weight_ptr,
        out_ptr,
        q_ptr,
        scale_ptr,
        row,
        cols,
        mask,
        valid,
        out_row_stride,
        eps,
        HIDDEN_SIZE,
        BLOCK_SIZE,
        STORE_NORMED,
        QUANTIZE,
    )
    if READ2:
        _rms_norm_store(
            mix2,
            weight2_ptr,
            out2_ptr,
            q2_ptr,
            scale2_ptr,
            row,
            cols,
            mask,
            valid,
            out2_row_stride,
            eps2,
            HIDDEN_SIZE,
            BLOCK_SIZE,
            STORE_NORMED2,
            QUANTIZE2,
        )


_Outputs = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


def _read_outputs(
    streams: torch.Tensor, weight: torch.Tensor, store_normed: bool, quantize: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shape = (streams.shape[0], weight.shape[0])
    num_scales = (streams.shape[0] + 127) // 128 * 128 * (weight.shape[0] // 32)
    return (
        streams.new_empty(shape if store_normed else (0,), dtype=weight.dtype),
        streams.new_empty(shape if quantize else (0,), dtype=torch.float8_e4m3fn),
        streams.new_empty((num_scales if quantize else 0,), dtype=torch.uint8),
    )


def _fused_wide_write_read_rms_norm_fake(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
    glp_dirs: torch.Tensor | None = None,
    glp_alphas: torch.Tensor | None = None,
    glp_rows: torch.Tensor | None = None,
) -> _Outputs:
    del glp_dirs, glp_alphas, glp_rows
    new_streams = (
        torch.empty_like(streams, memory_format=torch.contiguous_format)
        if update is not None
        else streams.new_empty((0,))
    )
    return (
        new_streams,
        *_read_outputs(streams, weight, store_normed, quantize),
        *_read_outputs(
            streams, weight if weight2 is None else weight2, store_normed2, quantize2
        ),
    )


def _fused_wide_write_read_rms_norm(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
    glp_dirs: torch.Tensor | None = None,
    glp_alphas: torch.Tensor | None = None,
    glp_rows: torch.Tensor | None = None,
) -> _Outputs:
    if (
        update is not None
        and streams.is_contiguous()
        and not torch.compiler.is_compiling()
    ):
        new_streams = streams
        out, q, scales = _read_outputs(streams, weight, store_normed, quantize)
        out2, q2, scales2 = _read_outputs(
            streams, weight if weight2 is None else weight2, store_normed2, quantize2
        )
        outputs: _Outputs = (new_streams, out, q, scales, out2, q2, scales2)
    else:
        outputs = _fused_wide_write_read_rms_norm_fake(
            streams,
            update,
            extra_update,
            write_logit,
            retention_logit,
            max_forget,
            read_logit,
            weight,
            eps,
            store_normed,
            quantize,
            read_logit2,
            weight2,
            eps2,
            store_normed2,
            quantize2,
        )
        new_streams, out, q, scales, out2, q2, scales2 = outputs
    read2 = read_logit2 is not None
    if not read2:
        read_logit2, weight2, eps2 = read_logit, weight, eps
        store_normed2, quantize2 = store_normed, quantize
        out2, q2, scales2 = out, q, scales
    assert read_logit2 is not None and weight2 is not None, (
        "read_logit2 without weight2"
    )
    num_tokens, width = streams.shape
    hidden_size = weight.shape[0]
    num_streams = width // hidden_size
    assert streams.stride(1) == 1 and width == num_streams * hidden_size, (
        streams.stride(),
        width,
        hidden_size,
    )
    for logit, w in ((read_logit, weight), (read_logit2, weight2)):
        assert w.shape == (hidden_size,) and w.is_contiguous(), w.shape
        assert logit.shape == (num_streams,) and logit.is_contiguous(), logit.shape
    if num_tokens == 0:
        return outputs
    write = update is not None
    if update is not None:
        assert streams.dtype in (torch.float32, update.dtype), streams.dtype
        assert update.shape == (num_tokens, hidden_size) and update.stride(1) == 1, (
            update.shape,
            update.stride(),
        )
    else:
        update = streams
    if extra_update is not None:
        assert extra_update.shape == update.shape and extra_update.stride(1) == 1, (
            extra_update.shape,
            extra_update.stride(),
        )
    (
        orig_new_streams,
        orig_out,
        orig_q,
        orig_scales,
        orig_out2,
        orig_q2,
        orig_scales2,
    ) = outputs
    if (
        hidden_size == 3072
        and num_streams == 3
        and streams.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight2.dtype == torch.bfloat16
        and read_logit.dtype == torch.float32
        and read_logit2.dtype == torch.float32
        and streams.stride(0) % 8 == 0
        and (not store_normed or orig_out.stride(0) % 8 == 0)
        and (not (read2 and store_normed2) or orig_out2.stride(0) % 8 == 0)
        and (
            not write
            or (
                update.dtype == torch.bfloat16
                and update.stride(0) % 8 == 0
                and (
                    extra_update is None
                    or (
                        extra_update.dtype == torch.bfloat16
                        and extra_update.stride(0) % 8 == 0
                    )
                )
                and write_logit is not None
                and write_logit.dtype == torch.float32
                and write_logit.is_contiguous()
                and retention_logit is not None
                and retention_logit.dtype == torch.float32
                and retention_logit.is_contiguous()
            )
        )
        and os.environ.get("SPARK_M5_WIDE_RES_CUDA", "1") != "0"
        and ensure_sm121_ops_loaded()
    ):
        torch.ops.m5nano_sm121.wide_write_read_rmsnorm_mxfp8(
            streams,
            update if write else None,
            extra_update if write else None,
            write_logit if write else None,
            retention_logit if write else None,
            max_forget if write else 0.0,
            read_logit,
            weight,
            eps,
            store_normed,
            quantize,
            orig_out,
            orig_q,
            orig_scales,
            read_logit2 if read2 else None,
            weight2 if read2 else None,
            eps2,
            read2 and store_normed2,
            read2 and quantize2,
            orig_out2,
            orig_q2,
            orig_scales2,
            orig_new_streams,
            glp_dirs,
            glp_alphas,
            glp_rows,
        )
        return outputs
    if glp_dirs is not None:
        raise RuntimeError(
            "GLP steering requires SM121 native wide_write_read_rmsnorm_mxfp8 "
            "(ensure SPARK_M5_WIDE_RES_CUDA=1 and hidden_size=3072, num_streams=3)."
        )
    if not store_normed:
        out = streams
    if not store_normed2:
        out2 = streams
    if not quantize:
        q = scales = streams
    if not quantize2:
        q2 = scales2 = streams
    num_rows = (
        scales.numel() // (hidden_size // 32)
        if quantize
        else scales2.numel() // (hidden_size // 32)
        if quantize2
        else num_tokens
    )
    block_size = triton.next_power_of_2(hidden_size)
    _fused_wide_read_rms_norm_kernel[(num_rows,)](
        streams,
        read_logit,
        weight,
        out,
        q,
        scales,
        read_logit2,
        weight2,
        out2,
        q2,
        scales2,
        update,
        update if extra_update is None else extra_update,
        write_logit if write else read_logit,
        retention_logit if write else read_logit,
        new_streams if write else streams,
        num_tokens,
        streams.stride(0),
        out.stride(0),
        out2.stride(0),
        update.stride(0),
        0 if extra_update is None else extra_update.stride(0),
        eps,
        eps2,
        max_forget if write else 0.0,
        NUM_STREAMS=num_streams,
        HIDDEN_SIZE=hidden_size,
        BLOCK_SIZE=block_size,
        STORE_NORMED=store_normed,
        QUANTIZE=quantize,
        READ2=read2,
        STORE_NORMED2=read2 and store_normed2,
        QUANTIZE2=read2 and quantize2,
        WRITE=write,
        EXTRA_UPDATE=extra_update is not None,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=min(max(block_size // 256, 4), 16),
        enable_fp_fusion=False,
    )
    return outputs


direct_register_custom_op(
    op_name="mistral_large5_fused_wide_write_read_rms_norm",
    op_func=_fused_wide_write_read_rms_norm,
    fake_impl=_fused_wide_write_read_rms_norm_fake,
)


class WideResidualReadout(nn.Module):
    """Mixes the residual streams into one model-width tensor."""

    def __init__(self, num_residuals: int) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = nn.Parameter(torch.empty(num_residuals, dtype=torch.float32))

    def read(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        factors = torch.sigmoid(self.read_logit.float())
        return torch.matmul(factors.to(residuals.dtype), residuals)

    def read_normed(self, hidden_states: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        return norm(self.read(hidden_states).to(norm.weight.dtype))


WideReadResult = tuple[torch.Tensor | None, torch.Tensor | QuantizedActivation]


class WideRead(NamedTuple):
    """A read+norm of the streams, and the linear it feeds if pre-quantized."""

    readout: WideResidualReadout
    norm: RMSNorm
    linear: nn.Module | None = None
    store_normed: bool = True


class WideResidualConnection(WideResidualReadout):
    """Reads a sublayer's input from the residual streams and writes its output."""

    def __init__(self, num_residuals: int, max_forget: float) -> None:
        super().__init__(num_residuals)
        self.max_forget = max_forget
        self.write_logit = nn.Parameter(torch.empty(num_residuals, dtype=torch.float32))
        self.retention_logit = nn.Parameter(
            torch.empty(num_residuals, dtype=torch.float32)
        )

    def write(self, hidden_states: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        shape = (1,) * (residuals.ndim - 2) + (self.num_residuals, 1)
        write = 2 * torch.sigmoid(self.write_logit.float())
        write = write.to(residuals.dtype).view(shape)
        retention = 1 - self.max_forget * torch.sigmoid(-self.retention_logit.float())
        retention = retention.to(residuals.dtype).view(shape)
        return torch.addcmul(
            residuals * retention,
            update.to(residuals.dtype).unsqueeze(-2),
            write,
        ).flatten(-2)

    def write_and_read(
        self,
        hidden_states: torch.Tensor,
        update: torch.Tensor,
        extra_update: torch.Tensor | None,
        reads: tuple[WideRead, ...],
        *,
        reduce_update: bool = False,
        glp_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:
        return wide_reads(
            hidden_states,
            reads,
            (self, update, extra_update),
            reduce_update=reduce_update,
            glp_tensors=glp_tensors,
        )


def _apply_glp_projection_ref(
    x: torch.Tensor,
    glp_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    if glp_tensors is None:
        return x
    dirs, alphas, rows = glp_tensors
    row_mask = (rows[: x.shape[0]] != 0).unsqueeze(-1)
    xf = x.float()
    dots = xf @ dirs.t()
    delta = (dots * alphas.unsqueeze(0)) @ dirs
    steered = (xf - delta).to(x.dtype)
    return torch.where(row_mask, steered, x)


def wide_reads(
    streams: torch.Tensor,
    reads: tuple[WideRead, ...],
    write: tuple[WideResidualConnection, torch.Tensor, torch.Tensor | None]
    | None = None,
    *,
    reduce_update: bool = False,
    glp_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:
    """Optional write, then up to two read+RMSNorms (+ MXFP8 quant) in one kernel."""
    connection, update, extra_update = write if write is not None else (None,) * 3
    weight = reads[0].norm.weight
    if not (
        current_platform.is_cuda()
        and not envs.VLLM_BATCH_INVARIANT
        and weight.dtype in (torch.bfloat16, torch.float16)
        and streams.dtype in (torch.float32, weight.dtype)
    ):
        if connection is not None:
            assert update is not None, "a write needs an update"
            if reduce_update:
                update = tensor_model_parallel_all_reduce(update)
            if extra_update is not None:
                update = update + extra_update
            streams = connection.write(streams, update)
        normed = [
            read.norm(
                _apply_glp_projection_ref(
                    read.readout.read(streams).to(read.norm.weight.dtype),
                    glp_tensors,
                )
            )
            for read in reads
        ]
        return streams, tuple((x, x) for x in normed)
    quantize = [
        r.linear is not None
        and weight.dtype == torch.bfloat16
        and weight.shape[0] % 128 == 0
        and get_input_quant_key(r.linear) == kMxfp8Dynamic
        for r in reads
    ]
    store_normed = [
        r.store_normed or not q for r, q in zip(reads, quantize, strict=True)
    ]
    args = [
        (r.readout.read_logit, r.norm.weight, r.norm.variance_epsilon, s, q)
        for r, s, q in zip(reads, store_normed, quantize, strict=True)
    ]
    if connection is not None and reduce_update:
        # Ensure the fused AR+wide-residual custom op is registered.
        import vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual  # noqa: F401, E501

        op = torch.ops.vllm.mistral_large5_fused_allreduce_wide_write_read_rms_norm
    else:
        op = torch.ops.vllm.mistral_large5_fused_wide_write_read_rms_norm
    glp_args = glp_tensors if glp_tensors is not None else (None, None, None)
    new_streams, *outputs = op(
        streams,
        update,
        extra_update,
        connection.write_logit if connection is not None else None,
        connection.retention_logit if connection is not None else None,
        connection.max_forget if connection is not None else 0.0,
        *args[0],
        *(args[1] if len(args) == 2 else (None, None, 0.0, False, False)),
        *glp_args,
    )
    results = tuple(
        (
            normed if s else None,
            QuantizedActivation(
                data=data,
                scale=scale,
                orig_dtype=weight.dtype,
                orig_shape=data.shape,
                quant_key=kMxfp8Dynamic,
            )
            if q
            else normed,
        )
        for s, q, (normed, data, scale) in zip(
            store_normed, quantize, (outputs[:3], outputs[3:]), strict=False
        )
    )
    return (new_streams if connection is not None else streams), results


def slice_quantized_activation_128(
    x: torch.Tensor | QuantizedActivation,
    start: int,
    end: int,
) -> torch.Tensor | QuantizedActivation:
    """Zero-copy row slice of a `QuantizedActivation` at a 128-row boundary."""
    assert start >= 0 and (start % 128) == 0 and start <= end, (start, end)
    if not isinstance(x, QuantizedActivation):
        return x[start:end]
    rows = end - start
    cols = int(x.data.shape[-1])
    assert (cols % 32) == 0, cols
    groups = cols // 32
    scale_start = start * groups
    scale_end = scale_start + ((rows + 127) // 128) * 128 * groups
    return QuantizedActivation(
        data=x.data[start:end],
        scale=x.scale[scale_start:scale_end],
        orig_dtype=x.orig_dtype,
        orig_shape=(rows, cols),
        quant_key=x.quant_key,
    )


def _pack_wide_read_results(
    store_normed: list[bool],
    quantize: list[bool],
    weight_dtype: torch.dtype,
    pair1: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    pair2: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[WideReadResult, ...]:
    return tuple(
        (
            normed if s else None,
            QuantizedActivation(
                data=data,
                scale=scale,
                orig_dtype=weight_dtype,
                orig_shape=data.shape,
                quant_key=kMxfp8Dynamic,
            )
            if q
            else normed,
        )
        for s, q, (normed, data, scale) in zip(
            store_normed, quantize, (pair1, pair2), strict=False
        )
    )


def wide_reads_split_128(
    streams: torch.Tensor,
    reads: tuple[WideRead, ...],
    m0: int,
    connection: WideResidualConnection,
    update0: torch.Tensor,
    extra_update0: torch.Tensor,
    on_half0_ready: Callable[[tuple[WideReadResult, ...]], None] | None,
    get_extra_update1: Callable[[], torch.Tensor],
    update1: torch.Tensor,
    *,
    glp_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:
    """Two-half (`[0:m0]`, `[m0:M]`, `m0 % 128 == 0`) in-place wide residual write+read.

    Executes Half 0 directly into the `[0:m0]` region of full-size output buffers,
    invokes `on_half0_ready(half0_results)` while Half 1's peer collective is still
    in flight on `comm_stream`, then joins `get_extra_update1()` and completes
    `[m0:M]` in-place without intermediate concatenations or extra copies.
    """
    num_tokens, width = streams.shape
    weight = reads[0].norm.weight
    hidden_size = int(weight.shape[0])
    num_streams = width // hidden_size
    read2 = len(reads) == 2

    can_native_split = (
        0 < m0 < num_tokens
        and (m0 % 128) == 0
        and len(reads) in (1, 2)
        and current_platform.is_cuda()
        and not envs.VLLM_BATCH_INVARIANT
        and not torch.compiler.is_compiling()
        and hidden_size == 3072
        and num_streams == 3
        and width == num_streams * hidden_size
        and streams.is_contiguous()
        and streams.dtype == torch.bfloat16
        and update0.dtype == torch.bfloat16
        and update1.dtype == torch.bfloat16
        and extra_update0.dtype == torch.bfloat16
        and update0.stride(1) == 1
        and update1.stride(1) == 1
        and extra_update0.stride(1) == 1
        and (update0.stride(0) % 8) == 0
        and (update1.stride(0) % 8) == 0
        and (extra_update0.stride(0) % 8) == 0
        and connection.write_logit.dtype == torch.float32
        and connection.write_logit.is_contiguous()
        and connection.retention_logit.dtype == torch.float32
        and connection.retention_logit.is_contiguous()
        and all(
            r.norm.weight.shape == (hidden_size,)
            and r.norm.weight.dtype == torch.bfloat16
            and r.norm.weight.is_contiguous()
            and r.readout.read_logit.shape == (num_streams,)
            and r.readout.read_logit.dtype == torch.float32
            and r.readout.read_logit.is_contiguous()
            for r in reads
        )
        and os.environ.get("SPARK_M5_WIDE_RES_CUDA", "1") != "0"
        and ensure_sm121_ops_loaded()
    )
    if not can_native_split:
        extra_update1 = get_extra_update1()
        full_update = torch.cat((update0, update1), dim=0)
        full_extra = torch.cat((extra_update0, extra_update1), dim=0)
        return wide_reads(
            streams,
            reads,
            (connection, full_update, full_extra),
            reduce_update=False,
            glp_tensors=glp_tensors,
        )

    quantize = [
        r.linear is not None
        and weight.dtype == torch.bfloat16
        and weight.shape[0] % 128 == 0
        and get_input_quant_key(r.linear) == kMxfp8Dynamic
        for r in reads
    ]
    store_normed = [
        r.store_normed or not q for r, q in zip(reads, quantize, strict=True)
    ]

    out1, q1, scales1 = _read_outputs(
        streams, reads[0].norm.weight, store_normed[0], quantize[0]
    )
    if read2:
        out2, q2, scales2 = _read_outputs(
            streams, reads[1].norm.weight, store_normed[1], quantize[1]
        )
    else:
        out2 = q2 = scales2 = streams.new_empty((0,))

    groups = hidden_size // 32  # 96
    sc_split = m0 * groups

    s0 = streams[:m0]
    o1_0 = out1[:m0] if store_normed[0] else out1
    q1_0 = q1[:m0] if quantize[0] else q1
    sc1_0 = scales1[:sc_split] if quantize[0] else scales1
    o2_0 = out2[:m0] if (read2 and store_normed[1]) else out2
    q2_0 = q2[:m0] if (read2 and quantize[1]) else q2
    sc2_0 = scales2[:sc_split] if (read2 and quantize[1]) else scales2

    glp_dirs_0 = glp_tensors[0] if glp_tensors is not None else None
    glp_alphas_0 = glp_tensors[1] if glp_tensors is not None else None
    glp_rows_0 = glp_tensors[2][:m0] if glp_tensors is not None else None
    glp_rows_1 = glp_tensors[2][m0:] if glp_tensors is not None else None

    torch.ops.m5nano_sm121.wide_write_read_rmsnorm_mxfp8(
        s0,
        update0,
        extra_update0,
        connection.write_logit,
        connection.retention_logit,
        connection.max_forget,
        reads[0].readout.read_logit,
        reads[0].norm.weight,
        reads[0].norm.variance_epsilon,
        store_normed[0],
        quantize[0],
        o1_0,
        q1_0,
        sc1_0,
        reads[1].readout.read_logit if read2 else None,
        reads[1].norm.weight if read2 else None,
        reads[1].norm.variance_epsilon if read2 else 0.0,
        read2 and store_normed[1],
        read2 and quantize[1],
        o2_0,
        q2_0,
        sc2_0,
        s0,
        glp_dirs_0,
        glp_alphas_0,
        glp_rows_0,
    )

    if on_half0_ready is not None:
        half0_results = _pack_wide_read_results(
            store_normed,
            quantize,
            weight.dtype,
            (o1_0, q1_0, sc1_0),
            (o2_0, q2_0, sc2_0),
        )
        on_half0_ready(half0_results)

    extra_update1 = get_extra_update1()
    if not (
        extra_update1.dtype == torch.bfloat16
        and extra_update1.stride(1) == 1
        and (extra_update1.stride(0) % 8) == 0
    ):
        extra_update1 = extra_update1.to(torch.bfloat16).contiguous()

    s1 = streams[m0:]
    o1_1 = out1[m0:] if store_normed[0] else out1
    q1_1 = q1[m0:] if quantize[0] else q1
    sc1_1 = scales1[sc_split:] if quantize[0] else scales1
    o2_1 = out2[m0:] if (read2 and store_normed[1]) else out2
    q2_1 = q2[m0:] if (read2 and quantize[1]) else q2
    sc2_1 = scales2[sc_split:] if (read2 and quantize[1]) else scales2

    torch.ops.m5nano_sm121.wide_write_read_rmsnorm_mxfp8(
        s1,
        update1,
        extra_update1,
        connection.write_logit,
        connection.retention_logit,
        connection.max_forget,
        reads[0].readout.read_logit,
        reads[0].norm.weight,
        reads[0].norm.variance_epsilon,
        store_normed[0],
        quantize[0],
        o1_1,
        q1_1,
        sc1_1,
        reads[1].readout.read_logit if read2 else None,
        reads[1].norm.weight if read2 else None,
        reads[1].norm.variance_epsilon if read2 else 0.0,
        read2 and store_normed[1],
        read2 and quantize[1],
        o2_1,
        q2_1,
        sc2_1,
        s1,
        glp_dirs_0,
        glp_alphas_0,
        glp_rows_1,
    )

    full_results = _pack_wide_read_results(
        store_normed,
        quantize,
        weight.dtype,
        (out1, q1, scales1),
        (out2, q2, scales2),
    )
    return streams, full_results
