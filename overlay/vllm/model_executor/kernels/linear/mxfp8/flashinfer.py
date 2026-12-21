# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import torch
from torch.nn.parameter import Parameter

from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    mxfp8_e4m3_quantize,
    swizzle_mxfp8_scale,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils import flashinfer as vllm_flashinfer
from vllm.utils.flashinfer import has_flashinfer, has_flashinfer_cutedsl
from vllm.utils.torch_utils import direct_register_custom_op

from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig

_SMALL_M_GEMV_MAX_K = 8192
def _sm121_small_m_gemv_max_tokens() -> int:
    if os.environ.get("SPARK_M5_SMALL_M_MXFP8_GEMV", "1") in (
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
    # Deferred import: mistral_large5's package __init__ transitively imports
    # this module (sp_residual), so a top-level import would be circular.
    from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
        ensure_sm121_ops_loaded,
    )

    if not (
        ensure_sm121_ops_loaded()
        and hasattr(torch.ops.m5nano_sm121, "mxfp8_small_m_gemv")
    ):
        return 0
    raw = int(os.environ.get("SPARK_M5_SMALL_M_MXFP8_MAX_M", "8"))
    return max(0, min(raw, 8))


def _sm121_mxfp8_linear_dispatch(
    x_bf16: torch.Tensor | None,
    q_fp8: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    max_small_m: int,
) -> torch.Tensor:
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if q_fp8 is not None:
        num_rows = int(q_fp8.shape[0])
    else:
        assert x_bf16 is not None
        num_rows = int(x_bf16.shape[0])

    if (
        1 <= num_rows <= max_small_m
        and k <= _SMALL_M_GEMV_MAX_K
        and (k % 128) == 0
        and weight.is_cuda
        and weight.is_contiguous()
        and weight_scale.is_contiguous()
        and weight_scale.dtype == torch.uint8
        and weight_scale.numel() == (((n + 127) // 128) * 128) * (k // 32)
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
        if q_fp8 is not None and q_scale is not None:
            if (
                q_fp8.is_contiguous()
                and q_scale.is_contiguous()
                and q_scale.dtype == torch.uint8
            ):
                output = torch.empty(
                    (num_rows, n), dtype=torch.bfloat16, device=weight.device
                )
                torch.ops.m5nano_sm121.mxfp8_small_m_gemv(
                    None,
                    q_fp8,
                    q_scale,
                    weight,
                    weight_scale,
                    bias,
                    output,
                )
                return output
        elif x_bf16 is not None and x_bf16.dtype == torch.bfloat16:
            x_2d = x_bf16 if x_bf16.stride(1) == 1 else x_bf16.contiguous()
            output = torch.empty(
                (num_rows, n), dtype=torch.bfloat16, device=weight.device
            )
            torch.ops.m5nano_sm121.mxfp8_small_m_gemv(
                x_2d,
                None,
                None,
                weight,
                weight_scale,
                bias,
                output,
            )
            return output

    if q_fp8 is not None and q_scale is not None:
        input_mxfp8, input_scale = q_fp8, q_scale
    else:
        assert x_bf16 is not None
        input_mxfp8, input_scale = mxfp8_e4m3_quantize(
            x_bf16, is_sf_swizzled_layout=True
        )

    w_contig = weight if weight.is_contiguous() else weight.contiguous()
    output = vllm_flashinfer.mm_mxfp8(
        input_mxfp8,
        w_contig.t(),
        input_scale,
        weight_scale,
        out_dtype=torch.bfloat16,
        backend="auto",
    )
    if bias is not None:
        output = output + bias
    return output


def _sm121_mxfp8_linear_dispatch_fake(
    x_bf16: torch.Tensor | None,
    q_fp8: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    max_small_m: int,
) -> torch.Tensor:
    del q_scale, weight_scale, bias, max_small_m
    src = q_fp8 if q_fp8 is not None else x_bf16
    assert src is not None
    return torch.empty(
        (src.shape[0], weight.shape[0]),
        dtype=torch.bfloat16,
        device=weight.device,
    )


direct_register_custom_op(
    op_name="sm121_mxfp8_linear_dispatch",
    op_func=_sm121_mxfp8_linear_dispatch,
    fake_impl=_sm121_mxfp8_linear_dispatch_fake,
)


def _sm121_mxfp8_linear_into_packed(
    packed_buf: torch.Tensor,
    col_offset: int,
    num_cols: int,
    x_bf16: torch.Tensor | None,
    q_fp8: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    max_small_m: int,
) -> None:
    n, k = int(weight.shape[0]), int(weight.shape[1])
    assert n == num_cols, (n, num_cols)
    if q_fp8 is not None:
        num_rows = int(q_fp8.shape[0])
    else:
        assert x_bf16 is not None
        num_rows = int(x_bf16.shape[0])
    if num_rows == 0 or n == 0:
        return

    out_view = packed_buf.narrow(1, col_offset, num_cols)
    if (
        1 <= num_rows <= max_small_m
        and k <= _SMALL_M_GEMV_MAX_K
        and (k % 128) == 0
        and weight.is_cuda
        and weight.is_contiguous()
        and weight_scale.is_contiguous()
        and weight_scale.dtype == torch.uint8
        and weight_scale.numel() == (((n + 127) // 128) * 128) * (k // 32)
        and out_view.is_cuda
        and out_view.dtype == torch.bfloat16
        and out_view.stride(1) == 1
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
        if q_fp8 is not None and q_scale is not None:
            if (
                q_fp8.is_contiguous()
                and q_scale.is_contiguous()
                and q_scale.dtype == torch.uint8
            ):
                torch.ops.m5nano_sm121.mxfp8_small_m_gemv(
                    None,
                    q_fp8,
                    q_scale,
                    weight,
                    weight_scale,
                    bias,
                    out_view,
                )
                return
        elif x_bf16 is not None and x_bf16.dtype == torch.bfloat16:
            x_2d = x_bf16 if x_bf16.stride(1) == 1 else x_bf16.contiguous()
            torch.ops.m5nano_sm121.mxfp8_small_m_gemv(
                x_2d,
                None,
                None,
                weight,
                weight_scale,
                bias,
                out_view,
            )
            return

    res = _sm121_mxfp8_linear_dispatch(
        x_bf16,
        q_fp8,
        q_scale,
        weight,
        weight_scale,
        bias,
        0,
    )
    out_view.copy_(res)


def _sm121_mxfp8_linear_into_packed_fake(
    packed_buf: torch.Tensor,
    col_offset: int,
    num_cols: int,
    x_bf16: torch.Tensor | None,
    q_fp8: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    max_small_m: int,
) -> None:
    del (
        packed_buf,
        col_offset,
        num_cols,
        x_bf16,
        q_fp8,
        q_scale,
        weight,
        weight_scale,
        bias,
        max_small_m,
    )
    return None


direct_register_custom_op(
    op_name="sm121_mxfp8_linear_into_packed",
    op_func=_sm121_mxfp8_linear_into_packed,
    mutates_args=["packed_buf"],
    fake_impl=_sm121_mxfp8_linear_into_packed_fake,
)


class FlashInferCutlassMxfp8LinearKernel(Mxfp8LinearKernel):
    """MXFP8 W8A8 GEMM via FlashInfer (B12x/auto on SM12x, CUTLASS on SM100+)."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not (
            current_platform.is_cuda() and current_platform.has_device_capability(100)
        ):
            return False, "requires >=sm_100 (Blackwell)"
        if not has_flashinfer():
            return False, "requires FlashInfer"
        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def input_quant_key(self) -> QuantKey:
        # Activations use FlashInfer's F8_128x4 swizzled scale layout.
        return kMxfp8Dynamic

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data  # [N, K]
        N, K = weight.shape

        scale_k = K // MXFP8_BLOCK_SIZE
        weight_scale_2d = layer.weight_scale.data[:N, :scale_k].contiguous()
        weight_scale_swizzled = swizzle_mxfp8_scale(weight_scale_2d, M=N, K=K)

        layer.weight = Parameter(weight.contiguous(), requires_grad=False)
        layer.weight_scale = Parameter(
            weight_scale_swizzled.contiguous(), requires_grad=False
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = layer.weight
        weight_scale = layer.weight_scale
        N, K = weight.shape

        min_dim = 128

        assert min_dim <= K, (
            f"mm_mxfp8 requires K >= {min_dim}, got K={K}. "
            f"in_features is too small for mm_mxfp8."
        )
        assert K % MXFP8_BLOCK_SIZE == 0, (
            f"mm_mxfp8 requires K to be divisible by {MXFP8_BLOCK_SIZE}, got K={K}."
        )
        assert min_dim <= N, (
            f"mm_mxfp8 requires N >= {min_dim}, got N={N}. "
            f"out_features is too small for mm_mxfp8."
        )

        qa = as_quantized_activation(x, self.input_quant_key())
        if qa is not None:
            out_dtype, input_shape = qa.orig_dtype, qa.orig_shape
        else:
            assert isinstance(x, torch.Tensor)
            out_dtype, input_shape = x.dtype, x.shape

        max_small_m = _sm121_small_m_gemv_max_tokens()
        if (
            max_small_m > 0
            and out_dtype == torch.bfloat16
            and K <= _SMALL_M_GEMV_MAX_K
            and (K % 128) == 0
        ):
            if qa is not None:
                output = torch.ops.vllm.sm121_mxfp8_linear_dispatch(
                    None,
                    qa.data,
                    qa.scale,
                    weight,
                    weight_scale,
                    bias,
                    max_small_m,
                )
            else:
                assert isinstance(x, torch.Tensor)
                output = torch.ops.vllm.sm121_mxfp8_linear_dispatch(
                    x.view(-1, K),
                    None,
                    None,
                    weight,
                    weight_scale,
                    bias,
                    max_small_m,
                )
            return output.view(*input_shape[:-1], N)

        if qa is not None:
            input_mxfp8, input_scale = qa.data, qa.scale
        else:
            assert isinstance(x, torch.Tensor)
            input_mxfp8, input_scale = mxfp8_e4m3_quantize(
                x.view(-1, K), is_sf_swizzled_layout=True
            )

        if not weight.is_contiguous():
            weight = weight.contiguous()

        backend = (
            "auto"
            if (
                current_platform.is_cuda()
                and current_platform.is_device_capability_family(120)
            )
            else "cutlass"
        )
        output = vllm_flashinfer.mm_mxfp8(
            input_mxfp8,
            weight.t(),
            input_scale,
            weight_scale,
            out_dtype=out_dtype,
            backend=backend,
        )

        if bias is not None:
            output = output + bias

        output_shape = (*input_shape[:-1], N)
        return output.view(output_shape)


class FlashInferCutedslMxfp8LinearKernel(Mxfp8LinearKernel):
    """MXFP8 W8A8 GEMM via FlashInfer CuTe-DSL (SM100/SM103)."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
        ):
            return False, "requires sm_100/sm_103 (Blackwell)"
        if not has_flashinfer_cutedsl():
            return False, "requires FlashInfer CuTe-DSL module"
        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def input_quant_key(self) -> QuantKey:
        # Activations use FlashInfer's F8_128x4 swizzled scale layout.
        return kMxfp8Dynamic

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data  # [N, K]
        N, K = weight.shape

        scale_k = K // MXFP8_BLOCK_SIZE
        weight_scale_2d = layer.weight_scale.data[:N, :scale_k].contiguous()
        weight_scale_swizzled = swizzle_mxfp8_scale(weight_scale_2d, M=N, K=K)

        # Store weight column-major [K, N] as mm_mxfp8 expects for operand B.
        layer.weight = Parameter(weight.contiguous().t(), requires_grad=False)
        layer.weight_scale = Parameter(
            weight_scale_swizzled.contiguous(), requires_grad=False
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = layer.weight  # [K, N], column-major
        weight_scale = layer.weight_scale
        K, N = weight.shape

        min_dim = 128

        assert min_dim <= K, (
            f"mm_mxfp8 requires K >= {min_dim}, got K={K}. "
            f"in_features is too small for mm_mxfp8."
        )
        assert K % MXFP8_BLOCK_SIZE == 0, (
            f"mm_mxfp8 requires K to be divisible by {MXFP8_BLOCK_SIZE}, got K={K}."
        )
        assert min_dim <= N, (
            f"mm_mxfp8 requires N >= {min_dim}, got N={N}. "
            f"out_features is too small for mm_mxfp8."
        )

        qa = as_quantized_activation(x, self.input_quant_key())
        if qa is not None:
            input_mxfp8, input_scale = qa.data, qa.scale
            out_dtype, input_shape = qa.orig_dtype, qa.orig_shape
        else:
            assert isinstance(x, torch.Tensor)
            out_dtype, input_shape = x.dtype, x.shape
            input_mxfp8, input_scale = mxfp8_e4m3_quantize(
                x.view(-1, K), is_sf_swizzled_layout=True
            )

        if not weight.t().is_contiguous():
            weight = weight.t().contiguous().t()

        output = vllm_flashinfer.mm_mxfp8(
            input_mxfp8,
            weight,
            input_scale,
            weight_scale,
            out_dtype=out_dtype,
            backend="cutedsl",
        )

        if bias is not None:
            output = output + bias

        output_shape = (*input_shape[:-1], N)
        return output.view(output_shape)


class FlashInferAutoMxfp8LinearKernel(Mxfp8LinearKernel):
    """MXFP8 W8A8 GEMM via FlashInfer with backend='auto' (CUTLASS / CuTe-DSL / TRTLLM)."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
        ):
            return False, "requires sm_100/sm_103 (Blackwell)"
        if not has_flashinfer():
            return False, "requires FlashInfer"
        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def input_quant_key(self) -> QuantKey:
        # Activations use FlashInfer's F8_128x4 swizzled scale layout.
        return kMxfp8Dynamic

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data  # [N, K]
        N, K = weight.shape

        scale_k = K // MXFP8_BLOCK_SIZE
        weight_scale_2d = layer.weight_scale.data[:N, :scale_k].contiguous()
        weight_scale_swizzled = swizzle_mxfp8_scale(weight_scale_2d, M=N, K=K)

        # Store weight column-major [K, N] as mm_mxfp8 expects for operand B.
        layer.weight = Parameter(weight.contiguous().t(), requires_grad=False)
        layer.weight_scale = Parameter(
            weight_scale_swizzled.contiguous(), requires_grad=False
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = layer.weight  # [K, N], column-major
        weight_scale = layer.weight_scale
        K, N = weight.shape

        min_dim = 128

        assert min_dim <= K, (
            f"mm_mxfp8 requires K >= {min_dim}, got K={K}. "
            f"in_features is too small for mm_mxfp8."
        )
        assert K % MXFP8_BLOCK_SIZE == 0, (
            f"mm_mxfp8 requires K to be divisible by {MXFP8_BLOCK_SIZE}, got K={K}."
        )
        assert min_dim <= N, (
            f"mm_mxfp8 requires N >= {min_dim}, got N={N}. "
            f"out_features is too small for mm_mxfp8."
        )

        qa = as_quantized_activation(x, self.input_quant_key())
        if qa is not None:
            input_mxfp8, input_scale = qa.data, qa.scale
            out_dtype, input_shape = qa.orig_dtype, qa.orig_shape
        else:
            assert isinstance(x, torch.Tensor)
            out_dtype, input_shape = x.dtype, x.shape
            input_mxfp8, input_scale = mxfp8_e4m3_quantize(
                x.view(-1, K), is_sf_swizzled_layout=True
            )

        if not weight.t().is_contiguous():
            weight = weight.t().contiguous().t()

        output = vllm_flashinfer.mm_mxfp8(
            input_mxfp8,
            weight,
            input_scale,
            weight_scale,
            out_dtype=out_dtype,
            backend="auto",
        )

        if bias is not None:
            output = output + bias

        output_shape = (*input_shape[:-1], N)
        return output.view(output_shape)


# The base vLLM registry (`vllm.model_executor.kernels.linear`) imports this
# legacy class name; keep it bound to the backend='auto' implementation.
FlashInferTrtllmMxfp8LinearKernel = FlashInferAutoMxfp8LinearKernel
