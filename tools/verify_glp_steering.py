#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""GPU parity test for Mistral 5 Nano GLP wide-residual read steering.

Verifies:
1. GGUF v3 GLP reader (`read_glp`) validates the deployed GLP file cleanly.
2. Unsteered rows (`glp_rows == 0`) produce 0-ULP bit-exact identical outputs
   (new_streams, out1, q1, scale1, out2, q2, scale2) to `glp=None`.
3. Steered rows (`glp_rows == 1`) match the FP32 reference symmetric orthonormal
   projection `x - sum_r alpha_r (d_r . x) d_r` before RMSNorm + MXFP8 quant,
   while leaving hyperstream writes (`new_streams`) 0-ULP untouched.
"""

from __future__ import annotations

import argparse
import sys

import torch

from vllm.models.mistral.mistral_large5.nvidia.glp import (
    MistralLarge5GLPSteering,
    read_glp,
)
from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import ensure_sm121_ops_loaded


def _rmsnorm_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.bfloat16).float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps) * w.float()).to(torch.bfloat16)


def _run_case(
    *,
    num_tokens: int,
    dirs: torch.Tensor,
    alphas: torch.Tensor,
    do_write: bool,
    do_read2: bool,
    quantize: bool,
) -> None:
    device = dirs.device
    hidden = 3072
    streams = torch.randn((num_tokens, 3 * hidden), dtype=torch.bfloat16, device=device)
    update = (
        torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device)
        if do_write
        else None
    )
    write_logit = torch.randn((3,), dtype=torch.float32, device=device) if do_write else None
    ret_logit = torch.randn((3,), dtype=torch.float32, device=device) if do_write else None
    rl1 = torch.randn((3,), dtype=torch.float32, device=device)
    w1 = torch.randn((hidden,), dtype=torch.bfloat16, device=device)
    rl2 = torch.randn((3,), dtype=torch.float32, device=device) if do_read2 else None
    w2 = torch.randn((hidden,), dtype=torch.bfloat16, device=device) if do_read2 else None
    eps1 = 1e-5
    eps2 = 1e-5
    max_forget = 0.25

    def _alloc():
        ns = torch.empty_like(streams) if do_write else torch.empty((0,), dtype=torch.bfloat16, device=device)
        num_scales = ((num_tokens + 127) // 128) * 128 * (hidden // 32)
        o1 = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=device)
        q1 = torch.empty((num_tokens, hidden) if quantize else (0,), dtype=torch.float8_e4m3fn, device=device)
        sc1 = torch.empty((num_scales if quantize else 0,), dtype=torch.uint8, device=device)
        o2 = torch.empty((num_tokens, hidden) if do_read2 else (0,), dtype=torch.bfloat16, device=device)
        q2 = torch.empty((num_tokens, hidden) if (do_read2 and quantize) else (0,), dtype=torch.float8_e4m3fn, device=device)
        sc2 = torch.empty((num_scales if (do_read2 and quantize) else 0,), dtype=torch.uint8, device=device)
        return ns, o1, q1, sc1, o2, q2, sc2

    def _call(glp_d, glp_a, glp_r):
        ns, o1, q1, sc1, o2, q2, sc2 = _alloc()
        torch.ops.m5nano_sm121.wide_write_read_rmsnorm_mxfp8(
            streams,
            update,
            None,
            write_logit,
            ret_logit,
            max_forget if do_write else 0.0,
            rl1,
            w1,
            eps1,
            True,
            quantize,
            o1,
            q1,
            sc1,
            rl2,
            w2,
            eps2,
            do_read2,
            do_read2 and quantize,
            o2,
            q2,
            sc2,
            ns,
            glp_d,
            glp_a,
            glp_r,
        )
        return ns, o1, q1, sc1, o2, q2, sc2

    ref_none = _call(None, None, None)

    zeros_mask = torch.zeros((num_tokens,), dtype=torch.int32, device=device)
    res_zero = _call(dirs, alphas, zeros_mask)
    for name, a, b in zip(
        ("new_streams", "out1", "q1", "sc1", "out2", "q2", "sc2"), ref_none, res_zero
    ):
        assert torch.equal(a, b), f"0-ULP mismatch on {name} when glp_rows==0"

    mixed_mask = torch.tensor(
        [i % 2 for i in range(num_tokens)], dtype=torch.int32, device=device
    )
    res_mixed = _call(dirs, alphas, mixed_mask)

    # 1. Hyperstream write must remain 0-ULP untouched for ALL rows.
    assert torch.equal(ref_none[0], res_mixed[0]), "new_streams was modified by GLP!"

    # 2. Unsteered even rows must be 0-ULP identical to ref_none.
    even_idx = torch.arange(0, num_tokens, 2, device=device)
    odd_idx = torch.arange(1, num_tokens, 2, device=device)
    assert torch.equal(ref_none[1][even_idx], res_mixed[1][even_idx]), "even out1 drifted"
    if do_read2:
        assert torch.equal(ref_none[4][even_idx], res_mixed[4][even_idx]), "even out2 drifted"

    # 3. Steered odd rows must match FP32 reference projection before RMSNorm.
    post_streams = res_mixed[0] if do_write else streams
    s3 = post_streams.view(num_tokens, 3, hidden)
    f1 = torch.sigmoid(rl1).to(torch.bfloat16).float()
    mix1 = (s3.float() * f1.view(1, 3, 1)).sum(dim=1).to(torch.bfloat16).float()
    proj1 = mix1 - ((mix1 @ dirs.t()) * alphas.unsqueeze(0)) @ dirs
    expected_o1_odd = _rmsnorm_ref(proj1[odd_idx], w1, eps1)
    max_diff1 = (res_mixed[1][odd_idx].float() - expected_o1_odd.float()).abs().max().item()
    assert max_diff1 <= 0.032, f"steered out1 max_diff={max_diff1}"
    # Verify steering actually moved the vector meaningfully.
    delta_steered = (res_mixed[1][odd_idx].float() - ref_none[1][odd_idx].float()).abs().max().item()
    assert delta_steered > 0.05, f"steering had no effect? delta={delta_steered}"

    if do_read2:
        assert rl2 is not None and w2 is not None
        f2 = torch.sigmoid(rl2).to(torch.bfloat16).float()
        mix2 = (s3.float() * f2.view(1, 3, 1)).sum(dim=1).to(torch.bfloat16).float()
        proj2 = mix2 - ((mix2 @ dirs.t()) * alphas.unsqueeze(0)) @ dirs
        expected_o2_odd = _rmsnorm_ref(proj2[odd_idx], w2, eps2)
        max_diff2 = (res_mixed[4][odd_idx].float() - expected_o2_odd.float()).abs().max().item()
        assert max_diff2 <= 0.032, f"steered out2 max_diff={max_diff2}"
    print(
        f"PASS: M={num_tokens} write={do_write} read2={do_read2} quant={quantize} "
        f"odd_max_diff={max_diff1:.5f} steered_delta={delta_steered:.4f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="Path to GLP GGUF file")
    args = ap.parse_args()

    assert ensure_sm121_ops_loaded(), "m5nano_sm121 native ops failed to load"
    spec = read_glp(args.gguf, num_layers=40, hidden_size=3072)
    print(
        f"Loaded GLP GGUF: spec_v{spec.spec_version} rank={spec.rank} "
        f"layers={min(spec.directions)}..{max(spec.directions)} ({len(spec.directions)}) "
        f"alpha={spec.alpha_served} sha256={spec.file_sha256[:12]}"
    )

    steering = MistralLarge5GLPSteering(
        spec, num_layers=40, max_tokens=1024, device="cuda"
    )
    layer_idx = min(spec.directions)
    dirs = steering.dirs[layer_idx]
    alphas = steering.alphas[layer_idx]

    torch.manual_seed(0)
    for num_tokens in (4, 16, 130):
        for do_write in (False, True):
            for do_read2 in (False, True):
                for quantize in (False, True):
                    _run_case(
                        num_tokens=num_tokens,
                        dirs=dirs,
                        alphas=alphas,
                        do_write=do_write,
                        do_read2=do_read2,
                        quantize=quantize,
                    )
    print("ALL GLP STEERING PARITY CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
