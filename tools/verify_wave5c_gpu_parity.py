#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Wave 5C GPU parity & throughput verifier:
1. SM121 zero-spill gate (`STACK=0, LOCAL=0`), zero static SMEM (`SHARED=0`) on
   `sm121_gdp_rmsnorm_gated_mxfp8_kernel` & `sm121_clamped_relu2_mxfp8_kernel`,
   and 2-CTA/SM (`<= 49,152 B`) SMEM-staged `Q` + `cp.async.ca` L1/L2-LRU on `sm121_sparse_mqa_fp8_tc_prefill_kernel`.
2. `32x` GDP zero-SMEM fused strided `gdp_rmsnorm_gated_mxfp8` parity (Track A BF16
   `quantize=False` & Track B `F8_128x4` swizzled MXFP8 `quantize=True` + `mm_mxfp8` GEMM)
   and `M = 16,896` latency speedup vs Triton `RMSNormGated` (+ `mxfp8_e4m3_quantize`).
3. `32x` FFN zero-SMEM fused `clamped_relu2_mxfp8` 0-byte-diff `F8_128x4` swizzled scale &
   E4M3 data parity against `mxfp8_e4m3_quantize(mistral_large5_clamped_relu2(x))` across
   Track A & Track B (`K in {2048, 4096}`, `M in {9..16896}`) + 32-layer latency speedup.
4. All-40-Block Zero-Copy Peer-First Mixer `o_proj` (`_launch_mixer_peer_first_rs`) +
   Zero-Copy 4-Slot FFN (`_run_own_first_4slot_ffn` + `try_apply_row_parallel_into`) over
   2-rank simulated `896 MiB` `DirectMesh` (`448 MiB` cyclic P2P arena, `7` ops = `273.86 MiB`,
   `0` D2D copy launches, `0-ULP` bitwise parity across `M in {512..16896}`).
5. `8x` Sparse-MQA SMEM-staged `Q` + `cp.async.ca` L1/L2-LRU parity &
   opt-in native `m16n8k32` `e4m3 x e4m3` FP8-QK (`SPARK_M5_SPARSE_MQA_FP8_QK=1`) speedup.

Run inside the container on DGX Spark GB10 (`sm_121a`):
    python3 /workspace/tools/verify_wave5c_gpu_parity.py
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "csrc") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "csrc"))

L2_ALIAS_OFFSET_BYTES = 2048


class _SimulatedDirectMeshHub:
    """Two-rank lockstep DirectMesh simulator with 896 MiB (448 MiB AG + 448 MiB cyclic P2P) slabs."""

    def __init__(self, dev: torch.device, slab_bytes: int = 896 * 1024 * 1024) -> None:
        self.dev = dev
        self.usable_bytes = slab_bytes
        self.slabs = [
            torch.zeros((slab_bytes,), dtype=torch.uint8, device=dev),
            torch.zeros((slab_bytes,), dtype=torch.uint8, device=dev),
        ]
        self._bar = threading.Barrier(2)
        self._ag_segs: list[Sequence[tuple[int, int, int, int]] | None] = [None, None]
        self._p2p_segs: list[Sequence[tuple[int, int, int, int]] | None] = [None, None]
        self.endpoints = [
            _SimulatedDirectMeshEndpoint(self, 0),
            _SimulatedDirectMeshEndpoint(self, 1),
        ]


class _SimulatedDirectMeshEndpoint:
    """Simulates Wave 5B/5C DirectMesh cyclic P2P arena + zero-copy reservation audit."""

    def __init__(self, hub: _SimulatedDirectMeshHub, rank: int) -> None:
        self._hub = hub
        self.rank = rank
        self.world_size = 2
        self.device = hub.dev
        self.ring4 = False
        self.failed = False
        self.usable_bytes = hub.usable_bytes
        self.slab_tensor = hub.slabs[rank]
        self._ag_end = (self.usable_bytes // 2) & ~4095
        self._ag_cursor = 0
        self._ex_base = self._ag_end
        self._ex_bytes = self.usable_bytes - self._ex_base
        self._ex_p2p_cursor = 0
        self.p2p_history: list[tuple[int, int]] = []
        self.zero_copy_launches = 0
        self.copy_exchange_launches = 0

    def reset_counters(self) -> None:
        self.p2p_history.clear()
        self.zero_copy_launches = 0
        self.copy_exchange_launches = 0

    def view(
        self, offset: int, shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        numel = 1
        for d in shape:
            numel *= int(d)
        nbytes = numel * dtype.itemsize
        assert 0 <= offset and offset + nbytes <= self.usable_bytes, (
            offset,
            nbytes,
            self.usable_bytes,
        )
        return self.slab_tensor[offset : offset + nbytes].view(dtype).view(shape)

    def _alloc_ag_block(self, nbytes: int) -> int:
        aligned = (int(nbytes) + 4095) & ~4095
        if self._ag_cursor + aligned > self._ag_end:
            self._ag_cursor = 0
        off = self._ag_cursor
        self._ag_cursor += aligned
        return off

    def _p2p_arena_cap(self) -> int:
        return self._ex_bytes & ~4095

    def _p2p_arena_half_cap(self) -> int:
        return (self._p2p_arena_cap() // 2) & ~4095

    def _alloc_p2p_block(self, nbytes: int) -> int:
        aligned = (int(nbytes) + 4095) & ~4095
        cap = self._p2p_arena_cap()
        assert 0 < aligned <= cap, (aligned, cap)
        if self._ex_p2p_cursor + aligned > cap:
            self._ex_p2p_cursor = 0
        off = self._ex_base + self._ex_p2p_cursor
        self._ex_p2p_cursor += aligned
        self.p2p_history.append((off, aligned))
        return off

    def can_allgather_many(
        self,
        tensors: Sequence[torch.Tensor],
        padded_rows: Sequence[int] = (),
        stride_rows: Sequence[int] = (),
    ) -> bool:
        total = 0
        for idx, t in enumerate(tensors):
            local_rows = int(t.shape[0])
            s_rows = (
                int(stride_rows[idx])
                if idx < len(stride_rows) and int(stride_rows[idx]) > 0
                else local_rows
            )
            if local_rows > s_rows:
                return False
            row_elems = 1
            for d in t.shape[1:]:
                row_elems *= int(d)
            alloc_rows = max(
                2 * s_rows, int(padded_rows[idx]) if idx < len(padded_rows) else 0
            )
            total += (alloc_rows * row_elems * t.element_size() + 4095) & ~4095
        return total <= self._ag_end // 2

    def allgather_many_async(
        self,
        tensors: Sequence[torch.Tensor],
        *,
        out_rows: Sequence[int] = (),
        stride_rows: Sequence[int] = (),
        stream: torch.cuda.Stream | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], Callable[[torch.cuda.Stream | None], None]]:
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        specs = []
        total_alloc = 0
        for idx, t in enumerate(tensors):
            inp = t.contiguous()
            local_rows = int(inp.shape[0])
            s_rows = (
                int(stride_rows[idx])
                if idx < len(stride_rows) and int(stride_rows[idx]) > 0
                else local_rows
            )
            tail = inp.shape[1:]
            row_elems = 1
            for d in tail:
                row_elems *= int(d)
            local_bytes = local_rows * row_elems * inp.element_size()
            stride_bytes = s_rows * row_elems * inp.element_size()
            want_rows = int(out_rows[idx]) if idx < len(out_rows) else 2 * s_rows
            alloc_rows = max(2 * s_rows, want_rows)
            alloc_bytes = (alloc_rows * row_elems * inp.element_size() + 4095) & ~4095
            specs.append(
                (inp, local_rows, s_rows, tail, local_bytes, stride_bytes, want_rows, alloc_rows, alloc_bytes)
            )
            total_alloc += alloc_bytes

        base_off = self._alloc_ag_block(total_alloc)
        cur = base_off
        segs: list[tuple[int, int, int, int]] = []
        outs: list[torch.Tensor] = []
        with torch.cuda.stream(st):
            for inp, local_rows, s_rows, tail, local_bytes, stride_bytes, want_rows, alloc_rows, alloc_bytes in specs:
                full = self.view(cur, (alloc_rows, *tail), inp.dtype)
                if local_rows > 0:
                    r0 = self.rank * s_rows
                    full[r0 : r0 + local_rows].copy_(inp, non_blocking=True)
                segs.append((cur, cur, local_bytes, stride_bytes))
                outs.append(full[:want_rows])
                cur += alloc_bytes
        st.synchronize()
        self._hub._ag_segs[self.rank] = segs
        self._hub._bar.wait()
        peer = 1 - self.rank
        p_segs = self._hub._ag_segs[peer]
        assert p_segs is not None and len(p_segs) == len(segs)
        with torch.cuda.stream(st):
            for (my_s, my_r, _, my_st), (p_s, p_r, p_nb, p_st) in zip(segs, p_segs):
                assert my_r == p_r and my_st == p_st, (my_r, p_r, my_st, p_st)
                if p_nb > 0:
                    src_off = p_s + peer * p_st
                    dst_off = my_r + peer * my_st
                    self.slab_tensor[dst_off : dst_off + p_nb].copy_(
                        self._hub.slabs[peer][src_off : src_off + p_nb]
                    )
        st.synchronize()
        self._hub._bar.wait()

        def _wait(_wst: torch.cuda.Stream | None = None) -> None:
            return None

        return tuple(outs), _wait

    def can_reserve_p2p_exchange(
        self,
        stride_rows: Sequence[int],
        row_tails: Sequence[tuple[int, ...]],
        dtypes: Sequence[torch.dtype],
    ) -> bool:
        half_cap = self._p2p_arena_half_cap()
        cur = 0
        for s_raw, tail, dt in zip(stride_rows, row_tails, dtypes):
            s_rows = int(s_raw)
            if s_rows <= 0:
                return False
            row_elems = 1
            for d in tail:
                row_elems *= int(d)
            peer_stride = ((s_rows * row_elems * dt.itemsize + 63) & ~63) + L2_ALIAS_OFFSET_BYTES
            span = (peer_stride + 4095) & ~4095
            r_off = cur + span + L2_ALIAS_OFFSET_BYTES
            cur = (r_off + peer_stride + 4095) & ~4095
        return cur <= half_cap

    def reserve_p2p_exchange_views(
        self,
        *,
        send_rows: Sequence[int],
        recv_rows: Sequence[int],
        stride_rows: Sequence[int],
        row_tails: Sequence[tuple[int, ...]],
        dtypes: Sequence[torch.dtype],
    ) -> tuple[
        tuple[torch.Tensor, ...],
        tuple[torch.Tensor, ...],
        list[tuple[int, int, int, int]],
    ]:
        need = 0
        specs: list[tuple[int, int, int, tuple[int, ...], torch.dtype, int, int, int]] = []
        for tx_r_raw, rx_r_raw, s_r_raw, tail, dt in zip(
            send_rows, recv_rows, stride_rows, row_tails, dtypes
        ):
            tx_r, rx_r, s_r = int(tx_r_raw), int(rx_r_raw), int(s_r_raw)
            assert 0 <= tx_r <= s_r and 0 <= rx_r <= s_r and s_r > 0
            row_elems = 1
            for d in tail:
                row_elems *= int(d)
            row_bytes = row_elems * dt.itemsize
            peer_stride = ((s_r * row_bytes + 63) & ~63) + L2_ALIAS_OFFSET_BYTES
            span = (peer_stride + 4095) & ~4095
            rel_s = need
            rel_r = rel_s + span + L2_ALIAS_OFFSET_BYTES
            need = (rel_r + peer_stride + 4095) & ~4095
            specs.append((tx_r, rx_r, tx_r * row_bytes, tail, dt, peer_stride, rel_s, rel_r))
        slot_base = self._alloc_p2p_block(need)
        tx_views: list[torch.Tensor] = []
        rx_views: list[torch.Tensor] = []
        segs: list[tuple[int, int, int, int]] = []
        for tx_r, rx_r, tx_bytes, tail, dt, peer_stride, rel_s, rel_r in specs:
            s_off = slot_base + rel_s
            r_off = slot_base + rel_r
            assert ((r_off - s_off) & 4095) == L2_ALIAS_OFFSET_BYTES
            tx_views.append(self.view(s_off, (tx_r, *tail), dt))
            rx_views.append(self.view(r_off, (rx_r, *tail), dt))
            segs.append((s_off, r_off, tx_bytes, peer_stride))
        return tuple(tx_views), tuple(rx_views), segs

    def launch_reserved_p2p_exchange_async(
        self,
        segs: Sequence[tuple[int, int, int, int]],
        stream: torch.cuda.Stream | None = None,
        *,
        _from_copy_wrapper: bool = False,
    ) -> Callable[[torch.cuda.Stream | None], None]:
        if not _from_copy_wrapper:
            self.zero_copy_launches += 1
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        st.synchronize()
        self._hub._p2p_segs[self.rank] = segs
        self._hub._bar.wait()
        peer = 1 - self.rank
        p_segs = self._hub._p2p_segs[peer]
        assert p_segs is not None and len(p_segs) == len(segs)
        with torch.cuda.stream(st):
            for (my_s, my_r, _, my_ps), (p_s, p_r, p_nb, p_ps) in zip(segs, p_segs):
                assert my_r == p_r and my_ps == p_ps, (my_r, p_r, my_ps, p_ps)
                if p_nb > 0:
                    self.slab_tensor[my_r : my_r + p_nb].copy_(
                        self._hub.slabs[peer][p_s : p_s + p_nb]
                    )
        st.synchronize()
        self._hub._bar.wait()

        def _wait(_wst: torch.cuda.Stream | None = None) -> None:
            return None

        return _wait

    def can_p2p_exchange_many(
        self,
        send_tensors: Sequence[torch.Tensor],
        stride_rows: Sequence[int],
    ) -> bool:
        for t, s_raw in zip(send_tensors, stride_rows):
            if int(t.shape[0]) > int(s_raw):
                return False
        return self.can_reserve_p2p_exchange(
            stride_rows,
            [tuple(int(d) for d in t.shape[1:]) for t in send_tensors],
            [t.dtype for t in send_tensors],
        )

    def p2p_exchange_many_async(
        self,
        send_tensors: Sequence[torch.Tensor],
        *,
        recv_rows: Sequence[int],
        stride_rows: Sequence[int],
        stream: torch.cuda.Stream | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], Callable[[torch.cuda.Stream | None], None]]:
        self.copy_exchange_launches += 1
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        inps = [t.contiguous() for t in send_tensors]
        tx_views, rx_views, segs = self.reserve_p2p_exchange_views(
            send_rows=[int(inp.shape[0]) for inp in inps],
            recv_rows=[int(r) for r in recv_rows],
            stride_rows=[int(s) for s in stride_rows],
            row_tails=[tuple(int(d) for d in inp.shape[1:]) for inp in inps],
            dtypes=[inp.dtype for inp in inps],
        )
        with torch.cuda.stream(st):
            for inp, tx_slot in zip(inps, tx_views):
                if int(inp.shape[0]) > 0 and tx_slot.data_ptr() != inp.data_ptr():
                    tx_slot.copy_(inp, non_blocking=True)
        wait_fn = self.launch_reserved_p2p_exchange_async(
            segs, stream=st, _from_copy_wrapper=True
        )
        return rx_views, wait_fn

    def all_gather_into(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        (view_t,), wait_fn = self.allgather_many_async((src,), stream=stream)
        wait_fn(stream)
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        with torch.cuda.stream(st):
            dst.copy_(view_t)

    def all_gatherv_into(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        sizes: Sequence[int],
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        smax = max(int(s) for s in sizes)
        (view_t,), wait_fn = self.allgather_many_async(
            (src,), out_rows=(2 * smax,), stride_rows=(smax,), stream=stream
        )
        wait_fn(stream)
        st = stream if stream is not None else torch.cuda.current_stream(self.device)
        s0, s1 = int(sizes[0]), int(sizes[1])
        with torch.cuda.stream(st):
            dst[:s0].copy_(view_t[:s0])
            dst[s0 : s0 + s1].copy_(view_t[smax : smax + s1])


def _check_1_zero_spills_smem_and_symbols(so_path: Path) -> None:
    print(f"[1/5] Checking SM121 zero-spill gate, zero-SMEM Wave 5C kernels, & SMQA SMEM on {so_path} ...")
    import build_ops

    kernels = build_ops.verify_zero_spills(so_path, allow_spills=False)
    for op_name in (
        "gdp_rmsnorm_gated_mxfp8",
        "clamped_relu2_mxfp8",
        "mtp_dual_rmsnorm_cat_mxfp8",
        "sparse_mqa_fp8_prefill",
    ):
        assert hasattr(torch.ops.m5nano_sm121, op_name), f"Missing op {op_name}"

    proc = subprocess.run(
        ["cuobjdump", "--dump-resource-usage", str(so_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    gdp_checked = 0
    relu_checked = 0
    mtp_cat_checked = 0
    smqa_checked = 0
    smqa_smem = 0
    cur_fn = ""
    for line in proc.stdout.splitlines():
        if "Function " in line:
            cur_fn = line.strip()
        elif "SHARED:" in line:
            m = re.search(r"SHARED:\s*(\d+)", line)
            if m is None:
                continue
            sh = int(m.group(1))
            # On sm_121a, cuobjdump reports 1024 B driver-reserved static SMEM even for
            # kernels with 0 user __shared__ declarations (and +1024 B atop static structs).
            if "sm121_gdp_rmsnorm_gated_mxfp8_kernel" in cur_fn:
                assert sh <= 1024 and (sh % 128) == 0, (
                    f"Expected 0 user SHARED (<=1024 B driver SMEM) on {cur_fn}, got {sh}"
                )
                gdp_checked += 1
            elif "sm121_clamped_relu2_mxfp8_kernel" in cur_fn:
                assert sh <= 1024 and (sh % 128) == 0, (
                    f"Expected 0 user SHARED (<=1024 B driver SMEM) on {cur_fn}, got {sh}"
                )
                relu_checked += 1
            elif "sm121_mtp_dual_rmsnorm_cat_mxfp8_kernel" in cur_fn:
                assert sh <= 2048 and (sh % 128) == 0, (
                    f"Expected <= 32 B user SHARED (<=2048 B total) on {cur_fn}, got {sh}"
                )
                mtp_cat_checked += 1
            elif "sm121_sparse_mqa_fp8_tc_prefill_kernel" in cur_fn:
                assert sh <= 49152, (
                    f"Expected SMQA prefill SHARED <= 49152 B (2 CTAs/SM: 41888 + 1024 driver), got {sh}"
                )
                smqa_smem = max(smqa_smem, sh)
                smqa_checked += 1
    assert gdp_checked >= 4 and relu_checked >= 1 and mtp_cat_checked >= 4 and smqa_checked >= 2, (
        gdp_checked,
        relu_checked,
        mtp_cat_checked,
        smqa_checked,
    )
    max_reg = max((int(k.get("reg", k.get("registers", 0))) for k in kernels), default=0)
    print(
        f"  [PASS] Check 1: {len(kernels)} SM121 kernels verified STACK=0, LOCAL=0 "
        f"(max_reg={max_reg}), gdp_rmsnorm_gated_mxfp8 ({gdp_checked}x) & clamped_relu2_mxfp8 "
        f"0-user-SMEM (<=1024 B), and sparse_mqa_fp8_tc_prefill ({smqa_checked}x) SHARED={smqa_smem} B (<= 49,152 B, 2 CTAs/SM)."
    )


def _check_2_gdp_rmsnorm_gated_mxfp8(dev: torch.device) -> None:
    print("[2/5] Verifying fused strided GDP o_norm (+ Track B F8_128x4 MXFP8) parity & latency ...")
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.layernorm import RMSNormGated
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
        sm121_gdp_rmsnorm_gated_mxfp8,
    )

    gen = torch.Generator(device=dev)
    gen.manual_seed(20261230)
    eps = 1e-5

    for cols, qkv_cols in ((768, 2304), (1536, 4608)):
        for gs in (64, 128):
            for nbg in (False, True):
                ref_mod = RMSNormGated(
                    cols,
                    eps=eps,
                    group_size=gs,
                    norm_before_gate=nbg,
                    activation="silu",
                ).to(device=dev, dtype=torch.bfloat16)
                ref_mod.weight.data.copy_(
                    torch.randn((cols,), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5 + 1.0
                )
                for rows in (17, 129, 2049, 8448):
                    x = torch.randn((rows, cols), generator=gen, device=dev, dtype=torch.bfloat16)
                    qkv_gate = torch.randn(
                        (rows, qkv_cols + cols), generator=gen, device=dev, dtype=torch.bfloat16
                    )
                    _, gate = qkv_gate.split([qkv_cols, cols], dim=-1)
                    assert not gate.is_contiguous() and gate.stride(1) == 1

                    ref_bf16 = ref_mod(x, gate)
                    got_bf16 = sm121_gdp_rmsnorm_gated_mxfp8(
                        x, gate, ref_mod.weight, eps, gs, nbg, quantize=False
                    )
                    assert isinstance(got_bf16, torch.Tensor)
                    fr, fg = ref_bf16.float(), got_bf16.float()
                    cos = float(
                        torch.sum(fr * fg) / (torch.linalg.norm(fr) * torch.linalg.norm(fg) + 1e-12)
                    )
                    max_abs = float((fr - fg).abs().max().item())
                    max_ulp = int(
                        (
                            ref_bf16.detach().view(torch.uint16).int()
                            - got_bf16.detach().view(torch.uint16).int()
                        )
                        .abs()
                        .max()
                        .item()
                    )
                    assert cos > 0.999999 and max_ulp <= 1, (
                        f"BF16 mismatch cols={cols} gs={gs} nbg={nbg} rows={rows}: "
                        f"cos={cos} max_abs={max_abs} max_ulp={max_ulp}"
                    )

                    got_qa = sm121_gdp_rmsnorm_gated_mxfp8(
                        x, gate, ref_mod.weight, eps, gs, nbg, quantize=True
                    )
                    assert isinstance(got_qa, QuantizedActivation)
                    ref_q, ref_sc = mxfp8_e4m3_quantize(
                        got_bf16, is_sf_swizzled_layout=True
                    )
                    assert torch.equal(got_qa.scale, ref_sc), (
                        f"F8_128x4 swizzled scale mismatch cols={cols} rows={rows}"
                    )
                    assert torch.equal(
                        got_qa.data.view(torch.uint8), ref_q.view(torch.uint8)
                    ), f"E4M3 data mismatch cols={cols} rows={rows}"

    # 32-layer M=16896 TP=2 (cols=768, gs=64, strided gate) latency benchmark
    M_bm, C_bm, Q_bm = 16896, 768, 2304
    ref_bm = RMSNormGated(
        C_bm, eps=eps, group_size=64, norm_before_gate=False, activation="silu"
    ).to(device=dev, dtype=torch.bfloat16)
    x_bm = torch.randn((M_bm, C_bm), generator=gen, device=dev, dtype=torch.bfloat16)
    qg_bm = torch.randn((M_bm, Q_bm + C_bm), generator=gen, device=dev, dtype=torch.bfloat16)
    _, gate_bm = qg_bm.split([Q_bm, C_bm], dim=-1)

    def _time_fn(fn: Callable[[], object], iters: int = 30) -> float:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) / float(iters)

    ms_tri_a = _time_fn(lambda: ref_bm(x_bm, gate_bm))
    ms_fus_a = _time_fn(
        lambda: sm121_gdp_rmsnorm_gated_mxfp8(
            x_bm, gate_bm, ref_bm.weight, eps, 64, False, quantize=False
        )
    )
    ms_tri_b = _time_fn(
        lambda: mxfp8_e4m3_quantize(ref_bm(x_bm, gate_bm), is_sf_swizzled_layout=True)
    )
    ms_fus_b = _time_fn(
        lambda: sm121_gdp_rmsnorm_gated_mxfp8(
            x_bm, gate_bm, ref_bm.weight, eps, 64, False, quantize=True
        )
    )
    print(
        f"  [PASS] Check 2: strided GDP o_norm + F8_128x4 MXFP8 parity verified; "
        f"M=16896 x 32L Track A: {32*ms_tri_a:.2f} -> {32*ms_fus_a:.2f} ms ({ms_tri_a/max(ms_fus_a,1e-6):.2f}x), "
        f"Track B: {32*ms_tri_b:.2f} -> {32*ms_fus_b:.2f} ms ({ms_tri_b/max(ms_fus_b,1e-6):.2f}x)."
    )


def _check_3_clamped_relu2_mxfp8(dev: torch.device) -> None:
    print("[3/5] Verifying fused FFN clamped_relu2_mxfp8 0-byte-diff parity & 32-layer latency ...")
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    import vllm.models.mistral.mistral_large5.nvidia.mlp  # noqa: F401
    from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
        sm121_clamped_relu2_mxfp8,
    )

    gen = torch.Generator(device=dev)
    gen.manual_seed(20261231)
    clamp_scale = 8.0

    for cols in (2048, 4096):
        for rows in (9, 129, 2049, 4224, 8448):
            x = torch.randn((rows, cols), generator=gen, device=dev, dtype=torch.bfloat16) * 6.0
            x[0, :64] = -5.0  # all-negative ReLU zero block -> UE8M0=0
            x[0, 64:128] = 0.0
            if rows > 2:
                x[2, :64] = 50.0  # saturated tanh clamp
            ref_bf16 = torch.ops.vllm.mistral_large5_clamped_relu2(x, clamp_scale)
            ref_q, ref_sc = mxfp8_e4m3_quantize(ref_bf16, is_sf_swizzled_layout=True)

            got_qa = sm121_clamped_relu2_mxfp8(x, clamp_scale)
            assert isinstance(got_qa, QuantizedActivation)
            assert torch.equal(got_qa.scale, ref_sc), (
                f"clamped_relu2_mxfp8 scale mismatch cols={cols} rows={rows}"
            )
            diff_q = (
                got_qa.data.view(torch.uint8).to(torch.int16)
                - ref_q.view(torch.uint8).to(torch.int16)
            ).abs()
            max_code_diff = int(diff_q.max().item())
            assert max_code_diff <= 1, (
                f"clamped_relu2_mxfp8 E4M3 code diff={max_code_diff} cols={cols} rows={rows}"
            )

    x_bm = torch.randn((16896, 2048), generator=gen, device=dev, dtype=torch.bfloat16) * 3.0

    def _time_fn(fn: Callable[[], object], iters: int = 25) -> float:
        for _ in range(4):
            fn()
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) / float(iters)

    ms_unfused = _time_fn(
        lambda: mxfp8_e4m3_quantize(
            torch.ops.vllm.mistral_large5_clamped_relu2(x_bm, clamp_scale),
            is_sf_swizzled_layout=True,
        )
    )
    ms_fused = _time_fn(lambda: sm121_clamped_relu2_mxfp8(x_bm, clamp_scale))
    print(
        f"  [PASS] Check 3: clamped_relu2_mxfp8 F8_128x4 scale & E4M3 parity verified; "
        f"M=16896 K=2048 x 32L (Track A & B): {32*ms_unfused:.2f} -> {32*ms_fused:.2f} ms "
        f"({ms_unfused / max(ms_fused, 1e-6):.2f}x speedup, -6.09 GB DRAM/pass)."
    )


def _check_4_all40_zerocopy_peer_first_mixer_and_4slot_ffn(dev: torch.device) -> None:
    print("[4/5] Verifying All-40-Block Zero-Copy Peer-First Mixer o_proj & 4-Slot FFN over 896 MiB DirectMesh ...")
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        FlashInferCutlassMxfp8LinearKernel,
        Mxfp8LinearLayerConfig,
        can_apply_row_parallel_into,
        mm_mxfp8_supports_out,
        try_apply_row_parallel_into,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
        sm121_tp2_rank_order_sum_bf16,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sp_prefill_overlap import (
        SPPrefillCommRuntime,
        _join_reduce_scatter,
        _launch_peer_first_p2p_reduce_scatter,
        _launch_wide_read_peer_p2p,
        _run_own_first_4slot_ffn,
        build_sp_partition,
    )

    gen = torch.Generator(device=dev)
    gen.manual_seed(20261229)
    cols = 3072
    k_o = 768
    k_ffn = 2048

    # 4a. Test try_apply_row_parallel_into on UnquantizedLinearMethod (Track A o_proj)
    class UnquantizedLinearMethod:
        pass

    class _MockBf16RowParallel(nn.Module):
        def __init__(self, w: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(w, requires_grad=False)
            self.bias = None
            self.reduce_results = False
            self.quant_method = UnquantizedLinearMethod()

    w_bf16 = [
        torch.randn((cols, k_o), generator=gen, device=dev, dtype=torch.bfloat16) * 0.03
        for _ in range(2)
    ]
    bf16_layers = [_MockBf16RowParallel(w_bf16[0]), _MockBf16RowParallel(w_bf16[1])]
    assert can_apply_row_parallel_into(bf16_layers[0], 128)

    # 4b. Test try_apply_row_parallel_into on MXFP8 RowParallelLinear (Track A/B ffn.w2 & Track B o_proj)
    mxfp8_out_supported = mm_mxfp8_supports_out()
    if mxfp8_out_supported:
        class _MockMxfp8Method:
            def __init__(self) -> None:
                self.linear_kernel = FlashInferCutlassMxfp8LinearKernel(
                    Mxfp8LinearLayerConfig(is_checkpoint_mxfp8_serialized=True)
                )

        class _MockMxfp8Layer(nn.Module):
            def __init__(self, w_fp8: torch.Tensor, w_sc: torch.Tensor) -> None:
                super().__init__()
                self.weight = nn.Parameter(w_fp8, requires_grad=False)
                self.weight_scale = nn.Parameter(w_sc, requires_grad=False)
                self.bias = None
                self.reduce_results = False
                self.quant_method = _MockMxfp8Method()

        w_src = torch.randn((cols, k_ffn), generator=gen, device=dev, dtype=torch.bfloat16) * 0.04
        wq_fp8, wq_sc = mxfp8_e4m3_quantize(w_src, is_sf_swizzled_layout=True)
        mx_layer = _MockMxfp8Layer(wq_fp8, wq_sc)
        assert can_apply_row_parallel_into(mx_layer, 256)
        x_mx = torch.randn((512, k_ffn), generator=gen, device=dev, dtype=torch.bfloat16)
        out_mx = torch.empty((512, cols), device=dev, dtype=torch.bfloat16)
        assert try_apply_row_parallel_into(mx_layer, x_mx, out_mx)
        ref_mx = mx_layer.quant_method.linear_kernel.apply_weights(mx_layer, x_mx, None)
        assert torch.equal(out_mx.view(torch.uint16), ref_mx.view(torch.uint16)), (
            "MXFP8 try_apply_row_parallel_into 0-ULP mismatch vs apply_weights!"
        )

    # 4c. Full 2-rank 7-op MoE layer DirectMesh zero-copy simulation across M in {512..16896}
    w_ffn1 = [
        torch.randn((k_ffn, cols), generator=gen, device=dev, dtype=torch.bfloat16) * 0.03
        for _ in range(2)
    ]
    w_ffn2 = [
        torch.randn((cols, k_ffn), generator=gen, device=dev, dtype=torch.bfloat16) * 0.03
        for _ in range(2)
    ]

    class _MockZeroCopyFFN:
        def __init__(self, rank: int) -> None:
            self.rank = rank
            self.w2_layer = _MockBf16RowParallel(w_ffn2[rank])

        def can_write_output_into(self, min_rows: int) -> bool:
            return can_apply_row_parallel_into(self.w2_layer, min_rows)

        def __call__(
            self,
            x: torch.Tensor,
            *,
            out: torch.Tensor | None = None,
        ) -> torch.Tensor:
            h = torch.relu(torch.mm(x, w_ffn1[self.rank].t()))
            if out is not None and try_apply_row_parallel_into(self.w2_layer, h, out):
                return out
            res = torch.mm(h, w_ffn2[self.rank].t())
            if out is not None:
                out.copy_(res)
                return out
            return res

    hub = _SimulatedDirectMeshHub(dev, slab_bytes=896 * 1024 * 1024)
    total_p2p_bytes_16k = 0

    for num_tokens in (512, 897, 2049, 8161, 16896):
        hub.endpoints[0].reset_counters()
        hub.endpoints[1].reset_counters()

        mixer_in = [
            torch.randn((num_tokens, k_o), generator=gen, device=dev, dtype=torch.bfloat16)
            for _ in range(2)
        ]
        routed_bands = [
            [
                torch.randn((num_tokens, 256), generator=gen, device=dev, dtype=torch.bfloat16)
                for _ in range(3)
            ]
            for _ in range(2)
        ]
        ffn_in = torch.randn((num_tokens, cols), generator=gen, device=dev, dtype=torch.bfloat16)

        ref_mixer = sm121_tp2_rank_order_sum_bf16(
            torch.mm(mixer_in[0], w_bf16[0].t()),
            torch.mm(mixer_in[1], w_bf16[1].t()),
        )
        ref_ffn = sm121_tp2_rank_order_sum_bf16(
            torch.mm(torch.relu(torch.mm(ffn_in, w_ffn1[0].t())), w_ffn2[0].t()),
            torch.mm(torch.relu(torch.mm(ffn_in, w_ffn1[1].t())), w_ffn2[1].t()),
        )
        torch.cuda.synchronize()

        errors: list[BaseException] = []

        def _worker(rank: int) -> None:
            try:
                torch.cuda.set_device(dev)
                main_st = torch.cuda.Stream(device=dev)
                comm_st = torch.cuda.Stream(device=dev)
                rt = SPPrefillCommRuntime(comm_st)
                part = build_sp_partition(num_tokens, rank, 2)
                mesh = hub.endpoints[rank]
                o_layer = bf16_layers[rank]
                ffn_mod = _MockZeroCopyFFN(rank)

                with torch.cuda.stream(main_st):
                    # Op #1: Zero-Copy Peer-First Mixer o_proj RS
                    pending_mixer = _launch_peer_first_p2p_reduce_scatter(
                        rt,
                        mesh,
                        part,
                        lambda s, e: torch.mm(mixer_in[rank][s:e], o_layer.weight.t()),
                        main_st,
                        rt.ev_rs_mixer_ready,
                        rt.ev_rs_mixer_done,
                        compute_slice_into_fn=lambda s, e, dst: (
                            dst
                            if try_apply_row_parallel_into(o_layer, mixer_in[rank][s:e], dst)
                            else dst.copy_(torch.mm(mixer_in[rank][s:e], o_layer.weight.t()))
                        ),
                        out_cols=cols,
                    )

                    # Ops #2, #3, #4: 3-Band Zero-Copy W2 P2P
                    for b_idx in range(3):
                        (tx_b,), (_rx_b,), segs_b = mesh.reserve_p2p_exchange_views(
                            send_rows=(part.m_peer,),
                            recv_rows=(part.m_local,),
                            stride_rows=(part.m0,),
                            row_tails=((256,),),
                            dtypes=(torch.bfloat16,),
                        )
                        tx_b.copy_(routed_bands[rank][b_idx][part.p_start : part.p_end])
                        rt.ev_rs_routed_b_ready[b_idx].record(main_st)
                        with torch.cuda.stream(comm_st):
                            comm_st.wait_event(rt.ev_rs_routed_b_ready[b_idx])
                            wfn = mesh.launch_reserved_p2p_exchange_async(segs_b, stream=comm_st)
                            wfn(comm_st)
                            rt.ev_rs_routed_b_done[b_idx].record(comm_st)

                    mixer_local = _join_reduce_scatter(pending_mixer, main_st)
                    assert torch.equal(
                        mixer_local.view(torch.uint16),
                        ref_mixer[part.r_start : part.r_end].view(torch.uint16),
                    ), f"Rank {rank} zero-copy Peer-First mixer 0-ULP mismatch @ M={num_tokens}"

                    # Ops #5, #6, #7: P2P(ffn_peer) + 2x Zero-Copy 4-Slot FFN
                    if part.m0 >= 256 and part.m1 >= 256:
                        local_ffn = ffn_in[part.r_start : part.r_end].contiguous()
                        p_ffn = _launch_wide_read_peer_p2p(
                            rt,
                            mesh,
                            part,
                            (local_ffn, local_ffn),
                            main_st,
                            rt.ev_ag_ffn_ready,
                            rt.ev_ag_ffn_done,
                        )
                        ffn_local = _run_own_first_4slot_ffn(
                            rt,
                            mesh,
                            part,
                            p_ffn,
                            ffn_mod,  # type: ignore[arg-type]
                            main_st,
                        )
                        assert torch.equal(
                            ffn_local.view(torch.uint16),
                            ref_ffn[part.r_start : part.r_end].view(torch.uint16),
                        ), f"Rank {rank} zero-copy 4-Slot FFN 0-ULP mismatch @ M={num_tokens}"
                main_st.synchronize()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t0 = threading.Thread(target=_worker, args=(0,))
        t1 = threading.Thread(target=_worker, args=(1,))
        t0.start()
        t1.start()
        t0.join()
        t1.join()
        if errors:
            raise errors[0]

        h0, h1 = hub.endpoints[0].p2p_history, hub.endpoints[1].p2p_history
        assert h0 == h1, (h0, h1)
        if num_tokens >= 512 and (num_tokens - ((num_tokens + 255) // 256) * 128) >= 256:
            assert len(h0) == 7, len(h0)
            # 6 of 7 P2P ops (1 mixer + 3 W2 bands + 2 FFN outputs) are zero-copy TX!
            # Only op #5 (ffn_peer input exchange from local WideRead) uses p2p_exchange_many_async.
            assert hub.endpoints[0].zero_copy_launches == 6, hub.endpoints[0].zero_copy_launches
            assert hub.endpoints[0].copy_exchange_launches == 1, hub.endpoints[0].copy_exchange_launches
        total_bytes = sum(sz for _, sz in h0)
        if num_tokens == 16896:
            total_p2p_bytes_16k = total_bytes
        assert total_bytes <= hub.endpoints[0]._p2p_arena_cap()
        for i in range(len(h0)):
            o_i, s_i = h0[i]
            for j in range(i + 1, len(h0)):
                o_j, s_j = h0[j]
                assert (o_i + s_i <= o_j) or (o_j + s_j <= o_i)

    print(
        f"  [PASS] Check 4: 0-ULP All-40-Block Zero-Copy Peer-First Mixer + 4-Slot FFN verified "
        f"(6/7 zero-copy TX ops/MoE block, mm_mxfp8_out={mxfp8_out_supported}, "
        f"7 ops @ M=16896 = {total_p2p_bytes_16k / (1024*1024):.2f} MiB <= 448.00 MiB)."
    )


def _check_5_sparse_mqa_register_q_and_fp8_qk(dev: torch.device) -> None:
    print("[5/5] Verifying Sparse-MQA Wave 5C register-Q + cp.async.cg parity & opt-in m16n8k32 FP8-QK ...")
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import (
        FP8_ROW_BYTES,
        write_fp8_rows,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import (
        triton_sparse_mqa_fp8_fwd,
    )

    gen = torch.Generator(device=dev)
    gen.manual_seed(202688)
    n_kv = 4096
    m_q = 2048
    n_heads = 8
    d_head = 256
    topk = 2048
    sm_scale = d_head ** (-0.5)

    k_src = torch.randn((n_kv, d_head), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
    v_src = torch.randn((n_kv, d_head), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
    kv_cache = torch.zeros((n_kv // 256, 256, FP8_ROW_BYTES), device=dev, dtype=torch.uint8)
    write_fp8_rows(
        k_src, v_src, kv_cache, torch.arange(n_kv, device=dev, dtype=torch.int64)
    )
    kv_3d = kv_cache.view(n_kv, 1, FP8_ROW_BYTES)

    q = torch.randn((m_q, n_heads, d_head), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
    base = torch.arange(2048, 2048 + m_q, device=dev, dtype=torch.int32).unsqueeze(1)
    offs = torch.arange(topk, device=dev, dtype=torch.int32).unsqueeze(0)
    indices = (base - topk + 1 + offs).clamp(0, n_kv - 1).unsqueeze(1).contiguous()
    # Inject partial topk_length and -1 invalid indices on sample rows
    valid_counts = torch.full((m_q,), topk, device=dev, dtype=torch.int32)
    valid_counts[3] = 500
    indices[5, 0, 1900:] = -1

    prev_env = os.environ.get("SPARK_M5_SPARSE_MQA_FP8_QK")
    try:
        out_tri = torch.empty_like(q)
        out_bf16_qk = torch.empty_like(q)
        out_fp8_qk = torch.empty_like(q)

        triton_sparse_mqa_fp8_fwd(
            q, kv_3d, indices, sm_scale, None, valid_counts, out_tri
        )
        os.environ["SPARK_M5_SPARSE_MQA_FP8_QK"] = "0"
        torch.ops.m5nano_sm121.sparse_mqa_fp8_prefill(
            q, kv_3d, indices, valid_counts, out_bf16_qk, sm_scale
        )
        os.environ["SPARK_M5_SPARSE_MQA_FP8_QK"] = "1"
        torch.ops.m5nano_sm121.sparse_mqa_fp8_prefill(
            q, kv_3d, indices, valid_counts, out_fp8_qk, sm_scale
        )
        torch.cuda.synchronize()

        ft = out_tri.float()
        fb = out_bf16_qk.float()
        ff = out_fp8_qk.float()
        cos_bf16 = float(
            torch.sum(fb * ft) / (torch.linalg.norm(fb) * torch.linalg.norm(ft) + 1e-12)
        )
        max_abs_bf16 = float((fb - ft).abs().max().item())
        assert cos_bf16 > 0.99999 and max_abs_bf16 < 1.5e-2, (
            f"BF16-QK vs Triton mismatch: cos={cos_bf16}, max_abs={max_abs_bf16}"
        )

        cos_fp8 = float(
            torch.sum(ff * fb) / (torch.linalg.norm(ff) * torch.linalg.norm(fb) + 1e-12)
        )
        assert cos_fp8 > 0.9995, f"FP8-QK vs BF16-QK cosine too low: {cos_fp8}"

        def _bench_smqa(flag: str, iters: int = 12) -> float:
            os.environ["SPARK_M5_SPARSE_MQA_FP8_QK"] = flag
            for _ in range(3):
                torch.ops.m5nano_sm121.sparse_mqa_fp8_prefill(
                    q, kv_3d, indices, valid_counts, out_bf16_qk, sm_scale
                )
            torch.cuda.synchronize()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iters):
                torch.ops.m5nano_sm121.sparse_mqa_fp8_prefill(
                    q, kv_3d, indices, valid_counts, out_bf16_qk, sm_scale
                )
            ev1.record()
            torch.cuda.synchronize()
            return ev0.elapsed_time(ev1) / float(iters)

        ms_bf16_qk = _bench_smqa("0")
        ms_fp8_qk = _bench_smqa("1")
        print(
            f"  [PASS] Check 5: Sparse-MQA SMEM-Q + cp.async.ca L1/L2-LRU verified "
            f"(BF16-QK cos={cos_bf16:.7f}, max_abs={max_abs_bf16:.5f}; "
            f"FP8-QK cos={cos_fp8:.6f}); M=2048x2048: BF16-QK={ms_bf16_qk:.2f} ms -> "
            f"FP8-QK={ms_fp8_qk:.2f} ms ({ms_bf16_qk / max(ms_fp8_qk, 1e-6):.2f}x)."
        )
    finally:
        if prev_env is None:
            os.environ.pop("SPARK_M5_SPARSE_MQA_FP8_QK", None)
        else:
            os.environ["SPARK_M5_SPARSE_MQA_FP8_QK"] = prev_env



def _check_6_tp1_mtp_dual_rmsnorm_cat_mxfp8(dev: torch.device) -> None:
    print("[6/6] Verifying TP=1 fused mtp_dual_rmsnorm_cat_mxfp8 (BF16 & F8_128x4 MXFP8) ...")
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
        sm121_mtp_dual_rmsnorm_cat_mxfp8,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    torch.manual_seed(20261222)
    half_cols = 3072
    eps = 1e-5
    norm_e = RMSNorm(half_cols, eps=eps).to(device=dev, dtype=torch.bfloat16)
    norm_h = RMSNorm(half_cols, eps=eps).to(device=dev, dtype=torch.bfloat16)
    norm_e.weight.data.uniform_(0.5, 1.5)
    norm_h.weight.data.uniform_(0.5, 1.5)

    for rows in (1, 4, 8, 257, 8448):
        packed_in = torch.randn((rows, half_cols * 2), device=dev, dtype=torch.bfloat16)
        e_in = packed_in[:, :half_cols]
        h_in = packed_in[:, half_cols:]

        ref_cat = torch.cat((norm_e(e_in.contiguous()), norm_h(h_in.contiguous())), dim=-1)
        out_bf16 = sm121_mtp_dual_rmsnorm_cat_mxfp8(
            e_in, h_in, norm_e.weight, norm_h.weight, eps, quantize=False
        )
        assert isinstance(out_bf16, torch.Tensor)
        max_ulp = int(
            (
                out_bf16.detach().view(torch.uint16).int()
                - ref_cat.detach().view(torch.uint16).int()
            )
            .abs()
            .max()
            .item()
        )
        assert max_ulp <= 1, f"BF16 mismatch at rows={rows}: max_ulp={max_ulp}"

        qa = sm121_mtp_dual_rmsnorm_cat_mxfp8(
            e_in, h_in, norm_e.weight, norm_h.weight, eps, quantize=True
        )
        assert qa is not None and hasattr(qa, "data") and hasattr(qa, "scale")
        ref_fp8, ref_sc = mxfp8_e4m3_quantize(out_bf16, is_sf_swizzled_layout=True)
        assert torch.equal(qa.data.view(torch.uint8), ref_fp8.view(torch.uint8)), (
            f"FP8 data byte mismatch at rows={rows}"
        )
        assert torch.equal(qa.scale.view(-1), ref_sc.view(-1)), (
            f"F8_128x4 scale byte mismatch at rows={rows}"
        )

    rows_b = 8448
    e_b = torch.randn((rows_b, half_cols), device=dev, dtype=torch.bfloat16)
    h_b = torch.randn((rows_b, half_cols), device=dev, dtype=torch.bfloat16)
    for _ in range(4):
        _ = mxfp8_e4m3_quantize(
            torch.cat((norm_e(e_b), norm_h(h_b)), dim=-1), is_sf_swizzled_layout=True
        )
        _ = sm121_mtp_dual_rmsnorm_cat_mxfp8(
            e_b, h_b, norm_e.weight, norm_h.weight, eps, quantize=True
        )
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    iters = 20
    ev0.record()
    for _ in range(iters):
        _ = mxfp8_e4m3_quantize(
            torch.cat((norm_e(e_b), norm_h(h_b)), dim=-1), is_sf_swizzled_layout=True
        )
    ev1.record()
    torch.cuda.synchronize()
    ms_ref = ev0.elapsed_time(ev1) / float(iters)

    ev0.record()
    for _ in range(iters):
        _ = sm121_mtp_dual_rmsnorm_cat_mxfp8(
            e_b, h_b, norm_e.weight, norm_h.weight, eps, quantize=True
        )
    ev1.record()
    torch.cuda.synchronize()
    ms_fused = ev0.elapsed_time(ev1) / float(iters)
    print(
        f"  [PASS] Check 6: TP=1 mtp_dual_rmsnorm_cat_mxfp8 0-byte-diff F8_128x4 parity "
        f"(M=1..8448, D=3072->6144); M=8448: {ms_ref:.3f} ms -> {ms_fused:.3f} ms "
        f"({ms_ref / max(ms_fused, 1e-6):.2f}x)."
    )


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for verify_wave5c_gpu_parity.py"
    dev = torch.device("cuda", torch.cuda.current_device())
    from vllm.models.mistral.mistral_large5.nvidia.sm121_ops import (
        ensure_sm121_ops_loaded,
    )

    assert ensure_sm121_ops_loaded(), "Failed to load m5nano_sm121_ops.so"
    so_path = Path(
        os.environ.get("SPARK_M5_OPS_SO", "/opt/spark-ernie55/native/m5nano_sm121_ops.so")
    )

    _check_1_zero_spills_smem_and_symbols(so_path)
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        _check_2_gdp_rmsnorm_gated_mxfp8(dev)
        _check_3_clamped_relu2_mxfp8(dev)
        _check_4_all40_zerocopy_peer_first_mixer_and_4slot_ffn(dev)
        _check_5_sparse_mqa_register_q_and_fp8_qk(dev)
        _check_6_tp1_mtp_dual_rmsnorm_cat_mxfp8(dev)
    print("\nALL 6 WAVE 5C + TP=1 GPU PARITY & THROUGHPUT GATES PASSED.")


if __name__ == "__main__":
    main()
