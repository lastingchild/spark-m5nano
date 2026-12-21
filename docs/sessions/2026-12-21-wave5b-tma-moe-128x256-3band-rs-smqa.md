# Session Log: Wave 5B SM121 TMA 128x256 MoE, L2 Ticket Combine, 3-Band Zero-Copy DirectMesh RS, and Native FP8 KV Writer

- **Date**: 2026-12-21
- **Branch**: `wave3`
- **Commits**: `9c0a19e` (Wave 5B patch), `b7d3d47` (zero-spill SMEM, `m5_fadd_rn` recursion fix, parity harness, default thermal gating)
- **Cluster**: 2x NVIDIA DGX Spark (GB10, `sm_121a`, 123.18 GiB UMA each), direct ConnectX-7 200GbE RoCEv2 (`spark-head` / `spark-worker`), TP=2
- **Model**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`1M` native context, `block_size=256`, `kv_cache_dtype=fp8_ds_mla`, `24 GiB` coexistence-safe KV cap)

---

## 1. Scope

Wave 5B introduced four SM121 prefill optimizations on top of Wave 5A (`2d585bf`):
1. **5B-1 (`SPARK_M5_MOE_TMA_PREFILL=1`)**: Native SM121 2D hardware TMA (`cuTensorMapEncodeTiled` via `cudaGetDriverEntryPoint`, `128x256`, `SWIZZLE_64B`, 0 weight repacking) `sm121_moe_tma_w1_quant_kernel` (`<128, 256>` bulk + `<64, 128>` tail).
2. **5B-2**: Persistent 48-CTA `128x256` `sm121_moe_tma_w2_band_kernel` (`3 x 256`-col bands, `[M_slice, 256]` FP32 L2-resident deterministic ordered-ticket combine with `discard.global.L2`, 0 `cudaMemsetAsync`, 0 separate cast kernel).
3. **5B-3 (`SPARK_M5_PREFILL_BANDED_MOE_RS=1`)**: Upgraded `DirectMesh` `448 MiB` cyclic P2P bump arena (`reserve_p2p_exchange_views` / `launch_reserved_p2p_exchange_async`) + zero-copy 3-band `W2` RDMA overlap + 1-launch `sm121_tp2_3band_sum_rmsnorm_bf16_kernel` scheduled behind `post_own0_fn` in 4-Slot FFN.
4. **5B-4 (`SPARK_M5_NATIVE_KV_FP8_WRITE=1`)**: Native SM121 4-warp/token vectorized `sm121_write_fp8_kv_rows_kernel` + 3-instruction `cvt.rn.f16x2.e4m3x2 -> bf16` `V` widening in `sparse_mqa_fp8_prefill`.

### Debugging & Live Fixes Applied (`b7d3d47`)
1. **Forward declarations**: Added forward declarations for `m5_cp_async_commit()` and `m5_cp_async_wait<N>()` before the TMA W1/W2 kernels in `csrc/m5nano_sm121_ops.cu`.
2. **Zero-spill SMEM fix**: Eliminated 6 stack spills (`STACK=128/256`) in `sm121_moe_count_sliced_and_quant_kernel` and `sm121_moe_scatter_sorted_kernel` by moving per-thread `seen[]` and `ex[]`/`wt[]` arrays into `__shared__` (128-thread scatter launch), achieving `kernels=195, max_reg=132, spilling=0`.
3. **Critical `m5_fadd_rn` infinite recursion fix**: `m5_fadd_rn(float x, float y)` accidentally called `m5_fadd_rn(x, y)` instead of `__fadd_rn(x, y)`, causing `nvcc` to fold away `slot 0` accumulation for all `top_k > 1` rows (`cosine=0.3104`). Replacing with `return __fadd_rn(x, y);` plus `": memory"` clobber on `m5_ldg_cg_f4` and `m5_fence_acq_rel_gpu()` after `ready_mask` immediately restored full 0-ULP deterministic parity.
4. **Parity harness & default thermal gating**: Updated `tools/verify_wave5b_gpu_parity.py` for `sm_121a` 1024B driver static SMEM, 3D KV view in Check 5, default-stream sync before dual-thread Check 3 worker launch, and `<= 1 ULP` RMSNorm reduction-tree tie tolerance (`1/196,608` elements). Updated `tools/bench_sparkdash_protocol.py` and `tools/quality_gate.py` so `--cool-nodes` defaults to `SPARK_COOL_NODES` -> `.env.local` (`HEAD,WORKER`) -> `local` (`60C` GPU / `70C` CPU thermal gating).

---

## 2. GPU Parity Verification (`verify_wave5b_gpu_parity.py` + `verify_wave5a_gpu_parity.py`)

All 10 GPU parity gates (5/5 Wave 5B + 5/5 Wave 5A) passed on GB10 (`sm_121a`):
- **5B Check 1**: 195 SM121 kernels verified `STACK=0, LOCAL=0` (`max_reg=132`), 3 TMA kernels `SHARED=1024` (driver-reserved, 128B-aligned).
- **5B Check 2**: TMA 128x256 MoE 0-ULP deterministic parity; `M=16896` TP=2 MoE layer `27.05 ms` (`39.3 TFLOP/s`, 28L=`757.5 ms`) -> **`22.39 ms`** (`47.5 TFLOP/s`, 28L=`627.0 ms`, **`1.21x` speedup**, `-130.5 ms` per 16K chunk).
- **5B Check 3**: 3-band zero-copy `DirectMesh` split-scatter + `post_own0_fn` verified across `M in {512..16896}` (`7` P2P ops @ `M=16896` = `272.30 MiB <= 448 MiB`).
- **5B Check 4**: `write_fp8_kv_rows` 100% 0-byte-diff across BF16/FP16 and `int32`/`int64`; `M=16896` x9 layers: Triton `0.709 ms` -> Native `0.677 ms` (`1.05x`).
- **5B Check 5**: `sparse_mqa_fp8_prefill` `V` widening `cos=0.9999992`, `max_abs=0.00024`; `M=2048x2048` latency `2.48 ms`.

---

## 3. End-to-End TP=2 Benchmarks (SparkDash Protocol)

### Memory Footprint (`24 GiB` KV Cap, `3,463,366` tokens / `3.30x` @ 1M)
- **Track A (default lossless)**: `spark-head` `MemAvailable=49 GiB`, `spark-worker` `MemAvailable=53 GiB`, `init engine=35.74s`, 0 crashes, 0 memguard events.
- **Track B (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`)**: `spark-head` `MemAvailable=49 GiB`, `spark-worker` `MemAvailable=54 GiB`, 0 crashes, 0 memguard events.

### Quality Gate (`tools/quality_gate.py`, 10 prompts, `top_logprobs=20`)
- **Track A vs Wave 5A Track A**: `mean_ppl=1.1759` (`dPPL=-0.18%`), `KL(mean/p50/p95)=0.00138/0.00000/0.00763`, `loops=0/10` (lossless).
- **Track B vs Wave 5B Track A**: `code_1/2/3` `3/3 exact`, `mean_ppl=1.1610` (`dPPL=-1.27%`), `KL(mean/p50/p95)=0.00219/0.00000/0.01249`, `loops=0/10`.

### PrefillBench (`4K..128K`, raw / calibrated median tok/s, TTFT median)

| Context | Track A Raw (med) | vs Wave 5A | Track A Cal (med) | Track A TTFT | Track B Raw (med) | Track B Cal (med) | Track B TTFT |
|---|---|---|---|---|---|---|---|
| 4K | **6,319.1 tok/s** | +4.5% | 7,509.4 tok/s | 0.643 s | 6,015.9 tok/s | 7,716.1 tok/s | 0.675 s |
| 8K | **6,971.4 tok/s** | +4.9% | 7,635.9 tok/s | 1.171 s | **7,603.3 tok/s** | 8,826.5 tok/s | 1.073 s |
| 16K | **7,179.7 tok/s** | +4.6% | 7,515.7 tok/s | 2.279 s | **7,911.2 tok/s** | 8,524.3 tok/s | 2.068 s |
| 32K | **7,134.1 tok/s** | +6.0% | 7,296.1 tok/s | 4.589 s | 6,953.4 tok/s | 7,180.2 tok/s | 4.708 s |
| 64K | **6,931.4 tok/s** | +5.4% | 7,006.9 tok/s | 9.451 s | 6,313.2 tok/s | 6,405.1 tok/s | 10.378 s |
| 128K | **6,420.2 tok/s** | +5.4% | 6,452.4 tok/s | **20.410 s** | 5,786.4 tok/s | 5,824.6 tok/s | 22.646 s |

- Track A achieved **+4.5% to +6.0%** throughput gains across every context length from 4K to 128K (`-1.11s` TTFT at 128K).
- Track B peaked at **`7,911.2 tok/s`** (`8,524.3` calibrated, `2.068s` TTFT) at 16K and **`7,603.3 tok/s`** (`8,826.5` calibrated) at 8K.

### DecodeBench (`C=1, 4, 8`, aggregate average / median tok/s)

| Category | Concurrency | Track A Agg avg / med | Track B Agg avg / med |
|---|---|---|---|
| structured | C=1 | 121.3 / 121.5 tok/s | 138.9 / 138.6 tok/s |
| structured | C=4 | 375.3 / 372.3 tok/s | 436.2 / 433.4 tok/s |
| structured | C=8 | 672.0 / 672.2 tok/s | 735.0 / 735.8 tok/s |
| code | C=1 | 93.7 / 92.9 tok/s | 104.5 / 103.1 tok/s |
| code | C=4 | 240.3 / 244.7 tok/s | 259.1 / 256.1 tok/s |
| code | C=8 | 357.2 / 362.1 tok/s | 361.3 / 369.6 tok/s |
| prose | C=1 | 54.8 / 55.1 tok/s | 63.4 / 63.1 tok/s |
| prose | C=4 | 110.5 / 116.3 tok/s | 147.0 / 145.3 tok/s |
| prose | C=8 | 179.8 / 178.4 tok/s | 203.1 / 216.8 tok/s |
