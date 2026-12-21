# Session Log: Wave 5C Fused GDP o_norm+MXFP8, clamped_relu2+MXFP8, All-40 Zero-Copy DirectMesh P2P, and Sparse-MQA L1/L2-LRU Hotfix (TP=2 & TP=1 Release)

- **Date**: 2026-12-21
- **Branch**: `wave3`
- **Commits**: `88a42e2` (Wave 5C patch), `3e57173` (SMQA `cp.async.ca` L1/L2-LRU hotfix & `NOTICE` update), plus harness/docs commit
- **Cluster**: 2x NVIDIA DGX Spark (GB10, `sm_121a`, 123.18 GiB UMA each), direct ConnectX-7 200GbE RoCEv2 (`spark-head` / `spark-worker`), TP=2 and single-node TP=1
- **Model**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`1M` native context, `block_size=256`, `kv_cache_dtype=fp8_ds_mla`, `24 GiB` coexistence-safe KV cap)

---

## 1. Scope & SMQA L1/L2-LRU Hotfix Diagnosis

Wave 5C completed the Wave 5 prefill stack atop Wave 5B (`b7d3d47`):
1. **5C-1 (`SPARK_M5_FUSE_GDP_ONORM_PREFILL=1`)**: Zero-spill, 0-user-SMEM (`__launch_bounds__(256, 4)`) `sm121_gdp_rmsnorm_gated_mxfp8_kernel<kQuant, kNormBeforeGate>` reading strided `(output, gate)` directly from `qkv_gate.split()` and fusing `F8_128x4` swizzled `UE8M0+E4M3` quantization on Track B (`-64` launches, `-1.66 GB` DRAM/pass).
2. **5C-2 (`SPARK_M5_FUSE_CLAMPED_RELU2_MXFP8=1`)**: Zero-spill, 0-user-SMEM `sm121_clamped_relu2_mxfp8_kernel` fusing `tanh`-clamped squared ReLU + `F8_128x4` swizzled `MXFP8` across all 32 FFN layers (`28x shared_experts + 4x dense_mlp`) on **both Track A and Track B** (`-128` launches, `-6.09 GB` LPDDR5X DRAM/pass).
3. **5C-3 (`SPARK_M5_PREFILL_MOE_PEER_FIRST_MIXER=1`, `SPARK_M5_PREFILL_ZEROCOPY_P2P_TX=1`)**: Added `try_apply_row_parallel_into` (`torch.mm(..., out=tx_view)` and `mm_mxfp8(..., out=tx_view)`), extended Peer-First mixer `o_proj` ReduceScatter to all 28 MoE blocks, and upgraded 4-Slot FFN sends to zero-copy `DirectMesh` TX views (`6/7` zero-copy P2P ops per MoE block, `-2.71 GiB` dynamic mixer buffers, `-6.62 GiB` cluster D2D copies).
4. **5C-4 (`SPARK_M5_SPARSE_MQA_FP8_QK=0` default, `=1` opt-in)**: Native SM121 `m16n8k32` `e4m3 x e4m3` FP8-QK opt-in path alongside lossless BF16-QK default.

### Live Diagnosis & Hotfix (`3e57173`)
- Initial Wave 5C Track A measurement showed `+1.7%` at 4K (`6,428.3 tok/s`) and `+0.2%` at 8K (`6,988.5 tok/s`), but regressed progressively at long context: `16K` `-2.1%`, `32K` `-5.7%`, `64K` `-10.2%`, and `128K` `-13.1%` (`20.41s -> 23.49s`, `+3.08s`), while Check 5 (`sparse_mqa_fp8_prefill`) slowed `2.48 -> 2.99 ms (+20.6%)` with `REG=143`.
- **Root cause**: Switching `m5_cp_async_ca_16` to `cp.async.cg` with `pol_l2 = m5_l2_policy(1)` (`L2::evict_first`) severed L1 KV tile sharing between co-resident CTAs and immediately evicted hot DSA top-2048 sink/recent KV rows from GB10's 24 MiB L2 once the KV pool exceeded L2 (`16K..128K`), generating ~800 GB of extra LPDDR5X DRAM misses.
- **Fix (`3e57173`)**: Restored Wave 5B's SMEM `s_q[8][264]` + `m5_cp_async_ca_16` (normal L1 + 24 MiB L2 LRU) for the default BF16-QK path, moved opt-in `SPARK_M5_SPARSE_MQA_FP8_QK=1` onto a `s_q_fp8[8][66]` SMEM union (`43,008 B <= 49,152 B`, 2 CTAs/SM, `max_reg=132`, `spilling=0`), and expanded `NOTICE` with upstream attributions.
- **Result**: Check 5 recovered to **`2.52 ms`** (BF16-QK) / **`2.25 ms`** (`1.12x`, FP8-QK), and Track A 128K prefill jumped from `23.49s` to **`20.124s` (`6,511.4 tok/s`, all-time record)**!

---

## 2. GPU Parity Verification (`verify_wave5c_gpu_parity.py` + `verify_wave5b_gpu_parity.py`)

All 10 GPU parity gates (5/5 Wave 5C + 5/5 Wave 5B) passed on GB10 (`sm_121a`):
- **5C Check 1**: `201` SM121 kernels verified `STACK=0, LOCAL=0` (`max_reg=132`), `gdp_rmsnorm_gated_mxfp8` (4x) & `clamped_relu2_mxfp8` 0-user-SMEM (`<= 1024 B`), `sparse_mqa_fp8_tc_prefill` (2x) `SHARED=43008 B <= 49,152 B` (2 CTAs/SM).
- **5C Check 2**: Strided GDP `o_norm` + `F8_128x4` MXFP8 parity (`cos=1.0, max_ulp<=1` BF16; 0-byte-diff MXFP8); `M=16896 x 32L`: Track A `118.30 -> 11.38 ms` (**`10.40x`**), Track B `121.31 -> 9.39 ms` (**`12.92x`**).
- **5C Check 3**: `clamped_relu2_mxfp8` 0-byte-diff `F8_128x4` scale & `E4M3` parity; `M=16896 K=2048 x 32L`: `31.81 -> 13.18 ms` (**`2.41x`**, `-6.09 GB` DRAM/pass).
- **5C Check 4**: All-40-Block Zero-Copy Peer-First Mixer + 4-Slot FFN 0-ULP parity across `M in {512..16896}` (`6/7` zero-copy TX ops/MoE block, `7` ops @ `M=16896` = `321.80 MiB <= 448.00 MiB`).
- **5C Check 5**: Sparse-MQA SMEM-Q + `cp.async.ca` L1/L2-LRU parity (BF16-QK `cos=0.9999992, max_abs=0.00049`; FP8-QK `cos=0.999974`); `M=2048x2048`: BF16-QK **`2.52 ms`** -> FP8-QK **`2.25 ms` (`1.12x`)**.

---

## 3. Release Benchmarks: TP=2 (2x DGX Spark) & TP=1 (1x DGX Spark)

All runs used `DEV_TREE=0 DEV_UNFREEZE=0`, `1M` native context, `24 GiB` KV pool cap, and active thermal gating (`GPU <= 60C, CPU <= 70C`).

### Memory Footprint (`123.18 GiB` UMA / Node, `1M` Context, `24 GiB` KV Cap)
- **TP=2 Track A**: `KV=3,463,366 tok (3.30x @ 1M)`, `init engine=29.09s`, `MemAvailable=48 GiB (head) / 53 GiB (worker)`
- **TP=2 Track B**: `KV=3,463,366 tok (3.30x @ 1M)`, `MemAvailable=49 GiB (head) / 54 GiB (worker)`
- **TP=1 Track A**: `weights=61.24 GiB`, `KV=24.0 GiB (3,147,772 tok, 3.00x @ 1M)`, `workspace=2.06 GiB`, `cudagraph=2.31 GiB`, `free_memory=22.67 GiB` (`MemAvailable=22 GiB`)
- **TP=1 Track B**: `weights=59.35 GiB`, `KV=24.0 GiB (3,147,772 tok, 3.00x @ 1M)`, `workspace=2.06 GiB`, `cudagraph=3.75 GiB`, `free_memory=27.40 GiB` (`MemAvailable=26 GiB`)

### Quality Gate (`tools/quality_gate.py`, 10 prompts, `top_logprobs=20`)
- **TP=2 Track A vs Wave 5B Track A**: `mean_ppl=1.1609 (dPPL=-1.28%)`, `KL(mean/p50/p95)=0.00083/0.00000/0.00475`, `loops=0/10`.
- **TP=2 Track B vs TP=2 Track A**: `mean_ppl=1.1648 (dPPL=+0.34%)`, `KL(mean/p50/p95)=0.00507/0.00002/0.03324`, `loops=0/10`.
- **TP=1 Track A vs TP=2 Track A**: `mean_ppl=1.1511 (dPPL=-0.84%)`, `KL(mean/p50/p95)=0.00204/0.00000/0.01236`, `loops=0/10`.
- **TP=1 Track B vs TP=1 Track A**: `mean_ppl=1.1678 (dPPL=+1.45%)`, `KL(mean/p50/p95)=0.00569/0.00002/0.03253`, `loops=0/10`.

### PrefillBench (`4K..128K`, raw / calibrated median tok/s, TTFT median)

| Context | TP=2 Track A (raw / cal) | TP=2 Track A TTFT | TP=2 Track B (raw / cal) | TP=2 Track B TTFT | TP=1 Track A (raw / cal) | TP=1 Track B (raw / cal) |
|---|---|---|---|---|---|---|
| 4K | 6,155.9 / 7,280.3 tok/s | 0.660 s | **6,656.2** / 8,053.4 tok/s | 0.610 s | 4,017.7 / 4,893.2 tok/s | 4,271.0 / 5,203.3 tok/s |
| 8K | **7,117.8** / 7,811.9 tok/s | 1.147 s | **7,730.8** / 8,592.3 tok/s | 1.056 s | 4,262.2 / 4,706.8 tok/s | 4,484.6 / 4,947.9 tok/s |
| 16K | **7,233.2** / 7,574.4 tok/s | 2.262 s | **7,931.8** / 8,360.8 tok/s | **2.063 s** | 4,299.1 / 4,513.6 tok/s | 4,568.2 / 4,796.4 tok/s |
| 32K | **7,302.7** / 7,472.5 tok/s | **4.483 s** | 6,991.5 / 7,153.2 tok/s | 4.682 s | 4,250.2 / 4,352.4 tok/s | 4,452.5 / 4,558.1 tok/s |
| 64K | **7,046.9** / 7,125.0 tok/s | **9.297 s** | 6,446.8 / 6,514.6 tok/s | 10.162 s | 4,084.1 / 4,130.6 tok/s | 4,266.5 / 4,314.4 tok/s |
| 128K | **6,511.4** / 6,544.5 tok/s | **20.124 s** | 5,841.8 / 5,869.5 tok/s | 22.431 s | 3,723.8 / 3,743.1 tok/s | 3,873.6 / 3,893.2 tok/s |

### DecodeBench (`C=1, 4, 8`, `T=1.0, top_p=0.95`, aggregate average / median tok/s)

| Category | Concurrency | TP=2 Track A (avg / med) | TP=2 Track B (avg / med) | TP=1 Track A (avg / med) | TP=1 Track B (avg / med) |
|---|---|---|---|---|---|
| structured | C=1 | 120.2 / 120.2 tok/s | **138.8 / 139.3 tok/s** | 64.6 / 64.8 tok/s | 74.6 / 74.9 tok/s |
| structured | C=4 | 394.1 / 393.0 tok/s | **428.4 / 428.1 tok/s** | 197.7 / 198.5 tok/s | 225.4 / 224.2 tok/s |
| structured | C=8 | 650.5 / 653.9 tok/s | **732.3 / 727.5 tok/s** | 343.7 / 343.1 tok/s | 377.9 / 374.1 tok/s |
| code | C=1 | 92.7 / 93.6 tok/s | **103.6 / 105.5 tok/s** | 50.0 / 49.7 tok/s | 57.0 / 56.9 tok/s |
| code | C=4 | 218.7 / 226.4 tok/s | **256.9 / 256.6 tok/s** | 124.8 / 125.3 tok/s | 142.2 / 140.4 tok/s |
| code | C=8 | 367.0 / 365.2 tok/s | **371.6 / 370.1 tok/s** | 188.4 / 188.9 tok/s | 202.6 / 205.3 tok/s |
| prose | C=1 | 54.9 / 54.7 tok/s | **63.9 / 63.6 tok/s** | 30.3 / 30.3 tok/s | 35.2 / 35.2 tok/s |
| prose | C=4 | 114.4 / 101.8 tok/s | **137.7 / 138.3 tok/s** | 68.3 / 68.3 tok/s | 76.0 / 78.4 tok/s |
| prose | C=8 | 185.3 / 184.6 tok/s | **204.8 / 205.9 tok/s** | 102.1 / 106.8 tok/s | 110.1 / 116.4 tok/s |
