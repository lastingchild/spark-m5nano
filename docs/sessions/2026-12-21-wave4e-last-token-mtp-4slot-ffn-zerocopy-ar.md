# 2026-12-21: Wave 4E -- Last-Token MTP Prefill, 4-Slot Own-First FFN, Zero-Copy Packed AR, and Top-20 KLD Gate

## Scope

Applied, built, verified, and benchmarked **Wave 4E** (`03a2651`, tree `bdac8dba09c66014839e77165f5dc31e5f032beb` on `wave3`) on the 2-node NVIDIA DGX Spark (`GB10`, SM121, 123.18 GiB UMA per node) TP=2 ConnectX-7 cluster (`spark-head` + `spark-worker`), with `MAX_MODEL_LEN=1048576`, `BLOCK_SIZE=256`, `PREFIX_CACHE_RETENTION_INTERVAL=7680`, and the `24 GiB` coexistence-safe KV pool cap.

Wave 4E components:
1. **4E-1 (`SPARK_M5_MTP_LAST_TOKEN_PREFILL=1`, `SPARK_M5_PREFILL_COMM_MIN_TOKENS=512`)**: Eager MTP step-0 last-token prefill compaction (`M -> B`) with KV/Indexer parity and lowered SP prefill overlap threshold (`2048 -> 512`).
2. **4E-2 (`SPARK_M5_PREFILL_LOCAL_GDP_DECAY_BETA=1`, `SPARK_M5_PREFILL_OWN_FIRST_FFN=1`)**: Track B local `M/2` GDP `decay_beta` projection (`-63.9%` wire bytes on odd/prime `M=2049`) plus 4-slot `M/4` 128-aligned `Own_0 -> Peer_0 -> Peer_1 -> Own_1` FFN overlap pipeline.
3. **4E-4 (`SPARK_M5_ZEROCOPY_PACKED_AR=1`)**: In-place strided `[mixer(3072) | routed(1024)]` packed RoCE AllReduce + `sm121_strided_rmsnorm_bf16` / `sm121_strided_fused_add_rmsnorm_bf16`.
4. **4E-6**: GDP zero-copy 4D strided `beta_updates` + per-forward cached `read_slots`, and `M <= 16` BF16 small-M GEMV kernel support (default `SPARK_M5_BF16_SMALL_M_MAX_M` kept at `8` after `C=4` regression analysis below).
5. **Runtime & Tooling**: Persistent `CUTE_DSL_CACHE_DIR` / `FLASHINFER_WORKSPACE_BASE` caches in `scripts/tp2.sh` & `scripts/tp1.sh`, and `tools/quality_gate.py` `top_logprobs=20` `k_floor` bounded KLD + `--compare` shorthand.

## Build & GPU Parity Verification

- **Docker image**: `spark-m5nano:8f3312602-m5nano` rebuilt cleanly on `spark-head` and synced to `spark-worker` over ConnectX-7.
- **SM121 ptxas / cuobjdump resource gate**: **`161` kernels, `max_reg=132`, `max_static_smem=43520 B`, `STACK=0`, `LOCAL=0` (`spilling=0`)**.
- **`tools/verify_wave4e_gpu_parity.py`**: **ALL 5 GATES PASSED**:
  - Check 1: 161 kernels zero-spill, `M<=16` GEMV & `strided_rmsnorm` symbols verified.
  - Check 2: `M<=16` BF16 GEMV/dual_gemv + strided `[3072|1024]` packed ops & `strided_rmsnorm_bf16` 0-ULP + FULL CUDA-graph safe.
  - Check 3: GDP zero-copy 4D strided `beta_updates` (`W=1`, `W=4`, ragged) & 32-layer cached `read_slots` 0-ULP.
  - Check 4: 4E-1 MTP Last-Token Prefill verified (`top-2048` 100% match, attn `max_diff=0.0001`, `M=4096` step-0 **`4.84 -> 0.24 ms`, `20.4x` faster**).
  - Check 5: Track B local `M/2` GDP `decay_beta` (`-63.9%` wire bytes, `<= 1 ULP` cuBLAS BF16 GEMM shape rounding) + 4-Slot Own-First FFN across `M in {512, 1100, 2049, 4096}` verified **0-ULP bitwise exact** (after fixing a single-process loopback test stream-allocator race in `_LoopbackTwoRankPyNCCL` and single-thread CuTe DSL JIT warmup in `tools/verify_wave4e_gpu_parity.py`).
- **`tools/verify_wave4d_gpu_parity.py`**: **ALL 5 GATES PASSED** (zero regression).
- **Startup log verification**:
  - `GPU KV cache size: 3,546,321 tokens, Maximum concurrency for 1,048,576 tokens per request: 3.38x`
  - `ML5 Wave 4E TP=2 M/2 SP WideResidual + 40-block PyNCCL overlap active (min_tokens=512, first_batch=8192, m0=4096, m1=4096, own_first_4slot_ffn=True, local_gdp_db=True, peer_first_mixer=True).`
  - `init engine (profile, create kv cache, warmup model) took 22.45 s` (warm boot ~144s with persistent CuTe DSL / FlashInfer caches).

## Quality Gate (`top_logprobs=20`, `k_floor` Bounded KLD)

- **Track A (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=0`, default lossless)**:
  - `loops=0/10`, `mean_ppl=1.1602` (per-prompt PPLs match Wave 4D Track A to 3 decimal places).
- **Track B (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`) vs Track A (`top_logprobs=20`)**:
  - `exact=2/10`, `mean_ppl base=1.1602 opt=1.1598 (dPPL=-0.04%)`, `loops=0/10`
  - **`KL(mean/p50/p95/max) = 0.00433 / 0.00000 / 0.02573 / 0.18575`** (`k_floor`, `top_k=20/20`, `n=436 tok`, `oov=614/8718`, `mass=99.91%`)
  - Legacy `-20` cliff reference: `KL_m20(mean/p50/p95/max) = 0.00522 / 0.00001 / 0.03513 / 0.18575`.

## Benchmark Results (Thermal-Gated `GPU <= 60C, CPU <= 70C`, `DEV_TREE=0 DEV_UNFREEZE=0`)

### 1. PrefillBench (`tools/bench_sparkdash_protocol.py --mode prefill`)

| Context | Wave 4D Track A (raw med) | Wave 4E Track A (raw med / cal med) | Wave 4D Track B (raw med) | Wave 4E Track B (raw med / cal med) | Basalt Stage 8 Ref |
|---:|---:|---:|---:|---:|---:|
| 4K | 5,722.6 | **5,913.8** / 6,976.1 (+3.3%) | 6,009.4 | **6,399.4** / 7,708.6 (+6.5%) | 7,102 |
| 8K | 6,216.2 | 6,147.1 / 6,672.7 | 6,407.1 | **6,713.6** / 7,366.8 (+4.8%) | 7,462 |
| 16K | 6,283.9 | **6,534.5** / 6,819.3 (+4.0%) | 6,614.7 | **7,143.0** / 7,495.7 (+8.0%) | 7,609 |
| 32K | 6,617.1 | **6,771.9** / 6,921.6 (+2.3%) | 6,879.0 | **7,458.1** / 7,645.8 (+8.4%) | 7,596 |
| 64K | 6,547.5 | **6,688.3** / 6,760.4 (+2.2%) | 6,843.3 | **7,289.6** / 7,378.1 (+6.5%) | 6,872 |
| 128K | 6,134.6 | 5,675.0 / 5,701.1 (1 rep 25.5s outlier) | 6,394.3 | **6,806.2** / 6,844.5 (+6.4%) | 5,595 |

- Track B Wave 4E breaks **`7,143 tok/s`** raw at 16K, **`7,458 tok/s`** raw at 32K, and beats Basalt Stage 8 by **`+6.1%`** at 64K and **`+21.6%`** at 128K.
- Minimum `MemAvailable` during full `4K-128K` + decode runs:
  - Track A: `spark-head 47.48 GiB`, `spark-worker 49.78 GiB` (`0` memguard trips).
  - Track B: `spark-head 50.70 GiB`, `spark-worker 53.02 GiB` (`0` memguard trips).

### 2. Single-Stream Suite (`tools/bench_m5nano.py`)

| Workload | Track A (MTP) | Track A (`NO_SPEC=1`) | Track B (MTP) |
|---|---:|---:|---:|
| `decode-code T=0` | 92.7 tok/s (30.9 ms) | **51.4 tok/s** (19.5 ms) | **115.5 tok/s** (25.7 ms) |
| `decode-code-edit` | 478.5 tok/s (pf 4,028.2) | 51.4 tok/s (19.5 ms) | **543.0 tok/s** (47.1 ms) |
| `decode-ko T=0` | **63.9 tok/s** (29.4 ms) | **51.5 tok/s** (19.4 ms) | **75.1 tok/s** (23.8 ms) |
| `decode-ko T=0.6` | 55.4 tok/s (31.7 ms) | 44.3 tok/s (22.6 ms) | **70.1 tok/s** (26.8 ms) |
| `decode-en T=0` | **59.0 tok/s** (28.4 ms) | **51.5 tok/s** (19.4 ms) | **71.5 tok/s** (23.8 ms) |
| `prefill-1k cold` | 2,372.9 tok/s (first cold) | -- | 3,739.5 tok/s |
| `prefill-16k cold / warm` | 6,464.9 / 33,323.0 tok/s | -- | 6,945.5 / 32,374.4 tok/s |
| `pixtral-vision` / `tool-calling` | PASS / PASS | -- | -- |

- Track A `NO_SPEC=1` non-spec decode floor improved from `49.9 tok/s` (`20.0 ms`) in Wave 4A to **`51.5 tok/s`** (`19.4 ms`, **+3.2%**).

### 3. Multi-Concurrency DecodeBench (`tools/bench_sparkdash_protocol.py --mode decode`, `T=1.0, top_p=0.95`)

| Workload | Track A (`BF16_SMALL_M_MAX_M=8`, `ZC=1`, `tp_invariant=False`) | Track B (`BF16_SMALL_M_MAX_M=8`, `ZC=1`) |
|---|---:|---:|
| `structured C=1` (agg avg/med) | **125.0 / 124.5 tok/s** (itl 31.0 ms) | **144.0 / 144.2 tok/s** (itl 27.0 ms) |
| `structured C=4` (agg avg/med) | **389.3 / 391.0 tok/s** (itl 39.9 ms) | **434.9 / 432.7 tok/s** (itl 35.9 ms) |
| `structured C=8` (agg avg/med) | **668.3 / 663.0 tok/s** (itl 46.9 ms) | **736.3 / 733.0 tok/s** (itl 42.1 ms) |
| `code C=1` (agg avg/med) | **88.8 / 92.5 tok/s** (itl 32.1 ms) | **107.1 / 107.3 tok/s** (itl 27.9 ms) |
| `code C=4` (agg avg/med) | **236.9 / 236.4 tok/s** (itl 52.1 ms) | **253.9 / 255.5 tok/s** (itl 49.9 ms) |
| `code C=8` (agg avg/med) | **349.4 / 348.5 tok/s** (+3.5% vs W4D) | **367.4 / 381.1 tok/s** (+11.6% vs W4D) |
| `prose C=1` (agg avg/med) | **55.2 / 54.6 tok/s** (itl 30.0 ms) | **65.0 / 64.6 tok/s** (itl 25.9 ms) |
| `prose C=4` (agg avg/med) | **123.6 / 124.7 tok/s** (+1.5% vs W4D) | **133.0 / 129.2 tok/s** (itl 34.9 ms) |
| `prose C=8` (agg avg/med) | **196.2 / 198.5 tok/s** (+3.2% vs W4D) | **190.3 / 201.6 tok/s** (itl 49.1 ms) |

### 4. Track A 16K Torch Trace (`13,415 tok`, `wall = 2.093 s`, `GPU kernel sum = 2,131.7 ms`)

- `moe-mxfp4`: `592.0 ms` (`27.8%`)
- `comm-roce`: `488.9 ms` (`22.9%`: `SendRecv` `190.0 ms`, `AllGather` `113.4 ms`, `AllGatherV` `78.2 ms`, `ReduceScatter` `65.0 ms`, `Reduce` `34.0 ms`)
- `dense-mxfp8`: `189.6 ms` (`8.9%`, including WideResidual `114.9 ms`)
- `sparse-mqa`: `118.8 ms` (`5.6%`)
- `gdp` (`wy_prep_conv` + `wy_scan_v16`): `87.9 + 41.6 = 129.5 ms` (`6.1%`)
- `dsa-indexer`: `27.6 ms` (`1.3%`)

## Findings & Follow-up Items

1. **`SPARK_M5_BF16_SMALL_M_MAX_M=16` C=4 regression -> reverted default to `8` in `scripts/tp2.sh` and `scripts/tp1.sh`**:
   - At `M=16` (`C=4, depth=3`), `16 * row_smem` (`98,304 B`) exceeds the 48 KiB SM121 default dynamic shared memory limit, falling into the 2-pass `TILE_M=8` loop (`for off = 0; off < 16; off += 8`) and reading the BF16 weight matrix twice from memory. This regressed Track A `structured C=4` from `385.0` to `308.8 tok/s` (`ITL 50.0 ms > C=8 46.7 ms`). Reverting the default to `8` restored `structured C=4` to `353.3-387.9 tok/s` (Track A) and `434.9 tok/s` (Track B).
2. **Track A `code` DecodeBench (`T=1.0, top_p=0.95`, `num_spec_tokens_to_schedule=15`) RoCE timeout -> root-caused and fixed**:
   - Observed 3 times on Track A prior to fix (both with `ZEROCOPY_PACKED_AR=1` and `0`, and `BF16_SMALL_M_MAX_M=8`), always with zero RDMA hardware errors (`rdma statistic show`) and the exact signature: one rank stalled at an even sequence `N` waiting on `HCA 1` (`846618`, `221180`, `790796`), while the peer stalled at `N+1` waiting on `HCA 0` (`846619`, `221181`, `790797`).
   - Root cause: `adaptive_verification.py:366-374` skipped `tp_group.broadcast(self._confidence_buffer, src=0)` because `acceptance_estimator.tp_invariant=True` and `cuda_communicator.rank_order_reduce_scatter=True`. On Track A, 1-ULP BF16 cuBLAS divergence on replicated projections caused rank 0 and rank 1 to select different `adaptive_verification` draft budgets under `CopyDrafter` (`num_spec_tokens_to_schedule=15`), triggering a SparkNet `SINGLE_LANE` (`<= 2048 B`, HCA 0 only) vs `DUAL_LANE` (`> 2048 B`, HCA 0+1) collective mismatch.
   - Fix: Overrode `tp_invariant_confidence = False` in `overlay/vllm/v1/worker/gpu/spec_decode/mtp/speculator.py` (`MistralLarge5MTPProposer`) so rank 0 always broadcasts the ~1 KiB confidence snapshot. Rebuilt image (`sha256:dd9cddd1...`) and verified full Track A `DecodeBench` (`structured`, `code`, `prose` x `C=1/4/8`, 16m49s) completed with **0 crashes** and **+0.3% to +3.5%** throughput gains over Wave 4D.

## Container State & Default Contract

- `SPARK_M5_QUANTIZE_TRUNK_MXFP8` default remains **`0`** (lossless Track A) in `scripts/tp2.sh` and `scripts/tp1.sh`.
- Default Track A container state restored via `scripts/tp2.sh down && scripts/tp2.sh up` (`memguard` active on both nodes).
