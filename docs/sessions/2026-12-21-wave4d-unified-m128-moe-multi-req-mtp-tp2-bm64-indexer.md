# Wave 4D: Unified M<=128 Tiled MoE, C>1 MTP Confidence/p75 Depth, and TP=2 BM=64 L2-Capped Prefill Indexer

- **Date**: 2026-12-21
- **Branch**: `wave3`
- **Base commit**: `9514698190b51d09bc6e6afe6659f7ae36808b45` (Wave 4C session log)
- **Patch commit**: `a941da9` (`csrc,overlay: Wave 4D unified M<=128 tiled MoE, C>1 MTP conf/depth gating, and TP=2 BM=64 L2-capped prefill indexer`, tree `e489b7b702ae513d955f119a132642e4eb9fb6c2`)
- **Image**: `spark-m5nano:8f3312602-m5nano` (`151` SM121 kernels, `max_reg=132`, `max_static_smem=43520 B`, `spilling=0`, `STACK=0, LOCAL=0`)
- **Cluster**: 2x NVIDIA GB10 (`spark-head`, `spark-worker`) over ConnectX-7 RoCE, `DEV_TREE=0 DEV_UNFREEZE=0`, unlocked GPU (`3,003 MHz`) and CPU (`performance`) clocks, thermal gating (`GPU <= 60C, CPU <= 70C`), `memguard` active (`0` trips).
- **Default lossless contract**: `SPARK_M5_QUANTIZE_TRUNK_MXFP8=0` remains the default in `scripts/tp2.sh`.

## 1. Build, Bug Fix, & GPU Parity Verification

- `scripts/build.sh` built and synced `spark-m5nano:8f3312602-m5nano` cleanly (`151` SM121 kernels, `spilling=0`).
- **Startup fix in `overlay/vllm/v1/worker/gpu/spec_decode/mtp/speculator.py`**:
  - During CUDA graph memory profiling, `MTPSpeculator.capture()` populated `self._mtp_depth_cg_state` for `depths=(2, 3, 4)`. When vLLM subsequently called `init_cudagraph_manager()` before real KV-cache allocation and warmup, `self._mtp_depth_cg_state` still retained the freed profiling graph managers for non-default depths `(2, 4)`. Under Wave 4D-2 (`SPARK_M5_MTP_MULTI_REQ_DEPTH=1`), activating `depth=2` during warmup replayed a freed profiling graph (`cudaGraphLaunch failed with error code 700`).
  - Fixed by clearing `self._mtp_depth_cg_state` and resetting `_mtp_active_depth` / `_mtp_neural_steps` inside `init_cudagraph_manager()` and at the start of `capture()`.
- Standalone GPU parity suites on `spark-head`:
  - `tools/verify_wave4d_gpu_parity.py`: **ALL 5 GATES PASSED**
    - Check 1: `151` SM121 kernels verified `STACK=0, LOCAL=0` (new `4D-1` `<8U>`/`<16U>` and `4D-3a` `BM=64` symbols verified).
    - Check 2 (`4D-1`): `0-ULP` bitwise exact across `M in {1..128}` + CUDA-graph replay at `M in {48, 96, 128}`. Timing (`x28 layers`): `M=32 tile8=37.69 ms vs tile16=37.05 ms (0.98x)`, `M=96 tiled16=54.54 ms vs csr=54.36 ms (1.00x)`, `M=128 tiled16=60.46 ms vs csr=59.85 ms (0.99x)`.
    - Check 3 (`4D-2`): `C > 1` per-request neural confidence gate (`cum_tau=0.08, step_tau=0.18, min_keep_conf=0.05`) + `p75` non-copy dynamic depth `(2, 3, 4)` verified.
    - Check 4 (`4D-3a`): `0-ULP` bitwise exact between `BM=64` and `BM=16` across all causal entries. Timing: `64K(sub_m=64, 16MiB) BM=64=0.208 ms vs BM=16=0.197 ms (0.94x)`, `128K(sub_m=32, 16MiB) BM=64=0.236 ms vs BM=16=0.242 ms (1.03x)`, `128K(sub_m=64, 32MiB) BM=64=0.424 ms vs BM=16=0.475 ms (1.12x)`.
    - Check 5 (`4D-3b`): 2-rank concurrent `TP=2` 64-row block-interleaved `M/2` sharded indexer verified across `M in {2048, 2049, 4061, 5169, 8192}` with `AllGather` serialized on `comm_stream` (added tie-aware check in test harness for `ReLU == 0.0` score ties at `M >= 3669`, confirming zero non-tie differences).
  - `tools/verify_wave4c_gpu_parity.py`: **ALL 5 CHECKS PASSED** (`73x WideResidual @ 13,361 tok: 230.42 ms -> 116.68 ms, 1.97x`).

## 2. Track A (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=0`, Default Lossless)

### Quality Gate (`tools/quality_gate.py`, `spec=15`)
Compared against Wave 4C Track A (`mean_ppl=1.1710`):
- **Exact match**: `10/10`
- **Mean PPL**: `1.1710 -> 1.1710` (`dPPL=+0.00%`)
- **KL (p50 / p95 / max)**: `0.00000 / 0.00000 / 0.00000` (`n=1994 tok`)
- **Loops**: `0/10`

### Full Suite (`tools/bench_m5nano.py`)
| Benchmark | Prompt / Gen | TTFT | Prefill (tok/s) | Decode (tok/s) | Acc / Step |
|---|---:|---:|---:|---:|---:|
| `decode-code T=0` | 50 / 256 | 0.080s | 628.7 | 95.9 | 2.90 (54.6%) / 30.2ms |
| `decode-code-edit` | 1059 / 512 | 0.772s | 1371.8 | **501.3** | 25.70 (96.3%) / 51.0ms |
| `decode-ko T=0` | 65 / 256 | 0.084s | 769.6 | 62.1 | 1.77 (24.9%) / 28.5ms |
| `decode-ko T=0.6` | 65 / 256 | 0.087s | 742.9 | 59.2 | 1.85 (22.8%) / 31.2ms |
| `decode-en T=0` | 36 / 256 | 0.069s | 519.8 | 60.2 | 1.71 (28.8%) / 28.4ms |
| `reasoning-low T=0` | 35 / 100 (48 rt) | 0.111s | 315.3 | 99.4 | 2.94 (46.8%) / 29.3ms |
| `prefill-1k cold` | 1102 / 8 | 0.293s | 3756.4 | 56.0 | 2.00 / 31.3ms |
| `prefill-4k cold` | 4218 / 8 | 0.753s | 5600.0 | 48.3 | 3.00 / 48.3ms |
| `prefill-4k warm` | 4218 (hit 2688) | 0.505s | 8353.0 | 67.9 | 3.00 / 34.4ms |
| `prefill-8k cold` | 8398 / 8 | 1.359s | 6181.0 | 44.6 | 3.00 / 52.3ms |
| `prefill-8k warm` | 8398 (hit 6720) | 0.403s | 20841.4 | 58.9 | 2.67 / 39.6ms |
| `prefill-16k cold` | 16188 / 8 | 2.383s | **6792.8** | 36.5 | 2.33 / 64.0ms |
| `prefill-16k warm` | 16188 (hit 14784) | 0.375s | 43120.4 | 74.5 | 2.33 / 31.3ms |
| `pixtral-vision` | 46 / 12 | 0.139s | 330.7 | 85.1 | PASS (`red and blue checkerboard pattern`) |
| `tool-calling` | 117 / 20 | 3.243s | 36.1 | 188.0 | PASS (`get_cluster_temp`) |

## 3. Multi-Concurrency Decode (`tools/bench_sparkdash_protocol.py --mode decode`, `C=1, 4, 8`)

| Track | Prompt | `C=1` (per-stream / agg avg) | `C=4` (per-stream / agg avg) | `C=8` (per-stream / agg avg) | `C=8` ITL (p50/p95) |
|---|---|---:|---:|---:|---:|
| **Track A** | `structured` | 124.2 / 123.7 tok/s | 96.6 / **385.0** tok/s | 84.0 / **666.6** tok/s | 46.9 / 51.9 ms |
| **Track A** | `code` | 93.0 / 93.0 tok/s | 61.4 / **236.4** tok/s | 212.2 / **337.5** tok/s | 70.1 / 95.5 ms |
| **Track A** | `prose` | 56.3 / 56.3 tok/s | 40.4 / **121.8** tok/s | 32.1 / **190.1** tok/s | 53.7 / 107.7 ms |
| **Track B** | `structured` | 143.8 / 143.4 tok/s | 108.6 / **433.8** tok/s | 92.7 / **735.4** tok/s | 42.1 / 47.0 ms |

- **Track B quality gate** vs Wave 4C Track B: **`10/10 exact`**, `mean_ppl 1.1550 -> 1.1550 (dPPL=+0.00%)`, `KL(p50/p95/max)=0.00000/0.00000/0.00000`, `loops=0/10`.
- **Track B stability note**: While Track A ran the full 21-minute decode (`C=1,4,8` across `structured/code/prose`) + `4K-128K` prefill sweep with zero errors, opt-in Track B (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`) completed `quality_gate`, full `4K-128K` prefill, and `structured C=1/4/8`, then encountered a 10s RoCE collective timeout (`rank 0 saw nothing from rank 1`) at the `structured C=8 -> code C=1` transition (reproducible across 2 runs). Keep `SPARK_M5_QUANTIZE_TRUNK_MXFP8=0` as the production default and investigate Track B `code C=1` RoCE hang separately.

## 4. SparkDash 4K-128K Cold Prefill Comparison (Raw Avg / Med tok/s)

| Context | Wave 4B Track A | Wave 4C Track A | Wave 4D Track A | Wave 4C Track B | Wave 4D Track B | Basalt Stage 8 Ref |
|---:|---:|---:|---:|---:|---:|---:|
| `4096` | 5,602.9 / 5,714.7 | 5,638.4 / 5,794.6 | 5,534.1 / 5,722.6 | 5,668.9 / 6,053.5 | **5,704.8 / 6,009.4** | 7,102 |
| `8192` | 6,206.4 / 6,183.9 | 6,365.2 / 6,362.8 | 6,193.6 / 6,216.2 | 6,515.1 / 6,504.9 | 6,427.3 / 6,407.1 | 7,462 |
| `16384` | 6,213.7 / 6,205.6 | 6,425.0 / 6,427.1 | 6,267.4 / 6,283.9 | 6,614.6 / 6,613.9 | 6,418.7 / 6,614.7 | 7,609 |
| `32768` | 6,064.7 / 6,223.4 | 6,489.4 / 6,485.8 | **6,613.1 / 6,617.1** | 6,748.9 / 6,755.1 | **6,878.8 / 6,879.0** | 7,596 |
| `65536` | 5,704.5 | 6,171.6 | **6,547.5** (+6.1%) | 6,402.3 | **6,843.3** (+6.9%, 99.6% Basalt) | 6,872 |
| `131072` | 5,162.4 | 5,247.4 | **6,134.6** (+16.9%, +9.6% vs Basalt) | 5,678.5 | **6,394.3** (+12.6%, +14.3% vs Basalt) | 5,595 |

### Calibrated Prefill Throughput (cal avg / med tok/s)
- **Track A** (`fixed overhead 102.92 ms`): `4K 6,442.1 / 6,693.4`, `8K 6,718.4 / 6,745.0`, `16K 6,524.7 / 6,542.6`, `32K 6,753.5 / 6,757.7`, `64K 6,615.5`, **`128K 6,164.3`**.
- **Track B** (`fixed overhead 106.78 ms`): `4K 6,725.1 / 7,137.1`, `8K 7,017.5 / 6,993.3`, `16K 6,700.0 / 6,913.1`, `32K 7,036.7 / 7,036.9`, **`64K 6,920.5`**, **`128K 6,427.8`**.

### Memory Headroom (`MemAvailable` Minimum During 4K-128K Sweep)
- **Track A**: `spark-head` `9.23 GiB` (`9,673,636 kB`), `spark-worker` `12.18 GiB` (`12,768,724 kB`), `0` memguard trips.
- **Track B**: `spark-head` `12.11 GiB` (`12,699,992 kB`), `spark-worker` `14.46 GiB` (`15,160,648 kB`), `0` memguard trips.
- Post-shutdown (`scripts/tp2.sh down`): both nodes idle (`0` containers, `118.4 GiB` / `119.0 GiB` `MemAvailable`).
