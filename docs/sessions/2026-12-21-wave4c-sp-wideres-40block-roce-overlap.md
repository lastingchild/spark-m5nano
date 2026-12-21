# Wave 4C: TP=2 M/2 SP WideResidual + 40-Block PyNCCL RoCE Overlap

- **Date**: 2026-12-21
- **Branch**: `wave3`
- **Base commit**: `f02cd4ce77f09f35e57352669d60af9e98764195` (Wave 4B session log)
- **Patch commit**: `3cc35b5` (`overlay/csrc: Wave 4C TP=2 M/2 SP WideResidual + 40-block RoCE overlap`)
- **Image**: `spark-m5nano:8f3312602-m5nano` (`145` SM121 kernels, `max_reg=132`, `max_static_smem=43520 B`, `STACK=0, LOCAL=0`)
- **Cluster**: 2x NVIDIA GB10 (`spark-head`, `spark-worker`) over ConnectX-7 RoCE, `DEV_TREE=0 DEV_UNFREEZE=0`, unlocked GPU (`3,003 MHz`) and CPU (`performance`) clocks, thermal gating (`GPU <= 60C, CPU <= 70C`), `memguard` active (`0` trips).
- **Default lossless contract**: `SPARK_M5_QUANTIZE_TRUNK_MXFP8=0` remains the default in `scripts/tp2.sh`.

## 1. Build & GPU Parity Verification

- `scripts/build.sh` built and synced `spark-m5nano:8f3312602-m5nano` cleanly (`145` SM121 kernels, `spilling=0`).
- Standalone GPU parity suites on `spark-head`:
  - `tools/verify_wave4c_gpu_parity.py`: **ALL 5 CHECKS PASSED**
    - Check 1: `145` SM121 kernels verified `STACK=0, LOCAL=0` (`max_reg=132`).
    - Check 2: Zero-reswizzle 128-row-aligned `F8_128x4` MXFP8 `AllGather/AllGatherV` 100.000% byte-identical across `M in {2048, 2049, 4061, 5169, 8161, 8192, 13361}`.
    - Check 3: Local `M/2` MoE prologue/epilogue + `808 B/tok` grouped gather + `768 B/tok` `ReduceScatter` verified `0-ULP` across `M in {2048, 2049, 4061, 8192}`.
    - Check 4: Peer-First `M0/M1` Full-Duplex `Send/Recv` verified `0-ULP` across `shared_experts`, Dense-FFN, and `o_proj` on live dual CUDA streams.
    - Check 5: 6-block hybrid 2-rank dual-stream SP stack verified across `M in {2048, 2049, 4061}` (rank 0 vs rank 1 bit-exact; `cos >= 0.99999` vs full-M reference); `73x WideResidual @ 13,361 tok`: `full=230.33 ms -> SP(M/2=6784)=118.04 ms` (`-112.29 ms`, `1.95x`).
    - Note: Fixed 4 test-harness issues in `tools/verify_wave4c_gpu_parity.py` Check 5 (missing `VllmConfig` context for `RMSNorm`, FP32/BF16 cast in mock `_MiniLinear`, `reduce_scatter` row-count assert scope in mock `_execute_batch`, and `cos`/`mean_abs` tolerance for cuBLAS split-M accumulation order across 6 mock layers).
  - `tools/verify_wave4b_gpu_parity.py`: **ALL CHECKS PASSED**.
  - `tools/verify_wave4a_gpu_parity.py`: **ALL CHECKS PASSED**.

## 2. Track A (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=0`, Default Lossless)

### Activation Log (`spark-head`)
Confirmed live activation on `>= 2048`-token prefill batches:
```text
ML5 Wave 4C TP=2 M/2 SP WideResidual + 40-block PyNCCL overlap active (min_tokens=2048, first_batch=8161, m0=4096, m1=4065, peer_first_ffn=True, peer_first_mixer=True).
```

### Quality Gate (`tools/quality_gate.py`, `spec=15`)
Compared against Wave 4B Track A (`mean_ppl=1.1710`):
- **Exact match**: `10/10`
- **Mean PPL**: `1.1710 -> 1.1710` (`dPPL=+0.00%`)
- **KL (p50 / p95 / max)**: `0.00000 / 0.00000 / 0.00000` (`n=1994 tok`)
- **Loops**: `0/10`

### Full Suite (`tools/bench_m5nano.py`)
| Benchmark | Prompt / Gen | TTFT | Prefill (tok/s) | Decode (tok/s) | Acc / Step |
|---|---:|---:|---:|---:|---:|
| `decode-code T=0` | 50 / 256 | 0.085s | 588.3 | 95.5 | 2.90 (54.6%) / 30.3ms |
| `decode-code-edit` | 1059 / 512 | 0.308s | 3441.5 | 488.0 | 25.65 (96.1%) / 52.4ms |
| `decode-ko T=0` | 65 / 256 | 0.080s | 811.9 | 61.8 | 1.77 (24.9%) / 28.6ms |
| `decode-ko T=0.6` | 65 / 256 | 0.087s | 747.5 | 59.1 | 1.85 (22.8%) / 31.3ms |
| `decode-en T=0` | 36 / 256 | 0.175s | 206.0 | 61.3 | 1.71 (28.8%) / 27.9ms |
| `reasoning-low T=0` | 35 / 100 (48 rt) | 0.143s | 245.1 | 102.0 | 2.94 (46.8%) / 28.6ms |
| `prefill-1k cold` | 1102 / 8 | 0.291s | 3784.9 | 56.0 | 2.00 / 31.2ms |
| `prefill-4k cold` | 4218 / 8 | 0.762s | 5536.8 | 43.8 | 2.67 / 53.3ms |
| `prefill-4k warm` | 4218 (hit 2688) | 0.496s | 8504.0 | 72.2 | 2.33 / 32.3ms |
| `prefill-8k cold` | 8398 / 8 | 1.380s | 6084.9 | 46.4 | 2.67 / 50.3ms |
| `prefill-8k warm` | 8398 (hit 6720) | 0.387s | 21675.8 | 72.9 | 2.67 / 32.0ms |
| `prefill-16k cold` | 16188 / 8 | 2.384s | **6789.1** | 39.1 | 2.33 / 59.7ms |
| `prefill-16k warm` | 16188 (hit 14784) | 0.360s | 44965.1 | 63.1 | 2.67 / 37.0ms |
| `pixtral-vision` | 46 / 12 | 0.142s | 324.0 | 85.3 | PASS (`red and blue checkerboard pattern`) |
| `tool-calling` | 117 / 20 | 3.250s | 36.0 | 177.5 | PASS (`get_cluster_temp`) |

### 16K Prefill Torch Trace (`profile_run.py --mode prefill --words 11000`, `13,389 tok`)
| Metric | Wave 4B Track A (`13,396 tok`) | Wave 4C Track A (`13,389 tok`) | Delta |
|---|---:|---:|---:|
| Wall time | 2,088 ms | 2,094 ms | +6 ms (within run noise; trace overhead) |
| GPU kernel sum | 2,292.6 ms | **2,101.4 ms** | **-191.2 ms (-8.3%)** |
| `WideResidual` (`sm121_wide_write_read_rmsnorm_mxfp8`) | ~226 ms | **~114.1 ms** (44.4 + 36.6 + 19.0 + 14.0) | **-111.9 ms (-49.5%)** |
| `moe-mxfp4` | 638.1 ms | **597.8 ms** | **-40.3 ms (-6.3%)** |
| `comm-roce` | 422.7 ms | 441.6 ms (203.5 AGV + 121.1 SendRecv + 103.2 Reduce) | +18.9 ms (overlapped across 40 blocks) |
| `gdp` (`wy_prep_conv` + `wy_scan_v16`) | 121.3 ms | 126.8 ms (86.4 + 40.4) | +5.5 ms |
| `sparse-mqa` | 116.8 ms | **115.9 ms** | -0.9 ms |

## 3. Track B (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`, Opt-in)

### Quality Gate (`tools/quality_gate.py`, `spec=15`)
- **vs Wave 4B Track B**: `exact=8/10`, `mean_ppl 1.1549 -> 1.1550 (dPPL=+0.02%)`, `KL(p50/p95)=0.00000/0.00000`, `loops=0/10`.
- **vs Wave 4C Track A**: `exact=3/10` (`code_1..3` exact), `mean_ppl 1.1710 -> 1.1550 (dPPL=-1.36%)`, `KL(p50/p95)=0.00000/0.01898`, `loops=0/10`.

### Prefill Suite (`tools/bench_m5nano.py --suite prefill --skip-features`)
- `prefill-1k cold`: `3,194.2 tok/s` (`ttft 0.345s`)
- `prefill-4k cold`: `5,145.0 tok/s` (`ttft 0.820s`) / `warm`: `8,218.1 tok/s`
- `prefill-8k cold`: `5,901.5 tok/s` (`ttft 1.423s`) / `warm`: `21,806.4 tok/s`
- `prefill-16k cold`: **`7,156.9 tok/s`** (`ttft 2.262s`) / `warm`: `45,469.6 tok/s`

## 4. SparkDash 4K-128K Prefill Comparison (Raw Avg / Med tok/s)

| Context | Wave 4B Track A | Wave 4C Track A | Track A Delta | Wave 4B Track B | Wave 4C Track B | Track B Delta | Basalt Stage 8 Ref |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `4096` | 5,602.9 / 5,714.7 | **5,638.4 / 5,794.6** | +0.6% / +1.4% | 5,920.2 / 5,948.4 | 5,668.9 / **6,053.5** | -4.2% / +1.8% | 7,102 |
| `8192` | 6,206.4 / 6,183.9 | **6,365.2 / 6,362.8** | +2.6% / +2.9% | 6,418.6 / 6,351.9 | **6,515.1 / 6,504.9** | +1.5% / +2.4% | 7,462 |
| `16384` | 6,213.7 / 6,205.6 | **6,425.0 / 6,427.1** | +3.4% / +3.6% | 6,367.2 / 6,617.0 | **6,614.6 / 6,613.9** | +3.9% / -0.0% | 7,609 |
| `32768` | 6,064.7 / 6,223.4 | **6,489.4 / 6,485.8** | +7.0% / +4.2% | 6,721.3 / 6,722.6 | **6,748.9 / 6,755.1** | +0.4% / +0.5% | 7,596 |
| `65536` | 5,704.5 | **6,171.6** | **+8.2%** | 6,283.5 | **6,402.3** | +1.9% | 6,872 |
| `131072` | 5,162.4 | **5,247.4** | +1.6% | 5,250.7 | **5,678.5** | **+8.1%** | 5,595 |

### Calibrated Prefill Throughput (cal avg / med tok/s)
- **Track A** (`fixed overhead 103.64 ms`): `4K 6,590.5 / 6,800.2`, `8K 6,925.0 / 6,922.2`, `16K 6,697.6 / 6,699.9`, `32K 6,625.5 / 6,621.7`, `64K 6,232.5`, `128K 5,269.3`.
- **Track B** (`fixed overhead 105.85 ms`): `4K 6,664.1 / 7,187.5`, `8K 7,116.6 / 7,104.3`, `16K 6,910.3 / 6,909.6`, `32K 6,899.5 / 6,905.9`, `64K 6,469.2`, `128K 5,704.7`.

### Memory Headroom (`MemAvailable` Minimum During 4K-128K Sweep)
- **Track A**: `spark-head` `13.04 GiB` (`13,674,848 kB`), `spark-worker` `16.07 GiB` (`16,846,984 kB`), `0` memguard trips.
- **Track B**: `spark-head` `13.17 GiB` (`13,808,480 kB`), `spark-worker` `15.59 GiB` (`16,343,832 kB`), `0` memguard trips.
- Post-shutdown (`scripts/tp2.sh down`): both nodes idle (`0` containers, `119.1 GiB` / `119.1 GiB` `MemAvailable`).
