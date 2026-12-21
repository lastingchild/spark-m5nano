# 2026-12-21 - Wave 4B Prefill Extreme (Hybrid CSR, SM121 TC Sparse-MQA, Fused GDP Conv1d+WY, 2K Overlap)

- **Repo state**: branch `wave3`, Wave 4B patch applied cleanly via `git am --3way` on top of `e7acd38` as `1c95d0d` (tree `4347f472...`), plus verifier tolerance refinement in `tools/verify_wave4b_gpu_parity.py` (scale-relative BF16 tolerance for uniform `[-112, +112]` E4M3 Sparse-MQA Check 3 and `ssm_max_abs <= 5e-4` for 2K-step recurrent FP32 GDP scan in Check 4).
- **Default contract**: `SPARK_M5_QUANTIZE_TRUNK_MXFP8=0` (strictly lossless BF16 trunk remains default; Track B is opt-in via runtime `EXTRA_ENV`).
- **Cluster**: 2x DGX Spark GB10 (`sm_121a`) TP=2 (`spark-head`, `spark-worker`).
- **Measurement conditions**: `DEV_TREE=0 DEV_UNFREEZE=0`, unlocked GPU clocks (`nvidia-smi -rgc`, max `3,003 MHz`), CPU `performance` governor, memguard `startup 4 GiB / steady 3 GiB`, thermal gating `GPU <= 60C, CPU <= 70C`, default `8192/8192`, `GPU_MEM_UTIL=0.80`, `SPARK_M5_PREFILL_COMM_MIN_TOKENS=2048`.

## 1. SM121 AOT Build (Zero-Spill Gate) & GPU Unit Parity

- `csrc/build_ops.py` AOT compilation on `sm_121a`:
  - `Built /opt/spark-ernie55/native/m5nano_sm121_ops.so (4,327,896 bytes)`
  - **`Summary: kernels=145, max_reg=132, max_static_smem=43520 B, spilling=0`** (`STACK=0, LOCAL=0` on all 145 SM121 kernels).
- `tools/verify_wave4b_gpu_parity.py`: **PASS**
  - Check 1: 145 SM121 kernels verified `STACK=0, LOCAL=0` (`max_reg=132`, all 5 Wave 4B kernel symbols present).
  - Check 2: MoE Hybrid `BM=128+BM=64` 4-Batch CSR (`M=2048, 8192`; `max_ulp=1, cos=0.9999999`; `M=8192` single-layer `5.691 ms -> 6.141 ms`).
  - Check 3: `sparse_mqa_fp8_prefill` (`h_q=8, 16; s_q=65, 512, 2048`; `cos=0.99999988`, normal-distribution `max_abs=0.000488`; `h_q=8, s_q=2048` **`2.711 ms -> 2.209 ms` [`1.23x`]**).
  - Check 4: `gdp_conv_wy_prefill_in_pool` (`conv_state` 0-ULP bit-exact, `out max_ulp=1`, `ssm max_abs=2.15e-04`; `T=4096` fused **`1.111 ms/layer`**).
- `tools/verify_wave4a_gpu_parity.py`: **PASS** (all 5 checks).

## 2. Quality Gate & Track A Decode / Feature Regression Check

- Head log confirmed `min_tokens=2048` overlap activation:
  - `ML5 dual-stream prefill PyNCCL comm overlap active (min_tokens=2048, first_batch=8192/2048/4096, shared_pipe=True, next_prologue=True).`
- **`tools/quality_gate.py`**:
  - **Track A (Wave 4A Track A vs Wave 4B Track A)**: **`10/10 exact`**, **`KL(p50/p95/max) = 0.00000 / 0.00000 / 0.00000`** (`n=1,994` tokens), `mean_ppl 1.1710 -> 1.1710` (`dPPL = +0.00%`), **`loops = 0/10`**.
  - **Track B (Wave 4A Track B vs Wave 4B Track B)**: `8/10 exact`, `KL(p50/p95) = 0.00000 / 0.00000`, `mean_ppl 1.1550 -> 1.1549` (`dPPL = -0.02%`), **`loops = 0/10`**.
- **Track A `bench_m5nano.py`**:
  - `decode-code T=0`: `96.1 tok/s` (`30.2 ms`), `decode-code-edit`: `498.1 tok/s` (`acc 25.70`, 96.3%), `decode-ko T=0/0.6`: `61.8 / 59.1 tok/s`, `decode-en T=0`: `60.0 tok/s`, `reasoning-low T=0`: `107.0 tok/s` (`27.2 ms`).
  - `prefill-16k warm`: **`45,207.5 tok/s`** (`0.358 s`, hit `14,784`), `pixtral-vision`: PASS (`83.9 tok/s`), `tool-calling`: PASS (`188.2 tok/s`).

## 3. Track A `16K` Prefill Kernel Trace Comparison (`profile_run.py` + `trace_top.py`)

| Kernel Family / Metric | Wave 3F (`13,361 tok`) | Wave 4B Track A (`13,396 tok`) | Delta |
| --- | ---: | ---: | ---: |
| Wall time (`max_tokens=1`) | `2,124 ms` | **`2,088 ms`** | **-36 ms** |
| Sum of GPU kernels | `2,332.9 ms` | `2,292.6 ms` | -40.3 ms |
| Concurrent overlap (`sum - wall`) | `208.9 ms` | `204.6 ms` | -4.3 ms |
| `gdp` (`conv1d` + `wy_prep` + `wy_scan`) | `176.3 ms` (`67.6 + 69.5 + 39.2`) | **`121.3 ms`** (`0.0 + 82.6 + 38.7`) | **-55.0 ms (-31.2%)** |
| `sparse-mqa` (prefill) | `141.0 ms` (Triton) | **`116.8 ms`** (SM121 TC) | **-24.2 ms (-17.2%)** |
| `comm-roce` (`RING_LL`) | `442.5 ms` (`19.0%`) | **`422.7 ms`** (`18.4%`) | **-19.8 ms** |
| `moe-mxfp4` (`BATCHES=4` hybrid) | `580.7 ms` (`24.9%`, 56x) | `638.1 ms` (`27.8%`, 224x2) | +57.4 ms (launch overhead) |

- Fused `gdp_conv_wy` eliminated `_causal_conv1d_fwd` (`67.6 ms`) completely (`-55.0 ms` net), and SM121 TC `sparse_mqa_fp8_prefill` cut `sparse-mqa` by `-24.2 ms`.
- `SPARK_M5_MOE_CSR_BATCHES=4` quadrupled W1/W2 kernel launches (56 -> 224 each for `<128>` and `<64>`), adding `+57.4 ms`. Setting `SPARK_M5_MOE_CSR_BATCHES=1` immediately recovered that overhead in the A/B below (`32K` `6,223 -> 6,337 med raw tok/s`, `-94 ms`).

## 4. `4K-128K` Cold Prefill Comparison (Track A, `BATCHES=1` A/B, and Track B 4A+4B Combined)

Measured with `tools/bench_sparkdash_protocol.py --mode prefill --cool-nodes spark-head,spark-worker`.
Min `MemAvailable` during 4K-128K sweep:
- Track A: **`14.13 GiB`** (`spark-head`) / **`17.13 GiB`** (`spark-worker`), `0` memguard trips.
- Track B: **`14.66 GiB`** (`spark-head`) / **`16.98 GiB`** (`spark-worker`), `0` memguard trips.

| Context | Prompt | Wave 3F/3G BF16 Raw med | Wave 4B Track A (`B=4`) TTFT / Raw avg / med | Wave 4B Track A (`B=1` A/B) Raw avg / med | **Wave 4B Track B (`MXFP8` trunk) TTFT / Raw avg / med** | Basalt Stage 8 Raw (% achieved Track B) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4K** | 4,061 | 5,680.8 | `0.711 s` / `5,602.9 / 5,714.7` | - | **`0.683 s` / `5,920.2 / 5,948.4`** (`cal 7,075.5`) | 7,102 (**83.8%**) |
| **8K** | 8,161 | 6,026.0 | `1.320 s` / `6,206.4 / 6,183.9` | - | **`1.285 s` / `6,418.6 / 6,351.9`** (`cal 7,019.3`) | 7,462 (**86.0%**) |
| **16K** | 16,361 | 6,107.9 | `2.636 s` / `6,213.7 / 6,205.6` | `6,173.3 / 6,244.4` | **`2.473 s` / `6,367.2 / 6,617.0`** (`cal 6,921.5`) | 7,609 (**87.0%**) |
| **32K** | 32,736 | 6,131.9 | `5.260 s` / `6,064.7 / 6,223.4` | **`6,334.1 / 6,336.7`** | **`4.870 s` / `6,721.3 / 6,722.6`** (`cal 6,876.2`) | 7,596 (**88.5%**) |
| **64K** | 65,511 | 5,653.8 | `11.505 s` / `5,704.5` | - | **`10.426 s` / `6,283.5`** (`cal 6,349.7`) | 6,872 (**91.4%**) |
| **128K** | 130,986 | 5,197.0 | `25.386 s` / `5,162.4` | - | **`25.040 s` / `5,250.7`** (`cal 5,273.8`) | 5,595 (**93.8%**) |

- Track B `bench_m5nano.py --suite prefill`: `prefill-16k cold` reached **`7,089.7 tok/s`** (`2.283 s`, 93.2% of Basalt Stage 8), `prefill-16k warm` `40,961.0 tok/s` (`0.395 s`), `prefill-8k warm` `22,249.3 tok/s` (`0.377 s`).

## 5. Cluster State

- Cluster cleanly stopped via `scripts/tp2.sh down`; memguard inactive on both nodes.
- Default `SPARK_M5_QUANTIZE_TRUNK_MXFP8=0` strictly lossless configuration preserved.
