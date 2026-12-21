# 2026-12-21 - Wave 4A Decode Extreme Optimizations (Track A) and Opt-In MXFP8 Trunk (Track B)

- **Repo state**: branch `wave3`, Wave 4A patch applied cleanly via `git am --3way` on top of `1c9e343` as `e3808df` (tree `da142b2c...`), plus two minor fixes:
  - `ceeb7bd`: guard `bf16_small_m_gemv_op` tile-M selection against 48 KiB default dynamic SMEM for large synthetic `K=8192`.
  - `566a77c`: use `getattr(layer.o_norm, "variance_epsilon", getattr(layer.o_norm, "eps", 1e-5))` for `RMSNormGated` in `nvidia/gdp.py` and fix `verify_wave4a_gpu_parity.py` near-zero BF16 ULP mask and mock harness inheritance.
- **Default contract**: `SPARK_M5_QUANTIZE_TRUNK_MXFP8=0` (strictly lossless BF16 trunk remains default; Track B is opt-in via runtime `EXTRA_ENV`).
- **Cluster**: 2x DGX Spark GB10 (`sm_121a`) TP=2 (`spark-head`, `spark-worker`).
- **Measurement conditions**: `DEV_TREE=0 DEV_UNFREEZE=0`, unlocked GPU clocks (`nvidia-smi -rgc`, max `3,003 MHz`), CPU `performance` governor, memguard `startup 4 GiB / steady 3 GiB`, thermal gating `GPU <= 60C, CPU <= 70C`, default `8192/8192`, `GPU_MEM_UTIL=0.80`.

## 1. SM121 AOT Build (Zero-Spill Gate) & GPU Unit Parity

- `csrc/build_ops.py` AOT compilation on `sm_121a`:
  - `Built /opt/spark-ernie55/native/m5nano_sm121_ops.so (3,909,624 bytes)`
  - **`Summary: kernels=131, max_reg=132, max_static_smem=43520 B, spilling=0`** (`STACK=0, LOCAL=0` across all 131 kernels including Wave 4A `bf16_small_m_gemv` and `bf16_dual_gemv`).
- `tools/verify_wave4a_gpu_parity.py`: **PASS** (all 5 checks: 131-kernel zero-spill audit; `bf16_small_m_gemv` `norm_mode=0/1/2/3` across `K=768..8192, M=1..8`; `bf16_dual_gemv` `M=1..8` + CUDAGraph capture & replay; packed `[mixer|routed]` strided `WideResidual` & `TP=2` local embedding 0-ULP bit-exact; multi-depth MTP capture & hysteresis `depths=(2,3,4)`; opt-in MXFP8 trunk block-32 quantization).
- `tools/verify_wave3g_gpu_parity.py`: **PASS** (all 4 checks).

## 2. Activation Logs & Quality Gate

- **Track A activation logs confirmed on `spark-head`**:
  - `ML5 Shortcut-Latent-MoE packed [mixer(3072) | routed(1024)] single RoCE AllReduce enabled (eliminating 28 target RDMA round-trips/step, bit-exact KL=0).`
  - `MTP TP=2 zero-AllReduce local embedding enabled (rank=0, mode=0, extra_rank_mib=768.0).`
  - `Target BF16 lm_head 6-bit Cauchy-Schwarz exact argmax screen ready (shard [0, 131072), 324.0 MiB read-only screen, M<=8, target BF16 weight untouched).`
  - `MTP multi-depth fused decode CUDA graphs captured: depths=(2, 3, 4), default=3, attrs=('prefill_cudagraph_manager', 'decode_cudagraph_manager').`
- **Track B activation logs confirmed on `spark-head`**:
  - `SPARK_M5_QUANTIZE_TRUNK_MXFP8=1: stream-quantized 216 unscaled BF16 trunk/draft tensors to SM121 block-32 MXFP8 (freed ~1935.6 MiB/rank)` (+ 2 draft tensors `~4.4 MiB/rank` in `SPEC_K=15`).
  - Idle `MemAvailable` after `NO_SPEC=1` boot: `16.66 GiB` (`spark-head`) / `18.57 GiB` (`spark-worker`).

### `tools/quality_gate.py` Summary (10 Prompts)

| Comparison | Exact | Mean PPL (base -> opt, dPPL) | KL (`p50 / p95 / max`) | Loops |
| --- | ---: | ---: | ---: | :---: |
| Track A `MULTI_DEPTH=0` vs `MULTI_DEPTH=1` | **`10/10`** | `1.1710 -> 1.1710` (**`+0.00%`**) | **`0.00000 / 0.00000 / 0.00000`** (`n=1,994`) | `0/10` |
| Track A `NO_SPEC=1` vs Track A `SPEC_K=15` | `3/10` (`code_1/2/3`) | `1.1613 -> 1.1710` (`+0.83%`) | `0.00000 / 0.02828 / 2.36121` (`n=717`) | `0/10` |
| Track A `SPEC_K=15` vs Track B `SPEC_K=15` (MXFP8 trunk) | `3/10` (`code_1/2/3`) | `1.1710 -> 1.1550` (**`-1.36%`**) | **`0.00000 / 0.01898 / 1.59359`** (`n=489`) | `0/10` |

## 3. Decode Performance Comparison (`NO_SPEC=1` Roofline & `SPEC_K=15` `bench_m5nano.py`)

### `NO_SPEC=1` Single-Step Target Roofline (`M=1`)

| Probe | Wave 3E `NO_SPEC=1` | Wave 4A Track A (`BF16` trunk) | Wave 4A Track B (`MXFP8` trunk) | Basalt Stage 8 Ref |
| --- | ---: | ---: | ---: | ---: |
| `decode-code T=0` | 44.4 tok/s (`22.6 ms`) | **51.4 tok/s (`19.5 ms`)** | **66.3 tok/s (`15.1 ms`)** | 68.9 tok/s (`14.52 ms`) |
| `decode-code-edit` | 44.4 tok/s (`22.6 ms`) | **51.3 tok/s (`19.5 ms`)** | **66.0 tok/s (`15.2 ms`)** | - |
| `decode-ko T=0` | 44.6 tok/s (`22.5 ms`) | **51.6 tok/s (`19.5 ms`)** | **66.3 tok/s (`15.1 ms`)** | - |
| `decode-ko T=0.6` | 39.2 tok/s (`25.9 ms`) | **44.3 tok/s (`22.7 ms`)** | **54.9 tok/s (`18.2 ms`)** | - |
| `decode-en T=0` | 43.5 tok/s (`23.0 ms`) | **51.6 tok/s (`19.4 ms`)** | **66.2 tok/s (`15.1 ms`)** | - |

### `SPEC_K=15` Full `bench_m5nano.py` (Wave 3G vs Wave 4A Track A vs Track B)

| Probe | Wave 3G (`N=3`) | Track A (`MD=0`) | Track A Default (`MD=1`) | **Track B (`MXFP8` trunk, `MD=1`)** |
| --- | ---: | ---: | ---: | ---: |
| `decode-code T=0` | 84.4 (`30.8 ms`) | 96.6 (`30.0 ms`) | **95.6 tok/s (`acc 2.90`, 30.3 ms)** | **109.7 tok/s (`acc 2.83`, 25.8 ms)** |
| `decode-code-edit` | 477.6 (`acc 26.50`) | 494.7 (`acc 25.65`) | **488.1 tok/s (`acc 25.65`, 52.4 ms)** | **538.5 tok/s (`acc 25.65`, 47.4 ms)** |
| `decode-ko T=0` | 59.9 (`28.6 ms`) | 64.4 (`28.5 ms`) | **64.5 tok/s (`acc 1.83`, 28.5 ms)** | **76.5 tok/s (`acc 1.82`, 23.7 ms)** |
| `decode-ko T=0.6` | 54.4 (`31.7 ms`) | 61.1 (`30.9 ms`) | **60.9 tok/s (`acc 1.88`, 31.0 ms)** | **69.2 tok/s (`acc 1.82`, 26.3 ms)** |
| `decode-en T=0` | 59.5 (`28.9 ms`) | 60.2 (`28.4 ms`) | **61.7 tok/s (`acc 1.71`, 27.8 ms)** | **71.5 tok/s (`acc 1.70`, 23.9 ms)** |
| `reasoning-low T=0` | 88.7 (`N=5`) | - | **102.7 tok/s (`acc 2.94`, 28.4 ms)** | **120.7 tok/s (`acc 3.12`, 25.6 ms)** |
| `prefill-16k warm` | 43,442 (`N=5`) | - | 43,619 tok/s (`0.371 s`) | 42,614 tok/s (`0.380 s`) |
| `pixtral-vision` | PASS (`55.3`) | - | **PASS (`84.6 tok/s`)** | **PASS (`152.8 tok/s`)** |
| `tool-calling` | PASS (`243.7`) | - | **PASS (`186.4 tok/s`)** | **PASS (`220.9 tok/s`)** |

## 4. Track B (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`) `4K-32K` Cold Prefill

Measured with `tools/bench_sparkdash_protocol.py --mode prefill --sizes 4096,8192,16384,32768 --cool-nodes spark-head,spark-worker`.

| Context | Prompt | Wave 3G (`BF16` trunk) Raw avg | Wave 4A Track B (`MXFP8` trunk) TTFT avg / med | Track B Raw avg / med | Track B Cal avg / med | Basalt Stage 8 Raw |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4K** | 4,061 | `5,600.2` | `0.677 / 0.680 s` | **`5,998.2 / 5,974.2`** (+7.1%) | `7,047.0 / 7,013.8` | 7,102 |
| **8K** | 8,161 | `6,022.6` | `1.337 / 1.340 s` | **`6,104.1 / 6,092.4`** (+1.4%) | `6,601.6 / 6,588.0` | 7,462 |
| **16K** | 16,361 | `6,063.7` | `2.641 / 2.641 s` | **`6,196.2 / 6,194.1`** (+2.2%) | `6,442.0 / 6,439.8` | 7,609 |
| **32K** | 32,736 | `6,133.3` (3F) | `5.261 / 5.254 s` | **`6,222.5 / 6,230.8`** (+1.5%) | `6,344.0 / 6,352.6` | 7,596 |

## 5. Cluster State

- Cluster cleanly stopped via `scripts/tp2.sh down`; memguard inactive on both nodes.
- Default `SPARK_M5_QUANTIZE_TRUNK_MXFP8=0` strictly lossless configuration preserved in `scripts/tp2.sh`.
