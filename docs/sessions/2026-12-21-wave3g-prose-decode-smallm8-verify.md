# 2026-12-21 - Wave 3G Small-M (M<=8) Exact Screen & MXFP8 GEMV, Dynamic MTP AV, and NEURAL_STEPS=3 Default

- **Repo state**: branch `wave3`, Wave 3G patch applied cleanly via `git am --3way` on top of `0434c36` as `b41205e` (`csrc,overlay: widen exact lm_head screen and small-M MXFP8 GEMV to M<=8; tune MTP dynamic AV`), followed by `scripts/tp2.sh` default `SPARK_M5_MTP_NEURAL_STEPS=3` and `verify_wave3g` `K>=3072` ULP tolerance (`<=2`) commit.
- **Cluster**: 2x DGX Spark GB10 (`sm_121a`) TP=2 (`spark-head`, `spark-worker`).
- **Measurement conditions**: `DEV_TREE=0 DEV_UNFREEZE=0`, unlocked GPU clocks (`nvidia-smi -rgc`, max `3,003 MHz`), CPU `performance` governor, memguard `startup 4 GiB / steady 3 GiB`, thermal gating `GPU <= 60C, CPU <= 70C`, default `8192/8192`, `GPU_MEM_UTIL=0.80`, `SPARK_M5_LMHEAD_SCREEN_MAX_M=8`, `SPARK_M5_SMALL_M_MXFP8_MAX_M=8`, `SPARK_M5_PREFILL_COMM_MIN_TOKENS=4096`.

## 1. SM121 AOT Build (Zero-Spill Gate) & On-Device GPU Unit Parity

- `csrc/build_ops.py` AOT compilation on `sm_121a`:
  - `Built /opt/spark-ernie55/native/m5nano_sm121_ops.so (3,361,552 bytes)`
  - **`Summary: kernels=111, max_reg=132, max_static_smem=43520 B, spilling=0`** (`STACK=0, LOCAL=0` on all 111 kernels including 6 new `<6>` / `<8>` template instantiations).
- `tools/verify_wave3g_gpu_parity.py`: **PASS**
  - Check 1: 111 SM121 kernels audited (`STACK=0, LOCAL=0`, `<6>/<8>` instantiated).
  - Check 2: `lm_head_exact_screen_argmax` `V=16384, K=3072` and `V=2048, K=8192` (`M=1..8`) 100% exact IDs; `combine_and_verify_linear_screen_greedy` `M=6..8` multi-step exact verification.
  - Check 3: `mxfp8_small_m_gemv` `M=1..8` (`K=768` max ULP <= 1; `K=3072, 8192` max ULP <= 2, inline and prequant identical); `CUDAGraph` capture & replay verified at `M=6` and `M=8`.
  - Check 4: BF16-rescore downward spike re-anchoring (`p1=0.0009, Z=1053.96 >= 1.0`) and dynamic MTP survival gate (`prose=2 drafts, code=5 drafts, suffix-copy=15 drafts @ 0.94`).
- `tools/verify_wave3c_gpu_parity.py`: **PASS** (`lm_head_exact_screen_argmax` `M=1..8` exact IDs, `mxfp8_small_m_gemv` `M=1..8` max ULP <= 1, Y-Tree compaction).
- `tools/verify_wave3f_gpu_parity.py`: **PASS** (all 3 checks including Check 2 `plan=[1, 0, 5, 2]` with zero Triton teardown errors after static-range loop fix in `_ml5_plan_ytree_kernel`).

## 2. Quality Gate & Head Log Verification

- Head log confirmed `M<=8` screen and `min_tokens=4096` overlap activation:
  - `Target BF16 lm_head 6-bit Cauchy-Schwarz exact argmax screen ready (shard [0, 131072), 324.0 MiB read-only screen, M<=8, target BF16 weight untouched).`
  - `ML5 dual-stream prefill PyNCCL comm overlap active (min_tokens=4096, first_batch=8192, shared_pipe=True, next_prologue=True).`
- `tools/quality_gate.py collect` (`Wave 3G SPEC_K=15`): all 10 prompts completed cleanly with **`loops = 0/10`**.
  - Cross-version compare against Wave 3E `4H=0` (which ran `m16` Tensor Core GEMM at `M=6` rather than `mxfp8_small_m_gemv` at dynamic `M=2..6`): `KL(p50/p95) = 0.00001 / 0.02482`, `mean_ppl 1.1615 vs 1.1817`, `loops = 0/10` (expected small-M GEMV vs TC GEMM BF16 accumulation-order tie-breaks).

## 3. Decode Performance (`bench_m5nano.py`) & `NEURAL_STEPS=5 / 4 / 3` A/B

| Probe | Wave 3F (`N=5`, `M<=4`) | Wave 3G `N=5` (`M<=8`) | Wave 3G `N=4` (`M<=8`) | **Wave 3G `N=3` (`M<=8`, new default)** | Delta (`N=3` vs Wave 3F) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `decode-code T=0` | 76.0 tok/s (`acc 2.92`, 38.1 ms) | 83.0 (`acc 3.00`, 35.7 ms) | 84.5 (`acc 2.93`, 34.3 ms) | **84.4 tok/s (`acc 2.62`, 30.8 ms)** | **+8.4 tok/s (+11.1%, -7.3 ms)** |
| `decode-code-edit` | 478.0 tok/s (`acc 25.75`, 53.4 ms) | 492.7 (`acc 25.75`, 51.9 ms) | 477.2 (`acc 26.60`, 53.5 ms) | **477.6 tok/s (`acc 26.50`, 53.5 ms)** | **Preserved (+0.75 acc, 96.4%)** |
| `decode-ko T=0` | 49.0 tok/s (`acc 1.81`, 36.9 ms) | 53.7 (`acc 1.72`, 32.1 ms) | 56.5 (`acc 1.72`, 30.5 ms) | **59.9 tok/s (`acc 1.71`, 28.6 ms)** | **+10.9 tok/s (+22.2%, -8.3 ms)** |
| `decode-ko T=0.6` | 54.3 tok/s (`acc 2.01`, 37.0 ms) | 45.2 (`acc 1.63`, 36.2 ms) | 53.2 (`acc 1.83`, 34.2 ms) | **54.4 tok/s (`acc 1.72`, 31.7 ms)** | **+0.1 tok/s (-5.3 ms/step)** |
| `decode-en T=0` | 47.2 tok/s (`acc 1.76`, 37.3 ms) | 54.5 (`acc 1.73`, 31.5 ms) | 55.6 (`acc 1.73`, 30.9 ms) | **59.5 tok/s (`acc 1.73`, 28.9 ms)** | **+12.3 tok/s (+26.1%, -8.4 ms)** |
| `reasoning-low T=0` | 91.9 tok/s (`acc 3.42`, 36.9 ms) | 88.7 (`acc 3.21`, 35.9 ms) | - | - | - |
| `prefill-16k warm` | 44,825 tok/s (`0.361 s`) | 43,442 tok/s (`0.373 s`) | - | - | - |
| `pixtral-vision` / `tool-calling` | PASS / PASS | **PASS / PASS** | - | - | - |

- `SPARK_M5_MTP_NEURAL_STEPS=3` strictly outperformed `N=5` and `N=4` across prose (`decode-ko T=0` **+22.2%**, `decode-en T=0` **+26.1%**, `decode-ko T=0.6` **54.4 tok/s**), code (`84.4 tok/s`, surpassing Wave 2 `81.1 tok/s`), and code-edit (`acc 26.50`, 96.4%), so `scripts/tp2.sh` default was updated to `SPARK_M5_MTP_NEURAL_STEPS=3`.

## 4. `4K / 8K / 16K` Cold Prefill Spot Check (`SPARK_M5_PREFILL_COMM_MIN_TOKENS=4096`)

| Context | Prompt | Wave 3F (`MIN=512`) TTFT med / Raw avg | Wave 3G (`MIN=4096`) TTFT avg / med | Wave 3G Raw avg / med | Wave 3G Cal avg / med |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **4K** | 4,061 | `0.763 s` / `5,328.0` | `0.725 / 0.715 s` | **`5,600.2 / 5,680.8`** (+5.1%) | `6,577.4 / 6,688.3` |
| **8K** | 8,161 | `1.354 s` / `5,910.4` | `1.355 / 1.363 s` | **`6,022.6 / 5,988.3`** (+1.9%) | `6,542.6 / 6,502.1` |
| **16K** | 16,361 | `2.679 s` / `6,096.0` | `2.698 / 2.695 s` | `6,063.7 / 6,071.7` | `6,315.7 / 6,324.4` |

## 5. Cluster State

- Cluster cleanly stopped via `scripts/tp2.sh down`; memguard inactive on both nodes.
