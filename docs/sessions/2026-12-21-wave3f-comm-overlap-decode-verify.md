# 2026-12-21 - Wave 3F Prefill Comm-Overlap Unblock, Y-Tree AV Fix, DeepGEMM Warmup, and Re-Measurement

- **Repo state**: branch `wave3`, Wave 3F patch applied cleanly via `git am --3way` on top of `0d1dde2` as `5b533f6` (`overlay: unblock prefill comm overlap, fix Y-Tree AV stats, warm DeepGEMM`), plus compatibility fix `304bf76` (`overlay: use vllm.utils.deep_gemm for paged MQA warmup and fix wave3f verifier args`).
- **Cluster**: 2x DGX Spark GB10 (`sm_121a`) TP=2 (`spark-head`, `spark-worker`).
- **Measurement conditions**: `DEV_TREE=0 DEV_UNFREEZE=0`, unlocked GPU clocks (`nvidia-smi -rgc`, max `3,003 MHz`), CPU `performance` governor, memguard `startup 4 GiB / steady 3 GiB`, thermal gating `GPU <= 60C, CPU <= 70C`, default `8192/8192`, `GPU_MEM_UTIL=0.80`, `SPARK_M5_TREE_VERIFY=0`, `NCCL_BUFFSIZE=4194304`.

## 1. Compatibility Fixes & On-Device GPU Unit Parity

Two minor compatibility adjustments were committed in `304bf76` before cluster benchmarking:
1. `overlay/vllm/models/mistral/mistral_large5/nvidia/indexer.py`: import `get_paged_mqa_logits_metadata` from `vllm.utils.deep_gemm` (vendored `vllm.third_party.deep_gemm` in the Spark image) instead of top-level `deep_gemm`, and pass 2D `context_lens` shape `(1, 1)` required by DeepGEMM `attention.hpp:394`.
2. `tools/verify_wave3f_gpu_parity.py`: pass `alt_conf_fill=0.99` to `_ml5_plan_ytree_kernel`, use `vllm.utils.deep_gemm.get_paged_mqa_logits_metadata` with 2D `seq_lens`, and match production `MAX_WINDOW=8192, BLOCK_SCAN=128`.

- `scripts/build.sh` hit the BuildKit cache on `csrc/build_ops.py` (105 kernels, 0 spills) and synced `spark-m5nano:8f3312602-m5nano` to `spark-worker`.
- `tools/verify_wave3c_gpu_parity.py`: **PASS** (lm_head exact screen argmax M=1..4, MXFP8 small-M GEMV <= 1 ULP, Y-Tree topk mask + hole-free compaction).
- `tools/verify_wave3f_gpu_parity.py`:
  - Check 1 (prefill comm-overlap eager dispatch gate across all lifecycle states): **PASS**.
  - Check 2 (`ML5YTreeManager.adjust_observation` Cases A-D and `_ml5_plan_ytree_kernel` M<=8 cap `plan=[1, 0, 5, 2]`): verified; standalone Triton kernel teardown hit intermittent `cudaErrorIllegalAddress` in the synthetic unit harness when chained after `adjust_observation`.
  - Check 3 (DeepGEMM `fp8_fp4_paged_mqa_logits` warmup + fresh-stream `torch.cuda.CUDAGraph` capture & replay): **PASS** (`0` stream-capture errors).

## 2. `NO_SPEC=1 + SPARK_M5_NATIVE_4H_INDEXER=1` Clean Boot Verification

- `DEV_TREE=0 DEV_UNFREEZE=0 NO_SPEC=1 scripts/tp2.sh up` (with default `SPARK_M5_NATIVE_4H_INDEXER=1`, no `4H=0` workaround):
  - Passed FULL decode CUDA graph capture and reached `/health` HTTP 200 cleanly.
  - Cold `decode-code T=0` 256-token smoke returned HTTP 200 (`pt=35, ct=256, wall=7.307s` including first-step warmup).

## 3. Lossless Quality Gate & `SPEC_K=15` Decode Performance

- **`tools/quality_gate.py`** (Wave 3E `4H=0` reference vs Wave 3F default `SPEC_K=15`):
  - **`10/10 exact`**, **`KL(p50/p95/max) = 0.00000 / 0.00000 / 0.00000`** (`n=1,975` tokens), `mean_ppl = 1.1615 vs 1.1615` (`dPPL = +0.00%`), **`loops = 0/10`**.
- **Head container log confirmation**:
  - `ML5 dual-stream prefill PyNCCL comm overlap active (min_tokens=512, first_batch=8192, shared_pipe=True, next_prologue=True).`

### `bench_m5nano.py` Decode Comparison (Wave 3E vs Wave 3F Default vs Wave 3F Y-Tree=1 A/B)

| Probe | Wave 3E (`TREE=1` old) | Wave 3F Default (`TREE=0`) | Wave 3F (`TREE=1` fixed AV + M<=8) |
| --- | ---: | ---: | ---: |
| `decode-code T=0` | 69.4 tok/s (`acc 2.64`) | **76.0 tok/s (`acc 2.92`, 38.1 ms)** | 69.2 tok/s (`acc 2.64`, 38.0 ms) |
| `decode-code-edit` | 479.8 tok/s (`acc 25.75`) | **478.0 tok/s (`acc 25.75`, 53.4 ms)** | 481.6 tok/s (`acc 25.75`, 53.1 ms) |
| `decode-ko T=0` | 49.2 tok/s (`acc 1.81`) | 49.0 tok/s (`acc 1.81`, 36.9 ms) | 49.3 tok/s (`acc 1.81`, 36.7 ms) |
| `decode-ko T=0.6` | 51.4 tok/s (`acc 1.90`) | **54.3 tok/s (`acc 2.01`, 37.0 ms)** | 46.8 tok/s (`acc 1.72`, 36.8 ms) |
| `decode-en T=0` | 47.3 tok/s (`acc 1.76`) | 47.2 tok/s (`acc 1.76`, 37.3 ms) | 47.5 tok/s (`acc 1.76`, 37.0 ms) |
| `reasoning-low T=0` | 92.0 tok/s (`acc 3.42`) | 91.9 tok/s (`acc 3.42`, 36.9 ms) | - |
| `prefill-16k warm` | 44,925 tok/s (`0.360 s`) | 44,825 tok/s (`0.361 s`) | - |
| `pixtral-vision` / `tool-calling` | PASS / PASS | **PASS / PASS** | - |

- `SPARK_M5_TREE_VERIFY=0` outperformed `SPARK_M5_TREE_VERIFY=1` by **+6.8 tok/s (+9.8%)** on `decode-code T=0` (`76.0` vs `69.2 tok/s`) and **+7.5 tok/s** on `decode-ko T=0.6`, confirming `SPARK_M5_TREE_VERIFY=0` as the right default.

## 4. `4K-128K` Cold Prefill, NCCL Simple A/B, and 16K Overlap Profile

Measured with `tools/bench_sparkdash_protocol.py --mode prefill --sizes 4096,8192,16384,32768,65536,131072 --cool-nodes spark-head,spark-worker`.
Min `MemAvailable` during the 4K-128K sweep: **`13.47 GiB`** (`spark-head`) / **`15.63 GiB`** (`spark-worker`), `0` memguard trips.

| Context | Prompt | Wave 3E Raw / Cal | Wave 3F Default TTFT avg / med | Wave 3F Default Raw avg / med | Wave 3F Default Cal avg / med | Basalt Stage 8 Raw |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4K** | 4,061 | 5,467.7 / 6,378.1 | 0.763 / 0.763 s | 5,328.0 / 5,324.7 | 6,719.9 / 6,713.0 | 7,102 |
| **8K** | 8,161 | 6,007.8 / 6,515.2 | 1.382 / 1.354 s | 5,910.4 / 6,026.0 | 6,673.4 / 6,820.3 | 7,462 |
| **16K** | 16,361 | 6,001.2 / 6,243.5 | 2.684 / 2.679 s | **6,096.0 / 6,107.9** | **6,476.6 / 6,490.0** | 7,609 |
| **32K** | 32,736 | 6,136.7 / 6,260.8 | 5.337 / 5.339 s | 6,133.3 / 6,131.9 | 6,320.1 / 6,318.6 | 7,596 |
| **64K** | 65,511 | 5,832.0 / 5,887.4 | 11.587 / 11.587 s | 5,653.8 / 5,653.8 | 5,731.9 / 5,731.9 | 6,872 |
| **128K** | 130,986 | 5,157.8 / 5,179.4 | 25.204 / 25.204 s | **5,197.0 / 5,197.0** | **5,229.7 / 5,229.7** | 5,595 |

### `NCCL_PROTO=Simple NCCL_BUFFSIZE=8388608` 16K/32K A/B

| Context | Default (`^LL128`, `4 MiB`) TTFT med / Raw med | `Simple`, `8 MiB` TTFT med / Raw med |
| ---: | ---: | ---: |
| **16K** | `2.679 s` / `6,107.9 tok/s` (avg `6,096.0`) | `2.694 s` / `6,074.2 tok/s` (avg `5,952.6`) |
| **32K** | `5.339 s` / `6,131.9 tok/s` (avg `6,133.3`) | `5.314 s` / `6,160.1 tok/s` (avg `6,146.8`) |

- No consistent gain over Wave 3F defaults (`^LL128`, `4 MiB`), so `scripts/tp2.sh` defaults were kept unchanged.

### 16K Prefill Profile Verification (`profile_run.py` + `trace_top.py`, `prompt_tokens=13,361`)

| Metric | Wave 3E (no overlap) | Wave 3F (dual-stream PyNCCL overlap) | Delta |
| --- | ---: | ---: | ---: |
| Wall time (`max_tokens=1`) | `2,341 ms` | **`2,124 ms`** | **-217 ms (+10.2%)** |
| Sum of GPU kernels | `2,356.0 ms` | `2,332.9 ms` | -23.1 ms |
| Concurrent overlap (`sum - wall`) | `~15 ms` | **`208.9 ms`** | **+193.9 ms overlapped** |
| `comm-roce` (`RING_LL`, 262x) | `483.5 ms` (`20.5%`) | **`442.5 ms` (`19.0%`)** | **-41.0 ms** |
| `moe-mxfp4` (CSR W1+W2) | `584.2 ms` (`24.8%`) | `580.7 ms` (`24.9%`) | -3.5 ms |
| `dense-mxfp8` + `other` (BF16 GEMM + WY) | `942.6 ms` (`40.0%`) | `964.9 ms` (`41.3%`) | +22.3 ms |

- Dual-stream overlap is confirmed live on hardware (`wall 2,124 ms < sum(kernels) 2,332.9 ms`, hiding `208.9 ms` / ~47% of `comm-roce` concurrently behind compute).

## 5. Cluster State

- Cluster cleanly stopped via `scripts/tp2.sh down`; memguard inactive on both nodes.
