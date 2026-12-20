# 2026-12-21 — Wave 3E Cold-Dense Slot-Mapping Hotfix, Lossless Quality Gate, and Long-Prefill Re-Measurement

- **Repo state**: branch `wave3`, Wave 3E hotfix commit `65c5884` (`overlay: map cold-dense Sparse-MQA slots across unified block strides`) applied cleanly via `git am --3way` on top of `8ca1c42`.
- **Cluster**: 2× DGX Spark GB10 (`sm_121a`) TP=2 (`spark-head`, `spark-worker`).
- **Measurement conditions**: `DEV_TREE=0 DEV_UNFREEZE=0`, unlocked GPU clocks (`nvidia-smi -rgc`, max `3,003 MHz`), CPU `performance` governor, memguard `startup 4 GiB / steady 3 GiB`, thermal gating `GPU <= 60°C, CPU <= 70°C`, default `8192/8192`, `GPU_MEM_UTIL=0.80`.

## 1. Image Build & On-Device GPU Unit Parity

- `scripts/build.sh` hit the Docker BuildKit cache on `csrc/build_ops.py` (Python-only overlay + verifier update) and synced `spark-m5nano:8f3312602-m5nano` to `spark-worker` over ConnectX-7.
- `tools/verify_wave3e_gpu_parity.py`: **PASS**
  - `q_len = 131, 300, 2304` across `block_stride_rows = 2496 >> page_size = 128` (`0x7F` FP8 NaN poison fill): `0` NaN/Inf and 100% bit-exact (`torch.equal`) BF16 gather parity.
  - Negative padding sentinel (`-1`) preservation verified.
- `tools/verify_wave3a_gpu_parity.py`: **PASS**
  - SM121 resource audit: 105 kernels, `max_reg=132`, `max_static_smem=43520 B`, `spilling=0`.
  - GDP WY parity and speed: `T=4218` `130.31 -> 37.59 ms` (`3.47×`), `T=8398` `254.14 -> 74.00 ms` (`3.43×`).
  - `wide_reads_split_128` (`M=1366, 4218, 8398`): 100% bit-exact (`torch.equal`) PASS (harness vLLM config context fix confirmed).

## 2. Cold >128-Token Prefill, Lossless Quality Gate, and 8K Greedy Parity

- **Immediate 138+ token cold single prefill + `logprobs=true` smoke** (empty prefix cache, `prompt_tokens=254`, `T=0`, `reasoning_effort=none`):
  - HTTP 200 in `1.46 s`, `64/64` finite logprobs, coherent text output (previously HTTP 400 `Out of range float values ... nan`).
- **`tools/quality_gate.py` (10 prompts including `ko_long_1` pt=209, `ko_long_2` pt=131, `en_long_1` pt=136)**:
  - **`SPEC_K=15` (`4H=0` vs `4H=1`)**: **`10/10 exact`**, **`KL(p50/p95/max) = 0.00000 / 0.00000 / 0.00000`** (`n=1,975` tokens), `mean_ppl = 1.1615 vs 1.1615` (`dPPL = +0.00%`), `loops = 0/10`.
  - **`NO_SPEC=1, 4H=0` vs `SPEC_K=15, 4H=1`**: `exact=2/10` (`code_1`, `code_2`), `KL(p50/p95/max) = 0.00000 / 0.01511 / 1.08782`, `mean_ppl = 1.1563 vs 1.1615` (`dPPL = +0.45%`), `loops = 0/10` (expected M=1 GEMV vs M=16 batched verify accumulation order difference).
  - Note: starting `NO_SPEC=1` with `SPARK_M5_NATIVE_4H_INDEXER=1` hit a `deep_gemm::init_jit` (`cudaFree(nullptr)`) `cudaErrorStreamCaptureUnsupported` error during FULL decode CUDA graph capture because the eager prefill dummy pass bypassed `deep_gemm`. Running `NO_SPEC=1 SPARK_M5_NATIVE_4H_INDEXER=0` warmed `deep_gemm` before capture and booted cleanly.
- **8K cold prompt greedy 256-token check (`prompt_tokens=9,653`, fixed nonce)**:
  - All three runs (`SPEC_K=15 4H=1`, `SPEC_K=15 4H=0`, `NO_SPEC=1 4H=0`) produced coherent structured engineering checklists (no NaN or control-character collapse).
  - `4H=0` vs `4H=1` at `SPEC_K=15` diverged at char 131 (`"Verify block-stride..."` vs `"Verify that KV cache..."`), consistent with <=3 FP32 ULP top-2048 boundary tie differences on repetitive long filler prompts.

## 3. Decode Performance (`NO_SPEC=1` Roofline & `SPEC_K=15` `bench_m5nano.py`)

### `NO_SPEC=1` Single-Step Target Roofline (`M=1, T=0`)

| Probe | Prompt | Tokens | Decode `tok/s` | Wall `tok/s` | `ms/step` | vs Wave 2 (`38.6 tok/s / 25.9 ms`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `decode-code T=0` | 50 | 256 | **44.4** | 43.9 | **22.6 ms** | **+15.0% (-3.3 ms)** |
| `decode-code-edit` | 1,059 | 512 | **44.4** | 43.5 | **22.6 ms** | +15.0% |
| `decode-ko T=0` | 65 | 256 | **44.6** | 43.7 | **22.5 ms** | +15.5% |
| `decode-ko T=0.6` | 65 | 256 | 39.2 | 38.9 | 25.9 ms | +1.6% |
| `decode-en T=0` | 36 | 256 | **43.5** | 43.2 | **23.0 ms** | +12.7% |

### `SPEC_K=15` Full `bench_m5nano.py` (`DEV_TREE=0 DEV_UNFREEZE=0`)

| Probe | Prompt (hit) | Tokens | TTFT | Decode `tok/s` | Wall `tok/s` | `acc len` | `ms/step` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `decode-code T=0` | 50 (0) | 256 | 0.084 s | 69.4 | 68.1 | 2.64 (30.2%) | 37.9 ms |
| `decode-code-edit` | 1,059 (0) | 512 | 0.293 s | **479.8** | 376.9 | **25.75 (96.1%)** | 53.2 ms |
| `decode-ko T=0` | 65 (0) | 256 | 0.103 s | 49.2 | 48.4 | 1.81 (15.2%) | 36.8 ms |
| `decode-ko T=0.6` | 65 (0) | 256 | 0.090 s | 51.4 | 50.7 | 1.90 (16.3%) | 37.0 ms |
| `decode-en T=0` | 36 (0) | 256 | 0.071 s | 47.3 | 46.9 | 1.76 (15.0%) | 37.2 ms |
| `reasoning-low T=0` | 35 (0) | 106 (48r) | 0.131 s | 92.0 | 83.3 | 3.42 (37.7%) | 36.8 ms |
| `prefill-16k warm` | 16,188 (14,784) | 8 | 0.360 s | 84.3 | 18.0 | 5.00 (72.7%) | 41.5 ms (`44,925 tok/s` pf) |
| `pixtral-vision` | 46 | 12 | 0.139 s | 51.2 | 30.5 | 2.00 | PASS |
| `tool-calling` | 117 | 20 | 3.248 s | 161.0 | 5.9 | 4.00 | PASS |

Note: `decode-code-edit` acceptance recovered from `19.85` (NaN-corrupted Wave 3D) to **`25.75` (`96.1%`)** once the >128-token cold-dense KV/GDP corruption was removed.

## 4. `4K–128K` Cold Prefill Re-Measurement (Normal 512-Expert Routing)

Measured with `tools/bench_sparkdash_protocol.py --mode prefill --sizes 4096,8192,16384,32768,65536,131072 --cool-nodes spark-head,spark-worker`.
Min `MemAvailable` during the 4K–128K sweep: **`13.39 GiB`** (`spark-head`) / **`15.63 GiB`** (`spark-worker`), `0` memguard trips.

| Context | Prompt | Wave 3D (NaN 10-Expert) Raw / Cal | Wave 3E (Clean 512-Expert) TTFT avg / med | Wave 3E Raw avg / med | Wave 3E Cal avg / med | Basalt Stage 8 Raw |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4K** | 4,061 | 5,818.7 / 6,839.1 | 0.744 / 0.741 s | 5,467.7 / 5,481.5 | 6,378.1 / 6,394.6 | 7,102 |
| **8K** | 8,161 | 6,225.8 / 6,761.3 | 1.358 / 1.362 s | 6,007.8 / 5,992.5 | 6,515.2 / 6,497.1 | 7,462 |
| **16K** | 16,361 | 6,472.2 / 6,749.4 | 2.727 / 2.719 s | 6,001.2 / 6,018.0 | 6,243.5 / 6,261.7 | 7,609 |
| **32K** | 32,736 | 6,327.1 / 6,456.6 | 5.335 / 5.333 s | 6,136.7 / 6,138.9 | 6,260.8 / 6,263.1 | 7,596 |
| **64K** | 65,511 | 5,872.1 / 5,927.3 | 11.233 / 11.233 s | 5,832.0 / 5,832.0 | 5,887.4 / 5,887.4 | 6,872 |
| **128K** | 130,986 | 4,986.3 / 5,006.1 | 25.397 / 25.397 s | **5,157.8 / 5,157.8** | **5,179.4 / 5,179.4** | 5,595 |

### 16K Cold Prefill Kernel Breakdown (`profile_run.py` + `trace_top.py`, `prompt_tokens=13,368`, `2.341 s` wall, `2,356.0 ms` GPU kernel time)

Because 16K clean prefill (`6,001 raw tok/s`) remained below the `7,200+` target, a single rank-0 torch profile was captured:

- **By family**:
  - `other` (mainly BF16 CUTLASS GEMM `cutlass_80_tensorop_bf16_s16816gemm_relu_bf16` `335.6 ms` + GDP WY prep/scan `108.7 ms` + cuDNN/nvjet MXFP8 GEMMs): `641.9 ms` (`27.2%`)
  - `moe-mxfp4` (`sm121_moe_tc_csr_w1_quant_kernel` `354.4 ms` + `sm121_moe_tc_csr_w2_kernel` `212.7 ms`): `584.2 ms` (`24.8%`)
  - `comm-roce` (`ncclDevKernel_AllReduce_Sum_bf16_RING_LL`, 262 calls): `483.5 ms` (`20.5%`)
  - `dense-mxfp8` (mainly `sm121_wide_write_read_rmsnorm_mxfp8_kernel` `225.9 ms` + FlashInfer MXFP8 GEMM `52.3 ms`): `300.7 ms` (`12.8%`)
  - `sparse-mqa` (`_sparse_mqa_fp8_final_kernel`, 18 calls): `141.0 ms` (`6.0%`)
  - `gdp` (`_causal_conv1d_fwd_kernel`, 64 calls; plus `sm121_gdp_wy_prep` `69.5 ms` and `sm121_gdp_wy_scan_v16` `39.2 ms` bucketed under `other`): `67.6 ms` (`2.9%`)
  - `dsa-indexer` (`sm121_dsa_indexer_score_tc_4h_kernel`, 477 calls): `49.3 ms` (`2.1%`, plus `topKPerRowPrefill` `13.7 ms`)
- **Primary bottlenecks explaining the 6.0K vs 7.6K gap**:
  1. **MoE CSR W1/W2 (`567.1 ms`, 24.8%)**: With healthy 512-expert routing, tokens spread across all 512 experts (`~160` tokens/expert per 8K chunk) rather than collapsing into 10 dense experts.
  2. **NCCL RING_LL AllReduce (`483.1 ms`, 20.5%)**: 262 large prefill BF16 AllReduce calls run on `RING_LL` instead of fast RoCE multi-CTA / ring-simple.
  3. **BF16 CUTLASS GEMM (`335.6 ms`, 14.2%)** and **wide residual norm/quant (`225.9 ms`, 9.6%)**.

## 5. Cluster State

- Cluster cleanly stopped via `scripts/tp2.sh down`; memguard inactive on both nodes.
