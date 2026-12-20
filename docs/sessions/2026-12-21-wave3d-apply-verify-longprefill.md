# 2026-12-21 — Wave 3A–3D Patch Series Apply, Verification, and 4K–256K Prefill Measurement

- **Repo state**: branch `wave3` (four `git am --3way` commits `3a2430a`, `f489778`, `83bdafb`, `fec7f06` on top of `8bb9097`, plus fixes `e8408cf`, `a790705`, `e0f50f4`, `9f5ed61`, `41989af`, `376fee4`, `6dfd06c`, `acb0e75`). Not pushed or merged to `main`.
- **Cluster**: 2× DGX Spark GB10 (`sm_121a`) TP=2.
- **Measurement conditions**: clean reboot, `DEV_TREE=0 DEV_UNFREEZE=0`, unlocked GPU clocks (`nvidia-smi -rgc`, max `3,003 MHz`), CPU `performance` governor, memguard `startup 4 GiB / steady 3 GiB`, thermal gating `GPU <= 60°C, CPU <= 70°C`.

## 1. Fixes Required to Build and Boot

The patch bundle needed changes to pass the build gate and start on hardware:

1. `scripts/build.sh`: include `patches/` in the remote Docker build context (Wave 3B Dockerfile copies the sparknet patch).
2. `csrc/m5nano_sm121_ops.cu` zero-spill gate (`STACK=0, LOCAL=0`):
   - `sm121_sparse_mqa_fp8_reduce_kernel`: `__launch_bounds__(256, 4)` -> `(256, 2)`.
   - `sm121_moe_tc_csr_w1_quant_kernel` / `w2_kernel`: load per-block scale factors at iteration start instead of holding prefetch registers across the MMA loop, reload `sfa`/`sfb` from shared memory per MMA, compute the `s_a` store base pointer once. Final build: 105 kernels, `max_reg=132`, `spilling=0`.
3. `overlay/.../mxfp8/flashinfer.py`: keep `FlashInferTrtllmMxfp8LinearKernel` symbol alias (base vllm linear registry imports the legacy name); defer `sm121_ops` import to break an import cycle at APIServer startup.
4. `overlay/.../nvidia/indexer.py`: make `k_cache_prefix` / `allow_unpadded_prefill` required positional parameters on `mistral_large5_indexer_q_quant_scale` (torch schema define rejects a str default on opaque `LayerNameType`).
5. `overlay/.../nvidia/model.py`: store `_next_layer` with `object.__setattr__` so `named_modules()` does not hide `model.layers.N.*` behind the layer-0 reparenting path (this broke MXFP8 `qscale_weight` mapping for `indexer.wq_b`).
6. `overlay/.../nvidia/ytree.py`: Triton kernel compile fixes (module-level ints replaced by literals in kernels; `del sampled_stride` removed from `_ml5_ytree_greedy_verify_kernel`).
7. `tools/verify_wave3d_gpu_parity.py`: FP32 score tolerance expressed as 4 ULP at score magnitude (observed <= 3 ULP vs torch einsum accumulation order); top-2048 check compares bit-exact score/value parity and allows index differences only among equal boundary ties. `tools/verify_wave3b_gpu_parity.py` calls current `build_ops.verify_zero_spills`.

## 2. Verification Results

- Host C++20 0-ULP parity + sub-chunk planner: PASS (all plans 4K..256K <= 36 MiB; 0 ULP; CTA skip 40.0% cold causal / 65.8% multi-req).
- `verify_wave3d_gpu_parity.py` on live SM121: PASS
  - score max abs diff: `1.526e-5` (cold tail), `4.578e-5` (chunk offset), `3.052e-5` (multi-req) = <= 3 FP32 ULP
  - zero dynamic allocation across 32K/128K/256K sub-chunks: delta `0 B`
  - top-2048: value parity on all 512 rows; exact index rows `486/512`, boundary-tie rows `26` (zero-score ties)
- `verify_wave3b_gpu_parity.py`: PASS (105 kernels zero-spill; MoE 0-ULP parity M=1..64; Sparse-MQA H=8/16 parity).
- `verify_wave3c_gpu_parity.py`: PASS (lm_head screen argmax exact, M<=4 GEMV <= 1 ULP, Y-Tree compaction).
- `verify_wave3a_gpu_parity.py`: GDP WY parity and speed pass; `verify_wide_reads_split_bit_exact` fails in test harness (`Current vLLM config is not set`) — harness context issue, unrelated to kernel edits.

## 3. Cluster Run (default config: 8192/8192, GPU_MEM_UTIL=0.80, 4H indexer=1, 36 MiB cap)

- KV cache: **`4,403,296` tokens** (`33.59×` @131,072); 46 FULL decode CUDA graphs captured; 324 MiB/rank exact lm_head screen.
- MemAvailable during startup: min `16.39 GiB` (head) / `17.90 GiB` (worker); idle `17.6` / `19.4 GiB`; `0` memguard trips.
- During 128K prefill: min `13.63 GiB` (head) / `15.88 GiB` (worker). 3 GiB steady guard concurrency margin > 10 GiB.

### Cold Prefill sweep (raw tokens/s, TTFT avg/med)

| Context | Prompt tokens | TTFT (avg / med) | raw tok/s avg / med | cal tok/s avg / med |
| ---: | ---: | ---: | ---: | ---: |
| 4K | 4,061 | 0.700 / 0.678 s | 5,818.7 / 5,991.8 | 6,839.1 / 7,075.6 |
| 8K | 8,161 | 1.311 / 1.310 s | 6,225.8 / 6,230.1 | 6,761.3 / 6,766.4 |
| 16K | 16,361 | 2.528 / 2.529 s | 6,472.2 / 6,469.8 | 6,749.4 / 6,746.8 |
| 32K | 32,736 | 5.174 / 5.180 s | 6,327.1 / 6,319.2 | 6,456.6 / 6,448.4 |
| 64K | 65,511 | 11.156 s | 5,872.1 | 5,927.3 |
| 128K | 130,986 | 26.271 s | 4,986.3 | 5,006.1 |

Targets in the handoff (16K 7,400+, 32K 7,300+, 64K 6,700+, 128K 5,500+) were not met; relative to Wave 2 the 8K–32K points improved (+9% at 8K, +13% at 16K) while 4K is ~unchanged.

### `bench_m5nano.py` highlights

- `decode-code T=0`: 72.9 tok/s (acc 2.64, 36.1 ms/step), `decode-code-edit`: 444.6 wall tok/s (acc 19.85), `decode-ko T=0/0.6`: 52.2/49.6 tok/s, `decode-en T=0`: 50.1 tok/s, `reasoning-low`: 95.6 tok/s.
- `prefill-16k warm`: 49,468 tok/s (`0.327 s`, hit 14,784); `prefill-8k warm`: 23,737 tok/s.
- Pixtral vision PASS; tool calling PASS.

### A/B smoke (16K / 32K)

| Config | 16K raw avg / TTFT | 32K raw avg / TTFT | KV tokens |
| --- | ---: | ---: | ---: |
| default (8192/8192, 0.80, 4H=1) | 6,472 / 2.528 s | 6,327 / 5.174 s | 4,403,296 |
| `SPARK_M5_NATIVE_4H_INDEXER=0` | 6,256 / 2.619 s | 6,280 / 5.213 s | — |
| old (16384/16896, 0.72, 4H=1) | 6,360 / 2.573 s | 6,146 / 5.326 s | 3,239,552 |

The 8K greedy 256-token text parity could not be meaningfully evaluated because of the pre-existing >128-token degradation below.

### 256K context smoke (`MAX_MODEL_LEN=262144`, GPU_MEM_UTIL=0.80)

- Startup passed with no memguard trip (startup min `15.61` / `17.33 GiB`); KV cache `6,341,352` tokens (`24.19×` @262,144).
- Single prefill: 128K `27.022 s` / 4,849 raw; 192K `48.348 s` / 4,066 raw; 256K `75.777 s` / 3,458 raw.
- Min MemAvailable during sweep: `13.53 GiB` (head) / `15.31 GiB` (worker); `0` memguard trips.

## 4. Pre-existing Issues Found (present on baseline image too)

- **Cold single prefill > 128 tokens degenerates** (`sparse_mqa.py:319` cold-dense branch for `q_len >= 128`): prompts of 126 tokens answer normally, 138+ tokens generate token id 0 / control characters; with `logprobs=true` the server returns HTTP 400 (`Out of range float values ... nan`). Reproduced identically on the baseline `8f3312602-m5nano` image.
- Consequence: `tools/quality_gate.py collect` fails at `ko_long_1` (131 tokens) with HTTP 400 on both baseline and Wave 3D; no `10/10 exact, KL = 0.00000` result is obtainable until the >128-token path is fixed. `verify_wave3a_gpu_parity.py` wide-reads check also fails for a missing vLLM config context.
- Decode is stable below the threshold; Wave 3D parity checks (kernel-level) pass.

## 5. Cluster State

- Cluster stopped cleanly with `scripts/tp2.sh down` after measurements; both nodes back to ~119 GiB available, memguard inactive.
- All measurement artifacts are outside the repo (ops scratch directory), not committed.
