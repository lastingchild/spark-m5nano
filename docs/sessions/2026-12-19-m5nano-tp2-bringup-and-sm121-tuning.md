# 2026-12-19 — `8f3312602-m5nano`: Mistral 5 Nano TP2 vLLM + SM121 Custom Kernel Bring-Up & Optimization

- **Date (KST)**: 2026-12-19
- **vLLM overlay rev**: `8f3312602-m5nano` (layered atop `spark-ernie55:8f3312602`)
- **Target**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano: 95.2B total / 6.7B active, 40 hybrid GDP + DSA Sparse-MQA + Shortcut-Latent-MoE blocks + 1-layer recurrent MTP + 30-layer Pixtral vision, Tekken v15 `262,144` vocab) at `TP=2` across 2× NVIDIA DGX Spark (`GB10`, `SM121` / `sm_121a`, `123.18 GiB` UMA) connected via direct dual-port 200GbE ConnectX-7 RoCEv2.
- **Networking**: Chris Owen's `dgx-spark-networking` (`sparknet`) `v0.9.4` (`6838c9b796f3`, RoCE ABI v10) + `VLLM_HOST_IP` ConnectX-7 control-plane isolation.

## 1. Architecture & Kernel Summary

Following the `spark-ernie55` production serving architecture (vLLM V1 + custom SM121 kernels + `sparknet` one-shot RoCE collectives, rather than a standalone custom C++ HTTP server), `spark-m5nano` integrates five native SM121 (`sm_121a`) CUDA custom ops in `csrc/m5nano_sm121_ops.cu` with a self-contained vLLM Python overlay (`overlay/vllm/`):

1. **SM121 Native FlashInfer `B12x` MXFP8 Linear + Persistent Multi-Rank Autotuning (`4.29×` Prefill & `-4.0 ms`/Step Decode)**
   - Files: `overlay/vllm/model_executor/kernels/linear/mxfp8/flashinfer.py`, `overlay/vllm/model_executor/models/config.py`
   - Root cause uncovered via 40-layer `torch.profiler`: upstream `FlashInferCutlassMxfp8LinearKernel` hardcoded `backend="cutlass"` while `MistralLarge5ModelConfig` hardcoded `enable_flashinfer_autotune = False`, leaving all `88` MXFP8 GEMMs at `19–40 TFLOPS` (`266.88 ms` @ 8K, `38.6%` of the entire model, super-linearly exploding `4×` to `~1,080 ms` @ 16K).
   - Fix: Dispatch `backend="auto"` on SM12x (`current_platform.is_device_capability_family(120)`) and enable persistent multi-rank `enable_flashinfer_autotune = True` cached under `$CACHE_DIR/vllm/flashinfer_autotune_cache`. Lifts all ML5 MXFP8 shapes to **`174–189 TFLOPS`**, cutting `88× MXFP8 GEMMs` at 8K from `266.88 -> 62.24 ms` (`-204.6 ms` @ 8K, `-950+ ms` @ 16K) and decode from `9.40 -> 5.41 ms` (`-4.0 ms`/step).

2. **SM121 Tensor Core `MXFP4 × MXFP8` Shortcut-Latent-MoE (`csrc/m5nano_sm121_ops.cu`)**
   - Uses `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0` with CuTe 6D swizzled `UE8M0` `uint32` scale loads, non-gated `clamped_relu2(16.0)` (`tanh.approx.f32` with exact intermediate BF16 rounding), persistent CUDA-graph-safe workspace, `<16U, true>` decode multi-pass, and `<128U, 2U, 4U, 4U>` (`BM=128, BN=128, BK=128`) CSR prefill.
   - Padded `s_a[kTileM][128]` -> `s_a[kTileM][144]` (`36` 4-byte banks = `32 + 4`, preserving 16B `uint4` alignment and 2-CTA/SM occupancy at 32 KiB SMEM) to eliminate 8-way shared-memory bank conflicts and added A-tile register double-buffer prefetch (`pre_a` + `pre_sa4`), cutting `28× MoE` from `385.4 -> 352.9 ms` (`-32.5 ms`) @ 8K and `702.6 -> 657.5 ms` (`-45.1 ms`, `-157.7 ms` vs `<256U>`) @ 16K.

3. **Native BF16->FP32 Tensor Core `GateLinear(3072, 512)` (`overlay/vllm/models/mistral/mistral_large5/nvidia/moe.py`)**
   - Checkpoint inspection confirmed `layers.*.gate.weight` is stored in native `BF16 [512, 3072]`. Because `GateLinear` only recognized SM90/SM100/`(12,0)`, `force_fp32_compute=True` on GB10 `(12,1)` upcast weights and activations (`23.1 ms` cast) to SIMT `magma_sgemmEx_kernel` (`58.0 ms` = `81.1 ms` @ 8K, `146.6 ms` @ 16K).
   - Keeping native BF16 weights on SM12x with `sm120_cublas_router_gemm` (`torch.mm(x, w.T, out_dtype=torch.float32)` + CUDA-graph pool lifetime guard) computes exact `BF16 × BF16` products in FP32 accumulation (`max_diff <= 2.8e-5`, `99.999–100.000%` top-10 match), cutting `28× GateLinear` from `81.1 -> 9.95 ms` (`-71 ms`) @ 8K, `146.6 -> 19.35 ms` (`-140 ms`) @ 16K, and `0.83 -> 0.24 ms` @ decode `M=16`.

4. **Register-Resident SM121 Gated DeltaProduct (`cake_gdp_mtp` & `gdp_prefill_in_pool`), Direct-FP8 Sparse-MQA, and Native 384-Thread `WideResidual` CUDA Kernel**
   - `cake_gdp_mtp` runs `J = 3` Householder updates across `12` local heads in registers (`1` warp per `8` V-rows, uniform + ragged `query_start_loc`, 100% FULL CUDA-graph safe); `gdp_prefill_in_pool` runs 96-CTA × 4-warp 16-token SMEM-batched prefill with packed 16-token prefix-cache boundary snapshots.
   - `MistralSparseMQAAttention` dispatches cold single-request dense prefixes (`<= 2048`) to `flash_attn_varlen_func`, direct-FP8 `triton_sparse_mqa_fp8_fwd` (`rows_per_prefill_query=0` on SM12x) on sparse tails/decode, and compacts MTP prefill `attn_output` to `output_indices` before `self.o_proj` (eliminating `M - 1` dead `o_proj` + `PyNCCL all_reduce` rows).
   - `wide_write_read_rmsnorm_mxfp8` (`384` threads = `12` warps × `uint4` = `3,072` cols exact, `0 B` spills, hardware `__nv_cvt_float2_to_fp8x2` + 2-shuffle 4-lane block-32 `F8_128x4` swizzled `UE8M0` quant) cuts decode `73× WideResidual` at `M=16` from `2.23 -> 1.40 ms` (`1.59×` faster, `<= 1` BF16 ULP across 25.8M elements).
   - Event-fenced side-stream `PyNCCL` overlap (`_forward_prefill_comm_overlap` for `M >= 1366` in `nvidia/model.py`) overlaps `mixer`, `routed`, and `shared` all-reduces behind Shortcut-Latent-MoE compute.

5. **Lossless Vocab-Shard Block Verification + Zero-Memory BF16 Draft Rescoring + 2-Anchor Tail-Copy Extension + CopyDrafter**
   - **Target `lm_head`**: untouched BF16 `[131072, 3072]`/rank (`compute_logits_local`) verified directly from vocabulary shards via 16-byte TileLang Sun et al. block verification (`rejection_sample_method="block"`, `SPARK_DS41F_DSPARK_DEAD_ROWS_TAU=0` -> **`KL = 0.00000`**).
   - **MTP Draft `lm_head` (`_Sm121Mxfp4VocabLinearMethod` + `_vp_bf16_rescore_kernel`)**: stream-quantizes `output.weight` at load time to SM121 MXFP4 (`204.00 MiB`/rank, `0.91 ms`) and rescores the **`256` block-winning candidates/shard (`_VP_BLOCK=512`)** in exact `BF16 -> FP32` using a non-owning reference to `target_model.language_model.lm_head.weight` (`0` extra MiB, `+0.025 ms`), lifting top-1 argmax parity from `69.53%` -> `>95.5%–99.8%` (`d_0` live acceptance `87.3%` on `decode-code`).
   - **Fused `NEURAL_K=5` Decode Graph + 2-Anchor Suffix-Copy Tail Extension (`SPEC_K=15`)**: `MTPSpeculator._generate_fused_drafts` captures `4` recurrent MTP decode steps (`SPARK_M5_MTP_NORM_MODE=1`) into a single fused FULL CUDA graph (`1` prefill graph + `1` fused decode graph = `2` graph launches for `5` neural drafts), followed by `_mtp_tail_copy_extend_kernel` (`anchor=5` `min_match=4`, fallback `anchor=2` `min_match=5` over `16K` history) filling slots up to `15` on code matches (`50–63%` per-position acceptance across tail positions `5..14` when matched) while trimming idle prose verification depth to `~5.0–5.5` (`SPARK_M5_TAIL_IDLE_CONF_C1=0.0`), alongside pre-step `CopyDrafter` (`min_match=8, max_drafts=31, initial_drafts=8`).
   - **Cached `MistralParser._build_drop_info(262144)`**: eliminates `~245 ms` per-request Python rebuild overhead, cutting short-prompt TTFT from `330 ms` -> **`71–88 ms`**.

## 2. Measured `TP=2` Benchmarks (2× DGX Spark GB10, `spark-m5nano:8f3312602-m5nano`)

Measured via `tools/bench_m5nano.py` over streaming SSE + `/metrics` (`MAX_MODEL_LEN=131072`, `MAX_NUM_BATCHED_TOKENS=16896`, `GPU_MEM_UTIL=0.72`, `kv_cache_dtype=fp8_ds_mla`, `reasoning_effort="none"` except `reasoning-low`):

### A. Single-Step Target Latency (`NO_SPEC=1`, Pure `M=1` Decode Roofline)

| Workload (`NO_SPEC=1`) | Prompt / Output Tokens | TTFT | Decode Throughput | Mean Step Latency (ITL) | vs Initial Bring-Up (`54.8 ms`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `decode-code T=0` | `50` / `256` | `0.084 s` | **`38.5 tok/s`** | **`26.0 ms/step`** | **`2.11×` faster (`-28.8 ms/step`)** |
| `decode-code-edit T=0` | `1,059` / `512` | `0.269 s` | **`38.6 tok/s`** | **`25.9 ms/step`** | **`2.12×` faster (`-28.9 ms/step`)** |
| `decode-ko T=0` | `65` / `256` | `0.113 s` | **`38.6 tok/s`** | **`25.9 ms/step`** | **`2.12×` faster (`-28.9 ms/step`)** |
| `decode-ko T=0.6` | `65` / `256` | `0.081 s` | **`38.5 tok/s`** | **`26.0 ms/step`** | **`2.11×` faster (`-28.8 ms/step`)** |
| `decode-en T=0` | `36` / `256` | `0.077 s` | **`38.5 tok/s`** | **`26.0 ms/step`** | **`2.11×` faster (`-28.8 ms/step`)** |

### B. Speculative Decode (`SPEC_K=15`, `NEURAL_K=5` MTP + BF16 Rescore + 2-Anchor Tail-Copy + CopyDrafter)

| Workload | Prompt / Output Tokens | TTFT | Decode Throughput | Mean Acceptance (`acc`) | Mean Verify Step (ITL) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`decode-code-edit T=0`** | `1,059` / `512` | `0.222 s` | **`572.8 – 649.2 tok/s`** | `21.50 – 23.45 tok/step` (`91.6–93.0%`) | **`35.8 – 37.2 ms`** | CopyDrafter (`max_drafts=31`) + MTP (`+60%` vs initial `406.1 tok/s`) |
| **`decode-code T=0`** (greenfield) | `50` / `512` | `0.088 s` | **`81.1 tok/s`** | `3.17 tok/step` (`d_0 = 87.3%`, tail `50–63%` on match) | **`39.2 ms`** | `+87.7%` vs initial `43.2 tok/s` (`2.11×` over `NO_SPEC=1`) |
| **`reasoning-low T=0`** | `35` / `100` (`rt=48`) | `0.115 s` | **`83.7 tok/s`** | `3.23 tok/step` (`34.3%`) | **`38.1 ms`** | `--reasoning-parser mistral` |
| **`tool-calling T=0`** | `117` / `20` | — | **`117.9 – 183.5 tok/s`** | `4.00 – 5.25 tok/step` (`65.2%`) | **`27.2 – 32.2 ms`** | `--tool-call-parser mistral` JSON arguments PASS |
| **`decode-ko T=0`** | `65` / `512` | `0.083 s` | **`46.8 tok/s`** | `1.77 tok/step` (adaptive depth `5.48`) | **`37.8 ms`** | Korean tax-law markdown table |
| **`decode-ko T=0.6`** | `65` / `512` | `0.086 s` | **`46.6 tok/s`** | `1.76 tok/step` (adaptive depth `5.36`) | **`37.8 ms`** | Stochastic vocab-shard block verify |
| **`decode-en T=0`** | `36` / `452` | `0.071 s` | **`45.6 tok/s`** | `1.73 tok/step` (adaptive depth `5.04`) | **`37.9 ms`** | Technical prose |
| **`pixtral-vision T=0`** | `46` / `12` | `0.138 s` | `28.9 tok/s` | `2.40 tok/step` | `76.0 ms` | Multimodal PNG: `"The image shows a red and blue checkerboard pattern."` PASS |

### C. Prefill Throughput (`max_tokens=1`, Uncalibrated `prompt_tokens / TTFT`, `131,072` Context)

| Context | Prompt Tokens | Cached Hit Tokens | TTFT | Prefill Throughput | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **`1K` cold** | `1,102` | `0` | `0.187 s` | **`5,888.1 tok/s`** | Single unchunked pass |
| **`4K` cold** | `4,218` | `0` | `0.703 – 0.716 s` | **`5,887.1 – 6,004.2 tok/s`** | `+67.7%` vs initial `3,580 tok/s` (`1.18 s`) |
| **`4K` warm** | `4,218` | `2,688` | `0.311 s` | **`13,558.8 tok/s`** | Hybrid Sparse-MQA + packed 16-token GDP prefix cache |
| **`8K` cold** | `8,398` | `0` | `1.409 – 1.522 s` | **`5,517.3 – 5,959.2 tok/s`** | Side-stream `PyNCCL` comm overlap + SM121 `B12x` MXFP8 |
| **`8K` warm** | `8,398` | `6,720` | `0.344 s` | **`24,403.2 tok/s`** | Prefix-cache replay |
| **`16K` cold** | `16,188` | `0` | `2.828 – 3.188 s` | **`5,078.5 – 5,723.8 tok/s`** | Single unchunked 16K pass, `0` OOM (`> 29 GiB` UMA free) |
| **`16K` warm** | `16,188` | `14,784` | `0.307 – 0.317 s` | **`51,042.6 – 52,667.5 tok/s`** | `91.3%` prefix hit in `0.31 s` |

### D. Memory, Stability & Lossless Parity Verification

- **KV Cache Pool (`GPU_MEM_UTIL=0.72`, `131,072` max context)**: **`51.64 GiB` (`3,254,168` tokens = `24.83×` concurrency at full `131,072` context)**.
- **Steady-State UMA Headroom (`steady memguard=active`, `3 GiB` floor)**: **`28.6 – 30.0 GiB` free (`head`)** and **`31.0 – 31.7 GiB` free (`worker`)** across the entire `1K..16K` cold/warm prefill and `512`-token decode benchmark suite.
- **Lossless Target Verification (`KL = 0.00000`)**: Target `lm_head` (`BF16`), GDP linear attention (`BF16` projections + `FP32` recurrent state), and latent-MoE projections (`BF16`) remain completely unquantized with `DEAD_ROWS_TAU=0` and Sun et al. `rejection_sample_method="block"`. Comparing `SPEC` (`M=6..32`) vs `NO_SPEC=1` (`M=1`) at `T=0` confirmed **`676` consecutive identical characters (`~170` tokens)** from token 0 on `decode-code` before standard non-batch-invariant `M=1` vs `M=6..16` FP accumulation tie flips.

## 3. Next Roadmap Items (For Follow-Up Sessions)

1. **Chunk-Parallel WY-Representation / FLA Tensor Core `GDP` Prefill (`M >= 64`)**: `gdp_prefill_in_pool` currently steps sequentially across 16-token SMEM windows (`~157 ms` @ 8K); converting `32× GDP` prefill to chunk-parallel WY matrix GEMMs can reclaim `~100+ ms` @ 8K and push cold prefill toward `7.5K–10K tok/s`.
2. **TP2 Sequence-Parallel (`SP`) MoE + Router Split on Large Prefills (`M >= 2048`)**: Currently `28× moe_mxfp4_forward` (`352.9 ms` @ 8K, `657.5 ms` @ 16K) runs replicated across all `M` tokens on both TP ranks (`I/2` tensor-parallel). Partitioning `M/2` tokens per rank or overlapping W1/W2 with 2-rank all-to-all/all-gather can nearly halve the dominant remaining prefill bottleneck.
3. **1-Split Dynamic Y-Tree or Multi-Candidate Top-2 MTP Branching at `C=1` for Greenfield Code**: Single-step target latency is already **`25.9 ms/step`** and `decode-code-edit` reaches **`573–649 tok/s`**, while greenfield `decode-code` (`81.1 tok/s`, `acc = 3.17`) is bounded solely by single-layer `mtp_layers.0` recurrent drift beyond `d >= 2`. Branching top-2 candidates at `d = 1..2` inside the unused lanes of the `16`-row `m16` Tensor Core verify tile (with GDP slot snapshotting) can raise greenfield `acc` from `3.17 -> 6–8+` (`160–200+ tok/s`) without increasing `m16` GEMM tile cost.

## 4. Verdict

- **Accepted** for `8f3312602-m5nano`: All Wave 1 & Wave 2 SM121 kernels, FlashInfer `B12x/auto` autotuning, native BF16 `GateLinear`, MTP BF16 candidate rescoring, `SPARK_M5_MTP_NORM_MODE=1`, 2-anchor tail-copy extension, and `GPU_MEM_UTIL=0.72` UMA configuration.
- Cluster stopped cleanly (`./scripts/tp2.sh down`) after verification per user instruction.
