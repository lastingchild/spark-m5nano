# vLLM Python Overlay & Native SM121 C++/CUDA Layer

`spark-m5nano` layers two self-contained components onto the verified DGX Spark GB10 base runtime (`spark-ernie55:8f3312602`, CUDA 13.5.37 SBSA + patched NCCL 2.30.7 + TileLang 0.1.15):

1. **`csrc/m5nano_sm121_ops.cu` -> `/opt/spark-ernie55/native/m5nano_sm121_ops.so`** (compiled AOT for `compute_121a,code=sm_121a`):
   - `m5nano_sm121::moe_mxfp4_forward` & `moe_reserve_workspace`: non-gated `MXFP4 × MXFP8` (`mma.sync.aligned.m16n8k32...kind::mxf8f6f4.block_scale`) Shortcut-Latent-MoE with `clamped_relu2`, persistent CUDA-graph-safe workspace, `<16U, true>` decode multi-pass, and `<128U, 2U, 4U, 4U>` (`BM=128, BN=128, BK=128`) CSR prefill with `s_a[kTileM][144]` zero-bank-conflict padding and A+B register double-buffer prefetch.
   - `m5nano_sm121::cake_gdp_mtp`: single-launch register-resident `J = 3` Householder Gated DeltaProduct kernel for decode, MTP drafting, and ragged CopyDrafter verification.
   - `m5nano_sm121::gdp_prefill_in_pool`: 96-CTA × 4-warp 16-token SMEM-batched register-resident GDP prefill kernel with packed 16-token prefix-cache state snapshots.
   - `m5nano_sm121::mxfp4_linear`: fused BF16->MXFP8 dynamic quant + `MXFP4 × MXFP8` Tensor Core GEMM for the stream-quantized MTP draft `lm_head`.
   - `m5nano_sm121::wide_write_read_rmsnorm_mxfp8`: 0-spill 384-thread (`12` warps × `uint4`) fused 3-stream Wide-Residual write + dual readout + RMSNorm + 4-lane subgroup MXFP8 quantization (`F8_128x4` swizzled `UE8M0` scales).
   - `m5nano_sm121::bf16_small_m_gemv` & `bf16_dual_gemv`: 0-spill `M <= 8` streaming BF16 GEMV with strided input support, optional inline full-row `RMSNorm` (`routed_expert_norm + up_proj`) and grouped SiLU-gated `RMSNorm` (`gdp.o_norm + o_proj`), plus single-launch dual-matrix `(gate [FP32], routed_expert_down_proj [BF16])` GEMV (`SPARK_M5_BF16_SMALL_M_GEMV=1`).
2. **`overlay/vllm/`** (copied at the end of `Dockerfile` for ~7-second Python-only incremental rebuilds) + **Chris Owen's `dgx-spark-networking` (`sparknet`) `v0.9.4`** (`6838c9b796f3`, RoCE ABI v10) + **`mistral-common 2.0.0rc1`**.

## Overlay Package Breakdown

| Directory / File | Role |
| --- | --- |
| `overlay/vllm/models/mistral/mistral_large5/nvidia/` | Full ML5 NVIDIA model package: `model.py` (hybrid 40-block causal/multimodal model, side-stream `PyNCCL` prefill comm overlap, `compute_logits_local`), `gdp.py` (Gated DeltaProduct + packed 16-token snapshots), `sparse_mqa.py` & `sparse_mqa_triton.py` (direct-FP8 SM12x Sparse-MQA + cold dense prefix FlashAttention + MTP `output_indices` pre-`o_proj` compaction), `indexer.py` (self-addressed 64-token FP8 DSA indexer), `moe.py` (Shortcut-Latent-MoE + SM12x BF16->FP32 Tensor Core `GateLinear`), `wide_residual.py` & `all_reduce_wide_residual.py` (SM121 CUDA dispatch + SparkNet one-shot AR), `mtp.py` (`MistralLarge5MTP` with `SPARK_M5_MTP_NORM_MODE=1` and streaming `204 MiB`/rank MXFP4 draft `lm_head`), `sm121_ops.py` |
| `overlay/vllm/model_executor/kernels/linear/mxfp8/flashinfer.py` & `models/config.py` | Unlocks FlashInfer `backend="auto"` (`B12xMxfp8GemmRunner`) + persistent multi-rank `enable_flashinfer_autotune=True` on SM12x (`4.29×` faster MXFP8 GEMMs: `189 TFLOPS` vs `40 TFLOPS`) |
| `overlay/vllm/v1/worker/gpu/spec_decode/mtp/speculator.py` | `MTPSpeculator` with `TP=1`/`TP=2` block-reduced greedy drafting (16-byte TP all-gather at `TP >= 2`), zero-memory exact BF16 candidate rescoring (`_vp_bf16_rescore_kernel`), fused `NEURAL_K=5` (`1 + 4`) decode CUDA graph (`_generate_fused_drafts`), and 2-anchor post-neural suffix-copy tail extension (`_mtp_tail_copy_extend_kernel`, `min_match=4`, `fallback_anchor=2`) |
| `overlay/vllm/v1/worker/gpu/model_runner.py` & `config/speculative.py` | Vocabulary-shard lossless block verification (`KL = 0.00000`), `CopyDrafter` integration (`min_match=8, max_drafts=31, initial_drafts=8`), active copy-streak 1-step MTP prefill fast-path, and `speculator.bind_req_states` |
| `overlay/vllm/distributed/device_communicators/cuda_communicator.py` | Bridges `sparknet` v0.9.4 `SparknetOneShotAllReduce` over dual ConnectX-7 RoCEv2 (`rocep1s0f0,roceP2p1s0f0`, GID 3) |
| `overlay/vllm/parser/mistral.py` & `tokenizers/mistral.py` | Reference-pinned process-wide caching of `MistralParser._build_drop_info(262144)` (`-245 ms` short-prompt TTFT) and Tekken v15 / Pixtral multimodal tokenizer hooks |
