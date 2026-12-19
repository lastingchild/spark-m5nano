# NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano) Model Facts

Based on consolidated checkpoint inspection (2026-12-18). Upstream weights = `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`58.94 GiB` consolidated safetensors) · vLLM model family = `MistralLarge5ForConditionalGeneration` / `MistralLarge5ForCausalLM` + `MistralLarge5MTP`.

## Layer Structure

- **95.2B total / 6.7B active parameters** (`hidden_size = 3072`, `intermediate_size = 12288`, Tekken v15 `vocab_size = 262,144`).
- **72 Megatron sublayers fused into 40 hybrid decoder blocks** (`32` Gated DeltaProduct linear-attention blocks + `8` DSA Sparse-MQA blocks; `4` dense FFN blocks + `28` Shortcut-Latent-MoE blocks + mixer-only sublayers):
  - **Gated DeltaProduct (`GDP`, 32 blocks)** — `num_heads = 24` (`12`/rank at TP2), `qk_dim = 128`, `v_dim = 64`, `num_householder = 3` (`J = 3` rank-1 Householder updates per token), causal depthwise `conv1d`, served in lossless **BF16** (`ssm_state` in **FP32** `[pool, 12, 64, 128]` with 16-token packed prefix-cache boundary snapshots).
  - **DSA Sparse-MQA (`8` blocks)** — `16` query heads (`8`/rank at TP2), `1` MQA KV head (`head_dim = 256`, NoPE), `fp8_ds_mla` (`528 B/row`) KV cache, paired with a self-addressed 4-head FP8 lightning indexer (padded to 32 heads for SM12x `fp8_mqa_logits`, `index_topk = 2048`, 64-token pages).
  - **Shortcut-Latent-MoE (`28` blocks)** — `3072 -> 768` (`routed_expert_down_proj` BF16) -> `512` routed experts (`top_k = 10`, `I = 4096 -> 2048`/rank at TP2, non-gated `clamped_relu2(16.0)`, `scoring_func = "sigmoid"`, `router_bias_space = "score"`, `routed_scaling_factor = 3.16`) -> `RMSNorm(768)` -> `768 -> 3072` (`routed_expert_up_proj` BF16), in parallel with `1` shared expert (`3072 -> 4096 -> 3072`, MXFP8) and a direct wide-residual shortcut readout.
  - **Dense Clamped-ReLU² FFN (`4` blocks)** — `3072 -> 12288 -> 3072` (`6144`/rank at TP2, MXFP8, non-gated `clamped_relu2(16.0)`).
  - **3-Stream Wide Residual (`num_residual_streams = 3`, `max_forget = 0.1`)** — width `3 × 3072 = 9216` BF16 streams with learned `read_logit`, `write_logit`, and `retention_logit` vectors per sublayer.
- **Built-in 1-Layer Recurrent MTP (`mtp_layers.0`)** — `norm_strategy = "megatron"` (`mtp_norm_e`, `mtp_norm_h`, `mtp_linear [6144 -> 3072]`, 1 DSA Sparse-MQA + Shortcut-Latent-MoE block, `mtp_norm`), sharing target `tok_embeddings` (`[262144, 3072]` BF16). Because `d = 0` consumes post-`trunk.norm` target hidden states, `mtp_norm` is applied before each `d -> d + 1` recurrent handoff (`SPARK_M5_MTP_NORM_MODE=1`) to match `mtp_norm_h` input statistics.
- **Pixtral Vision Tower (`30` layers)** — multimodal vision encoder + `VisionLanguageAdapter` projector into `3072` model width.

## Weight Format

- **Routed MoE experts (`28 + 1` layers × `512` experts)** = packed **MXFP4** (`uint8` E2M1 nibbles + CuTe 6D swizzled `UE8M0` block-32 scales).
- **Dense projections & shared experts (`qkv_proj`, `o_proj`, `shared_experts`, dense `w1/w2`, `mtp_linear`)** = **MXFP8** (`float8_e4m3fn` + `F8_128x4` swizzled `UE8M0` block-32 scales).
- **GDP projections, latent MoE `down_proj`/`up_proj`, router `gate.weight` (`[512, 3072]`), embeddings, and target `output.weight` (`[262144, 3072]`)** = untouched **BF16** (`KL = 0.00000`).
- **MTP draft `lm_head`** = stream-quantized at load time into **SM121 MXFP4** (`204 MiB`/rank at TP2) with zero-memory exact **BF16 candidate rescoring** (`256` block-winners/rank at TP2, `512` at TP1, rescored against target's already-loaded BF16 `lm_head.weight`).
- **Resident weights per node at TP2**: `~30.5 GiB`/rank (`58.94 GiB` total checkpoint).

## Tokenizer, Reasoning & Tool Parsers

- `mistral-common 2.0.0rc1` Tekken v15 tokenizer (`--tokenizer-mode mistral --config-format mistral --load-format mistral`).
- Supports `--reasoning-parser mistral` (`reasoning_effort` = `"none"`, `"low"`, `"medium"`, `"high"`) and `--tool-call-parser mistral --enable-auto-tool-choice`.
- `MistralParser._build_drop_info(vocab_size)` is cached per process to eliminate `~245 ms` per-request Python rebuild overhead across the `262,144`-token vocabulary.
