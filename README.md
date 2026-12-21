# spark-m5nano

Standalone vLLM + native SM121 CUDA runtime for serving **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (Mistral 5 Nano: 95.2B total / 6.7B active) at TP2 (with single-node TP1 support) on two **NVIDIA DGX Spark (`GB10`, `SM121` / ARM64)** nodes connected over direct dual-port 200GbE ConnectX-7 RoCEv2.

## Highlights

- **vLLM V1 + Native SM121 (`sm_121a`) CUDA Custom Ops + SparkNet `v0.9.4`**:
  - Built atop the verified DGX Spark GB10 base image (`spark-ernie55:8f3312602`: CUDA `13.5.37` SBSA, patched `sm_121` NCCL `2.30.7`, TileLang `0.1.15`)
  - [Chris Owen's `dgx-spark-networking` (`sparknet`) `v0.9.4`](https://github.com/christopherowen/dgx-spark-networking) (`6838c9b796f3`, RoCE ABI v10) one-shot RoCEv2 decode collectives over dual ConnectX-7 (`rocep1s0f0,roceP2p1s0f0`, GID 3) with automatic `VLLM_HOST_IP` ZMQ control-plane isolation
  - `mistral-common 2.0.0rc1` (Tekken v15 `262,144` vocab, Pixtral multimodal vision, `--reasoning-parser mistral`, `--tool-call-parser mistral`) with reference-safe process-cached `_build_drop_info` (`-245 ms` short-prompt TTFT: `330 -> 71–88 ms`)
  - AOT-compiled SM121 native CUDA custom ops (`csrc/m5nano_sm121_ops.cu` -> `m5nano_sm121_ops.so`) + Mistral Large 5 vLLM Python overlay (`overlay/vllm/`, rev `8f3312602-m5nano`)
- **Mistral 5 Nano GB10 (`SM121`) Optimizations**:
  - **SM121 FlashInfer `B12x` MXFP8 Linear + Multi-Rank Autotuning**: unlocks `mm_mxfp8(..., backend="auto")` (`B12xMxfp8GemmRunner`) and persistent `enable_flashinfer_autotune=True` on SM12x, lifting `88` MXFP8 GEMMs from `19–40` to **`174–189 TFLOPS`** (`8K`: `266.9 -> 62.2 ms`, **`4.29×` faster**; decode: `-4.0 ms`/step)
  - **SM121 Block-Scaled `MXFP4 × MXFP8` Shortcut-Latent-MoE (`moe_mxfp4_forward`)**: hardware `mma.sync.aligned.m16n8k32...kind::mxf8f6f4.block_scale` with CuTe 6D `UE8M0` scale loads, non-gated `clamped_relu2(16.0)`, `<16U, true>` decode multi-pass, `<128U, 2U, 4U, 4U>` (`BM=128, BN=128, BK=128`) CSR prefill with `s_a[kTileM][144]` bank-conflict-free SMEM and A+B double-buffer prefetch, plus checkpoint-native BF16->FP32 Tensor Core `GateLinear` (`81.1 -> 9.95 ms` @ 8K, `146.6 -> 19.35 ms` @ 16K)
  - **Register-Resident Gated DeltaProduct (`cake_gdp_mtp` & `gdp_prefill_in_pool`), Direct-FP8 Sparse-MQA & Native `WideResidual` CUDA**: single-launch `J = 3` Householder recurrent GDP decode/verify, 96-CTA 16-token SMEM-batched GDP prefill with packed 16-token prefix snapshots, direct-FP8 `fp8_ds_mla` Sparse-MQA + 64-token self-addressed FP8 lightning indexer (`topk=2048`), 0-spill 384-thread `wide_write_read_rmsnorm_mxfp8` (`1.59×` faster decode), and event-fenced side-stream `PyNCCL` prefill communication overlap
  - **100% Lossless Vocab-Shard Block Verification (`KL = 0.00000`) + Zero-Memory BF16 Draft Rescoring (`TP=1 & TP=2`) + Hybrid Tail-Copy / CopyDrafter**: untouched BF16 target `lm_head` verified from TP shards via 16-byte TileLang Sun et al. block verification (`rejection_sample_method="block"`, `DEAD_ROWS_TAU=0`), stream-quantized SM121 MXFP4 MTP draft `lm_head` (`204 MiB`/rank at TP2) with zero-memory exact BF16 rescoring of `_VP_BLOCK=512` winners (`69.5% -> 95.5%–99.8%` top-1 parity, `d_0 = 87.3%` live code acceptance), 1-graph fused `NEURAL_K=5` MTP decode (`SPARK_M5_MTP_NORM_MODE=1`), 2-anchor post-neural suffix-copy tail extension up to `SPEC_K=15`, and `CopyDrafter` (`min_match=8`, `max_drafts=31`, **`572.8–649.2 tok/s`** on `decode-code-edit`)

## Verified TP2 Benchmarks (2× DGX Spark GB10)

Standard benchmark protocol and criteria follow `spark-ernie55` (`tools/bench_sparkdash_protocol.py`, `tools/bench_m5nano.py`, and `tools/quality_gate.py`: clean reboot, clocks unlocked at GPU `3,003 MHz` and CPU big cores `3.9 GHz` `performance` governor, thermally gated `GPU <= 60°C, CPU <= 70°C`) using `scripts/tp2.sh` defaults (`--tokenizer-mode mistral --config-format mistral --load-format mistral --kv-cache-dtype fp8_ds_mla --max-model-len 131072 --max-num-batched-tokens 16896 --max-num-seqs 8 --gpu-memory-utilization 0.72 --speculative-config '{"method":"mtp","num_speculative_tokens":15,"draft_sample_method":"greedy","rejection_sample_method":"block","enable_adaptive_verification":true,"adaptive_verification_row_cost":0.0005,"adaptive_verification_single_req_row_cost_scale":0.15}'`, `46` compact FULL target CUDA graphs). Single-stream and cold/warm prefill figures below were measured on **`8f3312602-m5nano` (`2026-12-19`, `GPU_MEM_UTIL=0.72`)**; run `tools/bench_sparkdash_protocol.py --mode all --markdown` to populate the multi-concurrency `C=1..8` and `32K..128K` `sparkDash` cells.

### Prefill Throughput (`sparkDash PrefillBench`, uncalibrated `prompt_tokens / TTFT`, `8f3312602-m5nano`, `128K` context)

| Context | Prompt Tokens | Median TTFT | Prefill Throughput (Raw / Calibrated) | Wave 1 Base / Warm Prefix Replay | Repeats |
| --- | ---: | ---: | ---: | ---: | :---: |
| **1K** | `1,102` | `0.187 s` | **`5,888.1`** / `— tok/s` | cold single-pass (`hit=0`) | 1 |
| **4K** | `4,218` | `0.703 s` | **`6,004.2`** / `— tok/s` | `5,430.7 tok/s` (`+10.56%`) · warm **`13,558.8 tok/s`** (`0.311 s`, `hit=2,688`) | 3 |
| **8K** | `8,398` | `1.409 s` | **`5,959.2`** / `— tok/s` | `4,910.4 tok/s` (`+21.36%`) · warm **`24,403.2 tok/s`** (`0.344 s`, `hit=6,720`) | 3 |
| **16K** | `16,188` | `2.828 s` | **`5,723.8`** / `— tok/s` | `4,724.6 tok/s` (`+21.15%`) · warm **`52,667.5 tok/s`** (`0.307 s`, `hit=14,784`) | 3 |
| **32K** | — | — | `pending sparkDash --sizes 32768` | — | 3 |
| **64K** | — | — | `pending sparkDash --sizes 65536` | — | 2 |
| **128K** | — | — | `pending sparkDash --sizes 131072` | — | 2 |

### Decode Throughput (`sparkDash DecodeBench`, `maxTokens=2048`, `thinking=false`, `T=1.0`, `top_p=0.95`, `C=1/2 n=10/5 avg · C=4/8 n=3`, MTP `k=15` / `neural=5`, `128K` context)

| Prompt Type | `C=1` | `C=2` (per-stream / agg) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` TTFT (`p50`/`p95`) · ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1->200`) | `pending sparkDash` | `pending sparkDash` | `pending sparkDash` | `pending sparkDash` | `pending sparkDash` |
| **`code`** (`T=0 C=1`: **`81.1 tok/s`**) | `pending sparkDash` | `pending sparkDash` | `pending sparkDash` | `pending sparkDash` | `TTFT 88.0 ms` · `ITL 39.2 ms` (`T=0`) |
| **`prose`** (`T=0/0.6 C=1`: **`46.8 / 46.6 tok/s`**) | `pending sparkDash` | `pending sparkDash` | `pending sparkDash` | `pending sparkDash` | `TTFT 83.0 ms` · `ITL 37.8 ms` (`T=0`) |

> *ITL = inter-chunk SSE verify-step latency under MTP speculative decoding (`SPEC_K=15`, `NEURAL_K=5`, `SPARK_M5_MTP_NORM_MODE=1`, `SPARK_M5_VP_BF16_RESCORE=1`, `CopyDrafter max_drafts=31`). Run `python3 tools/bench_sparkdash_protocol.py --mode all --cool-nodes spark-head,spark-worker --markdown --out sparkdash.json` to emit the calibrated `4K..128K` `PrefillBench` and `T=1.0, top_p=0.95` `C=1..8` `DecodeBench` Markdown rows verbatim.*

### Memory & Integrity Verification

| Metric | Result |
| --- | --- |
| KV Cache Pool (`128K` default, `GPU_MEM_UTIL=0.72`, `8f3312602-m5nano`) | **`3,254,168` tokens** (`51.64 GiB` `fp8_ds_mla` + self-addressed FP8 DSA indexer + FP32 GDP recurrent state pool = **`24.83×`** @ `131,072`; `head` steady **`28.6–30.0 GiB`**, `worker` steady **`31.0–31.7 GiB`**, `0` OOMs across single-pass `16K` dual-stream prefills, `memguard=active`) |
| `quality_gate` & Lossless Block Verification (`KL = 0.00000`) | Untouched BF16 target `lm_head`, BF16 GDP + FP32 `ssm_state`, BF16 latent-MoE `down_proj`/`up_proj`, 16B TileLang vocab-shard Sun et al. `rejection_sample_method="block"` (`DEAD_ROWS_TAU=0`): **`676` consecutive char exact `T=0` prefix match** vs `NO_SPEC=1` (`tools/quality_gate.py` `10`-prompt logprob/KL suite included) |
| Target Single-Step Roofline (`NO_SPEC=1`, `M=1`, `8f3312602-m5nano`) | **`38.5–38.6 tok/s`** (**`25.9–26.0 ms/step`**, **`2.12×` faster** / `-28.9 ms` vs initial `54.8 ms` across `decode-code`, `decode-code-edit`, `decode-ko`, and `decode-en`) |
| CopyDrafter `max_drafts=31` + 2-Anchor Tail-Copy (`8f3312602-m5nano`) | `decode-code-edit C=1 T=0`: **`572.8–649.2 tok/s`** (`acc = 21.50–23.45 tok/step`, `91.6–93.0%`, `step = 35.8–37.2 ms`, `TTFT 222 ms`) |
| Single-Stream `bench_m5nano.py` Suite (`8f3312602-m5nano`) | `decode-code T=0`: **`81.1 tok/s`** (`acc 3.17`, `d_0 = 87.3%`, `39.2 ms`) · `reasoning-low T=0`: **`83.7 tok/s`** (`acc 3.23`, `38.1 ms`) · `tool-calling T=0`: **`117.9–183.5 tok/s`** (`acc 4.00–5.25`) · `decode-ko T=0 / T=0.6`: **`46.8 / 46.6 tok/s`** (`acc 1.77 / 1.76`, `37.8 ms`) · `decode-en T=0`: **`45.6 tok/s`** (`acc 1.73`, `37.9 ms`) · `pixtral-vision T=0`: **`28.9 tok/s`** (`TTFT 138 ms`, `PASS`) |

## Quickstart

### Prerequisites (Both DGX Spark Nodes)

1. **Base runtime image `spark-ernie55:8f3312602`** built or loaded on both nodes (provides CUDA `13.5.37` SBSA, `sm_121` vLLM C++ extensions, patched NCCL `2.30.7`, and TileLang `0.1.15`).
2. **UEFI Display Reserved Memory = `0.5 GB`** (`MemTotal ~123.18 GiB`) and headless UMA host tuning via [`scripts/host-prep.sh`](scripts/host-prep.sh):
   ```bash
   ssh spark-head 'bash -s check' < scripts/host-prep.sh
   ssh spark-head 'sudo bash -s apply' < scripts/host-prep.sh
   ssh spark-worker 'sudo bash -s apply' < scripts/host-prep.sh
   ```
3. **Direct ConnectX-7 200GbE RoCEv2 link** between `spark-head` and `spark-worker` (`kho=off` kernel boot parameter on DGX OS `7.0+`).

### 1. Download the model checkpoint (both nodes)

```bash
huggingface-cli download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir "$HOME/models/NemoChonk-Nano-95B-A7B-Preview"
```

### 2. Configure `.env.local` and build the image

```bash
cp .env.local.example .env.local   # fill in HEAD, WORKER, MASTER (CX7 IP), API_HOST, and MODEL
./scripts/build.sh spark-head --sync-to spark-worker
```

> **Tip**: Because `COPY overlay/vllm/` is placed at the end of [`Dockerfile`](Dockerfile), rebuilding after Python-only changes reuses all C++/CUDA builder layers and completes in ~7 seconds.

### 3. Reboot both nodes (recommended before benchmarking)

```bash
ssh spark-head 'sudo systemctl reboot' && ssh spark-worker 'sudo systemctl reboot'
```

### 4. Serve Mistral 5 Nano at TP2

```bash
./scripts/tp2.sh up
./scripts/tp2.sh status
./scripts/tp2.sh logs head
```

To disable speculative decoding (`M=1` target-only verification mode), run `NO_SPEC=1 ./scripts/tp2.sh up`. Stop the cluster and disarm `memguard` via `./scripts/tp2.sh down`.

### 5. Verify & Benchmark (`spark-ernie55` protocol)

```bash
python3 tools/bench_sparkdash_protocol.py --url http://<api-host>:8000 --mode all --cool-nodes spark-head,spark-worker --markdown --out sparkdash.json
python3 tools/bench_m5nano.py --url http://<api-host>:8000 --cool-nodes spark-head,spark-worker
python3 tools/quality_gate.py collect --url http://<api-host>:8000 --max-tokens 256 --cool-nodes spark-head,spark-worker --out run.json
```

## Key Environment Knobs ([`scripts/tp2.sh`](scripts/tp2.sh))

| Variable | Default | Description |
| --- | --- | --- |
| `GPU_MEM_UTIL` | `0.72` | Reserves `51.64 GiB` (`3.25M` KV tokens) while keeping `~30 GiB` UMA free for single-pass `16K` dual-stream prefills |
| `SPEC_K` | `15` | Total speculative verification width (`1 + 15 = 16` rows = 1 exact SM121 `m16` Tensor Core tile) |
| `SPARK_M5_MTP_NEURAL_STEPS` | `5` | Neural `mtp_layers.0` steps (`1` prefill + `4` fused-graph `M=1` decodes) before suffix-copy tail extension |
| `SPARK_M5_MTP_NORM_MODE` | `1` | Applies `mtp_norm` before `d -> d + 1` recurrent handoff, matching post-`trunk.norm` `d = 0` training statistics |
| `SPARK_M5_VP_BF16_RESCORE` | `1` | Rescores `_VP_BLOCK=512` MXFP4 draft `lm_head` block-winners against target's BF16 `lm_head.weight` (`0` extra MiB, active at `TP=1` & `TP=2`) |
| `SPARK_M5_TAIL_EXT` | `1` | Enables 2-anchor post-neural suffix-copy tail extension (`SPARK_M5_TAIL_EXT_MIN_MATCH=4`, `SPARK_M5_TAIL_EXT_FALLBACK_ANCHOR=2`) |
| `SPARK_M5_COPY_MIN_MATCH` | `8` | Pre-step `CopyDrafter` minimum suffix match (`max_drafts=31`, `initial_drafts=8`) |
| `NO_SPEC` | `0` | Set `NO_SPEC=1` to run target-only `M=1` decoding (`25.9 ms/step`) for lossless parity verification |

## Repository Layout

```text
spark-m5nano/
├── Dockerfile              # Multi-stage build atop spark-ernie55:8f3312602 (sparknet v0.9.4 + mistral-common 2.0.0rc1 + SM121 ops)
├── LICENSE                 # Apache-2.0 (upstream / third-party code)
├── LICENSE-MITNC-1.0       # MIT + NO CLAUDE License (first-party code, kernels, scripts, tools, docs)
├── NOTICE                  # Upstream attributions & licensing scope
├── csrc/                   # Native SM121 (sm_121a) C++/CUDA custom ops (m5nano_sm121_ops.cu)
├── overlay/                # vLLM Python overlay (Mistral Large 5 model, B12x MXFP8, MTPSpeculator BF16 rescore & tail-copy)
├── scripts/                # build.sh, tp2.sh, tp1.sh, dev-sync.sh, host-prep.sh, memguard.sh, memguard-start.sh
├── tools/                  # bench_sparkdash_protocol.py, bench_m5nano.py, quality_gate.py, verify_wave*_gpu_parity.py
└── docs/                   # Engine development log (README.md, model.md, kernel-map.md, overlay.md, rejected.md, sessions/)
```

## License & Attribution

This repository uses a mixed licensing structure to respect upstream licenses:

- **First-party code, SM121 kernels, scripts, tools, and documentation** (marked with `SPDX-License-Identifier: LicenseRef-MITNC-1.0`) are licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE-MITNC-1.0) -- a source-available license that grants MIT-style permissions to everyone except Anthropic, PBC and its affiliates/models. Using the Claude Code CLI solely as a local harness with non-Anthropic third-party or self-hosted models (without sending the code to Anthropic APIs/servers) is explicitly permitted.
- **Third-party / upstream code, packaging recipes, and patches** (`Dockerfile`, `overlay/vllm/` upstream base & modifications, `patches/sparknet-v0.9.4-multicta.patch`) remain under their original licenses ([Apache License 2.0](LICENSE), MIT, BSD-3-Clause).

See [NOTICE](NOTICE) for full upstream attributions (`lastingchild/spark-ernie55`, `christopherowen/spark-ds41f`, `christopherowen/dgx-spark-networking`, `vllm-project/vllm`, `mistralai/NemoChonk-Nano-95B-A7B-Preview`, `flashinfer-ai/flashinfer`) and licensing scope details.
