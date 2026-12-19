# spark-m5nano

Standalone vLLM + native SM121 CUDA runtime for serving **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (Mistral 5 Nano: 95.2B total / 6.7B active) at `TP=2` on two **NVIDIA DGX Spark (`GB10`, `SM121` / ARM64)** nodes connected over direct dual-port 200GbE ConnectX-7 RoCEv2.

## Highlights

- **vLLM V1 + Native SM121 (`sm_121a`) CUDA Custom Ops + SparkNet `v0.9.4`**:
  - Built atop the verified DGX Spark GB10 base image (`spark-ernie55:8f3312602`: CUDA `13.5.37` SBSA, patched `sm_121` NCCL `2.30.7`, TileLang `0.1.15`)
  - [Chris Owen's `dgx-spark-networking` (`sparknet`) `v0.9.4`](https://github.com/christopherowen/dgx-spark-networking) (`6838c9b796f3`, RoCE ABI v10) one-shot RoCEv2 decode collectives over dual ConnectX-7 (`rocep1s0f0,roceP2p1s0f0`, GID 3) with automatic `VLLM_HOST_IP` ZMQ control-plane isolation
  - `mistral-common 2.0.0rc1` (Tekken v15 `262,144` vocab, Pixtral multimodal vision, `--reasoning-parser mistral`, `--tool-call-parser mistral`) with process-cached `_build_drop_info` (`-245 ms` short-prompt TTFT: `330 -> 71–88 ms`)
  - AOT-compiled SM121 native CUDA custom ops (`csrc/m5nano_sm121_ops.cu` -> `m5nano_sm121_ops.so`) + Mistral Large 5 vLLM Python overlay (`overlay/vllm/`, rev `8f3312602-m5nano`)
- **Mistral 5 Nano GB10 (`SM121`) Kernel & Speculative Decoding Suite**:
  - **SM121 FlashInfer `B12x` MXFP8 Linear + Multi-Rank Autotuning**: unlocks `mm_mxfp8(..., backend="auto")` (`B12xMxfp8GemmRunner`) and persistent `enable_flashinfer_autotune=True` on SM12x, lifting `88` MXFP8 GEMMs from `19–40` to **`174–189 TFLOPS`** (`8K`: `266.9 -> 62.2 ms`, **`4.29×` faster**; decode: `-4.0 ms`/step)
  - **SM121 Block-Scaled `MXFP4 × MXFP8` Shortcut-Latent-MoE (`moe_mxfp4_forward`)**: hardware `mma.sync.aligned.m16n8k32...kind::mxf8f6f4.block_scale` with CuTe 6D `UE8M0` scale loads, non-gated `clamped_relu2(16.0)`, `<16U, true>` decode multi-pass, `<128U, 2U, 4U, 4U>` (`BM=128, BN=128, BK=128`) CSR prefill with `s_a[kTileM][144]` bank-conflict-free SMEM and A+B double-buffer prefetch, plus checkpoint-native BF16->FP32 Tensor Core `GateLinear` (`81.1 -> 9.95 ms` @ 8K, `146.6 -> 19.35 ms` @ 16K)
  - **Register-Resident Gated DeltaProduct (`cake_gdp_mtp` & `gdp_prefill_in_pool`), Direct-FP8 Sparse-MQA & Native `WideResidual` CUDA**: single-launch `J = 3` Householder recurrent GDP decode/verify, 96-CTA 16-token SMEM-batched GDP prefill with packed 16-token prefix snapshots, direct-FP8 `fp8_ds_mla` Sparse-MQA + 64-token self-addressed FP8 lightning indexer (`topk=2048`), 0-spill 384-thread `wide_write_read_rmsnorm_mxfp8` (`1.59×` faster decode), and event-fenced side-stream `PyNCCL` prefill communication overlap
  - **100% Lossless Vocab-Shard Block Verification (`KL = 0.00000`) + Zero-Memory BF16 Draft Rescoring + Hybrid Tail-Copy / CopyDrafter**: untouched BF16 target `lm_head` verified from TP shards via 16-byte TileLang Sun et al. block verification (`rejection_sample_method="block"`, `DEAD_ROWS_TAU=0`), stream-quantized SM121 MXFP4 MTP draft `lm_head` (`204 MiB`/rank) with zero-memory exact BF16 rescoring of `256` block-winners/shard (`69.5% -> 95.5%–99.8%` top-1 parity, `d_0 = 87.3%` live code acceptance), 1-graph fused `NEURAL_K=5` MTP decode, 2-anchor post-neural suffix-copy tail extension up to `SPEC_K=15`, and `CopyDrafter` (`max_drafts=31`, **`572.8–649.2 tok/s`** on `decode-code-edit`)

## Verified TP2 Benchmarks (2× DGX Spark GB10 `SM121`)

Measured on `spark-m5nano:8f3312602-m5nano` via [`tools/bench_m5nano.py`](tools/bench_m5nano.py) (`MAX_MODEL_LEN=131072`, `MAX_NUM_BATCHED_TOKENS=16896`, `GPU_MEM_UTIL=0.72`, `--kv-cache-dtype fp8_ds_mla`, `46` compact FULL target CUDA graphs). Full details are recorded in [`docs/sessions/2026-12-19-m5nano-tp2-bringup-and-sm121-tuning.md`](docs/sessions/2026-12-19-m5nano-tp2-bringup-and-sm121-tuning.md).

### 1. Target Single-Step Decode Latency (`NO_SPEC=1`, Pure `M=1` Roofline)

| Workload (`NO_SPEC=1`) | Output Tokens | TTFT | Decode Throughput | Single-Step Latency (ITL) | Speedup vs Initial (`54.8 ms`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`decode-code T=0`** | `256` | `84 ms` | **`38.5 tok/s`** | **`26.0 ms/step`** | **`2.11×` (`-28.8 ms`)** |
| **`decode-code-edit T=0`** | `512` | `269 ms` | **`38.6 tok/s`** | **`25.9 ms/step`** | **`2.12×` (`-28.9 ms`)** |
| **`decode-ko T=0`** | `256` | `113 ms` | **`38.6 tok/s`** | **`25.9 ms/step`** | **`2.12×` (`-28.9 ms`)** |
| **`decode-en T=0`** | `256` | `77 ms` | **`38.5 tok/s`** | **`26.0 ms/step`** | **`2.11×` (`-28.8 ms`)** |

### 2. Speculative Decode Throughput (`SPEC_K=15`, `NEURAL_K=5` MTP + BF16 Rescore + Tail-Copy + CopyDrafter)

| Workload | Prompt / Output Tokens | TTFT | Decode Throughput | Mean Acceptance (`acc`) | Mean Verify Step (ITL) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`decode-code-edit T=0`** | `1,059` / `512` | `222 ms` | **`572.8 – 649.2 tok/s`** | `21.50 – 23.45 tok/step` (`91.6–93.0%`) | **`35.8 – 37.2 ms`** |
| **`decode-code T=0`** (greenfield) | `50` / `512` | `88 ms` | **`81.1 tok/s`** | `3.17 tok/step` (`d_0 = 87.3%`) | **`39.2 ms`** |
| **`reasoning-low T=0`** | `35` / `100` (`rt=48`) | `115 ms` | **`83.7 tok/s`** | `3.23 tok/step` (`34.3%`) | **`38.1 ms`** |
| **`tool-calling T=0`** | `117` / `20` | — | **`117.9 – 183.5 tok/s`** | `4.00 – 5.25 tok/step` (`65.2%`) | **`27.2 – 32.2 ms`** |
| **`decode-ko T=0 / T=0.6`** | `65` / `512` | `83 / 86 ms` | **`46.8 / 46.6 tok/s`** | `1.77 / 1.76 tok/step` | **`37.8 ms`** |
| **`decode-en T=0`** | `36` / `452` | `71 ms` | **`45.6 tok/s`** | `1.73 tok/step` | **`37.9 ms`** |
| **`pixtral-vision T=0`** | `46` / `12` | `138 ms` | `28.9 tok/s` (`PASS`) | `2.40 tok/step` | `76.0 ms` |

### 3. Prefill Throughput (`max_tokens=1`, Uncalibrated `prompt_tokens / TTFT`, `131,072` Context)

| Context | Prompt Tokens | Cached Hit | Cold TTFT / Throughput | Warm Replay TTFT / Throughput |
| --- | ---: | ---: | ---: | ---: |
| **`1K`** | `1,102` | `0` | `0.187 s` / **`5,888.1 tok/s`** | — |
| **`4K`** | `4,218` | `2,688` | `0.703 s` / **`6,004.2 tok/s`** | `0.311 s` / **`13,558.8 tok/s`** |
| **`8K`** | `8,398` | `6,720` | `1.409 s` / **`5,959.2 tok/s`** | `0.344 s` / **`24,403.2 tok/s`** |
| **`16K`** | `16,188` | `14,784` | `2.828 s` / **`5,723.8 tok/s`** | `0.307 s` / **`52,667.5 tok/s`** |

### 4. Memory, UMA Stability & Lossless Integrity

| Metric | Measured Result |
| --- | --- |
| **KV Cache Pool (`131,072` max context, `GPU_MEM_UTIL=0.72`)** | **`3,254,168` tokens** (`51.64 GiB` `fp8_ds_mla` + self-addressed FP8 indexer + FP32 GDP recurrent pool = **`24.83×` concurrency at 128K**) |
| **Steady-State UMA Headroom (`steady memguard=active`, `3 GiB` floor)** | **`28.6 – 30.0 GiB` (`head`)** / **`31.0 – 31.7 GiB` (`worker`)** free `MemAvailable`, `0` OOMs across single-pass 16K prefills |
| **Lossless Target Distribution (`KL = 0.00000`)** | Untouched BF16 target `lm_head`, BF16 GDP + FP32 `ssm_state`, BF16 latent-MoE `down/up`, Sun et al. `rejection_sample_method="block"` (`DEAD_ROWS_TAU=0`), `676` consecutive char exact prefix match vs `NO_SPEC=1` |
| **Multimodal, Reasoning & Tool Calling** | Pixtral vision PNG (`checkerboard red/blue` `PASS`), `--reasoning-parser mistral` (`none`/`low` `PASS`), `--tool-call-parser mistral` (`PASS`) |

## Quickstart

### Prerequisites (Both DGX Spark Nodes)

1. **Base runtime image `spark-ernie55:8f3312602`** built or loaded on both nodes (provides CUDA `13.5.37` SBSA, `sm_121` vLLM C++ extensions, patched NCCL `2.30.7`, and TileLang `0.1.15`).
2. **UEFI Display Reserved Memory = `0.5 GB`** (`MemTotal ~123.18 GiB`) and headless UMA host tuning via [`scripts/host-prep.sh`](scripts/host-prep.sh):
   ```bash
   ssh spark-head 'bash -s check' < scripts/host-prep.sh
   ssh spark-head 'sudo bash -s apply' < scripts/host-prep.sh
   ssh spark-worker 'sudo bash -s apply' < scripts/host-prep.sh
   ```
3. **Direct ConnectX-7 200GbE RoCEv2 cable** between `spark-head` and `spark-worker` (`kho=off` kernel boot parameter on DGX OS `7.0+`).
4. **Model checkpoint (`58.94 GiB`)** placed at the same local NVMe path on both nodes:
   ```bash
   huggingface-cli download mistralai/NemoChonk-Nano-95B-A7B-Preview \
     --local-dir "$HOME/models/NemoChonk-Nano-95B-A7B-Preview"
   ```

### 1. Configure `.env.local` and Build

```bash
cp .env.local.example .env.local   # fill in HEAD, WORKER, MASTER (CX7 IP), API_HOST, and MODEL
./scripts/build.sh spark-head --sync-to spark-worker
```

> **Tip**: `COPY overlay/vllm/` is placed at the end of [`Dockerfile`](Dockerfile), so Python-only overlay edits rebuild on both nodes in ~7 seconds.

### 2. Serve Mistral 5 Nano at `TP=2`

```bash
./scripts/tp2.sh up
./scripts/tp2.sh status
./scripts/tp2.sh logs head
```

Stop the cluster and disarm `memguard`:

```bash
./scripts/tp2.sh down
```

### 3. Benchmark & Verify

```bash
python3 tools/bench_m5nano.py --suite all
```

## Key Environment Knobs ([`scripts/tp2.sh`](scripts/tp2.sh))

| Variable | Default | Description |
| --- | --- | --- |
| `GPU_MEM_UTIL` | `0.72` | Reserves `51.64 GiB` (`3.25M` KV tokens) while keeping `~30 GiB` UMA free for single-pass `16K` dual-stream prefills |
| `SPEC_K` | `15` | Total speculative verification width (`1 + 15 = 16` rows = 1 exact SM121 `m16` Tensor Core tile) |
| `SPARK_M5_MTP_NEURAL_STEPS` | `5` | Neural `mtp_layers.0` steps (`1` prefill + `4` fused-graph `M=1` decodes) before zero-cost suffix-copy tail extension |
| `SPARK_M5_MTP_NORM_MODE` | `1` | Applies `mtp_norm` before `d -> d + 1` recurrent handoff, matching post-`trunk.norm` `d = 0` training statistics |
| `SPARK_M5_VP_BF16_RESCORE` | `1` | Rescores `256` MXFP4 draft `lm_head` block-winners/shard against target's BF16 `lm_head.weight` (`0` extra MiB) |
| `SPARK_M5_TAIL_EXT` | `1` | Enables 2-anchor post-neural suffix-copy tail extension (`SPARK_M5_TAIL_EXT_MIN_MATCH=4`) |
| `SPARK_M5_COPY_MIN_MATCH` | `8` | Pre-step `CopyDrafter` minimum suffix match (`max_drafts=31`, `initial_drafts=8`) |
| `NO_SPEC` | `0` | Set `NO_SPEC=1` to run target-only `M=1` decoding (`25.9 ms/step`) for lossless parity verification |

## Repository Layout

- [`Dockerfile`](Dockerfile): Multi-stage build compiling `dgx-spark-networking` `v0.9.4`, `mistral-common 2.0.0rc1`, `csrc/m5nano_sm121_ops.cu`, and `overlay/vllm/`
- [`csrc/`](csrc/): Native SM121 (`sm_121a`) C++/CUDA custom operators (`moe_mxfp4_forward`, `cake_gdp_mtp`, `gdp_prefill_in_pool`, `mxfp4_linear`, `wide_write_read_rmsnorm_mxfp8`)
- [`overlay/vllm/`](overlay/vllm/): Mistral Large 5 model package, SM12x FlashInfer `B12x/auto` MXFP8 dispatch, `MTPSpeculator` BF16 rescoring & tail-copy extension, and `SparknetOneShotAllReduce`
- [`scripts/`](scripts/): `build.sh`, `tp2.sh`, `dev-sync.sh`, `host-prep.sh`, `memguard.sh`, `memguard-start.sh`
- [`tools/bench_m5nano.py`](tools/bench_m5nano.py): Streaming SSE + `/metrics` benchmark and `T=0` parity suite
- [`docs/`](docs/): Engine development log ([`README.md`](docs/README.md), [`model.md`](docs/model.md), [`kernel-map.md`](docs/kernel-map.md), [`overlay.md`](docs/overlay.md), [`rejected.md`](docs/rejected.md), [`sessions/`](docs/sessions/))

## License

Apache License 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
