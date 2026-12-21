# spark-m5nano

Standalone vLLM + native SM121 CUDA runtime for serving **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (Mistral 5 Nano: 95.2B total / 6.7B active) at TP2 (and single-node TP1) on **NVIDIA DGX Spark (`GB10`, `SM121` / ARM64)** nodes connected over direct dual-port 200GbE ConnectX-7 RoCEv2.

## Highlights

- **vLLM V1 + Native SM121 (`sm_121a`) CUDA Custom Ops + SparkNet `v0.9.4`**:
  - Built atop the verified DGX Spark GB10 base image (`spark-ernie55:8f3312602`: CUDA `13.5.37` SBSA, patched `sm_121` NCCL `2.30.7`, TileLang `0.1.15`)
  - [Chris Owen's `dgx-spark-networking` (`sparknet`) `v0.9.4`](https://github.com/christopherowen/dgx-spark-networking) (`6838c9b796f3`, RoCE ABI v10) one-shot RoCEv2 decode collectives over dual ConnectX-7 (`rocep1s0f0,roceP2p1s0f0`, GID 3) with split-phase multi-CTA (`SPARKNET_MULTI_CTA=1`) and automatic `VLLM_HOST_IP` ZMQ control-plane isolation
  - `mistral-common 2.0.0rc1` (Tekken v15 `262,144` vocab, Pixtral multimodal vision, `--reasoning-parser mistral`, `--tool-call-parser mistral`) with reference-safe process-cached `_build_drop_info` (`-245 ms` short-prompt TTFT)
  - AOT-compiled SM121 native CUDA custom ops (`csrc/m5nano_sm121_ops.cu` -> `m5nano_sm121_ops.so`: **`175` kernels, `max_reg=132`, `STACK=0, LOCAL=0`**) + Mistral Large 5 vLLM Python overlay (`overlay/vllm/`, rev `8f3312602-m5nano`)
- **Mistral 5 Nano GB10 (`SM121`) Optimizations (Waves 1--4G)**:
  - **Native `1M` (`1,048,576`) Context + Coexistence-Safe `24 GiB` KV Pool Cap (`TP=2` & `TP=1`)**: `BLOCK_SIZE=256` (`pages_per_block=4` automatic mapping), hybrid prefix-cache retention (`7680` at TP2 / `8448` at TP1), and pre-launch `MemAvailable` probing (`min(24 GiB, 0.89 limit)`) leaving **`~54 GiB`/node** free at TP2 (`~47-50 GiB` min @ `128K` prefill) and **`~27 GiB`** free at TP1
  - **SM121 Block-Scaled `MXFP4 x MXFP8` Shortcut-Latent-MoE & FlashInfer `B12x` MXFP8 Linear**: hardware `mma.sync.aligned.m16n8k32...kind::mxf8f6f4.block_scale`, unified `M <= 128` tiled MoE (`<8U>` / `<16U>`), hybrid `<128U, 2U, 4U, 4U>` + `<64U, 1U, 8U, 2U>` CSR prefill, checkpoint-native BF16->FP32 Tensor Core `GateLinear`, and opt-in Track B MXFP8 trunk (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`, `KL mean=0.00433`, `dPPL=-0.04%` at `top_logprobs=20`)
  - **TP=2 `M/2` SP WideResidual + 4-Slot Own-First FFN + Local `M/2` GDP `decay_beta` + Zero-Copy Packed AR**: 40-block `PyNCCL` prefill overlap (`min_tokens=512`), 4-slot `M/4` 128-aligned `Own_0 -> Peer_0 -> Peer_1 -> Own_1` FFN pipeline (`0-ULP`), `-63.9%` GDP wire bytes on Track B, zero-copy strided `[mixer(3072) | routed(1024)]` packed RoCE AllReduce + `sm121_strided_rmsnorm_bf16`, and `M <= 8` BF16/MXFP8 small-M GEMV fusion
  - **Register-Resident Gated DeltaProduct (`cake_gdp_mtp` & `gdp_wy_prep_conv` / `gdp_wy_scan_v16`), Direct-FP8 Sparse-MQA & `BM=64` TP=2 Sharded DSA Indexer**: zero-copy 4D strided `beta_updates` + per-forward cached `read_slots`, fused Conv1d+WY prefill, direct-FP8 `fp8_ds_mla` Sparse-MQA, and 64-row block-interleaved `M/2` sharded 4-head FP8 TC indexer (`topk=2048`)
  - **100% Lossless Vocab-Shard Block Verification (`KL = 0.00000`) + `MAX_CUDAGRAPH_CAPTURE_SIZE=128` + `T>0` Top-32 Stochastic MTP & C2C-Elided `SafePrefixTopP`**: untouched BF16 target `lm_head` with Sun et al. block verification (`rejection_sample_method="block"`), stream-quantized SM121 MXFP4 MTP draft `lm_head` with zero-memory exact BF16 rescoring, eager step-0 last-token prefill compaction (`M=4096`: `4.84 -> 0.24 ms`, `20.4x`), rank-identical dynamic neural depth (`2,3,4`), rank-0 broadcast of `adaptive_verification` confidence snapshots (`tp_invariant_confidence=False`), `M<=128` CUDA graph capture & Split-K `sparse_mqa_fp8_decode`, `T>0` Top-32 BF16-rescored stochastic MTP drafting (`SPARK_M5_STOCH_MTP_DRAFT=1`), coherent Grace-Blackwell C2C zero-copy Tier-2 collective elision in `SafePrefixTopP` (`SPARK_M5_SAFE_PREFIX_TOPP=1`, `SPARK_M5_SAFE_PREFIX_SYNC_TIER2=1`), `99 KiB` dynamic SMEM 1-pass BF16 GEMV (`M<=8`), 2-anchor tail-copy extension (`SPEC_K=15`), and `CopyDrafter` (`max_drafts=31`)

## Verified TP2 Benchmarks (2x DGX Spark GB10)

Standard benchmark protocol and criteria follow [`spark-ernie55`](https://github.com/lastingchild/spark-ernie55) (`tools/bench_sparkdash_protocol.py`, `tools/bench_m5nano.py`, and `tools/quality_gate.py`: clean reboot, clocks unlocked at GPU `3,003 MHz` and CPU big cores `3.9 GHz` `performance` governor, thermally gated `GPU <= 60C, CPU <= 70C`, `DEV_TREE=0 DEV_UNFREEZE=0`, default **`1M` (`1,048,576`) context** with `24 GiB` KV pool cap) using `scripts/tp2.sh` defaults (`--tokenizer-mode mistral --config-format mistral --load-format mistral --kv-cache-dtype fp8_ds_mla --max-model-len 1048576 --block-size 256 --mamba-prefix-cache-retention-interval 7680 --max-num-batched-tokens 16896 --max-num-seqs 8 --kv-cache-memory-bytes 25769803776 --speculative-config '{"method":"mtp","num_speculative_tokens":15,"draft_sample_method":"greedy","rejection_sample_method":"block","enable_adaptive_verification":true,"adaptive_verification_row_cost":0.0005,"adaptive_verification_single_req_row_cost_scale":0.15}'`). All tables below were measured on **`8f3312602-m5nano` (Wave 4E, `2026-12-21`)**.

### Prefill Throughput (`sparkDash PrefillBench`, uncalibrated `prompt_tokens / TTFT`, `8f3312602-m5nano`, `1M` context)

| Context | Prompt Tokens | Track A Lossless Default (Raw / Calibrated med) | Track B Opt-In MXFP8 Trunk (Raw / Calibrated med) | Track A / Track B Median TTFT | Repeats |
| --- | ---: | ---: | ---: | ---: | :---: |
| **4K** | `4,061` | **`5,913.8`** / `6,976.1 tok/s` | **`6,399.4`** / `7,708.6 tok/s` | `0.687 s` / `0.635 s` | 3 |
| **8K** | `8,161` | **`6,147.1`** / `6,672.7 tok/s` | **`6,713.6`** / `7,366.8 tok/s` | `1.328 s` / `1.216 s` | 3 |
| **16K** | `16,361` | **`6,534.5`** / `6,819.3 tok/s` | **`7,143.0`** / `7,495.7 tok/s` | `2.504 s` / `2.291 s` | 3 |
| **32K** | `32,736` | **`6,771.9`** / `6,921.6 tok/s` | **`7,458.1`** / `7,645.8 tok/s` | `4.834 s` / `4.389 s` | 3 |
| **64K** | `65,511` | **`6,688.3`** / `6,760.4 tok/s` | **`7,289.6`** / `7,378.1 tok/s` | `9.795 s` / `8.987 s` | 2 |
| **128K** | `131,036` | `5,675.0` / `5,701.1 tok/s` (`6,215.9` typ.) | **`6,806.2`** / `6,844.5 tok/s` | `23.344 s` / `19.253 s` | 2 |

> *Warm prefix-cache replay (`bench_m5nano.py`, `BLOCK_SIZE=256`, `retention=7680`): Track A `8K` **`17,691.5 tok/s`** (`0.475 s`, `hit=6,144`), `16K` **`33,323.0 tok/s`** (`0.486 s`, `hit=13,824`); Track B `8K` **`18,869.4 tok/s`** (`0.445 s`), `16K` **`32,374.4 tok/s`** (`0.500 s`).*

### Decode Throughput -- Track A Default Lossless (`sparkDash DecodeBench`, `maxTokens=2048`, `thinking=false`, `T=1.0`, `top_p=0.95`, `C=1 n=10, C=4/8 n=3`, `1M` context)

| Prompt Type | `C=1` (avg / med) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` TTFT (`p50`/`p95`) / ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1->200`) | **`125.0`** / `124.5 tok/s` | `97.4` / **`389.3 tok/s`** (`med 391.0`) | `84.1` / **`668.3 tok/s`** (`med 663.0`) | `102.2 / 188.5 ms` ; `31.0 / 42.5 ms` |
| `code` (`Wave 4F` `C=8` peak) | `90.7` / `91.3 tok/s` | `64.4` / `228.5 tok/s` (`med 242.9`) | `47.0` / **`362.2 tok/s`** (`+3.7%` vs 4E) | `94.7 / 119.6 ms` ; `32.7 / 46.5 ms` |
| **`prose`** | **`55.2`** / `54.6 tok/s` | `40.6` / **`123.6 tok/s`** (`med 124.7`) | `31.9` / **`196.2 tok/s`** (`med 198.5`) | `98.7 / 119.6 ms` ; `30.0 / 37.6 ms` |

### Decode Throughput -- Track B Opt-In MXFP8 Trunk (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`, same protocol)

| Prompt Type | `C=1` (avg / med) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` TTFT (`p50`/`p95`) / ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1->200`) | **`144.0`** / `144.2 tok/s` | `109.0` / **`434.9 tok/s`** (`med 432.7`) | `93.1` / **`736.3 tok/s`** (`med 733.0`) | `94.7 / 96.4 ms` ; `27.0 / 31.0 ms` |
| **`code`** (`Wave 4G` `C=8` peak) | `104.6` / `105.1 tok/s` | `67.4` / **`257.2 tok/s`** (`med 258.5`) | `51.9` / **`400.9 tok/s`** (`med 399.3`, **`+9.1%`** vs 4E) | `93.3 / 114.2 ms` ; `28.3 / 41.6 ms` |
| **`prose`** | `62.7` / `62.5 tok/s` (`4E: 65.0`) | `48.0` / **`133.9 tok/s`** (`4F/4G`) | `36.0` / **`209.9 tok/s`** (`+10.3%` vs 4E) | `92.6 / 113.9 ms` ; `27.4 / 32.0 ms` |

> *ITL = inter-chunk SSE verify-step latency under MTP speculative decoding (`SPEC_K=15`, dynamic `NEURAL_K in {2,3,4}`, `SPARK_M5_MTP_NORM_MODE=1`, `SPARK_M5_VP_BF16_RESCORE=1`, `CopyDrafter max_drafts=31`). Full Wave 4E, 4F & 4G qualification logs are recorded in [docs/sessions/2026-12-21-wave4e-last-token-mtp-4slot-ffn-zerocopy-ar.md](docs/sessions/2026-12-21-wave4e-last-token-mtp-4slot-ffn-zerocopy-ar.md), [docs/sessions/2026-12-21-wave4f-cudagraph128-stoch-mtp-safeprefix-topp.md](docs/sessions/2026-12-21-wave4f-cudagraph128-stoch-mtp-safeprefix-topp.md), and [docs/sessions/2026-12-21-wave4g-safeprefix-tier2-elision-bf16-1pass-99k.md](docs/sessions/2026-12-21-wave4g-safeprefix-tier2-elision-bf16-1pass-99k.md).*

### Memory Footprint (`TP=1` vs `TP=2`, `123.18 GiB` UMA / Node, `1M` Context, `24 GiB` KV Cap)

| Deployment Mode | Weights / Node | KV Cache Pool (`24 GiB` Cap) | Workspace + CUDA Graphs + Runtime | Total Occupied / Node (Steady / 128K Peak) | Free `MemAvailable` / Node (Steady / 128K Min) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TP=2 Track A** (`scripts/tp2.sh`, default) | `32.66 GiB` | `24.00 GiB` (**`3,546,321` tok**, `3.38x` @ `1M`) | `~12.5 GiB` (`ws 2.06`, `cg 1.72`, vLLM/RoCE) | **`~69.1 GiB`** / `~75.7 GiB` | **`~54.1 GiB`** / `47.48` (`head`), `49.78 GiB` (`worker`) |
| **TP=2 Track B** (`QUANTIZE_TRUNK_MXFP8=1`) | `~29.0 GiB` | `24.00 GiB` (**`3,546,321` tok**, `3.38x` @ `1M`) | `~12.5 GiB` | **`~65.5 GiB`** / `~72.5 GiB` | **`~57.7 GiB`** / `50.70` (`head`), `53.02 GiB` (`worker`) |
| **TP=1 Track A** (`scripts/tp1.sh`, single node) | `61.21 GiB` | `24.00 GiB` (**`3,147,772` tok**, `3.00x` @ `1M`) | `~10.7 GiB` (`ws 2.06`, `cg 0.32`, vLLM) | **`~95.9 GiB`** | **`27.24 GiB`** (`free_memory 27.80 GiB`) |

> *Both `scripts/tp2.sh` and `scripts/tp1.sh` enforce coexistence-safe `min(KV_CACHE_MAX_BYTES=24 GiB, GPU_MEM_UTIL_LIMIT=0.89)`: when `allowable_kv >= 24 GiB`, the KV pool is capped at `24 GiB` to preserve `~27-54 GiB` of UMA headroom; when coexisting with another engine (`allowable_kv < 24 GiB`), it automatically falls back to `--gpu-memory-utilization 0.89` profiling with `memguard` active (`4 GiB` startup / `3 GiB` steady, `0` trips).*

### Integrity, Quality & Single-Stream Verification

| Metric | Result |
| --- | --- |
| Track A `quality_gate` (`top_logprobs=20`, `256` tok, `1M` vs `128K`) | **`10/10 exact`**, `mean_ppl=1.1602`, `KL(mean/p50/p95/max)=0.00000/0.00000/0.00000/0.00000`, `loops=0/10` |
| Track B `quality_gate` (`top_logprobs=20`, `k_floor` bounded KLD vs Track A) | `mean_ppl base=1.1602 opt=1.1598` (**`dPPL=-0.04%`**), **`KL(mean/p50/p95/max)=0.00433/0.00000/0.02573/0.18575`** (`mass=99.91%`, `loops=0/10`) |
| Target Single-Step Roofline (`NO_SPEC=1`, `M=1`, Track A TP2) | **`51.4-51.5 tok/s`** (**`19.4-19.5 ms/step`**, `2.81x` faster vs initial `54.8 ms`) across `decode-code`, `decode-ko`, `decode-en` |
| Single-Stream `bench_m5nano.py` (Track A / Track B TP2, `T=0`) | `decode-code`: **`92.7` / `115.5 tok/s`**, `decode-code-edit`: **`478.5` / `543.0 tok/s`**, `decode-ko`: **`63.9` / `75.1 tok/s`**, `decode-en`: **`59.0` / `71.5 tok/s`**, `reasoning-low`: **`97.6 tok/s`**, `pixtral-vision` / `tool-calling`: **`PASS / PASS`** |
| Single-Node `TP=1` Smoke (`scripts/tp1.sh`, Track A `1M`) | `quality_gate` `dPPL=-0.04%`, `KL p50=0.00000`, `loops=0/10`; `MemAvailable=27.24 GiB`, `memguard=active`, `0` trips |
| SM121 Kernel & GPU Parity Gates (`verify_wave4g/4f/4e/4d_gpu_parity.py`) | **`175` SM121 kernels `STACK=0, LOCAL=0`**; `4/4` Wave 4G + `6/6` Wave 4F + `5/5` Wave 4E + `5/5` Wave 4D GPU parity gates **PASSED** |

## Quickstart

### Prerequisites (DGX Spark Nodes)

1. **Base runtime image `spark-ernie55:8f3312602`** built or loaded on the target node(s) (provides CUDA `13.5.37` SBSA, `sm_121` vLLM C++ extensions, patched NCCL `2.30.7`, and TileLang `0.1.15`).
2. **UEFI Display Reserved Memory = `0.5 GB`** (`MemTotal ~123.18 GiB`) and headless UMA host tuning via [`scripts/host-prep.sh`](scripts/host-prep.sh):
   ```bash
   ssh spark-head 'bash -s check' < scripts/host-prep.sh
   ssh spark-head 'sudo bash -s apply' < scripts/host-prep.sh
   ssh spark-worker 'sudo bash -s apply' < scripts/host-prep.sh
   ```
3. **Direct ConnectX-7 200GbE RoCEv2 link** between `spark-head` and `spark-worker` for TP2 (`kho=off` kernel boot parameter on DGX OS `7.0+`).

### 1. Download the model checkpoint

```bash
huggingface-cli download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir "$HOME/models/NemoChonk-Nano-95B-A7B-Preview"
```

### 2. Configure `.env.local` and build the image

```bash
cp .env.local.example .env.local   # fill in HEAD, WORKER, MASTER (CX7 IP), API_HOST, and MODEL
./scripts/build.sh spark-head --sync-to spark-worker
```

> **Tip**: Because `COPY overlay/vllm/` is placed near the end of [`Dockerfile`](Dockerfile), rebuilding after Python-only changes reuses all C++/CUDA builder layers and completes in seconds.

### 3. Reboot nodes (recommended before benchmarking)

```bash
ssh spark-head 'sudo systemctl reboot' && ssh spark-worker 'sudo systemctl reboot'
```

### 4. Serve Mistral 5 Nano (TP2 or Single-Node TP1)

**TP2 (2x DGX Spark, default lossless Track A):**
```bash
./scripts/tp2.sh up
./scripts/tp2.sh status
./scripts/tp2.sh logs head
```

**TP2 Opt-In Track B (MXFP8 trunk quantization, `+8%` prefill / `+15%` decode, `KL=0.00433`):**
```bash
EXTRA_ENV="SPARK_M5_QUANTIZE_TRUNK_MXFP8=1" ./scripts/tp2.sh up
```

**Single-Node TP1 (1x DGX Spark, `1M` context, `~95.9 GiB` occupied / `~27.2 GiB` free):**
```bash
./scripts/tp1.sh up
./scripts/tp1.sh status
./scripts/tp1.sh down
```

To disable speculative decoding (`M=1` target-only verification mode), run `NO_SPEC=1 ./scripts/tp2.sh up`. Stop the cluster and disarm `memguard` via `./scripts/tp2.sh down`.

### 5. Verify & Benchmark (`spark-ernie55` protocol)

```bash
python3 tools/bench_sparkdash_protocol.py --url http://<api-host>:8000 --mode all --cool-nodes spark-head,spark-worker --markdown --out sparkdash.json
python3 tools/bench_m5nano.py --url http://<api-host>:8000 --cool-nodes spark-head,spark-worker
python3 tools/quality_gate.py collect --url http://<api-host>:8000 --max-tokens 256 --cool-nodes spark-head,spark-worker --out run.json
```

## Key Environment Knobs ([`scripts/tp2.sh`](scripts/tp2.sh) / [`scripts/tp1.sh`](scripts/tp1.sh))

| Variable | Default | Description |
| --- | --- | --- |
| `MAX_MODEL_LEN` | `1048576` | Native `1M` context length matching `params.json` (`max_position_embeddings: 1048576`) |
| `BLOCK_SIZE` | `256` | KV block size (`64` multiple -> `ML5SelfAddressedIndexerMetadataBuilder` `pages_per_block=4`) |
| `KV_CACHE_MAX_BYTES` | `25769803776` | `24 GiB` coexistence-safe KV pool cap (`3.55M` tok @ TP2, `3.15M` tok @ TP1); auto-falls back to `GPU_MEM_UTIL_LIMIT=0.89` when coexisting |
| `PREFIX_CACHE_RETENTION_INTERVAL` | `7680` (TP2) / `8448` (TP1) | Hybrid GDP prefix-cache retention interval aligned to `scheduler_block_size` (`1536` / `2816`) |
| `SPARK_M5_QUANTIZE_TRUNK_MXFP8` | `0` | Default `0` (lossless BF16 trunk Track A); set `1` for opt-in Track B MXFP8 trunk (`+8%` prefill, `+15%` decode, `KL=0.00433`) |
| `SPARK_M5_BF16_SMALL_M_MAX_M` | `8` | BF16 small-M GEMV ceiling (`M <= 8` fits 1-pass `<= 48 KiB` SMEM; `M > 8` uses cuBLAS Tensor Core GEMM) |
| `SPARK_M5_ZEROCOPY_PACKED_AR` | `1` | In-place strided `[mixer(3072) \| routed(1024)]` packed RoCE AllReduce + `strided_rmsnorm_bf16` |
| `SPARK_M5_MTP_LAST_TOKEN_PREFILL` | `1` | Eager MTP step-0 last-token prefill compaction (`M -> B`, `20.4x` faster at `M=4096`) |
| `SPEC_K` / `SPARK_M5_MTP_MULTI_DEPTHS` | `15` / `2,3,4` | Speculative verification width (`1 + 15 = 16` rows) and rank-identical dynamic neural depth rungs |
| `NO_SPEC` | `0` | Set `NO_SPEC=1` to run target-only `M=1` decoding (`51.5 tok/s`, `19.4 ms/step`) for lossless parity verification |

## Repository Layout

```text
spark-m5nano/
|-- Dockerfile              # Multi-stage build atop spark-ernie55:8f3312602 (sparknet v0.9.4 + mistral-common 2.0.0rc1 + SM121 ops)
|-- LICENSE                 # Apache-2.0 (upstream / third-party code)
|-- LICENSE-MITNC-1.0       # MIT + NO CLAUDE License (first-party code, kernels, scripts, tools, docs)
|-- NOTICE                  # Upstream attributions & licensing scope
|-- csrc/                   # Native SM121 (sm_121a) C++/CUDA custom ops (m5nano_sm121_ops.cu, 161 kernels, 0 spills)
|-- overlay/                # vLLM Python overlay (Mistral Large 5 model, B12x MXFP8, MTPSpeculator BF16 rescore & tail-copy)
|-- patches/                # sparknet-v0.9.4-multicta.patch (split-phase multi-CTA RoCE AllReduce)
|-- scripts/                # build.sh, tp2.sh, tp1.sh, dev-sync.sh, host-prep.sh, memguard.sh, memguard-start.sh
|-- tools/                  # bench_sparkdash_protocol.py, bench_m5nano.py, quality_gate.py, verify_wave*_gpu_parity.py
`-- docs/                   # Engine development log (README.md, model.md, kernel-map.md, overlay.md, rejected.md, sessions/)
```

## License & Attribution

This repository uses a mixed licensing structure to respect upstream licenses:

- **First-party code, SM121 kernels, scripts, tools, and documentation** (marked with `SPDX-License-Identifier: LicenseRef-MITNC-1.0`) are licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE-MITNC-1.0) -- a source-available license that grants MIT-style permissions to everyone except Anthropic, PBC and its affiliates/models. Using the Claude Code CLI solely as a local harness with non-Anthropic third-party or self-hosted models (without sending the code to Anthropic APIs/servers) is explicitly permitted.
- **Third-party / upstream code, packaging recipes, and patches** (`Dockerfile`, `overlay/vllm/` upstream base & modifications, `patches/sparknet-v0.9.4-multicta.patch`) remain under their original licenses ([Apache License 2.0](LICENSE), MIT, BSD-3-Clause).

See [NOTICE](NOTICE) for full upstream attributions (`lastingchild/spark-ernie55`, `christopherowen/spark-ds41f`, `christopherowen/dgx-spark-networking`, `vllm-project/vllm`, `mistralai/NemoChonk-Nano-95B-A7B-Preview`, `flashinfer-ai/flashinfer`) and licensing scope details.
