# spark-m5nano

Standalone vLLM + native SM121 CUDA runtime for serving **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (Mistral 5 Nano: 95.2B total / 6.7B active) at TP2 (and single-node TP1) on **NVIDIA DGX Spark (`GB10`, `SM121` / ARM64)** nodes connected over direct dual-port 200GbE ConnectX-7 RoCEv2.

## Highlights

- **vLLM V1 + Native SM121 (`sm_121a`) CUDA Custom Ops + SparkNet `v0.9.4` DirectMesh**:
  - Built atop the verified DGX Spark GB10 base image (`spark-ernie55:8f3312602`: CUDA `13.5.37` SBSA, patched `sm_121` NCCL `2.30.7`, TileLang `0.1.15`)
  - [Chris Owen's `dgx-spark-networking` (`sparknet`) `v0.9.4`](https://github.com/christopherowen/dgx-spark-networking) (`6838c9b796f3`, RoCE ABI v10 + DirectMesh ABI v2) one-shot RoCEv2 decode collectives (`SPARKNET_MULTI_CTA=1`, `SPARKNET_ROCE_HOST_WAKE=0`) and Zero-SM DirectMesh prefill collectives over dual ConnectX-7 (`rocep1s0f0,roceP2p1s0f0`, GID 3) with `896 MiB` UMA slab (`448 MiB` AG + `448 MiB` cyclic P2P arena)
  - `mistral-common 2.0.0rc1` (Tekken v15 `262,144` vocab, Pixtral multimodal vision, `--reasoning-parser mistral`, `--tool-call-parser mistral`) with reference-safe process-cached `_build_drop_info` (`-245 ms` short-prompt TTFT)
  - AOT-compiled SM121 native CUDA custom ops (`csrc/m5nano_sm121_ops.cu` -> `m5nano_sm121_ops.so`: **`227` kernels, `max_reg=132`, `STACK=0, LOCAL=0`**) + Mistral Large 5 vLLM Python overlay (`overlay/vllm/`, rev `8f3312602-m5nano`)
- **Mistral 5 Nano GB10 (`SM121`) Optimizations (Waves 1--5D + GLP Co-Serving)**:
  - **Native `1M` (`1,048,576`) Context + Coexistence-Safe `24 GiB` KV Pool Cap (`TP=2` & `TP=1`)**: `BLOCK_SIZE=256` (`pages_per_block=4`), `16,896`-token single-pass TP2 prefill chunking (`11 * 1536`, `PREFIX_CACHE_RETENTION_INTERVAL=16896` @ TP2 / `8448` @ TP1), and pre-launch `MemAvailable` probing (`min(24 GiB, 0.89 limit)`) leaving **`~48-54 GiB`/node** free at TP2 and **`~22-27 GiB`** free at TP1
  - **Wave 5D Clean-Room 0-ULP ReLU^2-Sparse MoE `w2_col` + SM121 2D Hardware TMA `128x256` MoE + 3-Band DirectMesh RS**: load-time chunked in-place `moe_pack_w2_col` repack (`0 B` steady-state extra VRAM, `SPARK_M5_MOE_RELU2_SPARSE_W2=1`), warp `__ballot_sync` zero-neuron skip for decode/verify (`M=1..128`) and CSR short prefill (`M=129..511`), unified 2D-TMA `SWIZZLE_64B` + hybrid sparse tail (`rows <= 8`) + `e8m0 == 0` sub-tile skip on `w2_col`, `[M_slice, 256]` FP32 L2-resident ordered-ticket combine, 3-band zero-copy `W2` RDMA overlap + 1-launch `sm121_tp2_3band_sum_rmsnorm_bf16`, and opt-in **Fast (`MXFP8`)** profile (`PROFILE=fast`, `SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`)
  - **GLP Weightless Co-Serving (`spark-ds41f` / `vllm.weightless` contract)**: serve stock `mistralai/NemoChonk-Nano-95B-A7B-Preview` (0-ULP identical to steering off) and a GLP-steered alias (e.g. `msuiche/NemoChonk-Nano-95B-A7B-Preview-msuiche-steered-GLP`, `nemochonk-read-rank3-v3.gguf`, `rank=3`, `layers=10..36`) simultaneously from a single engine with `0 B` extra weight memory, per-request row-mask steering fused into `sm121_wide_write_read_rmsnorm_mxfp8_kernel<..., kGlp>`, and isolated KV prefix-cache block hashes (`vllm.weightless.BLOCK_HASH_KEY`)
  - **Zero-SMEM Fused Prefill Epilogues & All-40-Block Zero-Copy Peer-First P2P**: 0-user-SMEM strided GDP `o_norm + F8_128x4 MXFP8` (`10.4x` Lossless / `12.9x` Fast across 32L), 0-user-SMEM `clamped_relu2 + F8_128x4 MXFP8` across all 32 FFN layers on both Lossless & Fast profiles (`2.41x`, `-6.09 GB` DRAM/pass), `try_apply_row_parallel_into` in-place `DirectMesh` TX writes across all 40 blocks (`6/7` zero-copy P2P ops/MoE block), fused MTP dual-RMSNorm + cat + MXFP8 (`14.04x`), and native 4-warp/token `write_fp8_kv_rows` (`0-byte-diff`)
  - **Register-Resident Gated DeltaProduct, Direct-FP8 Sparse-MQA & `BM=64` Sharded DSA Indexer**: zero-copy 4D strided `beta_updates`, fused Conv1d+WY prefill (`gdp_wy_prep_conv` / `gdp_wy_scan_v16`), direct-FP8 `fp8_ds_mla` Sparse-MQA (`cp.async.ca` L1/L2-LRU + 3-inst `e4m3x2->bf16` V widening + opt-in `m16n8k32` FP8-QK), and 64-row block-interleaved `M/2` sharded 4-head FP8 TC indexer (`topk=2048`)
  - **100% Lossless Vocab-Shard Block Verification (`KL p50 = 0.00000`) + `MAX_CUDAGRAPH_CAPTURE_SIZE=128` + `T>0` Top-32 Stochastic MTP & C2C-Elided `SafePrefixTopP`**: untouched BF16 target `lm_head` with Sun et al. block verification, stream-quantized SM121 MXFP4 MTP draft `lm_head` with zero-memory exact BF16 rescoring, eager step-0 last-token prefill compaction (`20.4x`), rank-identical dynamic neural depth (`2,3,4`), `M<=128` CUDA graph capture, `T>0` Top-32 stochastic MTP drafting, C2C zero-copy Tier-2 elision in `SafePrefixTopP`, `99 KiB` dynamic SMEM 1-pass BF16 GEMV (`M<=8`), and `CopyDrafter` (`max_drafts=31`)

## Verified Release Benchmarks (`8f3312602-m5nano`, Wave 5D + GLP, `2026-12-21`)

Standard benchmark protocol and criteria follow [`spark-ernie55`](https://github.com/lastingchild/spark-ernie55) (`tools/bench_sparkdash_protocol.py`, `tools/bench_m5nano.py`, and `tools/quality_gate.py`: clocks unlocked, automatic thermal gating `GPU <= 60C, CPU <= 70C` via `.env.local`, `DEV_TREE=0 DEV_UNFREEZE=0`, default **`1M` (`1,048,576`) context** with `24 GiB` KV pool cap, measured with GLP co-serving enabled on the stock alias).

### TP=2 Prefill Throughput (2x DGX Spark GB10, `sparkDash PrefillBench`, `1M` context)

| Context | Prompt Tokens | Lossless Default (Raw / Calibrated med) | Fast (`MXFP8`, Raw / Calibrated med) | Lossless / Fast Median TTFT | Repeats |
| --- | ---: | ---: | ---: | ---: | :---: |
| **4K** | `4,061` | **`6,594.8`** / `7,824.9 tok/s` | **`6,694.1`** / `8,108.3 tok/s` | `0.616 s` / **`0.607 s`** | 3 |
| **8K** | `8,161` | **`7,142.3`** / `7,803.4 tok/s` | **`7,628.2`** / `8,465.4 tok/s` | `1.143 s` / **`1.070 s`** | 3 |
| **16K** | `16,361` | **`7,364.9`** / `7,700.4 tok/s` | **`7,967.1`** / `8,399.9 tok/s` | `2.221 s` / **`2.054 s`** | 3 |
| **32K** | `32,736` | **`7,320.4`** / `7,482.4 tok/s` | `7,021.4` / `7,184.4 tok/s` | **`4.472 s`** / `4.662 s` | 3 |
| **64K** | `65,511` | **`7,051.9`** / `7,126.2 tok/s` | `6,428.6` / `6,496.0 tok/s` | **`9.290 s`** / `10.191 s` | 2 |
| **128K** | `131,036` | **`6,522.5`** / `6,554.1 tok/s` | `5,814.5` / `5,841.9 tok/s` | **`20.090 s`** / `22.536 s` | 2 |

> *Warm prefix-cache replay (`bench_m5nano.py`, `BLOCK_SIZE=256`, `retention=16896`): Lossless `8K` **`18,105.2 tok/s`** (`0.464 s`, `hit=6,144`), `16K` **`26,625.2 tok/s`** (`0.608 s`, `hit=13,824`).*

### TP=2 Decode Throughput (`sparkDash DecodeBench`, `maxTokens=2048`, `thinking=false`, `T=1.0`, `top_p=0.95`, `C=1 n=10, C=4/8 n=3`, `1M` context)

**Lossless Profile (Default, BF16 trunk, `PROFILE=lossless`):**

| Prompt Type | `C=1` (avg / med) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` TTFT (`p50`/`p95`) / ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1->200`) | **`120.1`** / `120.0 tok/s` | `96.7` / **`387.2 tok/s`** (`avg 386.6`) | `84.5` / **`657.5 tok/s`** (`avg 654.8`) | `100.9 / 108.6 ms` ; `32.0 / 37.0 ms` |
| **`code`** | **`92.6`** / `92.6 tok/s` | `66.3` / **`249.2 tok/s`** (`avg 237.0`) | `51.1` / **`374.8 tok/s`** (`avg 377.9`) | `91.0 / 149.4 ms` ; `32.8 / 44.3 ms` |
| **`prose`** | **`54.3`** / `53.7 tok/s` | `41.1` / **`141.6 tok/s`** (`avg 137.3`) | `34.1` / **`221.3 tok/s`** (`avg 215.9`) | `89.1 / 107.8 ms` ; `31.6 / 37.0 ms` |

**Fast Profile (Opt-In `MXFP8` trunk, `PROFILE=fast`):**

| Prompt Type | `C=1` (avg / med) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` TTFT (`p50`/`p95`) / ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1->200`) | **`139.1`** / `138.8 tok/s` | `110.0` / **`440.7 tok/s`** (`avg 438.4`) | `93.1` / **`730.2 tok/s`** (`avg 734.2`) | `101.2 / 210.0 ms` ; `27.9 / 32.0 ms` |
| **`code`** | **`105.5`** / `105.3 tok/s` | `72.9` / **`278.2 tok/s`** (`avg 278.5`) | `56.9` / **`397.8 tok/s`** (`avg 396.4`) | `89.5 / 230.8 ms` ; `28.4 / 39.6 ms` |
| **`prose`** | **`63.6`** / `63.2 tok/s` | `47.8` / **`143.8 tok/s`** (`avg 143.8`) | `37.5` / **`227.9 tok/s`** (`avg 233.3`) | `89.0 / 162.0 ms` ; `27.2 / 32.7 ms` |

### Single-Node TP=1 Benchmarks (1x DGX Spark GB10, `scripts/tp1.sh`, `1M` context, `T=1.0`, `top_p=0.95`)

**TP=1 Prefill Throughput (`sparkDash PrefillBench`):**

| Context | Prompt Tokens | TP=1 Lossless Default (Raw / Cal med) | TP=1 Fast `MXFP8` (Raw / Cal med) | Lossless / Fast Median TTFT |
| --- | ---: | ---: | ---: | ---: |
| **4K** | `4,061` | `4,124.3` / `4,959.8 tok/s` | **`4,463.2`** / `5,321.4 tok/s` | `0.985 s` / `0.910 s` |
| **8K** | `8,161` | **`4,519.6`** / `4,976.8 tok/s` | **`4,965.3`** / `5,452.1 tok/s` | `1.806 s` / `1.644 s` |
| **16K** | `16,361` | `4,401.4` / `4,607.0 tok/s` | **`4,709.2`** / `4,916.9 tok/s` | `3.717 s` / `3.474 s` |
| **32K** | `32,736` | `4,294.0` / `4,389.5 tok/s` | **`4,548.0`** / `4,642.7 tok/s` | `7.624 s` / `7.198 s` |
| **64K** | `65,511` | `4,104.7` / `4,147.8 tok/s` | **`4,308.4`** / `4,350.4 tok/s` | `15.960 s` / `15.206 s` |
| **128K** | `131,036` | `3,731.6` / `3,749.3 tok/s` | **`3,892.3`** / `3,909.4 tok/s` | `35.116 s` / `33.665 s` |

**TP=1 Decode Throughput (`sparkDash DecodeBench`, aggregate med):**

| Prompt Type | TP=1 Lossless `C=1` / `C=4` / `C=8` | TP=1 Fast `C=1` / `C=4` / `C=8` | TP=1 Lossless / Fast `C=1` ITL (`p50`) |
| --- | ---: | ---: | ---: |
| **`structured`** | `64.7` / `199.7` / **`358.4 tok/s`** | `76.0` / `236.2` / **`399.5 tok/s`** | `57.0 ms` / `49.0 ms` |
| **`code`** | `50.9` / `134.7` / **`219.3 tok/s`** | `58.3` / `152.4` / **`230.2 tok/s`** | `57.9 ms` / `49.9 ms` |
| **`prose`** | `30.6` / `72.5` / **`104.2 tok/s`** | `36.0` / `83.9` / **`131.1 tok/s`** | `56.0 ms` / `47.9 ms` |

> *ITL = inter-chunk SSE verify-step latency under MTP speculative decoding (`SPEC_K=15`, dynamic `NEURAL_K in {2,3,4}`, `SPARK_M5_MTP_NORM_MODE=1`, `SPARK_M5_VP_BF16_RESCORE=1`, `CopyDrafter max_drafts=31`). Full Wave 5A--5D & GLP logs are recorded in [docs/sessions/2026-12-21-wave5a-directmesh-16k-embed-rs-lpt-csr.md](docs/sessions/2026-12-21-wave5a-directmesh-16k-embed-rs-lpt-csr.md), [docs/sessions/2026-12-21-wave5b-tma-moe-128x256-3band-rs-smqa.md](docs/sessions/2026-12-21-wave5b-tma-moe-128x256-3band-rs-smqa.md), [docs/sessions/2026-12-21-wave5c-gdp-onorm-mxfp8-zerocopy-p2p-smqa.md](docs/sessions/2026-12-21-wave5c-gdp-onorm-mxfp8-zerocopy-p2p-smqa.md), and [docs/sessions/2026-12-21-wave5d-relu2-sparse-w2-col-and-glp-coserving.md](docs/sessions/2026-12-21-wave5d-relu2-sparse-w2-col-and-glp-coserving.md).*

### Memory Footprint (`TP=1` vs `TP=2`, `123.18 GiB` UMA / Node, `1M` Context, `24 GiB` KV Cap)

| Deployment Mode | Weights / Node | KV Cache Pool (`24 GiB` Cap) | Workspace + CUDA Graphs + DirectMesh/Runtime | Total Occupied / Node (Steady) | Free `MemAvailable` / Node (Steady) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TP=2 Lossless** (`scripts/tp2.sh`, default) | `32.66 GiB` | `24.00 GiB` (**`3,463,366` tok**, `3.30x` @ `1M`) | `~14-17 GiB` (`ws`, `cg`, `896 MiB` DirectMesh, vLLM/RoCE) | **`~70-74 GiB`** | **`48 GiB`** (`head`), **`53 GiB`** (`worker`) |
| **TP=2 Fast** (`PROFILE=fast`, `MXFP8`) | `~30.7 GiB` | `24.00 GiB` (**`3,463,366` tok**, `3.30x` @ `1M`) | `~14-17 GiB` | **`~68-73 GiB`** | **`49 GiB`** (`head`), **`54 GiB`** (`worker`) |
| **TP=1 Lossless** (`scripts/tp1.sh`, default) | `61.24 GiB` | `24.00 GiB` (**`3,147,772` tok**, `3.00x` @ `1M`) | `~16.4 GiB` (`ws 2.06`, `cg 2.31`, non-torch/vLLM `12.0`) | **`~101 GiB`** | **`22 GiB`** (`free_memory 22.67 GiB`) |
| **TP=1 Fast** (`PROFILE=fast`, `MXFP8`) | `59.35 GiB` | `24.00 GiB` (**`3,147,772` tok**, `3.00x` @ `1M`) | `~15.3 GiB` (`ws 2.06`, `cg 3.75`, non-torch/vLLM `9.48`) | **`~96 GiB`** | **`26 GiB`** (`free_memory 27.40 GiB`) |

> *Both `scripts/tp2.sh` and `scripts/tp1.sh` enforce coexistence-safe `min(KV_CACHE_MAX_BYTES=24 GiB, GPU_MEM_UTIL_LIMIT=0.89)`: when `allowable_kv >= 24 GiB`, the KV pool is capped at `24 GiB` to preserve `~22-54 GiB` of UMA headroom; when coexisting with another engine (`allowable_kv < 24 GiB`), it automatically falls back to `--gpu-memory-utilization 0.89` profiling with `memguard` active (`4 GiB` startup / `3 GiB` steady, `0` trips).*

### Integrity, Quality & Kernel Parity Verification

| Metric | Result |
| --- | --- |
| TP=2 Lossless `quality_gate` (`top_logprobs=20`, vs Wave 5C Lossless) | `mean_ppl=1.1681` (`dPPL=+0.62%`), **`KL(mean/p50/p95)=0.00217/0.00000/0.01380`**, `loops=0/10` |
| TP=2 Fast `quality_gate` (`top_logprobs=20`, vs TP=2 Lossless) | `mean_ppl=1.1636` (`dPPL=-0.39%`), **`KL(mean/p50/p95)=0.00506/0.00003/0.02731`**, `loops=0/10` |
| TP=1 Lossless `quality_gate` (`top_logprobs=20`, vs TP=2 Lossless) | `mean_ppl=1.1653` (`dPPL=-0.24%`), **`KL(mean/p50/p95)=0.00196/0.00000/0.01301`**, `loops=0/10` |
| TP=1 Fast `quality_gate` (`top_logprobs=20`, vs TP=1 Lossless) | `mean_ppl=1.1686` (`dPPL=+0.28%`), **`KL(mean/p50/p95)=0.00605/0.00001/0.03119`**, `loops=0/10` |
| GLP Weightless Co-Serving (`C=8` mixed stock + steered, TP=2 & TP=1) | `24/24` kernel parity PASS; `C=8` mixed wave (`short + 2.4K SP-prefill + T=0/1.0`) 8/8 OK; stock 0-ULP pre/post match & KV prefix-cache isolation PASS |
| SM121 Kernel & GPU Parity Gates (`verify_wave5d/5c/5b/5a_gpu_parity.py`) | **`227` SM121 kernels `STACK=0, LOCAL=0` (`max_reg=132`)**; `5/5` Wave 5D + `6/6` Wave 5C/TP1 + `5/5` Wave 5B + `5/5` Wave 5A GPU parity gates **PASSED** |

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

**TP2 (2x DGX Spark, Lossless default profile):**
```bash
./scripts/tp2.sh up
./scripts/tp2.sh status
./scripts/tp2.sh logs head
```

**TP2 Fast Profile (`MXFP8` trunk quantization, `+8%` 16K prefill / `+15%` decode, `KL p50=0.00003`):**
```bash
PROFILE=fast ./scripts/tp2.sh up
```

**Single-Node TP1 (1x DGX Spark, `1M` context, `~96-101 GiB` occupied / `~22-26 GiB` free):**
```bash
./scripts/tp1.sh up                 # Lossless (default)
PROFILE=fast ./scripts/tp1.sh up    # Fast (MXFP8 trunk)
./scripts/tp1.sh status
./scripts/tp1.sh down
```

**Optional: GLP Weightless Co-Serving (Stock + Steered Alias on One Engine, `0 B` Extra Weights):**

Accept the gated repository terms on Hugging Face (`msuiche/NemoChonk-Nano-95B-A7B-Preview-msuiche-steered-GLP`) and download `nemochonk-read-rank3-v3.gguf` locally using [`scripts/download_glp.sh`](scripts/download_glp.sh) (GLP `.gguf` binaries are not bundled in this repository):
```bash
HF_TOKEN=hf_... ./scripts/download_glp.sh --sync   # downloads & syncs to WORKER for TP2
WEIGHTLESS_STEER_PATH="$HOME/models/NemoChonk-Nano-95B-A7B-Preview-msuiche-steered-GLP/nemochonk-read-rank3-v3.gguf" \
WEIGHTLESS_STEER_MODEL="mistralai/NemoChonk-Nano-95B-A7B-Preview-weightless" \
./scripts/tp2.sh up
```
Both `mistralai/NemoChonk-Nano-95B-A7B-Preview` (0-ULP lossless stock) and `mistralai/NemoChonk-Nano-95B-A7B-Preview-weightless` (GLP rank-3 steered) are served side-by-side in `/v1/models` with isolated KV prefix-cache block hashes. Works identically with `scripts/tp1.sh up`.

To disable speculative decoding (`M=1` target-only verification mode), run `NO_SPEC=1 ./scripts/tp2.sh up`. Stop the cluster and disarm `memguard` via `./scripts/tp2.sh down`.

### 5. Verify & Benchmark (`spark-ernie55` protocol)

`--cool-nodes` automatically defaults to `HEAD,WORKER` from `.env.local` (or `local` for single-node) for active `60C` GPU / `70C` CPU thermal gating (`--cool-nodes none` to disable):

```bash
python3 tools/bench_sparkdash_protocol.py --url http://<api-host>:8000 --mode all --markdown --out sparkdash.json
python3 tools/bench_m5nano.py --url http://<api-host>:8000
python3 tools/quality_gate.py collect --url http://<api-host>:8000 --max-tokens 256 --out run.json
```

## Key Environment Knobs ([`scripts/tp2.sh`](scripts/tp2.sh) / [`scripts/tp1.sh`](scripts/tp1.sh))

| Variable | Default | Description |
| --- | --- | --- |
| `MAX_MODEL_LEN` | `1048576` | Native `1M` context length matching `params.json` (`max_position_embeddings: 1048576`) |
| `BLOCK_SIZE` | `256` | KV block size (`64` multiple -> `ML5SelfAddressedIndexerMetadataBuilder` `pages_per_block=4`) |
| `KV_CACHE_MAX_BYTES` | `25769803776` | `24 GiB` coexistence-safe KV pool cap (`3.46M` tok @ TP2, `3.15M` tok @ TP1); auto-falls back to `GPU_MEM_UTIL_LIMIT=0.89` when coexisting |
| `PREFIX_CACHE_RETENTION_INTERVAL` | `16896` (TP2) / `8448` (TP1) | Hybrid GDP prefix-cache retention interval aligned to single-pass 16K/8K chunking |
| `PROFILE` | `lossless` | Serving profile: `lossless` (default BF16 trunk) or `fast` (sets `SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`) |
| `SPARK_M5_QUANTIZE_TRUNK_MXFP8` | `0` | Default `0` (Lossless BF16 trunk); set `1` (or `PROFILE=fast`) for Fast `MXFP8` trunk |
| `SPARK_M5_MOE_RELU2_SPARSE_W2` | `1` | Wave 5D load-time in-place `w2_col` repack (`0 B` extra VRAM) + 0-ULP ReLU^2-sparse MoE W2 |
| `SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS` | `8` | Hybrid sparse tail threshold inside 2D-TMA `w2_col` prefill (`1..8` rows bypass dense TMA) |
| `WEIGHTLESS_STEER_PATH` / `WEIGHTLESS_STEER_MODEL` | unset | Opt-in GLP `.gguf` path and second served model name for stock + steered co-serving |
| `WEIGHTLESS_STEER_ALPHA` | file default (`1.0`) | Optional positive finite alpha override for GLP projection strength |
| `SPARK_M5_MOE_TMA_PREFILL` | `1` | Native SM121 2D hardware TMA `128x256` MoE + L2-resident ordered-ticket W2 combine |
| `SPARK_M5_PREFILL_BANDED_MOE_RS` | `1` | 3-band zero-copy `DirectMesh` split-scatter MoE W2 + 1-launch `tp2_3band_sum_rmsnorm_bf16` |
| `SPARK_M5_FUSE_GDP_ONORM_PREFILL` | `1` | 0-user-SMEM strided GDP `o_norm` (+ fused `F8_128x4` MXFP8 on Fast profile) |
| `SPARK_M5_FUSE_CLAMPED_RELU2_MXFP8` | `1` | 0-user-SMEM fused `clamped_relu2 + F8_128x4` MXFP8 across all 32 FFN layers (Lossless & Fast) |
| `SPARK_M5_PREFILL_ZEROCOPY_P2P_TX` | `1` | In-place `DirectMesh` TX writes across all 40 blocks (`o_proj` + 4-Slot FFN) |
| `SPARK_M5_SPARSE_MQA_FP8_QK` | `0` | Default `0` (lossless BF16-QK `cp.async.ca` L1/L2-LRU); set `1` for opt-in `m16n8k32` FP8-QK |
| `SPARKNET_ROCE_HOST_WAKE` | `0` | Switchless RoCE wakeup hardening (prevents host-wake stalls under sustained 16K/128K load) |
| `SPARK_M5_BF16_SMALL_M_MAX_M` | `8` | BF16 small-M GEMV ceiling (`M <= 8` fits 1-pass `<= 99 KiB` SMEM; `M > 8` uses cuBLAS GEMM) |
| `SPEC_K` / `SPARK_M5_MTP_MULTI_DEPTHS` | `15` / `2,3,4` | Speculative verification width (`1 + 15 = 16` rows) and rank-identical dynamic neural depth rungs |
| `NO_SPEC` | `0` | Set `NO_SPEC=1` to run target-only `M=1` decoding for lossless parity verification |

## Repository Layout

```text
spark-m5nano/
|-- Dockerfile              # Multi-stage build atop spark-ernie55:8f3312602 (sparknet v0.9.4 + mistral-common 2.0.0rc1 + SM121 ops)
|-- LICENSE                 # Apache-2.0 (upstream / third-party code)
|-- LICENSE-MITNC-1.0       # MIT + NO CLAUDE License (first-party code, kernels, scripts, tools, docs)
|-- NOTICE                  # Upstream attributions & licensing scope
|-- csrc/                   # Native SM121 (sm_121a) C++/CUDA custom ops (m5nano_sm121_ops.cu, 227 kernels, 0 spills)
|-- overlay/                # vLLM Python overlay (Mistral Large 5 model, GLP steering, DirectMesh SP overlap, MTPSpeculator)
|-- patches/                # sparknet-v0.9.4-multicta.patch (split-phase multi-CTA RoCE + Zero-SM DirectMesh P2P)
|-- scripts/                # build.sh, tp2.sh, tp1.sh, download_glp.sh, dev-sync.sh, host-prep.sh, memguard*.sh
|-- tools/                  # bench_sparkdash_protocol.py, bench_m5nano.py, quality_gate.py, verify_wave*_gpu_parity.py, verify_glp_steering.py
`-- docs/                   # Engine development log (README.md, model.md, kernel-map.md, overlay.md, rejected.md, sessions/)
```

## License & Attribution

This repository uses a mixed licensing structure to respect upstream licenses:

- **First-party code, SM121 kernels, scripts, tools, and documentation** (marked with `SPDX-License-Identifier: LicenseRef-MITNC-1.0`) are licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE-MITNC-1.0) -- a source-available license that grants MIT-style permissions to everyone except Anthropic, PBC and its affiliates/models. Using the Claude Code CLI solely as a local harness with non-Anthropic third-party or self-hosted models (without sending the code to Anthropic APIs/servers) is explicitly permitted.
- **Third-party / upstream code, packaging recipes, and patches** (`Dockerfile`, `overlay/vllm/` upstream base & modifications, `patches/sparknet-v0.9.4-multicta.patch`) remain under their original licenses ([Apache License 2.0](LICENSE), MIT, BSD-3-Clause).

See [NOTICE](NOTICE) for full upstream attributions (`lastingchild/spark-ernie55`, `christopherowen/dgx-spark-networking`, `christopherowen/spark-ds41f`, `knapcio/ds41-fast`, `local-inference-lab/vllm`, `vllm-project/vllm`, `mistralai/NemoChonk-Nano-95B-A7B-Preview`, `tile-ai/tilelang`, `flashinfer-ai/flashinfer`) and licensing scope details.
