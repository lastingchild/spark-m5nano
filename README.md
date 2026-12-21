# spark-m5nano

Standalone vLLM + native SM121 CUDA runtime for serving **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (Mistral 5 Nano: 95.2B total / 6.7B active) at TP2 (and single-node TP1) on **NVIDIA DGX Spark (`GB10`, `SM121` / ARM64)** nodes connected over direct dual-port 200GbE ConnectX-7 RoCEv2.

## Highlights

- **vLLM V1 + Native SM121 (`sm_121a`) CUDA Custom Ops + SparkNet `v0.9.4` DirectMesh**:
  - Built atop the verified DGX Spark GB10 base image (`spark-ernie55:8f3312602`: CUDA `13.5.37` SBSA, patched `sm_121` NCCL `2.30.7`, TileLang `0.1.15`)
  - [Chris Owen's `dgx-spark-networking` (`sparknet`) `v0.9.4`](https://github.com/christopherowen/dgx-spark-networking) (`6838c9b796f3`, RoCE ABI v10 + DirectMesh ABI v2) one-shot RoCEv2 decode collectives (`SPARKNET_MULTI_CTA=1`, `SPARKNET_ROCE_HOST_WAKE=0`) and Zero-SM DirectMesh prefill collectives over dual ConnectX-7 (`rocep1s0f0,roceP2p1s0f0`, GID 3) with `896 MiB` UMA slab (`448 MiB` AG + `448 MiB` cyclic P2P arena)
  - `mistral-common 2.0.0rc1` (Tekken v15 `262,144` vocab, Pixtral multimodal vision, `--reasoning-parser mistral`, `--tool-call-parser mistral`) with reference-safe process-cached `_build_drop_info` (`-245 ms` short-prompt TTFT)
  - AOT-compiled SM121 native CUDA custom ops (`csrc/m5nano_sm121_ops.cu` -> `m5nano_sm121_ops.so`: **`201` kernels, `max_reg=132`, `STACK=0, LOCAL=0`**) + Mistral Large 5 vLLM Python overlay (`overlay/vllm/`, rev `8f3312602-m5nano`)
- **Mistral 5 Nano GB10 (`SM121`) Optimizations (Waves 1--5C)**:
  - **Native `1M` (`1,048,576`) Context + Coexistence-Safe `24 GiB` KV Pool Cap (`TP=2` & `TP=1`)**: `BLOCK_SIZE=256` (`pages_per_block=4`), `16,896`-token single-pass TP2 prefill chunking (`11 * 1536`, `PREFIX_CACHE_RETENTION_INTERVAL=16896` @ TP2 / `8448` @ TP1), and pre-launch `MemAvailable` probing (`min(24 GiB, 0.89 limit)`) leaving **`~48-54 GiB`/node** free at TP2 and **`~22-27 GiB`** free at TP1
  - **SM121 2D Hardware TMA `128x256` MoE + L2-Resident Ticket Combine + 3-Band Zero-Copy DirectMesh RS**: `SWIZZLE_64B` zero-repack 2D TMA `W1`/`W2` (`27.05 -> 22.39 ms/layer`, `47.5 TFLOP/s`, `1.21x`), `[M_slice, 256]` FP32 L2-resident ordered-ticket deterministic combine (`discard.global.L2`), 3-band zero-copy `W2` RDMA overlap + 1-launch `sm121_tp2_3band_sum_rmsnorm_bf16` behind `post_own0_fn`, unified `M <= 128` tiled decode MoE, and opt-in Track B MXFP8 trunk (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`)
  - **Zero-SMEM Fused Prefill Epilogues & All-40-Block Zero-Copy Peer-First P2P**: 0-user-SMEM strided GDP `o_norm + F8_128x4 MXFP8` (`10.4x` Track A / `12.9x` Track B across 32L), 0-user-SMEM `clamped_relu2 + F8_128x4 MXFP8` across all 32 FFN layers on both Track A & B (`2.41x`, `-6.09 GB` DRAM/pass), `try_apply_row_parallel_into` in-place `DirectMesh` TX writes across all 40 blocks (`6/7` zero-copy P2P ops/MoE block), and native 4-warp/token `write_fp8_kv_rows` (`0-byte-diff`)
  - **Register-Resident Gated DeltaProduct, Direct-FP8 Sparse-MQA & `BM=64` Sharded DSA Indexer**: zero-copy 4D strided `beta_updates`, fused Conv1d+WY prefill (`gdp_wy_prep_conv` / `gdp_wy_scan_v16`), direct-FP8 `fp8_ds_mla` Sparse-MQA (`cp.async.ca` L1/L2-LRU + 3-inst `e4m3x2->bf16` V widening + opt-in `m16n8k32` FP8-QK), and 64-row block-interleaved `M/2` sharded 4-head FP8 TC indexer (`topk=2048`)
  - **100% Lossless Vocab-Shard Block Verification (`KL p50 = 0.00000`) + `MAX_CUDAGRAPH_CAPTURE_SIZE=128` + `T>0` Top-32 Stochastic MTP & C2C-Elided `SafePrefixTopP`**: untouched BF16 target `lm_head` with Sun et al. block verification, stream-quantized SM121 MXFP4 MTP draft `lm_head` with zero-memory exact BF16 rescoring, eager step-0 last-token prefill compaction (`20.4x`), rank-identical dynamic neural depth (`2,3,4`), `M<=128` CUDA graph capture, `T>0` Top-32 stochastic MTP drafting, C2C zero-copy Tier-2 elision in `SafePrefixTopP`, `99 KiB` dynamic SMEM 1-pass BF16 GEMV (`M<=8`), and `CopyDrafter` (`max_drafts=31`)

## Verified Release Benchmarks (`8f3312602-m5nano`, Wave 5C, `2026-12-21`)

Standard benchmark protocol and criteria follow [`spark-ernie55`](https://github.com/lastingchild/spark-ernie55) (`tools/bench_sparkdash_protocol.py`, `tools/bench_m5nano.py`, and `tools/quality_gate.py`: clocks unlocked, automatic thermal gating `GPU <= 60C, CPU <= 70C` via `.env.local`, `DEV_TREE=0 DEV_UNFREEZE=0`, default **`1M` (`1,048,576`) context** with `24 GiB` KV pool cap).

### TP=2 Prefill Throughput (2x DGX Spark GB10, `sparkDash PrefillBench`, `1M` context)

| Context | Prompt Tokens | Track A Lossless Default (Raw / Calibrated med) | Track B Opt-In MXFP8 Trunk (Raw / Calibrated med) | Track A / Track B Median TTFT | Repeats |
| --- | ---: | ---: | ---: | ---: | :---: |
| **4K** | `4,061` | `6,155.9` / `7,280.3 tok/s` (`6,428.3` warm) | **`6,656.2`** / `8,053.4 tok/s` | `0.660 s` / **`0.610 s`** | 3 |
| **8K** | `8,161` | **`7,117.8`** / `7,811.9 tok/s` | **`7,730.8`** / `8,592.3 tok/s` | `1.147 s` / **`1.056 s`** | 3 |
| **16K** | `16,361` | **`7,233.2`** / `7,574.4 tok/s` | **`7,931.8`** / `8,360.8 tok/s` | `2.262 s` / **`2.063 s`** | 3 |
| **32K** | `32,736` | **`7,302.7`** / `7,472.5 tok/s` | `6,991.5` / `7,153.2 tok/s` | **`4.483 s`** / `4.682 s` | 3 |
| **64K** | `65,511` | **`7,046.9`** / `7,125.0 tok/s` | `6,446.8` / `6,514.6 tok/s` | **`9.297 s`** / `10.162 s` | 2 |
| **128K** | `131,036` | **`6,511.4`** / `6,544.5 tok/s` | `5,841.8` / `5,869.5 tok/s` | **`20.124 s`** / `22.431 s` | 2 |

> *Warm prefix-cache replay (`bench_m5nano.py`, `BLOCK_SIZE=256`, `retention=16896`): Track A `8K` **`18,105.2 tok/s`** (`0.464 s`, `hit=6,144`), `16K` **`26,625.2 tok/s`** (`0.608 s`, `hit=13,824`).*

### TP=2 Decode Throughput (`sparkDash DecodeBench`, `maxTokens=2048`, `thinking=false`, `T=1.0`, `top_p=0.95`, `C=1 n=10, C=4/8 n=3`, `1M` context)

**Track A Default Lossless (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=0`):**

| Prompt Type | `C=1` (avg / med) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` TTFT (`p50`/`p95`) / ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1->200`) | **`120.2`** / `120.2 tok/s` | `98.0` / **`394.1 tok/s`** (`med 393.0`) | `82.5` / **`650.5 tok/s`** (`med 653.9`) | `111.2 / 686.5 ms` ; `31.9 / 38.2 ms` |
| **`code`** | `92.7` / `93.6 tok/s` | `66.3 (med)` / `218.7 tok/s` (`med 226.4`) | `49.8 (med)` / **`367.0 tok/s`** (`med 365.2`) | `95.9 / 116.3 ms` ; `32.7 / 45.9 ms` |
| **`prose`** | **`54.9`** / `54.7 tok/s` | `39.4` / `114.4 tok/s` (`med 101.8`) | `31.9` / **`185.3 tok/s`** (`med 184.6`) | `96.8 / 117.9 ms` ; `31.8 / 38.1 ms` |

**Track B Opt-In MXFP8 Trunk (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`):**

| Prompt Type | `C=1` (avg / med) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` TTFT (`p50`/`p95`) / ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1->200`) | **`138.8`** / `139.3 tok/s` | `107.4` / **`428.4 tok/s`** (`med 428.1`) | `92.6` / **`732.3 tok/s`** (`med 727.5`) | `99.3 / 111.5 ms` ; `27.8 / 31.7 ms` |
| **`code`** | **`103.6`** / `105.5 tok/s` | `68.1` / **`256.9 tok/s`** (`med 256.6`) | `53.3 (med)` / **`371.6 tok/s`** (`med 370.1`) | `94.9 / 113.3 ms` ; `28.4 / 42.3 ms` |
| **`prose`** | **`63.9`** / `63.6 tok/s` | `45.1` / **`137.7 tok/s`** (`med 138.3`) | `34.7` / **`204.8 tok/s`** (`med 205.9`) | `92.8 / 154.9 ms` ; `27.5 / 33.3 ms` |

### Single-Node TP=1 Benchmarks (1x DGX Spark GB10, `scripts/tp1.sh`, `1M` context, `T=1.0`, `top_p=0.95`)

**TP=1 Prefill Throughput (`sparkDash PrefillBench`):**

| Context | Prompt Tokens | TP=1 Track A Lossless (Raw / Cal med) | TP=1 Track B MXFP8 (Raw / Cal med) | Track A / Track B Median TTFT |
| --- | ---: | ---: | ---: | ---: |
| **4K** | `4,061` | `4,017.7` / `4,893.2 tok/s` | **`4,271.0`** / `5,203.3 tok/s` | `1.011 s` / `0.951 s` |
| **8K** | `8,161` | `4,262.2` / `4,706.8 tok/s` | **`4,484.6`** / `4,947.9 tok/s` | `1.915 s` / `1.820 s` |
| **16K** | `16,361` | **`4,299.1`** / `4,513.6 tok/s` | **`4,568.2`** / `4,796.4 tok/s` | `3.806 s` / `3.581 s` |
| **32K** | `32,736` | `4,250.2` / `4,352.4 tok/s` | **`4,452.5`** / `4,558.1 tok/s` | `7.702 s` / `7.352 s` |
| **64K** | `65,511` | `4,084.1` / `4,130.6 tok/s` | **`4,266.5`** / `4,314.4 tok/s` | `16.041 s` / `15.355 s` |
| **128K** | `131,036` | `3,723.8` / `3,743.1 tok/s` | **`3,873.6`** / `3,893.2 tok/s` | `35.189 s` / `33.828 s` |

**TP=1 Decode Throughput (`sparkDash DecodeBench`, aggregate avg / med):**

| Prompt Type | TP=1 Track A `C=1` / `C=4` / `C=8` | TP=1 Track B `C=1` / `C=4` / `C=8` | TP=1 Track A / B `C=1` ITL (`p50`) |
| --- | ---: | ---: | ---: |
| **`structured`** | `64.6` / `197.7` / **`343.7 tok/s`** | `74.6` / `225.4` / **`377.9 tok/s`** | `57.9 ms` / `49.1 ms` |
| **`code`** | `50.0` / `124.8` / **`188.4 tok/s`** | `57.0` / `142.2` / **`202.6 tok/s`** | `58.9 ms` / `50.1 ms` |
| **`prose`** | `30.3` / `68.3` / **`102.1 tok/s`** | `35.2` / `76.0` / **`110.1 tok/s`** | `57.0 ms` / `48.3 ms` |

> *ITL = inter-chunk SSE verify-step latency under MTP speculative decoding (`SPEC_K=15`, dynamic `NEURAL_K in {2,3,4}`, `SPARK_M5_MTP_NORM_MODE=1`, `SPARK_M5_VP_BF16_RESCORE=1`, `CopyDrafter max_drafts=31`). Full Wave 5A, 5B & 5C logs are recorded in [docs/sessions/2026-12-21-wave5a-directmesh-16k-embed-rs-lpt-csr.md](docs/sessions/2026-12-21-wave5a-directmesh-16k-embed-rs-lpt-csr.md), [docs/sessions/2026-12-21-wave5b-tma-moe-128x256-3band-rs-smqa.md](docs/sessions/2026-12-21-wave5b-tma-moe-128x256-3band-rs-smqa.md), and [docs/sessions/2026-12-21-wave5c-gdp-onorm-mxfp8-zerocopy-p2p-smqa.md](docs/sessions/2026-12-21-wave5c-gdp-onorm-mxfp8-zerocopy-p2p-smqa.md).*

### Memory Footprint (`TP=1` vs `TP=2`, `123.18 GiB` UMA / Node, `1M` Context, `24 GiB` KV Cap)

| Deployment Mode | Weights / Node | KV Cache Pool (`24 GiB` Cap) | Workspace + CUDA Graphs + DirectMesh/Runtime | Total Occupied / Node (Steady) | Free `MemAvailable` / Node (Steady) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TP=2 Track A** (`scripts/tp2.sh`, default) | `32.66 GiB` | `24.00 GiB` (**`3,463,366` tok**, `3.30x` @ `1M`) | `~14-17 GiB` (`ws`, `cg`, `896 MiB` DirectMesh, vLLM/RoCE) | **`~70-74 GiB`** | **`48 GiB`** (`head`), **`53 GiB`** (`worker`) |
| **TP=2 Track B** (`QUANTIZE_TRUNK_MXFP8=1`) | `~30.7 GiB` | `24.00 GiB` (**`3,463,366` tok**, `3.30x` @ `1M`) | `~14-17 GiB` | **`~68-73 GiB`** | **`49 GiB`** (`head`), **`54 GiB`** (`worker`) |
| **TP=1 Track A** (`scripts/tp1.sh`, default) | `61.24 GiB` | `24.00 GiB` (**`3,147,772` tok**, `3.00x` @ `1M`) | `~16.4 GiB` (`ws 2.06`, `cg 2.31`, non-torch/vLLM `12.0`) | **`~101 GiB`** | **`22 GiB`** (`free_memory 22.67 GiB`) |
| **TP=1 Track B** (`QUANTIZE_TRUNK_MXFP8=1`) | `59.35 GiB` | `24.00 GiB` (**`3,147,772` tok**, `3.00x` @ `1M`) | `~15.3 GiB` (`ws 2.06`, `cg 3.75`, non-torch/vLLM `9.48`) | **`~96 GiB`** | **`26 GiB`** (`free_memory 27.40 GiB`) |

> *Both `scripts/tp2.sh` and `scripts/tp1.sh` enforce coexistence-safe `min(KV_CACHE_MAX_BYTES=24 GiB, GPU_MEM_UTIL_LIMIT=0.89)`: when `allowable_kv >= 24 GiB`, the KV pool is capped at `24 GiB` to preserve `~22-54 GiB` of UMA headroom; when coexisting with another engine (`allowable_kv < 24 GiB`), it automatically falls back to `--gpu-memory-utilization 0.89` profiling with `memguard` active (`4 GiB` startup / `3 GiB` steady, `0` trips).*

### Integrity, Quality & Kernel Parity Verification

| Metric | Result |
| --- | --- |
| TP=2 Track A `quality_gate` (`top_logprobs=20`, vs Wave 5B Track A) | `mean_ppl=1.1609` (`dPPL=-1.28%`), **`KL(mean/p50/p95)=0.00083/0.00000/0.00475`**, `loops=0/10` |
| TP=2 Track B `quality_gate` (`top_logprobs=20`, vs TP=2 Track A) | `mean_ppl=1.1648` (`dPPL=+0.34%`), **`KL(mean/p50/p95)=0.00507/0.00002/0.03324`**, `loops=0/10` |
| TP=1 Track A `quality_gate` (`top_logprobs=20`, vs TP=2 Track A) | `mean_ppl=1.1511` (`dPPL=-0.84%`), **`KL(mean/p50/p95)=0.00204/0.00000/0.01236`**, `loops=0/10` |
| TP=1 Track B `quality_gate` (`top_logprobs=20`, vs TP=1 Track A) | `mean_ppl=1.1678` (`dPPL=+1.45%`), **`KL(mean/p50/p95)=0.00569/0.00002/0.03253`**, `loops=0/10` |
| Single-Stream `bench_m5nano.py` (Wave 5C Track A TP2, `T=0`) | `decode-code`: **`94.3 tok/s`**, `decode-code-edit`: **`498.6 tok/s`**, `decode-ko`: **`61.9 tok/s`**, `decode-en`: **`55.5 tok/s`**, `reasoning-low`: **`102.5 tok/s`**, `pixtral-vision` / `tool-calling`: **`PASS / PASS`** |
| SM121 Kernel & GPU Parity Gates (`verify_wave5c/5b/5a_gpu_parity.py`) | **`201` SM121 kernels `STACK=0, LOCAL=0` (`max_reg=132`)**; `5/5` Wave 5C + `5/5` Wave 5B + `5/5` Wave 5A GPU parity gates **PASSED** |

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

**TP2 Opt-In Track B (MXFP8 trunk quantization, `+10%` 16K prefill / `+15%` decode, `KL p50=0.00002`):**
```bash
EXTRA_ENV="SPARK_M5_QUANTIZE_TRUNK_MXFP8=1" ./scripts/tp2.sh up
```

**Single-Node TP1 (1x DGX Spark, `1M` context, `~96-101 GiB` occupied / `~22-26 GiB` free):**
```bash
./scripts/tp1.sh up
./scripts/tp1.sh status
./scripts/tp1.sh down
```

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
| `SPARK_M5_QUANTIZE_TRUNK_MXFP8` | `0` | Default `0` (lossless BF16 trunk Track A); set `1` for opt-in Track B MXFP8 trunk |
| `SPARK_M5_MOE_TMA_PREFILL` | `1` | Native SM121 2D hardware TMA `128x256` MoE + L2-resident ordered-ticket W2 combine |
| `SPARK_M5_PREFILL_BANDED_MOE_RS` | `1` | 3-band zero-copy `DirectMesh` split-scatter MoE W2 + 1-launch `tp2_3band_sum_rmsnorm_bf16` |
| `SPARK_M5_FUSE_GDP_ONORM_PREFILL` | `1` | 0-user-SMEM strided GDP `o_norm` (+ fused `F8_128x4` MXFP8 on Track B) |
| `SPARK_M5_FUSE_CLAMPED_RELU2_MXFP8` | `1` | 0-user-SMEM fused `clamped_relu2 + F8_128x4` MXFP8 across all 32 FFN layers (Track A & B) |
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
|-- csrc/                   # Native SM121 (sm_121a) C++/CUDA custom ops (m5nano_sm121_ops.cu, 201 kernels, 0 spills)
|-- overlay/                # vLLM Python overlay (Mistral Large 5 model, B12x MXFP8, DirectMesh SP overlap, MTPSpeculator)
|-- patches/                # sparknet-v0.9.4-multicta.patch (split-phase multi-CTA RoCE + Zero-SM DirectMesh P2P)
|-- scripts/                # build.sh, tp2.sh, tp1.sh, dev-sync.sh, host-prep.sh, memguard.sh, memguard-start.sh
|-- tools/                  # bench_sparkdash_protocol.py, bench_m5nano.py, quality_gate.py, verify_wave*_gpu_parity.py
`-- docs/                   # Engine development log (README.md, model.md, kernel-map.md, overlay.md, rejected.md, sessions/)
```

## License & Attribution

This repository uses a mixed licensing structure to respect upstream licenses:

- **First-party code, SM121 kernels, scripts, tools, and documentation** (marked with `SPDX-License-Identifier: LicenseRef-MITNC-1.0`) are licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE-MITNC-1.0) -- a source-available license that grants MIT-style permissions to everyone except Anthropic, PBC and its affiliates/models. Using the Claude Code CLI solely as a local harness with non-Anthropic third-party or self-hosted models (without sending the code to Anthropic APIs/servers) is explicitly permitted.
- **Third-party / upstream code, packaging recipes, and patches** (`Dockerfile`, `overlay/vllm/` upstream base & modifications, `patches/sparknet-v0.9.4-multicta.patch`) remain under their original licenses ([Apache License 2.0](LICENSE), MIT, BSD-3-Clause).

See [NOTICE](NOTICE) for full upstream attributions (`lastingchild/spark-ernie55`, `christopherowen/dgx-spark-networking`, `christopherowen/spark-ds41f`, `knapcio/ds41-fast`, `local-inference-lab/vllm`, `vllm-project/vllm`, `mistralai/NemoChonk-Nano-95B-A7B-Preview`, `tile-ai/tilelang`, `flashinfer-ai/flashinfer`) and licensing scope details.
