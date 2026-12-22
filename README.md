# spark-m5nano

Standalone vLLM + native SM121 CUDA runtime for serving **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (Mistral 5 Nano: 95.2B total / 6.7B active) at TP2 (and single-node TP1) on **NVIDIA DGX Spark (`GB10`, `SM121` / ARM64)** nodes connected over direct dual-port 200GbE ConnectX-7 RoCEv2.

## Highlights

| Area | Details |
| --- | --- |
| **1M Context & KV Cap** | Native `1M` context + coexistence-safe `24 GiB` KV pool cap: `BLOCK_SIZE=256`, `fp8_ds_mla` KV cache (`3.30x` @ TP2 / `3.00x` @ TP1), automatic `0.89` coexistence fallback + `memguard`. |
| **Lossless Speculative & Fast Profile** | Lossless speculative decoding (`PROFILE=lossless`) & opt-in `MXFP8` trunk (`PROFILE=fast`): `dNLL = 0.0000` vs upstream vLLM (`docs/lossless-standard.md`), 2-stage 0-ULP target screen, `Q2` MTP draft head + `K=1..5` adaptive depth, `T>0` stochastic MTP + `SafePrefixTopP`, and `CopyDrafter`. |
| **GLP Weightless Co-Serving** | `spark-ds41f` / `vllm.weightless`: serve stock (0-ULP lossless) and GLP-steered aliases simultaneously from one engine with `0 B` extra weights and isolated KV prefix-cache hashes. |

## Verified Release Benchmarks (`8f3312602-m5nano`, Wave 6E/6F + GLP, `2026-12-22`)

Standard benchmark protocol and criteria follow [`spark-ernie55`](https://github.com/lastingchild/spark-ernie55) (`tools/bench_sparkdash_protocol.py`, `tools/bench_m5nano.py`, and `tools/quality_gate.py`: clocks unlocked, automatic thermal gating `GPU <= 60C, CPU <= 70C` via `.env.local`, `DEV_TREE=0 DEV_UNFREEZE=0`, default **`1M` (`1,048,576`) context** with `24 GiB` KV pool cap, measured with GLP co-serving enabled on the stock alias).

### TP=2 Prefill Throughput (2x DGX Spark GB10, `sparkDash PrefillBench`, `1M` context)

| Context | Prompt Tokens | Lossless Default (Raw / Calibrated med) | Fast (`MXFP8`, Raw / Calibrated med) | Lossless / Fast Median TTFT | Repeats |
| --- | ---: | ---: | ---: | ---: | :---: |
| **4K** | `4,061` | `6,241.8` / `7,332.3 tok/s` | **`6,747.4`** / `8,171.6 tok/s` | `0.651 s` / **`0.602 s`** | 3 |
| **8K** | `8,161` | `6,212.6` / `6,706.7 tok/s` | **`7,745.4`** / `8,601.8 tok/s` | `1.314 s` / **`1.054 s`** | 3 |
| **16K** | `16,361` | `6,742.6` / `7,022.6 tok/s` | **`7,804.0`** / `8,215.0 tok/s` | `2.427 s` / **`2.096 s`** | 3 |
| **32K** | `32,736` | `6,798.3` / `6,937.7 tok/s` | **`6,980.7`** / `7,140.4 tok/s` | `4.815 s` / **`4.689 s`** | 3 |
| **64K** | `65,511` | **`6,595.9`** / `6,660.8 tok/s` | `6,386.4` / `6,452.4 tok/s` | **`9.932 s`** / `10.258 s` | 2 |
| **128K** | `131,036` | **`6,120.8`** / `6,148.6 tok/s` | `5,789.1` / `5,816.1 tok/s` | **`21.408 s`** / `22.635 s` | 2 |

> *Warm prefix-cache replay (`bench_m5nano.py`, `BLOCK_SIZE=256`, `retention=16896`): Lossless `8K` **`18,105.2 tok/s`** (`0.464 s`, `hit=6,144`), `16K` **`26,625.2 tok/s`** (`0.608 s`, `hit=13,824`).*

### TP=2 Decode Throughput (`sparkDash DecodeBench`, `maxTokens=2048`, `thinking=false`, `T=1.0`, `top_p=0.95`, `C=1 n=10, C=4/8 n=3`, `1M` context)

**Lossless Profile (Default, BF16 trunk, `PROFILE=lossless`):**

| Prompt Type | `C=1` (avg / med) | `C=4` (per-stream med / agg med) | `C=8` (per-stream med / agg med) | `C=1` TTFT (`p50`/`p95`) / ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1->200`) | **`126.3`** / `126.4 tok/s` | `99.5` / **`396.7 tok/s`** (`avg 398.7`) | `87.4` / **`692.8 tok/s`** (`avg 692.3`) | `94.9 / 104.9 ms` ; `30.5 / 34.9 ms` |
| **`code`** | **`96.6`** / `97.0 tok/s` | `68.4` / **`258.8 tok/s`** (`avg 259.0`) | `52.4` / **`392.6 tok/s`** (`avg 391.9`) | `91.2 / 109.6 ms` ; `31.3 / 43.1 ms` |
| **`prose`** | **`57.4`** / `57.5 tok/s` | `42.3` / **`138.5 tok/s`** (`avg 138.6`) | `35.0` / **`204.2 tok/s`** (`avg 197.3`) | `88.7 / 111.8 ms` ; `30.2 / 35.0 ms` |

**Fast Profile (Opt-In `MXFP8` trunk + Row-Scaled FP8 `lm_head`, `PROFILE=fast`):**

| Prompt Type | `C=1` (avg / med) | `C=4` (per-stream med / agg med) | `C=8` (per-stream med / agg med) | `C=1` TTFT (`p50`/`p95`) / ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: |
| **`structured`** (`count 1->200`) | **`159.8`** / `160.1 tok/s` | `113.3` / **`454.6 tok/s`** (`avg 452.4`) | `100.4` / **`792.8 tok/s`** (`avg 793.8`) | `96.1 / 105.4 ms` ; `24.0 / 27.9 ms` |
| **`code`** | **`116.6`** / `116.7 tok/s` | `74.5` / **`285.4 tok/s`** (`avg 287.4`) | `58.3` / **`430.5 tok/s`** (`avg 432.3`) | `83.5 / 124.1 ms` ; `24.9 / 37.8 ms` |
| **`prose`** | **`73.0`** / `72.8 tok/s` | `48.6` / **`149.6 tok/s`** (`avg 150.1`) | `39.7` / **`239.0 tok/s`** (`avg 227.5`) | `85.4 / 109.8 ms` ; `24.0 / 27.5 ms` |

### Single-Node TP=1 Benchmarks (1x DGX Spark GB10, `scripts/tp1.sh`, `1M` context, `T=1.0`, `top_p=0.95`)

**TP=1 Prefill Throughput (`sparkDash PrefillBench`):**

| Context | Prompt Tokens | TP=1 Lossless Default (Raw / Cal med) | TP=1 Fast `MXFP8` (Raw / Cal med) | Lossless / Fast Median TTFT |
| --- | ---: | ---: | ---: | ---: |
| **4K** | `4,061` | `3,854.3` / `4,563.4 tok/s` | **`4,454.0`** / `5,357.5 tok/s` | `1.054 s` / `0.912 s` |
| **8K** | `8,161` | `4,205.4` / `4,592.9 tok/s` | **`4,429.1`** / `4,832.4 tok/s` | `1.941 s` / `1.843 s` |
| **16K** | `16,361` | `4,103.0` / `4,278.7 tok/s` | **`4,496.2`** / `4,694.6 tok/s` | `3.988 s` / `3.639 s` |
| **32K** | `32,736` | `4,002.2` / `4,083.9 tok/s` | **`4,441.5`** / `4,536.1 tok/s` | `8.180 s` / `7.370 s` |
| **64K** | `65,511` | `3,824.7` / `3,861.7 tok/s` | **`4,234.3`** / `4,276.8 tok/s` | `17.128 s` / `15.471 s` |
| **128K** | `131,036` | `3,488.0` / `3,503.3 tok/s` | **`3,826.5`** / `3,843.7 tok/s` | `37.567 s` / `34.245 s` |

**TP=1 Decode Throughput (`sparkDash DecodeBench`, aggregate med):**

| Prompt Type | TP=1 Lossless `C=1` / `C=4` / `C=8` | TP=1 Fast `C=1` / `C=4` / `C=8` | TP=1 Lossless / Fast `C=1` ITL (`p50`) |
| --- | ---: | ---: | ---: |
| **`structured`** | **`69.9`** / `205.8` / **`365.2 tok/s`** | **`89.4`** / `242.1` / **`434.9 tok/s`** | `53.6 ms` / `41.9 ms` |
| **`code`** | **`52.6`** / `133.7` / **`217.9 tok/s`** | **`67.1`** / `163.9` / **`236.4 tok/s`** | `55.0 ms` / `42.9 ms` |
| **`prose`** | **`32.3`** / `67.6` / **`118.7 tok/s`** | **`41.5`** / `86.6` / **`134.4 tok/s`** | `53.0 ms` / `41.0 ms` |

> *`Enntity/sparkmodelbench --lanes decode` (`T=0.0, reasoning_effort=low`, 15/15 PASS, TP=1): **Lossless** `PROSE 53.8 / CODE 49.0 / STRUCTURED 56.8 tok/s`; **Fast** `PROSE 60.3 / CODE 57.3 / STRUCTURED 68.2 tok/s`.*
> *ITL = inter-chunk SSE verify-step latency under MTP speculative decoding (`SPEC_K=15`, dynamic `NEURAL_K in {1..5}` at `C=1` / `{2..4}` at `C>1`, `Q2` draft head + Top-4 BF16 rescore, `CopyDrafter max_drafts=31`). Full Wave 5A--6E & GLP logs are recorded in [docs/sessions/2026-12-22-wave6-lossless-0dnll-and-decode-release.md](docs/sessions/2026-12-22-wave6-lossless-0dnll-and-decode-release.md) and prior session logs under `docs/sessions/`.*

### Memory Footprint (`TP=1` vs `TP=2`, `123.18 GiB` UMA / Node, `1M` Context, `24 GiB` KV Cap)

| Deployment Mode | Weights / Node | KV Cache Pool (`24 GiB` Cap) | Workspace + CUDA Graphs + DirectMesh/Runtime | Total Occupied / Node (Steady) | Free `MemAvailable` / Node (Steady) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TP=2 Lossless** (`scripts/tp2.sh`, default) | `32.91 GiB` | `24.00 GiB` (**`3,463,366` tok**, `3.30x` @ `1M`) | `~16.1 GiB` (`ws 2.06`, `cg`, `896 MiB` DirectMesh, vLLM/RoCE) | **`~73 GiB`** | **`48.4 GiB`** (`head`), **`53 GiB`** (`worker`) |
| **TP=2 Fast** (`PROFILE=fast`, `MXFP8` + FP8 `lm_head`) | `31.58 GiB` | `24.00 GiB` (**`3,463,366` tok**, `3.30x` @ `1M`) | `~16.2 GiB` (`ws 2.06`, `cg`, `896 MiB` DirectMesh, vLLM/RoCE) | **`~72 GiB`** | **`49.8 GiB`** (`head`), **`54 GiB`** (`worker`) |
| **TP=1 Lossless** (`scripts/tp1.sh`, default) | `61.06 GiB` | `24.00 GiB` (**`3,147,772` tok**, `3.00x` @ `1M`) | `~14.2 GiB` (`ws 2.06`, `cg 0.68`, non-torch/vLLM `11.5`) | **`~100 GiB`** | **`22.8 GiB`** (`free_memory`) |
| **TP=1 Fast** (`PROFILE=fast`, `MXFP8` + FP8 `lm_head`) | `58.43 GiB` | `24.00 GiB` (**`3,147,772` tok**, `3.00x` @ `1M`) | `~15.8 GiB` (`ws 2.06`, `cg 3.61`, non-torch/vLLM `12.2`) | **`~98 GiB`** | **`24.8 GiB`** (`free_memory`) |

> *Both `scripts/tp2.sh` and `scripts/tp1.sh` enforce coexistence-safe `min(KV_CACHE_MAX_BYTES=24 GiB, GPU_MEM_UTIL_LIMIT=0.89)`: when `allowable_kv >= 24 GiB`, the KV pool is capped at `24 GiB` to preserve `~22-54 GiB` of UMA headroom; when coexisting with another engine (`allowable_kv < 24 GiB`), it automatically falls back to `--gpu-memory-utilization 0.89` profiling with `memguard` active (`4 GiB` startup / `3 GiB` steady, `0` trips).*

### Integrity, Quality & Kernel Parity Verification

| Metric | TP=2 Lossless (`default`) | TP=2 Fast (`PROFILE=fast`) | TP=1 Lossless (`default`) | TP=1 Fast (`PROFILE=fast`) |
| --- | --- | --- | --- | --- |
| **Prompt NLL** (`52,384` tok vs `vanilla_vllm 0.996121`) | *(identical weights/ops to TP=1)* | *(identical weights/ops to TP=1)* | **`0.996076`** (**`dNLL = -0.000045`**, `0.0000` @ 4dp) | `0.998083` (`dNLL = +0.001962`, `< +0.015`) |
| **Repeatability & Finite** (`fidelity --repeats 2`) | - | - | **`0.000000 / 0.000000`**, `non_finite = 0` (**PASS**) | `short 0.000000` / `32K 0.001074`, `non_finite = 0` |
| **KLD (`mean / p50 / p95`)** (`quality_gate`, `top_k=20`) | *(TP=2 reference)* | `0.00415 / 0.00001 / 0.02304` (vs TP=2 Lossless) | `0.00313 / 0.00000 / 0.01797` (vs TP=2 Lossless) | `0.00617 / 0.00003 / 0.03412` (vs TP=1 Lossless) |
| **Distribution Distance** (`TVD` / `sqrt_JSD`) | *(TP=2 reference)* | `TVD 1.59% (p50 0.005%)` / `sqrt_JSD 0.01679` | `KL p50 = 0.00000` | `KL p50 = 0.00003` |
| **`dPPL` & Repetition Loops** (`10` prompts) | `mean_ppl 1.1629`, **`loops = 0/10`** | `dPPL -0.43%`, **`loops = 0/10`** | `dPPL -0.77%`, **`loops = 0/10`** | `dPPL +1.24%`, **`loops = 0/10`** |
| **SparkModelBench** (`--lanes decode`, 15 gates) | - | - | **`15/15 PASS`** (`53.8 / 49.0 / 56.8 tok/s`) | **`15/15 PASS`** (`60.3 / 57.3 / 68.2 tok/s`) |
| **GLP Co-Serving & Mixed Stress** | `C=8` mixed `8/8` PASS, stock `0-ULP` & KV iso | **`16/16` PASS** (`2x C=8`, `think ON/OFF`, `3.3K/8.8K`, `base+wl`), canary exact | `24/24` kernel parity PASS | Co-serving smoke PASS |
| **SM121 Kernels & GPU Parity** (`verify_wave5a..6f`) | **`300` kernels `STACK=0, LOCAL=0`** (`max_reg=165`), Wave 5A--6E **PASS** | **`300` kernels `STACK=0, LOCAL=0`**, Wave 6F `7/7` **PASS** | **`300` kernels `STACK=0, LOCAL=0`**, Wave 5A--6E **PASS** | **`300` kernels `STACK=0, LOCAL=0`**, Wave 6F `7/7` **PASS** |

#### Lossless Standard (`PROFILE=lossless`)

`PROFILE=lossless` (default) enforces **`dNLL <= +0.00005` (`0.0000` at 4dp, zero degradation)** and **`repeatability = 0.000000`** vs the upstream vLLM serving recipe (`--kv-cache-dtype fp8_ds_mla`, matching `params.json`'s `"fp8_kv_cache": true`):

- **Unmodified target weights**: `BF16` trunk + `MXFP4` routed MoE + untouched `BF16` target `lm_head` (zero target weight requantization; draft-only quantization is verified via Sun et al. lossless block verification).
- **Teacher-forced Prompt NLL gate** (enforced by `tools/quality_gate.py fidelity --repeats 2`, frozen in [`docs/nll_reference.json`](docs/nll_reference.json)): **Wave 6E Lossless** achieves **`dNLL = -0.000045`** (`0.0000` @ 4dp) and **`0.000000 / 0.000000`** repeatability across all 47 chunks (`52,384` tokens), with monotonic ordering `Pure BF16 KV (0.993796) < Wave 6E Ozaki-2 (0.996076) < Upstream vanilla_vllm (0.996121)`.
- **Opt-in `PROFILE=fast` (`MXFP8` trunk + Row-Scaled FP8 `lm_head`)**: Achieves `+20-27%` higher decode throughput (`TP=2 C=1 structured 159.8 / code 116.6 / prose 73.0 tok/s`) with `dNLL = +0.001962` (`KL p50 = 0.00001`, `TVD p50 = 0.005%`, `loops = 0/10`), well within SparkModelBench's `+0.015` full-credit bound while isolated from the strict lossless default. See [`docs/lossless-standard.md`](docs/lossless-standard.md) for the full contract.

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
|-- LICENSE                 # MIT + NO CLAUDE License (MITNC-1.0, primary repo license)
|-- LICENSE-MITNC-1.0       # MIT + NO CLAUDE License (MITNC-1.0)
|-- LICENSE-APACHE-2.0      # Apache-2.0 (upstream / third-party code)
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
- **Third-party / upstream code, packaging recipes, and patches** (`Dockerfile`, `overlay/vllm/` upstream base & modifications, `patches/sparknet-v0.9.4-multicta.patch`) remain under their original licenses ([Apache License 2.0](LICENSE-APACHE-2.0), MIT, BSD-3-Clause).

See [NOTICE](NOTICE) for full upstream attributions (`lastingchild/spark-ernie55`, `christopherowen/dgx-spark-networking`, `christopherowen/spark-ds41f`, `knapcio/ds41-fast`, `local-inference-lab/vllm`, `vllm-project/vllm`, `mistralai/NemoChonk-Nano-95B-A7B-Preview`, `tile-ai/tilelang`, `flashinfer-ai/flashinfer`) and licensing scope details.
