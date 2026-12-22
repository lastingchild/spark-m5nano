# Lossless Serving Standard (`PROFILE=lossless`)

`spark-m5nano` targets **`dNLL = 0.0000`** relative to the upstream vLLM serving recipe for `mistralai/NemoChonk-Nano-95B-A7B-Preview`. Every optimization enabled by default under `PROFILE=lossless` must satisfy the contract below.

## 1. Weight, Activation, and KV Cache Contract

| Component | Official Checkpoint (`params.json`) | `PROFILE=lossless` (Default) | `PROFILE=fast` (Opt-In) |
| --- | --- | --- | --- |
| Dense trunk (`attention`, `GDP`, `shared_experts`, `dense FFN`, `bottlenecks`) | `BF16` | **Unmodified `BF16`** | Load-time `MXFP8` (`E4M3` + `UE8M0`) |
| Routed MoE experts (`512` experts, `top-10`) | `MXFP4` (`experts_fake_quant: "mxfp4"`) | **Unmodified `MXFP4`** (reversible `w2_col` repack, 0-ULP zero-neuron skip) | Unmodified `MXFP4` |
| Target `lm_head` (`262,144` vocab) | `BF16` | **Untouched `BF16`** (certified 0-ULP Cauchy-Schwarz screen for `T=0`, exact `BF16` GEMV for `T>0` & `echo`) | Untouched `BF16` |
| KV cache & DSA indexer | `fp8_kv_cache: true`, `fp8_indexer: true` | **`fp8_ds_mla`** (matches `params.json`) | `fp8_ds_mla` |
| MTP draft layer & draft head | Draft-only (verified by target) | Draft-only `Q2`/`MXFP4` + exact `BF16` rescoring; every emitted token is **target-verified** via Sun et al. lossless block verification | Same |
| GLP weightless co-serving (opt-in) | N/A | Stock model alias executes `kGlp=false` / `glp_rows==0` (**0-ULP identical** to steering off) with isolated KV prefix-cache hashes (`vllm.weightless.BLOCK_HASH_KEY`) | Same |

## 2. Quantitative Acceptance Gates

### A. Teacher-Forced Prompt NLL (`Enntity/sparkmodelbench --lanes fidelity`)

Prompt NLL is **independent of MTP speculative decoding and greedy sampling**: it runs a single teacher-forced prefill pass (`/v1/completions`, `echo=true`, `logprobs=1`, `skip_tokens=32`) over the frozen 47-chunk corpus (`fidelity_corpus.json`, `52,384` scored tokens: `22,711` short + `29,673` 32K long).

Frozen reference values live in [`docs/nll_reference.json`](nll_reference.json):

| Reference / Mode | KV Cache | `short` NLL | `long_32k` NLL | `overall` NLL | `dNLL` vs `vanilla_vllm` | Repeatability |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| *SparkModelBench pure-BF16-KV anchor (`sparkchonk-030-strict`)* | `bf16` | `1.448716` | `0.645611` | `0.993796` | *(BF16 KV)* | - |
| **Wave 6C `PROFILE=lossless`** (Ozaki-2 + Router-Order full) | `fp8_ds_mla` | `1.452017` | `0.646690` | `0.995838` | **`-0.000283`** | **`0.000000`** |
| **Wave 6E `PROFILE=lossless`** (Release default, 2-CTA/SM Ozaki-2 + 2-Scan DSA) | `fp8_ds_mla` | `1.452017` | `0.647109` | **`0.996076`** | **`-0.000045`** (`0.0000` @ 4dp) | **`0.000000`** |
| **Upstream `vanilla_vllm`** (`NO_SPEC=1`, all SM121 custom kernels OFF) | `fp8_ds_mla` | `1.452346` | `0.646937` | `0.996121` | `+0.000000` | - |
| *Wave 6 `PROFILE=fast` (opt-in `MXFP8` trunk)* | `fp8_ds_mla` | `1.456565` | `0.648111` | `0.998615` | `+0.002494` | - |

- **Primary gate (`tools/quality_gate.py fidelity --repeats 2`)**: Enforces one-sided NLL degradation bound **`dNLL_overall <= +0.00005`** (`<= +0.0000` at 4dp; lower/negative `dNLL` is strictly better), **`non_finite == 0`**, and **`max_rep_chunk_diff <= 1e-6`** (`0.000000` repeatability across all 47 chunks).
- **Monotonic precision proof**: `Pure BF16 KV (0.993796) < Wave 6C Ozaki-2 (0.995838) < Wave 6E (0.996076) < Upstream vanilla_vllm (0.996121)`. Because NLL = `-mean(log p(x_t | x_<t))`, negative `dNLL` reflects 22-bit Ozaki-2 + FP32 48x48 inverse recovering rounding loss from upstream 8-bit BF16 Triton chunked GDP.
- **Secondary gate (vs SparkModelBench pure-BF16-KV anchor)**: Both `short` (`+0.0033`) and `long_32k` (`+0.0015`) stay far below the `+0.015` full-credit lossless threshold.

### B. Greedy Decode Quality Gate (`tools/quality_gate.py`)

- **Median KL divergence**: **`KL p50 = 0.00000`**, `loops = 0/10`.
- **Why `dPPL` is not literally `0.00%` under `VLLM_BATCH_INVARIANT=0`**:
  Under standard non-batch-invariant BF16 execution (`VLLM_BATCH_INVARIANT=0`), dynamic verification batch sizes (`M = 1 + draft_len`), FP32 reduction order (`fmaf` vs Tensor Core `mma`), and TP=2 RoCE AllReduce introduce `+-1 ULP` BF16 logit differences. On a near-tie greedy token (e.g. `50.1%` vs `49.9%`), a `+-1 ULP` flip selects an alternate valid phrasing, causing `mean_ppl` across 10 generated continuations to vary naturally by `+-0.2%` to `+-0.6%` even when `KL p50 = 0.00000` and teacher-forced `dNLL = 0.0000`.
- By contrast, **`PROFILE=fast` (`MXFP8` trunk)** introduces genuine weight quantization (`KL mean = 0.005-0.006`, ~2.5-3x higher than `PROFILE=lossless`, while still maintaining `loops = 0/10` and `|dPPL| < 1%`).

### C. Kernel & Zero-Spill Gate

- Every compiled SM121 kernel in `m5nano_sm121_ops.so` must pass **`STACK=0, LOCAL=0`** (`csrc/build_ops.py verify_zero_spills`).
- Every new kernel wave must pass its dedicated GPU parity harness (`tools/verify_wave*_gpu_parity.py`) before merge.
