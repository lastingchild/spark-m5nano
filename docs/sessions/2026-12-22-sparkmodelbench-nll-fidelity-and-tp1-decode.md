# SparkModelBench TP=1 Decode & Teacher-Forced Fidelity NLL Baseline (2026-12-22)

## Summary

1. Standardized serving profiles in `scripts/tp2.sh`, `scripts/tp1.sh`, and `README.md` to **`PROFILE=lossless`** (default BF16 trunk) vs **`PROFILE=fast`** (opt-in `SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`).
2. Ran **`Enntity/sparkmodelbench`** (`--lanes decode`, RigMark `protocol 1.3.0`, `T=0`, `reasoning_effort=low`, `8192`-token cap, 5 runs per workload, clocks unlocked ~2,480 MHz) in parallel on single-node TP=1 `lossless` and `fast`.
3. Established and recorded the frozen **vanilla upstream vLLM** teacher-forced Prompt NLL reference (`docs/nll_reference.json`) via `Enntity/sparkmodelbench --lanes fidelity` (46 short chunks + 1x 32K codebase document = `52,384` scored tokens, `skip_tokens=32`).

## 1. SparkModelBench TP=1 Decode Results (`--lanes decode`, 15/15 Gates PASS)

| Workload | TP=1 Lossless (`PROFILE=lossless`) | TP=1 Fast (`PROFILE=fast`, `MXFP8`) | Fast vs Lossless |
| --- | ---: | ---: | ---: |
| **PROSE** (median / range) | `47.3 tok/s` (`37.3-50.0`, 5/5) | **`58.1 tok/s`** (`43.3-60.6`, 5/5) | **`+22.8%`** |
| **CODE** (median / range) | `46.2 tok/s` (`45.9-47.5`, 5/5) | **`55.8 tok/s`** (`54.9-56.4`, 5/5) | **`+20.8%`** |
| **STRUCTURED** (median / range) | `55.4 tok/s` (`55.1-55.7`, 5/5) | **`66.3 tok/s`** (`64.5-67.1`, 5/5) | **`+19.7%`** |

## 2. Teacher-Forced Prompt NLL Fidelity (`--lanes fidelity`, 52,384 Scored Tokens)

Reference corpus: `fidelity_corpus.json` (`sha256=123bf1032502...`, `skip_tokens=32`, `short=22,711` tok, `long_32k=29,673` tok, `overall=52,384` tok).

| Engine / Mode | KV Cache | `short` NLL | `long_32k` NLL | `overall` NLL | `dNLL` vs `vanilla_vllm` |
| --- | :---: | ---: | ---: | ---: | ---: |
| **Upstream `vanilla_vllm`** (`NO_SPEC=1`, all SM121 custom kernels OFF) | `fp8_ds_mla` | `1.452346` | `0.646937` | `0.996121` | **`+0.000000`** |
| **Wave 5C (`w2_row`, `SPARSE_W2=0`)** | `fp8_ds_mla` | `1.453184` | `0.646893` | `0.996459` | `+0.000338` |
| **Wave 5D (`w2_col, mr=0`)** | `fp8_ds_mla` | `1.452620` | `0.646773` | `0.996147` | **`+0.000026`** |
| **Wave 5D default (`w2_col, mr=8`)** | `fp8_ds_mla` | `1.453010` | `0.646275` | `0.996034` | **`-0.000087`** |
| *SparkModelBench leaderboard anchor (`sparkchonk-030-strict`)* | `bf16` | `1.448716` | `0.645611` | `0.993796` | *(BF16 KV)* |

### Notes
- The official `NemoChonk-Nano-95B-A7B-Preview` checkpoint `params.json` specifies `"fp8_kv_cache": true` and `"fp8_indexer": true`, matching vLLM's `--kv-cache-dtype fp8_ds_mla`.
- Relative to upstream `vanilla_vllm` (`fp8_ds_mla`), Wave 5D default (`w2_col`) achieves **`dNLL = -0.000087`** overall (`+0.000026` with `mr=0`, i.e., `0.0000` to 4 decimal places).
- Relative to SparkModelBench's pure-BF16-KV anchor (`1.4487 / 0.6456`), Wave 5D `fp8_ds_mla` sits at `+0.0043` (`short`) and `+0.0007` (`long_32k`), well within the `+0.015` full-credit lossless threshold.
- Frozen reference values are saved in `docs/nll_reference.json` for all future waves.
