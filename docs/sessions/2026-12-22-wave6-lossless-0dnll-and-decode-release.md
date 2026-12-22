# Session Log: Wave 6A--6E Release Verification (`0.0000` dNLL, `0.000000` Repeatability, Q2 Draft Head & Full TP=2/TP=1 Benchmarks)

- **Date**: 2026-12-22
- **Branch / Image**: `wave3` (`520d815`), `spark-m5nano:8f3312602-m5nano` (`258` SM121 kernels, `max_reg=165`, `STACK=0, LOCAL=0`)
- **Model**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`1M` context, `24 GiB` KV pool cap, GLP co-serving enabled on stock alias)

## 1. Wave 6A--6E Engineering Summary

| Wave | Commit | Key Changes | Verification |
| --- | :---: | --- | --- |
| **6A** | `f34cb53` | 2-bit Lloyd-Max `Q2` MTP draft `lm_head` + fused Top-4 BF16 rescore (`-191 MiB` @ TP=1), 2-stage planar (`hi4 -> lo2 -> BF16`) 0-ULP target screen, small-M `compute_logits_local` BF16 GEMV, adaptive `K=1..5` MTP | `5/5` `verify_wave6a_gpu_parity.py` PASS; `SparkModelBench` TP=1 Lossless `PROSE 47.3 -> 53.8 (+13.7%)`, `CODE 46.2 -> 49.0 (+6.1%)`, `STRUCTURED 55.4 -> 56.8 (+2.5%)` |
| **6B** | `ac76cc1` | Lower 2D-TMA MoE + TP=1 eager prefill threshold `512 -> 129`, `SPARK_M5_MOE_SPARSE_PREFILL_MAX_ROWS=0`, deterministic `sm121_dsa_indexer_topk_prefill_kernel`, `TILE_M=8` single-pass Q2 draft head, `LMHEAD_MAX_M=8`, scope `K=1/K=5` to `C=1` | `5/5` `verify_wave6b_gpu_parity.py` PASS; eliminated `M<512` `+-0.025` NLL jitter (`repeatability = 0.000000`); recovered & beat Wave 5D across `C=1/4/8` |
| **6C** | `2d91377` | 0-ULP router-order (`k=0..9` `fmaf`) 2D-TMA MoE combine (`SPARK_M5_MOE_TMA_ROUTER_ORDER=1`) + Ozaki-2 scaled dual-FP16 (22-bit mantissa) Tensor Core GDP WY + exact FP32 48x48 forward-sub inverse (`SPARK_M5_GDP_WY_OZAKI2=1`); fixed `sm121_moe_tma_build_plan_kernel` `STACK=32 -> 0` | `5/5` `verify_wave6c_gpu_parity.py` PASS (`ssm_err 1.13e-3 -> 1.31e-6`, `860x`); `fidelity` `overall = 0.995838` (`dNLL = -0.000283`, `repeatability = 0.000000`) |
| **6D** | `895e347` | L2-capped `SPARK_M5_MOE_TMA_ROUTER_MAX_M=1536` (`-57.75 MiB` `slot_w2`), `float4` 4096-bin DSA Top-K, faster Ozaki-2 prep/scan; 3-way prefill A/B isolated 128K cost (`DSA Top-K +5.12s`, `Ozaki-2 +2.85s`, `Router-Order +1.46s`) | `5/5` `verify_wave6d_gpu_parity.py` PASS; 128K TP=1 prefill recovered `44.73s -> 39.49s` (`-5.25s`), flagged `+0.000212` `dNLL` shift from 3-block inverse reassociation |
| **6E** | `520d815` | Restored 0-byte-diff Wave 6C Ozaki-2 bit-exactness with 2-CTA/SM 48 KiB phased-union scan (`48,080 B`, 1-wave 96-CTA on 48 SMs) + 1,024-thread 2-Scan Direct-SMEM-Emit DSA Top-K | `verify_wave6e_gpu_parity.py` PASS (`258` kernels `0` spills); **`fidelity` `dNLL = -0.000045` (`0.0000` @ 4dp), `repeatability = 0.000000`**; 128K TP=1 prefill recovered to `37.57s` (`3,488.0 tok/s`, `-7.17s` vs 6C) |

## 2. Prompt NLL Fidelity & Quality Gate Progression (`tools/quality_gate.py fidelity --repeats 2`)

| Configuration | `short` NLL | `long_32k` NLL | `overall` NLL | `dNLL` vs `vanilla_vllm` | Repeatability (max chunk diff) | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| *SparkModelBench pure-BF16-KV anchor* | `1.448716` | `0.645611` | `0.993796` | *(BF16 KV)* | - | ref |
| **Upstream `vanilla_vllm`** (`fp8_ds_mla`, `NO_SPEC=1`) | `1.452346` | `0.646937` | `0.996121` | `+0.000000` | - | ref |
| Wave 6A `PROFILE=lossless` (pre-determinism fix) | `1.451534` / `1.453119` | `0.646381` / `0.646491` | `0.995454` / `0.996203` | `-0.000667` / `+0.000082` | `0.021066` | FAIL |
| Wave 6B `PROFILE=lossless` | `1.453632` | `0.646659` | `0.996521` | `+0.000400` | `0.000000` | FAIL |
| Wave 6C `PROFILE=lossless` | `1.452017` | `0.646690` | `0.995838` | `-0.000283` | `0.000000` | PASS |
| Wave 6D `PROFILE=lossless` | `1.452976` | `0.646829` | `0.996333` | `+0.000212` | `0.000000` | FAIL |
| **Wave 6E `PROFILE=lossless` (Release)** | **`1.452017`** | **`0.647109`** | **`0.996076`** | **`-0.000045`** (`0.0000` @ 4dp) | **`0.000000`** | **PASS** |
| Wave 6 `PROFILE=fast` (`MXFP8` trunk) | `1.456565` | `0.648111` | `0.998615` | `+0.002494` | - | opt-in |

- **Greedy `quality_gate` (`top_logprobs=20`)**:
  - TP=2 Lossless vs TP=1 Lossless: `dPPL = -0.77%`, `KL(mean/p50/p95) = 0.00313 / 0.00000 / 0.01797`, `loops = 0/10`.
  - TP=2 Fast vs TP=2 Lossless: `dPPL = +0.16%`, `KL(mean/p50/p95) = 0.00547 / 0.00002 / 0.03011`, `loops = 0/10`.

## 3. Final Wave 6E Release Benchmarks (`sparkDash` Protocol, Thermal-Gated `GPU<=60C CPU<=70C`)

### TP=2 Prefill (`4K..128K`, Raw / Calibrated med, TTFT)
| Context | TP=2 Lossless | TP=2 Fast (`MXFP8`) |
| --- | ---: | ---: |
| **4K** (`4,061`) | `6,241.8` / `7,332.3 tok/s` (`0.651 s`) | `6,427.4` / `7,675.5 tok/s` (`0.632 s`) |
| **8K** (`8,161`) | `6,212.6` / `6,706.7 tok/s` (`1.314 s`) | `7,179.6` / `7,893.1 tok/s` (`1.137 s`) |
| **16K** (`16,361`) | `6,742.6` / `7,022.6 tok/s` (`2.427 s`) | `7,244.1` / `7,589.3 tok/s` (`2.259 s`) |
| **32K** (`32,736`) | `6,798.3` / `6,937.7 tok/s` (`4.815 s`) | `6,561.0` / `6,699.0 tok/s` (`4.989 s`) |
| **64K** (`65,511`) | `6,595.9` / `6,660.8 tok/s` (`9.932 s`) | `6,067.2` / `6,125.5 tok/s` (`10.798 s`) |
| **128K** (`131,036`) | `6,120.8` / `6,148.6 tok/s` (`21.408 s`) | `5,528.0` / `5,552.1 tok/s` (`23.704 s`) |

### TP=2 Decode (`T=1.0, top_p=0.95, maxTokens=2048`)
| Profile / Prompt | `C=1` (avg / med) | `C=4` (ps med / agg med) | `C=8` (ps med / agg med) | `C=1` ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: |
| **Lossless `structured`** | `126.3` / `126.4` | `99.5` / `396.7` (`avg 398.7`) | `87.4` / `692.8` (`avg 692.3`) | `30.5 / 34.9 ms` |
| **Lossless `code`** | `96.6` / `97.0` | `68.4` / `258.8` (`avg 259.0`) | `52.4` / `392.6` (`avg 391.9`) | `31.3 / 43.1 ms` |
| **Lossless `prose`** | `57.4` / `57.5` | `42.3` / `138.5` (`avg 138.6`) | `35.0` / `204.2` (`avg 197.3`) | `30.2 / 35.0 ms` |
| **Fast `structured`** | `148.1` / `148.5` | `113.0` / `450.7` (`avg 451.3`) | `96.4` / `760.0` (`avg 759.1`) | `25.9 / 29.7 ms` |
| **Fast `code`** | `110.6` / `110.6` | `73.5` / `276.8` (`avg 276.7`) | `55.7` / `414.5` (`avg 412.2`) | `26.9 / 38.0 ms` |
| **Fast `prose`** | `68.7` / `68.5` | `47.7` / `149.9` (`avg 155.3`) | `38.2` / `172.7` (`avg 183.7`) | `25.7 / 31.1 ms` |

### TP=1 Prefill & Decode
- **TP=1 Lossless Prefill**: `4K 3,854.3` (`1.054s`), `8K 4,205.4` (`1.941s`), `16K 4,103.0` (`3.988s`), `32K 4,002.2` (`8.180s`), `64K 3,824.7` (`17.128s`), `128K 3,488.0 tok/s` (`37.567s`).
- **TP=1 Fast Prefill**: `4K 4,145.5` (`0.980s`), `8K 4,464.5` (`1.828s`), `16K 4,325.4` (`3.783s`), `32K 4,178.0` (`7.835s`), `64K 3,974.1` (`16.484s`), `128K 3,608.8 tok/s` (`36.310s`).
- **TP=1 Lossless Decode (`C=1 / C=4 agg / C=8 agg`)**: `structured 69.9 / 205.8 / 365.2`, `code 52.6 / 133.7 / 217.9`, `prose 32.3 / 67.6 / 118.7 tok/s`.
- **TP=1 Fast Decode (`C=1 / C=4 agg / C=8 agg`)**: `structured 82.5 / 241.8 / 402.2`, `code 61.4 / 140.0 / 233.1`, `prose 38.9 / 87.8 / 130.8 tok/s`.

## 4. Wave 6F (`PROFILE=fast` Near-Lossless Turbo, `300` Kernels `0` Spills) & Mixed Co-Serving Stress Test
- **`PROFILE=lossless`**: 100% untouched (`dNLL = -0.000045`, `repeatability = 0.000000`).
- **`PROFILE=fast` upgrades**: Fast prefill separation (`OZAKI2=0`, `SPARSE_MQA_FP8_QK=1`, `ROUTER_ORDER=0`, `SPARSE_PREFILL_MAX_ROWS=8`), fused `W8A16` MXFP8 small-M decode kernels, 9-phase row-scaled MXFP8 target `lm_head` (`-743 MiB` @ TP=1 / `-371.5 MiB`/rank @ TP=2), and L2-MSE optimal `UE8M0` loader.
- **Verification**: `7/7` `verify_wave6f_gpu_parity.py` PASS; TP=1 Fast `fidelity` improved to `overall = 0.998083` (`dNLL = +0.001962`, `short = +0.003051`); TP=2 Fast `quality_gate` vs TP=2 Lossless improved to `KL(mean/p50/p95) = 0.00415 / 0.00001 / 0.02304`, `TVD = 1.59% / 0.005%`, `sqrt_JSD = 0.01679`, `loops = 0/10`.
- **TP=2 Fast (`sparkDash`)**:
  - Prefill: `4K 6,747.4` (`0.602s`), `8K 7,745.4` (`1.054s`), `16K 7,804.0` (`2.096s`), `32K 6,980.7` (`4.689s`), `64K 6,386.4` (`10.258s`), `128K 5,789.1 tok/s` (`22.635s`).
  - Decode (`C=1 / C=4 agg / C=8 agg`): `structured 159.8 / 454.6 / 792.8`, `code 116.6 / 285.4 / 430.5`, `prose 73.0 / 149.6 / 239.0 tok/s`.
- **TP=1 Fast (`sparkDash`)**:
  - Prefill: `4K 4,454.0` (`0.912s`), `8K 4,429.1` (`1.843s`), `16K 4,496.2` (`3.639s`), `32K 4,441.5` (`7.370s`), `64K 4,234.3` (`15.471s`), `128K 3,826.5 tok/s` (`34.245s`).
  - Decode (`C=1 / C=4 agg / C=8 agg`): `structured 89.4 / 242.1 / 434.9`, `code 67.1 / 163.9 / 236.4`, `prose 41.5 / 86.6 / 134.4 tok/s`.
- **Mixed Co-Serving Stress (`tools/stress_mixed_coserving.py --require-weightless --waves 2`)**: **16/16 streams PASS** (`2x C=8` waves mixing `base + weightless`, `thinking ON (low/high) + OFF`, `3.3K/8.8K SP-prefill + short decode`, `T=0/1.0`), pre/post stock canary **100% exact match**, `/health` OK.
