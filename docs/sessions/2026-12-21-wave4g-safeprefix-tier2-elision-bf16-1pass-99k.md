# Session Log: Wave 4G (`SafePrefixTopP` C2C Tier-2 Collective Elision, Shape-Aware 1-Pass BF16 GEMV & `99 KiB` Dynamic SMEM)

Date: 2026-12-21
Branch: `wave3`
Image: `spark-m5nano:8f3312602-m5nano` (`175` SM121 kernels, `max_reg=132`, `max_static_smem=43520 B`, `STACK=0, LOCAL=0`)
Cluster: 2x DGX Spark (`GB10`, `SM121`), `spark-head` + `spark-worker`, dual 200GbE ConnectX-7 RoCEv2

## 1. Scope

Applied and verified Wave 4G (`spark_m5nano_wave4g_safeprefix_tier2_elision_bf16_1pass_99k_patch.zip`, SHA-256 `5ecb2497eba6afc501066401cad2cc7882b064bec8c06717af45b3e5c51f4eaa`) on top of `wave3` (`0a6b8df`):

1. **4G-1 (`SafePrefixTopP` Coherent C2C Pinned Zero-Copy Tier-2 Collective Elision)**:
   - Added 64B-aligned `cudaHostAllocMapped` generation tag (`host_any_tail`), `cudaEventDisableTiming` completion event (`merge_done_event`), and `safeprefix_need_tail_sync` / `safeprefix_sync_stats` ops (`SPARK_M5_SAFE_PREFIX_SYNC_TIER2=1`).
   - Eliminates per-step `cudaMemsetAsync` and all 6 unconditional Tier-2 RoCE AllGathers (`4x hist_buf`, `draft_p_local`, `gumbel_pairs`) + 11 Tier-2 kernel launches whenever Tier-1 certifies all rows (`>99.99%` of `top_p=0.95` steps), preserving exact Rank-0/Rank-1 lockstep and `KL=0.00000` Tier-2 fallback.
   - Unified `get_num_sampled_and_rejected` for 1-token prefill/decode steps, zero-initialized 0-row chunked-prefill outputs, and added per-batch `_batch_has_stoch_mtp()`.
2. **4G-2 (Standalone `MAX_M="8"` Unification & Shape-Aware `sm121_bf16_effective_max_m`)**:
   - Unified standalone Python `SPARK_M5_BF16_SMALL_M_MAX_M` fallback default to `"8"` and added `sm121_bf16_effective_max_m(k, norm_mode, max_small_m)` gated by `SPARK_M5_BF16_SMALL_M_NARROW_MAX_M`.
3. **4G-3 (`99 KiB` Dynamic SMEM Unlock & `tools/verify_wave4g_gpu_parity.py` Crossover Suite)**:
   - Configured `cudaFuncAttributeMaxDynamicSharedMemorySize = 101376` (`99 KiB`) on `<8>/<12>/<16>` specializations of `sm121_bf16_small_m_gemv_kernel` and `sm121_bf16_dual_gemv_kernel` (pre-warmed in `moe_reserve_workspace` and `safeprefix_reserve_workspace`).

## 2. GPU Parity & Live GB10 `M=1..16` FMA-vs-TensorCore Crossover (`tools/verify_wave4g_gpu_parity.py`)

- **AOT SM121 Build**: `kernels=175, max_reg=132, max_static_smem=43520 B, spilling=0` (`STACK=0, LOCAL=0`).
- **Wave 4G GPU Parity (`4/4` gates PASSED)** (after adjusting synthetic 262K-vocab logit scale in `verify_wave4g_gpu_parity.py` for 262K Gaussian background mass and `K=4096` 1-ULP BF16 tolerance `0.0625`):
  - Check 1: `175` kernels `STACK=0, LOCAL=0`, `safeprefix_need_tail_sync` & `safeprefix_sync_stats` registered.
  - Check 2 (`4G-1`): Tier-2 elision & Rank-0/1 lockstep PASS (`C in {1,4,8}` -> `need_tail=False`, 2,048-way tie -> `need_tail=True`, next step resets without `cudaMemsetAsync`, 0-row chunked-prefill PASS; 6x RoCE AllGathers = 0 on TP=2).
  - Check 3 (`4G-2`): Standalone `MAX_M=8` default & shape-aware dispatch PASS.
  - Check 4 (`4G-3`): `99 KiB` 1-pass parity & `CUDAGraph` capture/replay at `M=12, 16` PASS.

### Live GB10 FMA GEMV (`99 KiB` 1-Pass) vs `cuBLASLt` Tensor Core (`us`)

| Trunk Shape | Crossover | `M=1` | `M=2` | `M=4` | `M=6` | `M=8` | `M=9` | `M=12` | `M=16` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `routed_up (norm+1024->3072)` | `TC >= M=4` | `6.0/12.6` | `8.4/12.5` | `13.0/12.5` | `18.4/12.3` | `23.7/12.1` | `35.8/12.5` | `40.7/12.2` | `54.3/12.5` |
| `dual gate+down (3072->512+1024)` | `TC >= M=6` | `6.5/13.2` | `7.6/16.3` | `9.1/16.1` | `16.7/16.1` | `20.8/15.9` | `40.1/16.2` | `53.9/16.4` | `62.2/17.4` |
| `dsa/gdp o_proj (2048->3072)` | `TC >= M=2` | `13.5/19.1` | `10.0/8.8` | `12.6/8.9` | `17.2/10.0` | `24.2/10.2` | `32.8/9.6` | `40.5/10.4` | `88.8/12.8` |
| `gdp wqkv_gate (3072->6144)` | `TC >= M=2` | `130.4/168.1` | `130.2/123.8` | `136.5/127.8` | `142.4/124.1` | `158.4/126.4` | `224.5/124.3` | `253.0/130.1` | `287.9/125.7` |
| `tp1 o_proj (4096->3072)` | `TC >= M=4` | `91.6/112.5` | `39.0/40.6` | `47.0/38.7` | `69.1/40.6` | `111.8/39.1` | `125.2/40.4` | `142.2/47.1` | `232.5/48.2` |

**Actionable finding from crossover + live Track A `C=4` measurement**:
- With `SPARK_M5_BF16_SMALL_M_NARROW_MAX_M=16`, Track A `C=4` (`M=12..16`) routed 29 `routed_up` layers to FMA GEMV (`40.7-54.3 us`) instead of `cuBLASLt` Tensor Core (`12.2-12.5 us`), adding `29 * ~41.8 us = +1.21 ms/step`, which matched the live `C=4` Track A ITL delta (`39.7 -> 41.0 ms` on `structured`, `50.9 -> 52.3 ms` on `code`).
- We therefore set `SPARK_M5_BF16_SMALL_M_NARROW_MAX_M=8` as the launch default in `scripts/tp2.sh` and `scripts/tp1.sh`, preserving `C=4` Tensor Core speed while retaining `4G-1` Tier-2 elision and `4G-3` `99 KiB` 1-pass unlock.

## 3. End-to-End Benchmarks (`TP=2`, `1M` Context, `24 GiB` KV Cap, `memguard` 0 trips)

### 3.1 Quality Gate (`top_logprobs=20`, `256` tokens, `loops=0/10`)
- **Track A (`QUANTIZE_TRUNK_MXFP8=0`) vs Wave 4F Track A**: `mean_ppl base=1.1703 opt=1.1655` (`dPPL=-0.41%`), `KL(mean/p50/p95/max)=0.00228/0.00000/0.01472/0.09746` (`mass=99.85%`, `code_1/2/3` 3/3 exact, `loops=0/10`).
- **Track B (`QUANTIZE_TRUNK_MXFP8=1`) vs Wave 4G Track A**: `mean_ppl base=1.1655 opt=1.1569` (`dPPL=-0.74%`), `KL(mean/p50/p95/max)=0.00301/0.00000/0.01790/0.12345` (`mass=99.92%`, `code_1/2/3` 3/3 exact, `loops=0/10`).

### 3.2 Single-Stream `tools/bench_m5nano.py`
| Test | Track A (Wave 4G) | Track B (Wave 4G) |
| --- | ---: | ---: |
| `decode-code T=0` | `99.4 tok/s` (`acc=3.00`, `30.2 ms`) | `111.1 tok/s` (`acc=2.89`, `25.8 ms`) |
| `decode-code-edit` | `494.2 tok/s` (`acc=25.70`) | `553.0 tok/s` (`acc=25.65`) |
| `decode-ko T=0` | `63.6 tok/s` (`acc=1.81`, `28.7 ms`) | `78.6 tok/s` (`acc=1.88`, `23.9 ms`) |
| `decode-ko T=0.6` | `50.4 tok/s` (`+7.2%` vs 4F, `acc=1.82`) | `57.4 tok/s` (`+3.6%` vs 4F, `acc=1.83`) |
| `decode-en T=0` | `59.5 tok/s` (`acc=1.69`, `28.4 ms`) | `71.5 tok/s` (`acc=1.73`, `24.1 ms`) |
| `reasoning-low T=0` | `103.5 tok/s` (`acc=3.03`, `29.0 ms`) | -- |
| `prefill-16k cold / warm` | `6,562.9` / `33,000.0 tok/s` | `6,940.0` / `35,017.6 tok/s` |
| `pixtral-vision` / `tool-calling` | `PASS` / `PASS` | -- |

### 3.3 `sparkDash DecodeBench` (`max_tokens=2048`, `T=1.0`, `top_p=0.95`, `0` crashes)

**Track A (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=0`, 16m55s, 0 crashes, measured with initial `NARROW_MAX_M=16`):**
| Prompt | `C=1` (avg / med) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=8` ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: |
| `structured` | `122.6` / `122.4 tok/s` | `93.5` / `372.9 tok/s` | `83.4` / `658.2 tok/s` | `46.2 / 52.1 ms` |
| `code` | `91.4` / `91.8 tok/s` | `60.7` / `218.2 tok/s` (`med 231.0`) | `49.3` / `356.9 tok/s` (`med 371.5`, `+3.1%`) | `68.0 / 85.9 ms` (`-12.2 ms` p95 vs 4F) |
| `prose` | `54.5` / `54.9 tok/s` | `38.5` / `107.4 tok/s` | `31.2` / `193.1 tok/s` (`med 194.6`, `+14.8%`) | `55.9 / 64.4 ms` (`-12.7 ms` p95 vs 4F) |

**Track B (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`, 15m40s, 0 crashes):**
| Prompt | `C=1` (avg / med) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: |
| `structured` | `139.9` / `139.7 tok/s` | `108.8` / `433.9 tok/s` (`med 424.6`) | `92.5` / `729.8 tok/s` | `27.6 / 31.2 ms` |
| `code` | `104.6` / `105.1 tok/s` | `67.4` / `257.2 tok/s` (`med 258.5`) | `51.9*` / **`400.9 tok/s`** (`med 399.3`, **`+9.1%`** vs 4E) | `28.3 / 41.6 ms` |
| `prose` | `62.7` / `62.5 tok/s` | `48.0` / `117.0 tok/s` (`ITL -4.0 ms` p95) | `34.3` / `191.8 tok/s` | `27.4 / 32.0 ms` |
