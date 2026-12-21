# Session Log: Wave 4F (`MAX_CUDAGRAPH_CAPTURE_SIZE=128`, `T>0` Top-32 Stochastic MTP, `SafePrefixTopP`, and RoCE Confidence Sync)

Date: 2026-12-21
Branch: `wave3`
Image: `spark-m5nano:8f3312602-m5nano` (`175` SM121 kernels, `max_reg=132`, `max_static_smem=43520 B`, `STACK=0, LOCAL=0`)
Cluster: 2x DGX Spark (`GB10`, `SM121`), `spark-head` + `spark-worker`, dual 200GbE ConnectX-7 RoCEv2

## 1. Scope

Applied and verified Wave 4F (`spark_m5nano_wave4f_cudagraph128_stoch_mtp_safeprefix_topp_patch.zip`, SHA-256 `897672f6e3654691b09874dc0c6e453db5f281d59fe248367da43ea9ec357091`) on top of `origin/wave3` (`99ed2a2`):

1. **4F-0 (RoCE TP Confidence Sync & 16B Direct RDMA)**:
   - `MTPSpeculator.tp_invariant_confidence = False` + `SPARK_M5_TP_INVARIANT_CONFIDENCE=0` gate in `overlay/vllm/v1/worker/gpu/model_runner.py` so `AdaptiveVerificationManager.record_confidences` always broadcasts Rank 0's confidence snapshot across TP ranks.
   - 16-byte `PACK_BYTES`-aligned `SafePrefixTopP` Tier-2 AllGather buffers (`draft_p_local`, `gumbel_pairs`).
2. **4F-1 (`MAX_CUDAGRAPH_CAPTURE_SIZE=128` + `M<=128` Split-K `sparse_mqa_fp8_decode`)**:
   - Raised `MAX_CUDAGRAPH_CAPTURE_SIZE` default from `64` to `128` in `scripts/tp2.sh` and `scripts/tp1.sh` (preserving `SPARK_M5_BF16_SMALL_M_MAX_M=8`).
   - Lifted `kSparseMqaMaxTokens` (`64 -> 128`) and `kSparseMqaMaxTokenSplits` (`512 -> 1024`) in `csrc/m5nano_sm121_ops.cu`, and raised `MTPSpeculator._ensure_vp_scratch` floor to `128`.
3. **4F-2 (`T>0` Lossless Top-32 BF16-Rescored Stochastic MTP Drafting)**:
   - Added SM121 `mtp_stoch_draft_reduce` / `mtp_stoch_draft_combine` / `mtp_stoch_clear_mask` (`SPARK_M5_STOCH_MTP_DRAFT=1`), preserving 0-ULP greedy argmax at `T=0` while sampling bit-identically across TP ranks from an exact Top-32 BF16-rescored proposal at `T>0`.
4. **4F-3 (Zero-Host-Sync Native SM121 `SafePrefixTopP` Shard-Local Verification)**:
   - Added Tier-1 `safeprefix_topp_pack` + `safeprefix_topp_verify_merge` and GPU-predicated Tier-2 4-round 8-bit exact IEEE-754 radix + shard-local residual Gumbel-Max tail (`SPARK_M5_SAFE_PREFIX_TOPP=1`, `KL=0`).

## 2. Bugs Found & Fixed During Bring-Up

1. **`csrc/m5nano_sm121_ops.cu:11827` (`CUDA_CHECK` undefined)**:
   - Replaced undefined `CUDA_CHECK(cudaMemsetAsync(...))` in `safeprefix_reserve_workspace` with `TORCH_CHECK(cudaMemsetAsync(...) == cudaSuccess, ...)`.
2. **`tools/verify_wave4f_gpu_parity.py` (1-GPU loopback Tier-2 replay state)**:
   - In the single-GPU TP=2 loopback test, `safeprefix_tail_radix_update` mutated the shared single-GPU workspace (`d_row_k_rem`, `d_row_prefix_hi`) on rank 0 before replaying rank 1. Added `_replay_rank_state` to reset per-round state via `radix_hist(..., round_idx=0)` before replaying rounds.
3. **`overlay/vllm/v1/worker/gpu/model_runner.py` (`SafePrefixTopP` `draft_sampled` off-by-1)**:
   - Initial live Track A run saw `0.0%` (`0 / 5,538`) acceptance on all `T > 0` requests (`decode-ko T=0.6`: `27.7 tok/s`).
   - Root cause: `logits_rows(input_batch)` returns `input_ids[logits_indices]`, where `row = start + 0` is the previous accepted input token and `start + 1 .. start + k` are drafts `0 .. k-1` (compare vLLM `rejection_sampler_utils.py:557` which loads `draft_sampled_ptr + logit_idx + 1`), whereas all 5 `safeprefix_*` CUDA kernels index `draft_ptr[row]`.
   - Fix: In both `_verify_or_sample_safeprefix_topp` and `_verify_full_logits_with_stoch_q`, shift `draft_sampled` left by 1 on GPU (`torch.cat((draft_sampled[1:], draft_sampled.new_full((1,), -1)))`, zero host sync) while keeping `draft_sampled` unshifted for `apply_sampling_params`.
   - Result: `decode-ko T=0.6` jumped immediately from `27.7 tok/s (0.0% acc)` to `47.0 tok/s (acc=1.69, 20.3%)`, and `prose` (`T=1.0`) achieved `mean acceptance length 1.74-1.87` (`pos-0 acceptance 48-57%`).

## 3. GPU Parity & Build Gates

- **AOT SM121 Build (`csrc/m5nano_sm121_ops.cu`)**: `kernels=175, max_reg=132, max_static_smem=43520 B, spilling=0` (`STACK=0, LOCAL=0`).
- **`tools/verify_wave4f_gpu_parity.py`**: All 6 gates (`[0/5]..[5/5]`) **PASSED**:
  - Check 0 (`4F-0`): `tp_invariant_confidence=False`, 16B RDMA alignment PASS
  - Check 1: 175 kernels `STACK=0, LOCAL=0` PASS
  - Check 2 (`4F-1`): `M=65..128` Split-K `sparse_mqa_fp8_decode` & CUDA graph PASS (`M=128: 0.517 ms`)
  - Check 3 (`4F-2`): Top-32 Stochastic MTP Drafter PASS
  - Check 4 (`4F-3`): `SafePrefixTopP` Tier-1/Tier-2 PASS (`M=32: 0.842 ms`, `M=128: 2.156 ms`)
  - Check 5: `32,768` MC draws: `out_of_support=0`, `KL=0.000975`, acceptance `greedy=15.6% -> stoch_top32=73.0%` (`4.67x`) PASS.

## 4. End-to-End Benchmarks (`TP=2`, `1M` Context, `24 GiB` KV Cap, `memguard` 0 trips)

### 4.1 Quality Gate (`top_logprobs=20`, `256` tokens, `loops=0/10`)
- **Track A (`QUANTIZE_TRUNK_MXFP8=0`)**: `mean_ppl=1.1703`, `KL(mean/p50)=0.00337/0.00001` vs Wave 4E Track A (`1.1602`), `loops=0/10` (matches baseline `1M`/`block_size=256` run-to-run variance).
- **Track B (`QUANTIZE_TRUNK_MXFP8=1`) vs Wave 4F Track A**: `mean_ppl base=1.1703 opt=1.1651` (`dPPL=-0.44%`), `KL(mean/p50/p95/max)=0.00436/0.00000/0.02394/0.11711` (`mass=99.92%`, `code_1/2/3` 3/3 exact, `loops=0/10`).

### 4.2 Single-Stream `tools/bench_m5nano.py` (`T=0` unless noted)
| Test | Track A (Wave 4F) | Track B (Wave 4F) |
| --- | ---: | ---: |
| `decode-code T=0` | `96.0 tok/s` (`acc=2.92`, `30.2 ms`) | `94.9 tok/s` (`acc=2.46`, `25.6 ms`) |
| `decode-code-edit` | `495.3 tok/s` (`acc=25.70`) | `547.7 tok/s` (`acc=25.65`) |
| `decode-ko T=0` | `65.5 tok/s` (`acc=1.87`, `28.6 ms`) | `80.1 tok/s` (`acc=1.92`, `23.9 ms`) |
| `decode-ko T=0.6` | `47.0 tok/s` (`acc=1.69`, `35.9 ms`) | `55.4 tok/s` (`acc=1.76`, `32.0 ms`) |
| `decode-en T=0` | `57.5 tok/s` (`acc=1.66`, `28.8 ms`) | `66.9 tok/s` (`acc=1.59`, `23.8 ms`) |
| `reasoning-low T=0` | `84.5 tok/s` (`acc=3.03`) | -- |
| `prefill-4k cold / warm` | `4,244.9` / `5,940.7 tok/s` | `6,903.3` / `9,893.0 tok/s` |
| `prefill-8k cold / warm` | `5,406.2` / `17,909.9 tok/s` | `6,604.0` / `19,051.1 tok/s` |
| `prefill-16k cold / warm` | `6,417.0` / `31,432.4 tok/s` | `6,648.9` / `33,714.3 tok/s` |
| `pixtral-vision` / `tool-calling` | `PASS` / `PASS` | -- |

### 4.3 `sparkDash DecodeBench` (`max_tokens=2048`, `T=1.0`, `top_p=0.95`, `0` crashes)

**Track A (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=0`, 15m21s, 0 crashes):**
| Prompt | `C=1` (avg / med) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: |
| `structured` | `121.6` / `121.7 tok/s` | `97.8` / `389.2 tok/s` | `83.5` / `661.8 tok/s` | `31.9 / 36.0 ms` |
| `code` | `90.7` / `91.3 tok/s` | `64.4` / `228.5 tok/s` (`med 242.9`) | `288.4*` / `362.2 tok/s` (`+3.7%` vs 4E) | `32.7 / 46.5 ms` |
| `prose` | `54.6` / `54.1 tok/s` | `41.5` / `106.4 tok/s` (`med 107.9`) | `31.2` / `181.9 tok/s` | `31.7 / 37.4 ms` |

**Track B (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`, 14m49s, 0 crashes):**
| Prompt | `C=1` (avg / med) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` ITL (`p50`/`p95`) |
| --- | ---: | ---: | ---: | ---: |
| `structured` | `140.4` / `140.8 tok/s` | `108.3` / `386.7 tok/s` (`med 416.7`) | `91.8` / `723.8 tok/s` | `27.6 / 32.0 ms` |
| `code` | `107.7` / `106.4 tok/s` | `849.7*` / `255.8 tok/s` | `50.9` / `386.3 tok/s` (`+5.1%` vs 4E) | `28.5 / 42.3 ms` |
| `prose` | `63.2` / `63.5 tok/s` | `44.2` / `133.9 tok/s` (`med 135.2`, `+4.6%`) | `36.0` / `209.9 tok/s` (`+10.3%` vs 4E) | `27.5 / 33.0 ms` |

## 5. Key Performance Observation (Follow-Up Opportunity)

- At `C=8` (`M > 64`), `MAX_CUDAGRAPH_CAPTURE_SIZE=128` + `M<=128` Split-K `sparse_mqa_fp8_decode` + Top-32 stochastic MTP delivered strong gains: Track A `code C=8` **`+3.7%`** (`349.4 -> 362.2 tok/s`), Track B `code C=8` **`+5.1%`** (`367.4 -> 386.3 tok/s`), and Track B `prose C=8` **`+10.3%`** (`190.3 -> 209.9 tok/s`).
- At `C=1` (`T=1.0, top_p=0.95`), although stochastic MTP increased `prose` mean acceptance length to `1.74-1.87`, `C=1` ITL increased by `+0.6-1.7 ms/step` (`30.0 -> 31.7 ms` Track A, `25.9 -> 27.5 ms` Track B). Cause: when `top_p < 1.0`, `_verify_or_sample_safeprefix_topp` unconditionally executes 6 Tier-2 RoCE AllGathers (`4x hist_buf` + `draft_p_local` + `gumbel_pairs`) even when Tier-1 already certified 100% of rows (`d_any_tail == 0`). A future Wave 4G can gate or coalesce Tier-2 AllGathers (or check a single 4B `d_any_tail` flag / fused Tier-2) to reclaim that `~1.5 ms/step` at `C=1` and unlock the full stochastic MTP gain on `prose C=1`.
