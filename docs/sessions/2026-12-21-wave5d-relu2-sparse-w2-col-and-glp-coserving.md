# Wave 5D + TP1 Upgrade + GLP Weightless Co-Serving (2026-12-21)

## Summary

Completed final release optimization and co-serving verification on `spark-m5nano` (`8f3312602-m5nano`, `227` SM121 kernels, `max_reg=132`, `STACK=0, LOCAL=0`):

1. **TP=1 Prefill/Decode Unlock (`ec22b43`)**:
   - Enabled Wave 5C zero-SMEM fusions (`gdp_rmsnorm_gated_mxfp8`, `clamped_relu2_mxfp8`, `write_fp8_kv_rows`) on TP=1 eager prefill, added fused `sm121_mtp_dual_rmsnorm_cat_mxfp8` (`9.952 ms -> 0.709 ms`, `14.04x`, 0-byte-diff `F8_128x4`), and tuned TP=1 `2x` dim thresholds (`SPARK_M5_MOE_TILE8_MAX_M=128`, `SPARK_M5_BF16_SMALL_M_NARROW_MAX_M=16`).
2. **GLP Weightless Co-Serving (`e55bfa6`)**:
   - Implemented `spark-ds41f` / `vllm.weightless`-compatible co-serving for `msuiche/NemoChonk-Nano-95B-A7B-Preview-msuiche-steered-GLP` (`nemochonk-read-rank3-v3.gguf`, `spec_v3`, `rank=3`, `orthonormal=True`, `layers=10..36`, `alpha=1.0`) without bundling gated `.gguf` binaries in the repo (`scripts/download_glp.sh` helper provided).
   - Templated `sm121_wide_write_read_rmsnorm_mxfp8_kernel<kWrite, kQuant1, kRead2, kQuant2, kGlp>` so stock serving compiles identically (`kGlp=false`, 0 spill / 0 register delta) and steered rows apply FP32 symmetric orthonormal rank-k projection on learned wide-residual reads right before RMSNorm while leaving hyperstream writes (`new_streams`) and MTP draft weights untouched.
   - Populated static GPU `glp.rows` buffer in `model_runner.py` from post-compaction `input_batch.query_start_loc_np` via a persistent pinned CPU buffer (`pin_memory=True`) for FULL/PIECEWISE CUDA Graphs, eager prefill, and TP=2 SP prefill (`part.r_start:part.r_end`).
3. **Wave 5D Clean-Room 0-ULP ReLU^2-Sparse MoE `w2_col` (`6bf1132`)**:
   - Load-time chunked in-place `moe_pack_w2_col` repack (`0 B` steady-state extra VRAM, `SPARK_M5_MOE_RELU2_SPARSE_W2=1` default ON).
   - Zero-dynamic-SMEM warp `__ballot_sync` ReLU^2-sparse `w2_col` decode/verify (`M=1..128`) and CSR short prefill (`M=129..511`), plus unified 2D-TMA `SWIZZLE_64B` + hybrid sparse tail (`rows <= 8`) + `e8m0 == 0` sub-tile skip across TP=1 and TP=2 3-band DirectMesh RS.
   - Eliminated a `STACK=256` spill in `sm121_moe_tma_w2_band_kernel` by unrolling the 8-row sparse reduction epilogue (`#pragma unroll` over `0..7` with CTA-uniform `if (r >= rows) break`), restoring `227/227` kernels at `STACK=0, LOCAL=0`.

## GPU Parity & Co-Serving Verification

- **Wave 5D 5-Gate Parity (`tools/verify_wave5d_gpu_parity.py`)**: **5/5 PASS** (`227` kernels `STACK=0, LOCAL=0`, 0-byte-diff repack, decode/verify `M=1..128` + CUDA Graph parity, CSR + 2D-TMA + TP=2 3-band RS parity, `0 B` VRAM delta).
- **GLP Kernel Parity (`tools/verify_glp_steering.py`)**: **24/24 PASS** (`M in {4, 16, 130}`, all `write x read2 x quant` combinations; 0-ULP exact on unsteered rows and `new_streams`, FP32 reference match on steered rows).
- **Live Co-Serving Stress Test (TP=2 Track A & TP=1 Track B)**:
  - `/v1/models` exposes both `mistralai/NemoChonk-Nano-95B-A7B-Preview` and `mistralai/NemoChonk-Nano-95B-A7B-Preview-weightless` (`3,463,366` KV tokens @ TP=2, `3.30x` @ `1M`).
  - `C=8` concurrent mixed wave (`4` stock + `4` weightless across short prompts, `2,447`-token SP-prefill prompts, `T=0` and `T=1.0`): `8/8` OK in `4.59 s` (`181.2 tok/s` agg); pre/post stock logprobs 0-ULP identical, confirming zero steering leakage and isolated KV prefix-cache hashes.

## Final Release Benchmarks (`sparkDash` Protocol, Wave 5D + GLP, `1M` Context)

### TP=2 (2x DGX Spark GB10)

| Benchmark | TP=2 Track A (Lossless BF16) | TP=2 Track B (MXFP8 Trunk) |
| --- | ---: | ---: |
| Prefill 4K / 8K / 16K (raw med) | `6,594.8` / `7,142.3` / **`7,364.9 tok/s`** | `6,694.1` / `7,628.2` / **`7,967.1 tok/s`** (`2.054 s`) |
| Prefill 32K / 64K / 128K (raw med) | **`7,320.4`** / **`7,051.9`** / **`6,522.5 tok/s`** (`20.090 s`) | `7,021.4` / `6,428.6` / `5,814.5 tok/s` |
| Decode `structured` C=1 / C=4 / C=8 (agg med) | `120.0` / `387.2` / **`657.5 tok/s`** | `138.8` / `440.7` / **`730.2 tok/s`** |
| Decode `code` C=1 / C=4 / C=8 (agg med) | `92.6` / `249.2` / **`374.8 tok/s`** | `105.3` / `278.2` / **`397.8 tok/s`** |
| Decode `prose` C=1 / C=4 / C=8 (agg med) | `53.7` / `141.6` / **`221.3 tok/s`** | `63.2` / `143.8` / **`227.9 tok/s`** |
| `quality_gate` (Track A vs Track B) | `mean_ppl=1.1681`, `loops=0/10` | `mean_ppl=1.1636` (`dPPL=-0.39%`), `KL=0.00506`, `loops=0/10` |

### TP=1 (1x DGX Spark GB10)

| Benchmark | TP=1 Track A (Lossless BF16) | TP=1 Track B (MXFP8 Trunk) |
| --- | ---: | ---: |
| Prefill 4K / 8K / 16K (raw med) | `4,124.3` / **`4,519.6`** / `4,401.4 tok/s` | `4,463.2` / **`4,965.3`** / `4,709.2 tok/s` |
| Prefill 32K / 64K / 128K (raw med) | `4,294.0` / `4,104.7` / `3,731.6 tok/s` | `4,548.0` / `4,308.4` / `3,892.3 tok/s` |
| Decode `structured` C=1 / C=4 / C=8 (agg med) | `64.7` / `199.7` / **`358.4 tok/s`** | `76.0` / `236.2` / **`399.5 tok/s`** |
| Decode `code` C=1 / C=4 / C=8 (agg med) | `50.9` / `134.7` / **`219.3 tok/s`** | `58.3` / `152.4` / **`230.2 tok/s`** |
| Decode `prose` C=1 / C=4 / C=8 (agg med) | `30.6` / `72.5` / **`104.2 tok/s`** | `36.0` / `83.9` / **`131.1 tok/s`** |
| `quality_gate` (Track A vs Track B) | `mean_ppl=1.1653`, `loops=0/10` | `mean_ppl=1.1686` (`dPPL=+0.28%`), `KL=0.00605`, `loops=0/10` |
