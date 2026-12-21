# Session Log: Wave 5A Zero-SM DirectMesh, 16,896 Single-Pass Chunking, 4-Band embed_tokens RS, and LPT MoE CSR

- **Date**: 2026-12-21
- **Branch**: `wave3`
- **Commits**: `8b4599b` (Wave 5A patch), `2d585bf` (live-cluster fixes & parity harness)
- **Cluster**: 2x NVIDIA DGX Spark (GB10, `sm_121a`, 123.18 GiB UMA each), direct ConnectX-7 200GbE RoCEv2 (`spark-head` / `spark-worker`), TP=2
- **Model**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`1M` native context, `block_size=256`, `kv_cache_dtype=fp8_ds_mla`, `24 GiB` coexistence-safe KV cap)

---

## 1. Scope

Wave 5A replaced the prefill PyNCCL transport with Zero-SM `DirectMesh` RDMA over ConnectX-7, aligned single-pass 16K prefill chunking to `16,896` tokens (`11 * 1536`, 10 internal GDP checkpoints), added fused `vocab_embed_masked_bf16` + 4-band `embed_tokens` ReduceScatter + `tp2_rank_order_sum_bf16`, and enabled 4-bucket `m16`-quantum descending LPT MoE CSR scheduling.

### Live-Cluster Fixes Applied (`2d585bf`)
1. **Clean `sparknet-v0.9.4-multicta.patch`**: Rebased `DirectMesh` RDMA additions directly onto the verified `d17e14b` one-shot RoCE proxy base, avoiding `sparknet` build conflicts.
2. **`DirectMesh` attribute fix**: Fixed `self.is_ring4 -> self.ring4` in `DirectMesh` endpoint initialization.
3. **RoCE stability default**: Kept `SPARKNET_ROCE_HOST_WAKE=0` as the default in `scripts/tp2.sh` to prevent host-wake stalls under sustained 16K/128K traffic.
4. **Parity harness**: Updated `tools/verify_wave5a_gpu_parity.py` for container paths and verified all 5 GPU parity gates (`STACK=0, LOCAL=0` across all 191 SM121 kernels).

---

## 2. GPU Parity Verification (`tools/verify_wave5a_gpu_parity.py`)

All 5 Wave 5A GPU parity gates passed on GB10 (`sm_121a`):
- **Check 1**: 191 SM121 kernels verified `STACK=0, LOCAL=0` (`max_reg=132`) and all Wave 5A ops registered.
- **Check 2**: `vocab_embed_masked_bf16` + `tp2_rank_order_sum_bf16` 0-ULP bitwise parity; `M_local=8448` fused `1.169 ms` vs eager `4.979 ms` (`4.26x`).
- **Check 3**: 2-rank simulated `DirectMesh` uneven `[m0, m1]` AllGather, ReduceScatter, 4-Slot FFN, and 4-band `embed_tokens` RS verified 0-ULP across `M in {512..16896}`.
- **Check 4**: 4-bucket `m16`-quantum descending LPT MoE CSR executed cleanly on SM121.
- **Check 5**: `_roce_only_requested` fail-closed policy and `16,896` (`11 * 1536`) single-pass 16K alignment verified.

---

## 3. End-to-End TP=2 Benchmarks (SparkDash Protocol)

### Memory Footprint (`24 GiB` KV Cap, `3,463,366` tokens / `3.30x` @ 1M)
- **Track A (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=0`, default lossless)**: `spark-head` `MemAvailable=51.53 GiB`, `spark-worker` `MemAvailable=53.84 GiB`, 0 crashes, 0 memguard events.
- **Track B (`SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`, opt-in)**: `spark-head` `MemAvailable=52.10 GiB`, `spark-worker` `MemAvailable=54.33 GiB`, 0 crashes, 0 memguard events.

### Quality Gate (`tools/quality_gate.py`, 10 prompts, `top_logprobs=20`)
- **Track A vs Wave 4G Track A**: `code_1/2/3` `3/3 exact`, `mean_ppl=1.1780` (`dPPL=+1.07%`), `KL(mean/p50)=0.00364/0.00001`, `loops=0/10`.
- **Track B vs Wave 5A Track A**: `code_1/2/3` `3/3 exact`, `mean_ppl=1.1688` (`dPPL=-0.78%`), `KL(mean/p50)=0.00306/0.00000`, `loops=0/10`.

### PrefillBench (`4K..128K`, raw / calibrated median tok/s, TTFT median)

| Context | Track A Raw (med) | Track A Cal (med) | Track A TTFT (med) | Track B Raw (med) | Track B Cal (med) | Track B TTFT (med) |
|---|---|---|---|---|---|---|
| 4K | 6,046.3 tok/s | 7,214.7 tok/s | 0.672 s | 6,487.3 tok/s | 7,777.5 tok/s | 0.626 s |
| 8K | 6,647.2 tok/s | 7,293.3 tok/s | 1.228 s | 5,866.6 tok/s | 6,339.9 tok/s | 1.391 s |
| 16K | 6,866.9 tok/s | 7,195.4 tok/s | 2.383 s | 5,976.4 tok/s | 6,212.0 tok/s | 2.738 s |
| 32K | 6,730.8 tok/s | 6,884.7 tok/s | 4.864 s | 5,923.1 tok/s | 6,036.5 tok/s | 5.527 s |
| 64K | 6,575.3 tok/s | 6,647.8 tok/s | 9.963 s | 5,733.7 tok/s | 5,786.3 tok/s | 11.426 s |
| 128K | 6,089.6 tok/s | 6,120.6 tok/s | 21.518 s | 5,387.8 tok/s | 5,410.9 tok/s | 24.321 s |

- Note on Track B `8K..128K` in Wave 5A: At `16,896` chunk size, FlashInfer `b12x` `mm_mxfp8` autotuner buckets capped at `<= 8192` fell back to `tactic=-1` for unsharded calls, which was subsequently improved by Wave 5B's TMA MoE + 3-band RS pipeline.

### DecodeBench (`C=1, 4, 8`, aggregate average / median tok/s)

| Category | Concurrency | Track A Agg avg / med | Track B Agg avg / med |
|---|---|---|---|
| structured | C=1 | 121.4 / 121.5 tok/s | 140.3 / 140.0 tok/s |
| structured | C=4 | 383.4 / 385.5 tok/s | 436.5 / 442.7 tok/s |
| structured | C=8 | 670.0 / 670.7 tok/s | 729.3 / 733.2 tok/s |
| code | C=1 | 95.6 / 91.9 tok/s | 105.2 / 105.4 tok/s |
| code | C=4 | 231.8 / 230.1 tok/s | 248.1 / 253.3 tok/s |
| code | C=8 | 359.9 / 360.7 tok/s | 375.5 / 380.4 tok/s |
| prose | C=1 | 54.6 / 54.6 tok/s | 64.3 / 64.8 tok/s |
| prose | C=4 | 118.3 / 121.1 tok/s | 125.9 / 117.9 tok/s |
| prose | C=8 | 187.6 / 187.3 tok/s | 201.2 / 207.4 tok/s |
