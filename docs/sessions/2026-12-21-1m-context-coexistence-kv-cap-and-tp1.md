# Native 1M Context, Coexistence-Safe 24 GiB KV Cap, and Single-Node TP=1 Recipe

- **Date**: 2026-12-21
- **Branch**: `wave3`
- **Base commit**: `d933d10` (Wave 4D session log)
- **Changes**:
  - `scripts/tp2.sh`: Updated defaults to `MAX_MODEL_LEN=1048576` (native 1M from `params.json`), `BLOCK_SIZE=256`, `PREFIX_CACHE_RETENTION_INTERVAL=7680` (`5 * 1536`, nearest multiple of ML5 TP=2 hybrid `scheduler_block_size=1536` to `8192`), and coexistence-safe KV pool sizing `min(KV_CACHE_MAX_BYTES=24 GiB, GPU_MEM_UTIL_LIMIT=0.89)` probing post-defrag `MemAvailable` on both nodes (passing `--gpu-memory-utilization 0.89` unconditionally so `init_device` free-memory checks never fall back to vLLM's `0.92` default, and appending `--kv-cache-memory-bytes 25769803776` when `allowable_kv >= 24 GiB`).
  - `scripts/tp1.sh`: New single-node TP=1 recipe inheriting all SM121/MTP/`memguard` defaults with `--tensor-parallel-size 1`, `MAX_MODEL_LEN=1048576`, `BLOCK_SIZE=256`, `PREFIX_CACHE_RETENTION_INTERVAL=8448` (`3 * 2816`, nearest multiple of ML5 TP=1 hybrid `scheduler_block_size=2816` to `8192`), and single-node non-KV estimate `66 GiB` (`62 GiB` when `SPARK_M5_QUANTIZE_TRUNK_MXFP8=1`).
  - `overlay/vllm/v1/worker/gpu/model_runner.py`: Fixed `self._sampler_out_2d` default from `False` to `True` in `__init__`. When `--kv-cache-memory-bytes` skips `profile_run()`, `_sampler_out_2d` previously stayed `False`, causing `_sample_greedy_exact_screen` to return a 1D tensor and trigger `TypeError: 'int' object does not support item deletion` in `async_utils.py:257` on the first `logprobs=None, T=0` prefill request.

## 1. TP=2 1M Verification (`scripts/tp2.sh`)

- **KV pool decision**: `KV pool cap active: --kv-cache-memory-bytes 25769803776 (24.00 GiB; min_avail=117.94 GiB, allowable_kv=67.39 GiB >= 24.00 GiB)`.
- **Startup & Allocation**:
  - Wall time: **`147s`** (`init engine took 21.15 s`, down from `~72s` with profiling).
  - `GPU KV cache size`: **`3,546,321 tokens`**, **`Maximum concurrency for 1,048,576 tokens per request: 3.38x`** (`kv lcm block sizes 1536`).
  - Post-boot `memory_breakdown`: `weights=32.66 GiB`, `kv_cache=24.0 GiB`, `workspace=2.06 GiB`, `cudagraph=1.72 GiB`, **`free_memory=54.05 GiB`** (`memguard=active`, `0` trips).
  - Wave 4C SP WideResidual + 40-block PyNCCL overlap and MTP multi-depth `(2, 3, 4)` CUDA graphs active.
- **Quality Gate (`tools/quality_gate.py`, `spec=15`)**:
  - At `MAX_MODEL_LEN=131072` + `BLOCK_SIZE=256` + `PREFIX_CACHE_RETENTION_INTERVAL=7680` + `24 GiB` cap: **`10/10 exact, KL=0.00000/0.00000/0.00000, dPPL=+0.00%, loops=0/10`** vs Wave 4D Track A.
  - At `MAX_MODEL_LEN=1048576` (1M): `mean_ppl=1.1672` (`dPPL=-0.32%` vs 128K `1.1710`), `KL p50=0.00000`, `code_1..3` `3/3 exact`, `loops=0/10`. (Changing `max_seq_len` to `1048576` selects a separate FlashInfer autotune cache key with `189` tuned MXFP8 GEMM configs vs `168` at `128K`, producing minor FP8 accumulation-order variance.)
- **`bench_m5nano.py` Full Suite (TP=2 1M)**:
  - Decode: `decode-code T=0` **`94.9 tok/s`**, `decode-code-edit` **`495.6 tok/s`** (`acc=25.70, 96.3%`), `decode-ko T=0` **`62.4 tok/s`**, `decode-en T=0` **`62.6 tok/s`**, `reasoning-low` **`100.6 tok/s`**.
  - Prefill & Warm Cache: `prefill-4k cold/warm` `5,710.1 / 7,036.7 tok/s` (`hit=1536`), `prefill-8k cold/warm` `5,263.2 / 17,716.2 tok/s` (`hit=6144`), `prefill-16k cold/warm` `6,031.5 / 32,709.6 tok/s` (`hit=13824`).
  - Features: `pixtral-vision` PASS, `tool-calling` PASS.
  - Note on `< 7680` short multi-turn caching: with `prefix_cache_retention_interval=7680` and `scheduler_block_size=1536`, prompts spanning `>= 2` full blocks (`prefill-4k/8k/16k warm`) hit `1536 / 6144 / 13824` tokens, while a 2-turn `1925`-token prompt (1 full block + tail) saw `cached_tokens=0` on turn 2.
- **`128K` Cold Prefill & Memory Headroom (`bench_sparkdash_protocol.py --sizes 131072`)**:
  - Throughput: **`6,215.9 raw / 6,248.4 cal tok/s`** (`ttft 21.081s`, `+81.3 tok/s` vs Wave 4D Track A `6,134.6`).
  - Minimum `MemAvailable` during `128K` prefill: `spark-head` **`48.29 GiB`** (`50,632,312 kB`), `spark-worker` **`51.15 GiB`** (`53,639,740 kB`), `0` memguard trips (up from `9.2 / 12.2 GiB` uncapped).

## 2. Single-Node TP=1 1M Verification (`scripts/tp1.sh`)

- **KV pool decision**: `TP=1 KV pool cap active: --kv-cache-memory-bytes 25769803776 (24.00 GiB; avail=119.33 GiB, non_kv_est=66 GiB, allowable_kv=39.78 GiB >= 24.00 GiB)`.
- **Startup & Allocation**:
  - Wall time: **`127s`** (`init engine took 22.36 s`).
  - `GPU KV cache size`: **`3,147,772 tokens`**, **`Maximum concurrency for 1,048,576 tokens per request: 3.00x`** (`kv lcm block sizes 2816`, `retention=8448 = 3 * 2816`).
  - Post-boot `memory_breakdown`: `weights=61.21 GiB`, `kv_cache=24.0 GiB`, `workspace=2.06 GiB`, `cudagraph=0.32 GiB`, **`free_memory=27.80 GiB`** (`MemAvailable=27.24 GiB`, `memguard=active`, `0` trips).
- **Quality Gate (`tools/quality_gate.py`, `spec=15`)**:
  - `mean_ppl=1.1667` (`dPPL=-0.04%` vs TP=2 1M `1.1672`, `-0.37%` vs Wave 4D TP=2 128K `1.1710`), `KL p50=0.00000`, `loops=0/10`.
- **Smoke Bench (`tools/bench_m5nano.py --skip-features`)**:
  - Decode: `decode-code T=0` **`50.3 tok/s`** (`acc=2.55, step=50.7ms`), `decode-code-edit` **`281.7 tok/s`** (`acc=26.50, 96.4%`), `decode-ko T=0` **`34.3 tok/s`**, `decode-ko T=0.6` **`31.5 tok/s`**, `decode-en T=0` **`35.0 tok/s`**.
  - Prefill: `prefill-1k cold` `2,390.5`, `prefill-4k cold` `3,811.1`, `prefill-8k cold/warm` `3,893.2 / 5,950.2 tok/s` (`hit=2816`), `prefill-16k cold/warm` `4,175.1 / 12,591.5 tok/s` (`hit=11264`).
- **Clean Shutdown (`scripts/tp1.sh down`)**: `0` containers running, `MemAvailable=119.14 GiB` (`124,922,696 kB`), `m5nano-tp1-memguard.service=inactive`.
