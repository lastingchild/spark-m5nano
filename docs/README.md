# docs — Mistral 5 Nano (`spark-m5nano`) Engine Development Log

All development records for this engine (Docker runtime, native SM121 CUDA kernels, and vLLM Python overlay) live here. Cluster operations config (SSH hostnames, direct ConnectX-7 IPs, and model paths) belongs in gitignored `.env.local` (see [`.env.local.example`](../.env.local.example)).

| File | Contents |
|---|---|
| [model.md](model.md) | Model facts — `mistralai/NemoChonk-Nano-95B-A7B-Preview` 40-block hybrid architecture (`32× GDP` + `8× DSA Sparse-MQA` + `28× Shortcut-Latent-MoE` + `4× Dense-ReLU²` + `3-stream Wide Residual` + `MTP` + `Pixtral`) and weight formats |
| [kernel-map.md](kernel-map.md) | Kernels running per block in prefill & decode, source files, and measured GB10 SM121 impact |
| [rejected.md](rejected.md) | Tried-and-rejected attempts with measured GB10 numbers, reasons, and lossless verification criteria |
| [overlay.md](overlay.md) | Native SM121 C++/CUDA library (`csrc/m5nano_sm121_ops.cu`) and vLLM Python overlay (`overlay/vllm/`) breakdown |
| [lossless-standard.md](lossless-standard.md) | `PROFILE=lossless` contract, teacher-forced Prompt NLL gate (`dNLL = 0.0000` vs upstream vLLM), and `PROFILE=fast` separation |
| [nll_reference.json](nll_reference.json) | Frozen upstream vLLM (`fp8_ds_mla`) and SparkModelBench (`bf16` KV) teacher-forced Prompt NLL reference values |
| [sessions/](sessions/) | Session logs `YYYY-MM-DD-<topic>.md` — one per session |

## Documentation Rules

- Leave one record per work session in `sessions/`. Use KST timestamps and absolute dates instead of relative dates.
- Record commits, measured numbers, and verdicts (accepted / rejected) together. Add a row to `rejected.md` for any rejected attempt.
- Update the corresponding row in `kernel-map.md` whenever a kernel changes.
- Do not write cluster hostnames, private LAN/RoCE IPs, local user paths, or tokens in tracked files (those belong in `.env.local`).

## Milestones (TP2 · 2× GB10)

| Date | Base Commit (`spark-m5nano`) | 8K prefill | Decode Korean T=0 | Notes |
|---|---|---:|---:|---|
| 2026-12-18 | Initial `TP=2` bring-up (`8f3312602-m5nano` base) | 4K `3,580.0 tok/s` | — (`code` `43.2` · `code-edit` `406.1 tok/s`, `step 54.8 ms`) | Initial vLLM + `sparknet` v0.9.4 + SM121 MoE/GDP bring-up; stock `backend="cutlass"` MXFP8 (`enable_flashinfer_autotune=False`, `ttft 330 ms`) |
| 2026-12-19 | Wave 1 (`MoE <128U>` + side-stream `PyNCCL` + cached `MistralParser` + vocab-shard verify) | 8K `4,910.4` (4K `5,430.7` · 16K `4,724.6` · warm 4K `12,229.5 tok/s`) | — (`code` `61.1` · `code-edit` `514.5` · `tool` `183.5 tok/s`, `ttft 76–84 ms`) | Short-prompt TTFT `-245 ms`; 16B vocab-parallel greedy draft + TileLang shard block verify (`KL = 0.00000`) |
| 2026-12-19 | `e7bf44b` (`8f3312602-m5nano` Wave 2) | 8K **`5,959.2`** (1K `5,888.1` · 4K **`6,004.2`** · 16K **`5,723.8`** · warm 4K/8K/16K `13,558.8` / `24,403.2` / **`52,667.5 tok/s`**) | ko T=0 **`46.8`** (`ko T=0.6` `46.6` · `code` **`81.1`** · `code-edit` **`572.8–649.2`** · `en` `45.6` · `reasoning-low` **`83.7`** · `NO_SPEC` **`38.6 tok/s`** / `25.9 ms`) | SM121 `B12x/auto` MXFP8 autotune (`189 TFLOPS`, `4.29×`), MoE `s_a[128][144]` bank-conflict padding + A/B prefetch, 384-thread native `WideResidual` CUDA (`1.59×`), BF16 `GateLinear` (`7.6×`), MTP `NORM_MODE=1` + `NEURAL_K=5` + 0-MiB BF16 rescoring + 2-anchor tail-copy + `CopyDrafter` (`min_match=8, max_drafts=31`), `3.25M` KV tok (`51.64 GiB`, `24.83×` @ 128K), `30.0 / 31.7 GiB` steady UMA free (`memguard=active`), lossless `KL = 0.00000` ([session log](sessions/2026-12-19-m5nano-tp2-bringup-and-sm121-tuning.md)) |
| 2026-12-19 | Audit hardening & `spark-ernie55` benchmark alignment | (kernels unchanged from `e7bf44b`) | (kernels unchanged from `e7bf44b`) | Enabled `TP=1` BF16 draft rescoring (`speculator.py`), added `SPARK_M5_TAIL_EXT_FALLBACK_ANCHOR`, aligned `SPARK_M5_COPY_MIN_MATCH=8` Python default, hardened `tp2.sh` remote healthcheck / `$HOME` expansion, `build.sh` CX7 sync retry, and `_cached_build_drop_info` config ref pinning; added `tools/bench_sparkdash_protocol.py` + `tools/quality_gate.py` and unified `README.md` / `docs/` benchmark tables with `spark-ernie55` |

Detailed numbers and conditions = `sessions/`.
