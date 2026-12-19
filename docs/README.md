# docs — Mistral 5 Nano (`spark-m5nano`) Engine Development Log

All development records for this engine (Docker runtime, native SM121 CUDA kernels, and vLLM Python overlay) live here. Cluster operations config (SSH hostnames, direct ConnectX-7 IPs, and model paths) belongs in gitignored `.env.local` (see [`.env.local.example`](../.env.local.example)).

| File | Contents |
| --- | --- |
| [model.md](model.md) | Model facts — `mistralai/NemoChonk-Nano-95B-A7B-Preview` 40-block hybrid architecture (`32× GDP` + `8× DSA Sparse-MQA` + `28× Shortcut-Latent-MoE` + `4× Dense-ReLU²` + `3-stream Wide Residual` + `MTP` + `Pixtral`) and weight formats |
| [kernel-map.md](kernel-map.md) | Kernels running per block in prefill & decode, source files, and measured GB10 SM121 impact |
| [rejected.md](rejected.md) | Tried-and-rejected attempts with measured GB10 numbers, reasons, and lossless verification criteria |
| [overlay.md](overlay.md) | Native SM121 C++/CUDA library (`csrc/m5nano_sm121_ops.cu`) and vLLM Python overlay (`overlay/vllm/`) breakdown |
| [sessions/](sessions/) | Session logs `YYYY-MM-DD-<topic>.md` — one per session |

## Documentation Rules

- Leave one record per work session in `sessions/`. Use KST timestamps and absolute dates instead of relative dates.
- Record measured numbers, kernel changes, and verdicts (accepted / rejected) together. Add a row to `rejected.md` for any rejected attempt.
- Update the corresponding row in `kernel-map.md` whenever a kernel changes.
- Do not write cluster hostnames, private LAN/RoCE IPs, local user paths, or tokens in tracked files (those belong in `.env.local`).

## Milestones (`TP=2` · 2× DGX Spark GB10 `SM121`)

| Date | Revision | Cold Prefill (`1K / 4K / 8K / 16K`) | Warm Prefill (`4K / 8K / 16K`) | Decode (`code / code-edit / ko / reasoning-low`) | Notes |
| --- | --- | --- | --- | --- | --- |
| 2026-12-18 | Initial `TP=2` bring-up (`8f3312602-m5nano` base) | 4K `3,580 tok/s` | — | `code` `43.2` · `code-edit` `406.1 tok/s` (`step 54.8 ms`, `ttft 330 ms`) | Initial vLLM + `sparknet` v0.9.4 + SM121 MoE/GDP bring-up; stock `backend="cutlass"` MXFP8 (`enable_flashinfer_autotune=False`) |
| 2026-12-19 | Wave 1 (`MoE <128U>` + side-stream `PyNCCL` overlap + cached `MistralParser` + vocab-shard draft/verify) | 4K `5,430.7` · 8K `4,910.4` · 16K `4,724.6 tok/s` | 4K `12,229.5 tok/s` | `code` `61.1` · `code-edit` `514.5` · `tool` `183.5 tok/s` (`ttft 76–84 ms`) | Short-prompt TTFT `-245 ms`; 16B vocab-parallel greedy draft + TileLang shard block verify (`KL = 0.00000`) |
| 2026-12-19 | Wave 2 (`8f3312602-m5nano`: SM121 `B12x/auto` MXFP8 autotune + MoE `s_a[144]` prefetch + native `WideResidual` CUDA + BF16 `GateLinear` + MTP BF16 rescoring & 2-anchor tail-copy) | **1K `5,888.1` · 4K `5,887.1–6,004.2` · 8K `5,517.3–5,959.2` · 16K `5,078.5–5,723.8 tok/s`** | **4K `13,558.8` · 8K `24,403.2` · 16K `51,042.6–52,667.5 tok/s`** | **`code` `81.1` · `code-edit` `572.8–649.2` · `ko` `46.8` · `en` `45.6` · `reasoning-low` `83.7 tok/s`** (`NO_SPEC=1`: **`25.9 ms/step`**, `38.6 tok/s`) | `88× MXFP8` `4.29×` faster (`189 TFLOPS`), `GateLinear` `7.6×` faster, `NO_SPEC` step `54.8 -> 25.9 ms` (`2.12×`), `3.25M` KV cache tokens (`51.64 GiB`, `24.83×` @ 128K), `30.0 / 31.7 GiB` steady UMA headroom (`memguard=active`), lossless `KL = 0.00000` ([session log](sessions/2026-12-19-m5nano-tp2-bringup-and-sm121-tuning.md)) |
