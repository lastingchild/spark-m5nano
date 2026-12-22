#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Standalone benchmark reproducing the sparkDash PrefillBench & DecodeBench protocols.

Aligned with `spark-ernie55/tools/bench_sparkdash_protocol.py` for Mistral 5 Nano.

Measures:
  1. PrefillBench: sequential unique-prefix prompts (4K..128K) with 16-token
     fixed-overhead calibration and both average and median throughput across repeats.
  2. DecodeBench: concurrent streaming decode throughput for `structured`,
     `code`, and `prose` prompts with `thinking=false` and/or `thinking=true`,
     reporting both average and median across repeats (`--min-decode-samples 10`
     by default; decode tok/s = (completion_tokens - 1) / (t_last - t_first)).

Usage:
  python3 tools/bench_sparkdash_protocol.py --url http://127.0.0.1:8000 --mode all
  python3 tools/bench_sparkdash_protocol.py --url http://127.0.0.1:8000 --mode all --cool-nodes head,worker --max-gpu-temp 60 --max-cpu-temp 70
  python3 tools/bench_sparkdash_protocol.py --url http://127.0.0.1:8000 --mode decode --thinking both
  python3 tools/bench_sparkdash_protocol.py --url http://127.0.0.1:8000 --mode prefill --sizes 4096,8192,16384,32768,65536,131072
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import dataclass, field
import json
import math
import statistics
import subprocess
import time
import urllib.request
import os
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "mistralai/NemoChonk-Nano-95B-A7B-Preview"


def _read_env_local() -> dict[str, str]:
    vals: dict[str, str] = {}
    env_local = Path(__file__).resolve().parents[1] / ".env.local"
    if env_local.is_file():
        for raw_line in env_local.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def default_cool_nodes() -> list[str]:
    if env_nodes := os.environ.get("SPARK_COOL_NODES"):
        raw = env_nodes.strip()
        if raw.lower() in ("none", "off", "0", "false"):
            return []
        return [x.strip() for x in raw.split(",") if x.strip()]
    local_env = _read_env_local()
    nodes: list[str] = []
    for key in ("HEAD", "WORKER"):
        val = (os.environ.get(key) or local_env.get(key) or "").strip()
        if val and val not in nodes:
            nodes.append(val)
    return nodes if nodes else ["local"]


def resolve_cool_nodes(raw: str) -> list[str]:
    s = raw.strip()
    if not s:
        return default_cool_nodes()
    if s.lower() in ("none", "off", "0", "false"):
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def default_api_url() -> str:
    if url := os.environ.get("SPARK_M5_API_URL"):
        return url
    host = os.environ.get("API_HOST", "")
    if host in ("0.0.0.0", "::"):
        host = ""
    port = os.environ.get("API_PORT", "8000")
    fallback_host = ""
    env_local = Path(__file__).resolve().parents[1] / ".env.local"
    if env_local.is_file():
        for raw_line in env_local.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k == "API_HOST" and v and v not in ("0.0.0.0", "::") and not host:
                host = v
            elif k in ("MASTER", "HEAD") and v and not fallback_host:
                fallback_host = v
            elif k == "API_PORT" and v and "API_PORT" not in os.environ:
                port = v
    return f"http://{host or fallback_host or '127.0.0.1'}:{port}"

_TEMP_PROBE_CMD = (
    "gpu=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null "
    "| head -n1 | tr -d '[:space:]'); "
    "cpu=$(awk 'BEGIN{m=0} {v=$1/1000.0; if(v>m) m=v} END{if(m>0) printf \"%.1f\", m}' "
    "/sys/class/thermal/thermal_zone*/temp 2>/dev/null); "
    "printf \"%s %s\\n\" \"${gpu:-NA}\" \"${cpu:-NA}\""
)


@dataclass
class CooldownConfig:
    cooldown_s: float = 15.0
    phase_cooldown_s: float = 30.0
    cool_nodes: list[str] = field(default_factory=list)
    max_gpu_temp: float = 60.0
    max_cpu_temp: float = 70.0
    cool_poll_s: float = 3.0
    cool_timeout_s: float = 180.0


def _parse_temp(token: str) -> float | None:
    if not token or token == "NA":
        return None
    try:
        return float(token)
    except ValueError:
        return None


def probe_node_temps(node: str) -> tuple[float | None, float | None]:
    """Return (gpu_c, cpu_c) for a local or SSH node, or (None, None) on failure."""
    if node in ("local", "localhost", "127.0.0.1"):
        cmd = ["bash", "-c", _TEMP_PROBE_CMD]
    else:
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            node,
            _TEMP_PROBE_CMD,
        ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
    except Exception:
        return None, None
    if res.returncode != 0:
        return None, None
    parts = res.stdout.strip().split()
    if len(parts) < 2:
        return None, None
    return _parse_temp(parts[0]), _parse_temp(parts[1])


def _format_temps(readings: dict[str, tuple[float | None, float | None]]) -> str:
    items = []
    for node, (g, c) in readings.items():
        gs = f"{g:.0f}C" if g is not None else "NA"
        cs = f"{c:.1f}C" if c is not None else "NA"
        items.append(f"{node}(gpu={gs},cpu={cs})")
    return ", ".join(items)


def _is_cool(
    readings: dict[str, tuple[float | None, float | None]],
    max_gpu: float,
    max_cpu: float,
) -> bool:
    return all(
        (g is None or g <= max_gpu) and (c is None or c <= max_cpu)
        for g, c in readings.values()
    )


def wait_cooldown(cfg: CooldownConfig | None, label: str, *, is_phase: bool = False) -> None:
    """Rest between benchmark phases/repeats using thermal gating or fixed sleep."""
    if cfg is None:
        return
    if not cfg.cool_nodes:
        sec = cfg.phase_cooldown_s if is_phase else cfg.cooldown_s
        if sec > 0:
            print(f"[cooldown:{label}] sleeping {sec:.0f}s...", flush=True)
            time.sleep(sec)
        return

    readings = {n: probe_node_temps(n) for n in cfg.cool_nodes}
    if all(g is None and c is None for g, c in readings.values()):
        sec = cfg.phase_cooldown_s if is_phase else cfg.cooldown_s
        print(
            f"[cooldown:{label}] thermal probe unavailable on {','.join(cfg.cool_nodes)}; "
            f"falling back to {sec:.0f}s sleep",
            flush=True,
        )
        if sec > 0:
            time.sleep(sec)
        return

    if _is_cool(readings, cfg.max_gpu_temp, cfg.max_cpu_temp):
        if is_phase:
            print(f"[cooldown:{label}] already cool: {_format_temps(readings)}", flush=True)
        return

    print(
        f"[cooldown:{label}] waiting for GPU<={cfg.max_gpu_temp:.0f}C CPU<={cfg.max_cpu_temp:.0f}C "
        f"(now: {_format_temps(readings)})",
        flush=True,
    )
    t0 = time.monotonic()
    poll_s = max(cfg.cool_poll_s, 0.5)
    while True:
        time.sleep(poll_s)
        readings = {n: probe_node_temps(n) for n in cfg.cool_nodes}
        elapsed = time.monotonic() - t0
        if _is_cool(readings, cfg.max_gpu_temp, cfg.max_cpu_temp):
            print(
                f"[cooldown:{label}] cooled in {elapsed:.1f}s ({_format_temps(readings)})",
                flush=True,
            )
            return
        if cfg.cool_timeout_s > 0 and elapsed >= cfg.cool_timeout_s:
            print(
                f"[cooldown:{label}] WARN timeout after {elapsed:.1f}s ({_format_temps(readings)}), continuing",
                flush=True,
            )
            return

DECODE_PROMPTS = {
    "structured": (
        "Count from 1 to 200, one number per line, with no extra commentary."
    ),
    "code": (
        "Write a clean, self-contained Python implementation of a thread-safe LRU cache "
        "with TTL expiration, doubly-linked list + dict storage, and unit tests."
    ),
    "prose": (
        "Write a clear, well-structured essay explaining how maritime trade networks "
        "shaped economic and cultural exchange across East Asia from the 10th to the 18th century."
    ),
}

FILLER_UNIT = (
    "The quick brown fox jumps over the lazy dog near the quiet harbor while "
    "distant ships unload cargo under clear autumn skies. "
)


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def stream_chat(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    temperature: float,
    top_p: float = 0.95,
    thinking: bool | None = None,
    timeout: float = 360.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if thinking is not None:
        payload["reasoning_effort"] = "low" if thinking else "none"

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    itl_ms: list[float] = []
    chunks = 0
    usage: dict[str, Any] | None = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (
                    delta.get("content")
                    or delta.get("reasoning")
                    or delta.get("reasoning_content")
                    or ""
                )
                if txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    elif t_last is not None:
                        itl_ms.append((now - t_last) * 1000.0)
                    t_last = now
                    chunks += 1

    t_end = time.perf_counter()
    pt = int(usage["prompt_tokens"]) if usage and "prompt_tokens" in usage else 0
    ct = (
        int(usage["completion_tokens"])
        if usage and "completion_tokens" in usage
        else chunks
    )
    ttft_ms = ((t_first - t0) if t_first is not None else (t_end - t0)) * 1000.0
    decode_s = max((t_last - t_first) if (t_first and t_last) else 1e-6, 1e-6)
    decode_tps = (ct - 1) / decode_s if ct > 1 else 0.0
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_ms": ttft_ms,
        "duration_ms": (t_end - t0) * 1000.0,
        "decode_tps": decode_tps,
        "itl_ms": itl_ms,
        "itl_p50_ms": percentile(itl_ms, 0.50),
        "itl_p95_ms": percentile(itl_ms, 0.95),
    }



def _get_max_model_len(base_url: str, model: str) -> int | None:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/v1/models", timeout=30) as r:
            data = json.loads(r.read().decode()).get("data") or []
        for m in data:
            if m.get("id") == model and m.get("max_model_len"):
                return int(m["max_model_len"])
    except Exception:
        pass
    return None


def _count_prompt_tokens(base_url: str, model: str, text: str) -> int:
    payload = {"model": model, "prompt": text}
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/tokenize",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return int(json.loads(r.read().decode())["count"])


def run_prefill_bench(
    base_url: str,
    model: str,
    sizes: list[int],
    cooldown: CooldownConfig | None = None,
) -> list[dict[str, Any]]:
    print("=== PrefillBench (sparkDash protocol) ===", flush=True)
    # Warmup (~512 tokens)
    stream_chat(
        base_url,
        model,
        f"[warmup-{time.time_ns()}] " + FILLER_UNIT * 22 + "\nReply with OK.",
        max_tokens=8,
        temperature=0.0,
    )

    # Calibrate fixed per-request overhead (3 samples of ~16 tokens)
    cal_ttfts = []
    for i in range(3):
        res = stream_chat(
            base_url,
            model,
            f"[cal-{i}-{time.time_ns()}] Reply with the word OK.",
            max_tokens=8,
            temperature=0.0,
        )
        cal_ttfts.append(res["ttft_ms"])
    overhead_ms = statistics.median(cal_ttfts)
    print(
        f"Calibrated fixed overhead: {overhead_ms:.2f} ms (samples={[round(x, 1) for x in cal_ttfts]})",
        flush=True,
    )

    max_model_len = _get_max_model_len(base_url, model)
    try:
        unit_tokens = max(1, round(_count_prompt_tokens(base_url, model, FILLER_UNIT * 8) / 8.0))
    except Exception:
        unit_tokens = 25
    print(
        f"Filler calibration: {unit_tokens} tokens/FILLER_UNIT (max_model_len={max_model_len})",
        flush=True,
    )

    rows = []
    for s_idx, target in enumerate(sizes):
        repeats = 3 if target <= 32768 else (2 if target <= 131072 else 1)
        # Keep prompt + 8 completion tokens + chat-template margin within max_model_len
        # (Mistral Tekken FILLER_UNIT is ~25 tokens, so a 131072 target would overflow 131072).
        budget = target
        if max_model_len:
            budget = min(budget, max_model_len - 64)
        reps = max(1, (budget - 48) // unit_tokens)
        ttfts = []
        pts = []
        tps_list = []
        raw_tps_list = []
        for r in range(repeats):
            prompt = (
                f"[pf-{target}-{r}-{time.time_ns()}] "
                + (FILLER_UNIT * reps)
                + "\nReply with OK."
            )
            res = stream_chat(
                base_url,
                model,
                prompt,
                max_tokens=8,
                temperature=0.0,
            )
            adj_ms = max(res["ttft_ms"] - min(overhead_ms, res["ttft_ms"] * 0.5), 1.0)
            tps = (res["prompt_tokens"] / adj_ms) * 1000.0
            raw_tps = (res["prompt_tokens"] / max(res["ttft_ms"], 1.0)) * 1000.0
            ttfts.append(res["ttft_ms"])
            pts.append(res["prompt_tokens"])
            tps_list.append(tps)
            raw_tps_list.append(raw_tps)
            if r + 1 < repeats and (target >= 32768 or res["ttft_ms"] >= 10000.0):
                wait_cooldown(cooldown, f"prefill-{target}-rep{r + 1}")
        row = {
            "target_tokens": target,
            "prompt_tokens": int(statistics.median(pts)),
            "mean_ttft_ms": round(statistics.mean(ttfts), 2),
            "median_ttft_ms": round(statistics.median(ttfts), 2),
            "ttft_p50_ms": round(percentile(ttfts, 0.50), 2),
            "ttft_p95_ms": round(percentile(ttfts, 0.95), 2),
            "mean_uncalibrated_tps": round(statistics.mean(raw_tps_list), 2),
            "uncalibrated_tps": round(statistics.median(raw_tps_list), 2),
            "mean_tps": round(statistics.mean(tps_list), 2),
            "median_tps": round(statistics.median(tps_list), 2),
            "repeats": repeats,
        }
        rows.append(row)
        print(
            f"  {target:>6d} tok | pt={row['prompt_tokens']:>6d} | "
            f"ttft avg/med={row['mean_ttft_ms']/1000:6.3f}/{row['median_ttft_ms']/1000:6.3f}s "
            f"(p95={row['ttft_p95_ms']/1000:6.3f}s) | "
            f"raw avg/med={row['mean_uncalibrated_tps']:7.1f}/{row['uncalibrated_tps']:7.1f} | "
            f"cal avg/med={row['mean_tps']:7.1f}/{row['median_tps']:7.1f} tok/s (n={repeats})",
            flush=True,
        )
        if s_idx + 1 < len(sizes):
            wait_cooldown(cooldown, f"after-prefill-{target}")
    return rows


def run_decode_bench(
    base_url: str,
    model: str,
    thinking_modes: list[bool],
    max_tokens: int,
    temperature: float,
    top_p: float = 0.95,
    decode_repeats: int = 3,
    min_decode_samples: int = 10,
    concurrencies: list[int] | None = None,
    prompts: list[str] | None = None,
    cooldown: CooldownConfig | None = None,
) -> list[dict[str, Any]]:
    print("\n=== DecodeBench (sparkDash protocol) ===", flush=True)
    # Warmup
    stream_chat(
        base_url,
        model,
        "Count from 1 to 10.",
        max_tokens=32,
        temperature=temperature,
        top_p=top_p,
        thinking=False,
    )

    conc_list = concurrencies or [1, 2, 4, 8]
    prompt_list = prompts or ["structured", "code", "prose"]
    plan = [(ptype, conc_list) for ptype in prompt_list]
    blocks = [
        (thinking, ptype, c)
        for thinking in thinking_modes
        for ptype, conc_list in plan
        for c in conc_list
    ]
    total_blocks = len(blocks)
    out_rows = []
    cur_thinking: bool | None = None
    for b_idx, (thinking, ptype, c) in enumerate(blocks):
        if thinking != cur_thinking:
            cur_thinking = thinking
            print(
                f"\n--- thinking={str(thinking).lower()} (max_tokens={max_tokens}, T={temperature}, top_p={top_p}) ---",
                flush=True,
            )
        base_prompt = DECODE_PROMPTS[ptype]
        min_reps = math.ceil(min_decode_samples / c) if min_decode_samples > 0 else 1
        reps = max(1, decode_repeats, min_reps)
        run_mean_tps: list[float] = []
        run_agg_tps: list[float] = []
        all_ttfts: list[float] = []
        all_e2es: list[float] = []
        all_itl: list[float] = []
        total_tokens = 0
        for rep in range(reps):
            prompts = [
                f"[{ptype}-{c}-{rep}-{i}-{time.time_ns()}] {base_prompt}"
                for i in range(c)
            ]
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                results = list(
                    ex.map(
                        lambda p: stream_chat(
                            base_url,
                            model,
                            p,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            thinking=thinking,
                        ),
                        prompts,
                    )
                )
            wall_s = time.perf_counter() - t0
            ttfts = [r["ttft_ms"] for r in results]
            e2es = [r["duration_ms"] for r in results]
            med_ttft = statistics.median(ttfts)
            tot_dec = sum(max(r["completion_tokens"] - 1, 0) for r in results)
            run_mean_tps.append(statistics.mean(r["decode_tps"] for r in results))
            run_agg_tps.append(tot_dec / max(wall_s - med_ttft / 1000.0, 1e-3))
            all_ttfts.extend(ttfts)
            all_e2es.extend(e2es)
            all_itl.extend(x for r in results for x in r["itl_ms"])
            total_tokens += sum(r["completion_tokens"] for r in results)

            is_last_overall = (b_idx + 1 == total_blocks) and (rep + 1 == reps)
            if not is_last_overall and rep + 1 < reps and (wall_s >= 10.0 or c >= 4):
                wait_cooldown(cooldown, f"{ptype}-C{c}-rep{rep + 1}")

        row = {
            "thinking": thinking,
            "prompt_type": ptype,
            "concurrency": c,
            "repeats": reps,
            "stream_samples": reps * c,
            "mean_per_stream_tps": round(statistics.mean(run_mean_tps), 2),
            "aggregate_tps": round(statistics.mean(run_agg_tps), 2),
            "mean_agg_tps": round(statistics.mean(run_agg_tps), 2),
            "median_per_stream_tps": round(statistics.median(run_mean_tps), 2),
            "median_agg_tps": round(statistics.median(run_agg_tps), 2),
            "stdev_per_stream_tps": round(statistics.stdev(run_mean_tps), 2) if len(run_mean_tps) > 1 else 0.0,
            "stdev_agg_tps": round(statistics.stdev(run_agg_tps), 2) if len(run_agg_tps) > 1 else 0.0,
            "mean_ttft_ms": round(statistics.mean(all_ttfts), 2),
            "median_ttft_ms": round(statistics.median(all_ttfts), 2),
            "ttft_p50_ms": round(percentile(all_ttfts, 0.50), 2),
            "ttft_p95_ms": round(percentile(all_ttfts, 0.95), 2),
            "itl_p50_ms": round(percentile(all_itl, 0.50), 2),
            "itl_p95_ms": round(percentile(all_itl, 0.95), 2),
            "e2e_p50_ms": round(percentile(all_e2es, 0.50), 2),
            "e2e_p95_ms": round(percentile(all_e2es, 0.95), 2),
            "total_tokens": total_tokens,
        }
        out_rows.append(row)
        print(
            f"  {ptype:10s} C={c} (n={reps}, samples={reps * c}) | "
            f"per-stream avg/med={row['mean_per_stream_tps']:6.1f}/{row['median_per_stream_tps']:6.1f} tok/s | "
            f"agg avg/med={row['aggregate_tps']:6.1f}/{row['median_agg_tps']:6.1f} tok/s (sd={row['stdev_agg_tps']:4.1f}) | "
            f"ttft(p50/p95)={row['ttft_p50_ms']:5.1f}/{row['ttft_p95_ms']:5.1f} ms | "
            f"itl(p50/p95)={row['itl_p50_ms']:5.1f}/{row['itl_p95_ms']:5.1f} ms",
            flush=True,
        )
        if b_idx + 1 < total_blocks:
            wait_cooldown(cooldown, f"after-{ptype}-C{c}")
    return out_rows



def format_markdown_summary(summary: dict[str, Any]) -> str:
    """Format sparkDash results into spark-ernie55 README Markdown tables."""
    lines: list[str] = []
    prefill = summary.get("prefill") or []
    if prefill:
        lines.append("### Prefill Throughput (`sparkDash PrefillBench`, uncalibrated `prompt_tokens / TTFT`)")
        lines.append("")
        lines.append("| Context | Prompt Tokens | Median TTFT | Prefill Throughput (Raw / Calibrated) | Repeats |")
        lines.append("| --- | ---: | ---: | ---: | :---: |")
        for r in prefill:
            label = f"**{r['target_tokens'] // 1024}K**"
            pt = f"`{r['prompt_tokens']:,}`"
            ttft = f"`{r['median_ttft_ms'] / 1000.0:.3f} s`"
            raw_cal = f"**`{r['mean_uncalibrated_tps']:,.1f}`** / `{r['mean_tps']:,.1f} tok/s`"
            lines.append(f"| {label} | {pt} | {ttft} | {raw_cal} | {r['repeats']} |")
        lines.append("")

    decode = summary.get("decode") or []
    if decode:
        by_thinking: dict[bool, dict[tuple[str, int], dict[str, Any]]] = {}
        for r in decode:
            by_thinking.setdefault(bool(r["thinking"]), {})[(r["prompt_type"], int(r["concurrency"]))] = r
        for thinking, cells in by_thinking.items():
            lines.append(f"### Decode Throughput (`sparkDash DecodeBench`, `thinking={str(thinking).lower()}`)")
            lines.append("")
            lines.append("| Prompt Type | `C=1` | `C=2` (per-stream / agg) | `C=4` (per-stream / agg) | `C=8` (per-stream / agg) | `C=1` TTFT (`p50`/`p95`) | ITL (`p50`/`p95`) |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for ptype in ("structured", "code", "prose"):
                title = "**`structured`** (`count 1->200`)" if ptype == "structured" else f"**`{ptype}`**"
                c1, c2, c4, c8 = (cells.get((ptype, k)) for k in (1, 2, 4, 8))
                s1 = f"**`{c1['aggregate_tps']:.1f} tok/s`**" if c1 else "--"
                s2 = f"`{c2['mean_per_stream_tps']:.1f}` / **`{c2['aggregate_tps']:.1f} tok/s`**" if c2 else "--"
                s4 = f"`{c4['mean_per_stream_tps']:.1f}` / **`{c4['aggregate_tps']:.1f} tok/s`**" if c4 else "--"
                s8 = f"`{c8['mean_per_stream_tps']:.1f}` / **`{c8['aggregate_tps']:.1f} tok/s`** (`med {c8['median_agg_tps']:.1f}`)" if c8 else "--"
                lat = f"`{c1['ttft_p50_ms']:.1f} / {c1['ttft_p95_ms']:.1f} ms` | `{c1['itl_p50_ms']:.1f} / {c1['itl_p95_ms']:.1f} ms`" if c1 else "--"
                lines.append(f"| {title} | {s1} | {s2} | {s4} | {s8} | {lat} |")
            lines.append("")
    return "\n".join(lines).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="sparkDash-protocol Prefill & Decode benchmark")
    ap.add_argument("--url", default=default_api_url(), help="OpenAI-compatible base URL")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Served model ID")
    ap.add_argument("--mode", choices=("all", "prefill", "decode"), default="all")
    ap.add_argument(
        "--preset",
        choices=("sparkdash", "greedy-low"),
        default="sparkdash",
        help="Sampling preset: 'sparkdash' (T=1.0, top_p=0.95, thinking=false) or 'greedy-low' (T=0.0, top_p=1.0, thinking=true, max_tokens=8192)",
    )
    ap.add_argument("--thinking", choices=("false", "true", "both"), default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument(
        "--decode-repeats",
        type=int,
        default=3,
        help="Repeats per decode concurrency (both average and median reported; default 3, raised by --min-decode-samples)",
    )
    ap.add_argument(
        "--min-decode-samples",
        type=int,
        default=10,
        help="Minimum total stream samples per decode cell via ceil(min_samples / C) floor (0 to disable; default 10)",
    )
    ap.add_argument(
        "--concurrencies",
        default="1,2,4,8",
        help="Comma-separated decode concurrencies (default 1,2,4,8)",
    )
    ap.add_argument(
        "--prompts",
        default="structured,code,prose",
        help="Comma-separated decode prompt types (default structured,code,prose)",
    )
    ap.add_argument(
        "--sizes",
        default="4096,8192,16384,32768,65536,131072",
        help="Comma-separated prefill context sizes",
    )
    ap.add_argument("--cooldown-s", type=float, default=15.0, help="Timed cooldown (s) between steps/heavy repeats (0 to disable)")
    ap.add_argument("--phase-cooldown-s", type=float, default=30.0, help="Timed cooldown (s) between decode and prefill phases")
    ap.add_argument("--cool-nodes", default="", help="Comma-separated SSH hosts (or 'local', 'none' to disable) for active GPU/CPU thermal gating; defaults to HEAD,WORKER from .env.local or 'local'")
    ap.add_argument("--max-gpu-temp", type=float, default=60.0, help="Target max GPU temp (C) when --cool-nodes is set")
    ap.add_argument("--max-cpu-temp", type=float, default=70.0, help="Target max CPU thermal_zone temp (C) when --cool-nodes is set")
    ap.add_argument("--cool-poll-s", type=float, default=3.0, help="Polling interval (s) for thermal-gated cooldown")
    ap.add_argument("--cool-timeout-s", type=float, default=180.0, help="Max thermal wait (s) before warning and continuing")
    ap.add_argument("--markdown", action="store_true", help="Print README-formatted Markdown tables")
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()
    if args.preset == "greedy-low":
        if args.thinking is None:
            args.thinking = "true"
        if args.max_tokens is None:
            args.max_tokens = 8192
        if args.temperature is None:
            args.temperature = 0.0
        if args.top_p is None:
            args.top_p = 1.0
    else:
        if args.thinking is None:
            args.thinking = "false"
        if args.max_tokens is None:
            args.max_tokens = 2048
        if args.temperature is None:
            args.temperature = 1.0
        if args.top_p is None:
            args.top_p = 0.95

    cool_nodes = resolve_cool_nodes(args.cool_nodes)
    cooldown = CooldownConfig(
        cooldown_s=args.cooldown_s,
        phase_cooldown_s=args.phase_cooldown_s,
        cool_nodes=cool_nodes,
        max_gpu_temp=args.max_gpu_temp,
        max_cpu_temp=args.max_cpu_temp,
        cool_poll_s=args.cool_poll_s,
        cool_timeout_s=args.cool_timeout_s,
    )

    summary: dict[str, Any] = {
        "url": args.url,
        "model": args.model,
        "min_decode_samples": args.min_decode_samples,
        "cooldown": {
            "cooldown_s": args.cooldown_s,
            "phase_cooldown_s": args.phase_cooldown_s,
            "cool_nodes": cool_nodes,
            "max_gpu_temp": args.max_gpu_temp,
            "max_cpu_temp": args.max_cpu_temp,
        },
    }
    if args.mode in ("all", "decode"):
        modes = [False, True] if args.thinking == "both" else [args.thinking == "true"]
        concurrencies = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
        prompts = [x.strip() for x in args.prompts.split(",") if x.strip()]
        summary["decode"] = run_decode_bench(
            args.url,
            args.model,
            modes,
            args.max_tokens,
            args.temperature,
            args.top_p,
            args.decode_repeats,
            min_decode_samples=args.min_decode_samples,
            concurrencies=concurrencies,
            prompts=prompts,
            cooldown=cooldown,
        )
        if args.mode == "all":
            wait_cooldown(cooldown, "decode->prefill", is_phase=True)
    if args.mode in ("all", "prefill"):
        sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
        summary["prefill"] = run_prefill_bench(args.url, args.model, sizes, cooldown=cooldown)

    md = format_markdown_summary(summary)
    summary["markdown"] = md
    if args.markdown and md:
        print("\n=== Markdown Tables (spark-ernie55 README layout) ===\n", flush=True)
        print(md, flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
