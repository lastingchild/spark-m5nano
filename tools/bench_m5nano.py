#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Standard TP=2 benchmark & verification suite for spark-m5nano (NemoChonk-Nano-95B-A7B-Preview).

Measures via streaming SSE + vLLM `/metrics`:
  - decode-code      (T=0, 256 tok, pure code synthesis)
  - decode-code-edit (T=0, 384 tok, realistic code refactoring with CopyDrafter + MTP)
  - decode-ko        (T=0 & T=0.6, 256 tok)
  - decode-en        (T=0, 256 tok)
  - prefill-1k       (cold)
  - prefill-4k       (cold & warm prefix-cache hit)
  - prefill-8k       (cold)
  - Mean acceptance length (1 + accepted / steps), ITL / ms/step, tool call, and Pixtral vision.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import re
import time
import sys
import urllib.request
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_sparkdash_protocol import CooldownConfig, default_api_url, percentile, wait_cooldown  # noqa: E402


def _unused_legacy_api_url() -> str:
    if url := os.environ.get("SPARK_M5_API_URL"):
        return url
    host = os.environ.get("API_HOST", "")
    port = os.environ.get("API_PORT", "8000")
    env_local = Path(__file__).resolve().parents[1] / ".env.local"
    if not host and env_local.is_file():
        for raw_line in env_local.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k == "API_HOST" and v and v != "0.0.0.0":
                host = v
            elif k == "API_PORT" and v:
                port = v
    return f"http://{host or '127.0.0.1'}:{port}"


def get_metrics(base: str) -> dict[str, float]:
    out = {
        "vllm:spec_decode_num_drafts_total": 0.0,
        "vllm:spec_decode_num_draft_tokens_total": 0.0,
        "vllm:spec_decode_num_accepted_tokens_total": 0.0,
    }
    try:
        txt = urllib.request.urlopen(f"{base}/metrics", timeout=10).read().decode()
    except Exception:
        return out
    for k in tuple(out.keys()):
        matches = re.findall(
            rf"^{re.escape(k)}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)", txt, re.M
        )
        if matches:
            out[k] = sum(float(v) for v in matches)
    return out


def run_req(
    base: str,
    messages: list[dict[str, Any]],
    *,
    model: str,
    max_tokens: int = 256,
    temperature: float = 0.0,
    reasoning_effort: str | None = "none",
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload_dict: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort and reasoning_effort != "default":
        payload_dict["reasoning_effort"] = reasoning_effort
    if tools is not None:
        payload_dict["tools"] = tools

    body = json.dumps(payload_dict).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    m0 = get_metrics(base)
    t0 = time.perf_counter()
    ttft: float | None = None
    t_first: float | None = None
    t_last: float | None = None
    itl_ms: list[float] = []
    usage: dict[str, Any] | None = None
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    tool_chunks: list[str] = []
    sse_token_events = 0

    with urllib.request.urlopen(req, timeout=300) as resp:
        for line in resp:
            if not line.startswith(b"data: "):
                continue
            raw = line[6:].strip()
            if raw == b"[DONE]":
                break
            d = json.loads(raw)
            if d.get("usage"):
                usage = d["usage"]
            choices = d.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            c_txt = delta.get("content") or ""
            r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
            t_calls = delta.get("tool_calls") or []
            if c_txt or r_txt or t_calls:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                    ttft = now - t0
                elif t_last is not None:
                    itl_ms.append((now - t_last) * 1000.0)
                t_last = now
                sse_token_events += 1
                if c_txt:
                    content_chunks.append(c_txt)
                if r_txt:
                    reasoning_chunks.append(r_txt)
                if t_calls:
                    tool_chunks.append(json.dumps(t_calls))

    total_s = time.perf_counter() - t0
    m1 = get_metrics(base)
    drafts = (
        m1["vllm:spec_decode_num_drafts_total"]
        - m0["vllm:spec_decode_num_drafts_total"]
    )
    proposed = (
        m1["vllm:spec_decode_num_draft_tokens_total"]
        - m0["vllm:spec_decode_num_draft_tokens_total"]
    )
    accepted = (
        m1["vllm:spec_decode_num_accepted_tokens_total"]
        - m0["vllm:spec_decode_num_accepted_tokens_total"]
    )

    usage = usage or {}
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))

    eff_ttft = ttft if ttft is not None else total_s
    dec_s = max((t_last - t_first) if (t_first and t_last) else (total_s - eff_ttft), 1e-6)
    steps = drafts if drafts > 0 else float(max(sse_token_events - 1, 1))
    mean_acc = (1.0 + accepted / drafts) if drafts > 0 else 1.0
    accept_pct = (100.0 * accepted / proposed) if proposed > 0 else 0.0

    return {
        "pt": pt,
        "cached": cached,
        "ct": ct,
        "rt": rt,
        "ttft": eff_ttft,
        "total": total_s,
        "prefill_tps": pt / max(eff_ttft, 1e-6),
        "decode_tps": max(ct - 1, 0) / dec_s if ct > 1 else 0.0,
        "wall_tps": ct / max(total_s, 1e-6),
        "steps": steps,
        "proposed": proposed,
        "accepted": accepted,
        "accept_pct": accept_pct,
        "mean_acc": mean_acc,
        "ms_per_step": (dec_s * 1000.0 / steps) if steps > 0 else 0.0,
        "itl_p50_ms": percentile(itl_ms, 0.50),
        "itl_p95_ms": percentile(itl_ms, 0.95),
        "content": "".join(content_chunks),
        "reasoning": "".join(reasoning_chunks),
        "tool_calls": "".join(tool_chunks),
    }


def show(name: str, r: dict[str, Any]) -> None:
    print(
        f"[{name:18s}] pt={r['pt']:4d} (hit={r['cached']:4d}) ct={r['ct']:3d} (rt={r['rt']:3d}) | "
        f"ttft={r['ttft']:6.3f}s tot={r['total']:6.3f}s | "
        f"pf={r['prefill_tps']:7.1f} dec={r['decode_tps']:6.1f} wall={r['wall_tps']:6.1f} tok/s | "
        f"steps={r['steps']:3.0f} acc={r['mean_acc']:.2f} ({r['accept_pct']:4.1f}%) step={r['ms_per_step']:5.1f}ms",
        flush=True,
    )


def _make_test_png_data_url() -> str:
    # Deterministic 64x64 RGB checkerboard PNG generated via stdlib zlib/struct (no PIL needed on host).
    import struct
    import zlib

    w, h = 64, 64
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            if ((x // 16) + (y // 16)) % 2 == 0:
                row.extend((220, 40, 40))
            else:
                row.extend((40, 100, 220))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


CODE_EDIT_SOURCE = '''import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Coroutine, Generic, Hashable, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


@dataclass(slots=True)
class CacheEntry(Generic[V]):
    value: V
    expires_at: float
    created_at: float
    hits: int = 0


class AsyncTTLCache(Generic[K, V]):
    """Async LRU cache with per-entry TTL and per-key singleflight lock coalescing."""

    def __init__(
        self,
        maxsize: int = 1024,
        default_ttl: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if maxsize <= 0:
            raise ValueError(f"maxsize must be positive, got {maxsize}")
        if default_ttl <= 0:
            raise ValueError(f"default_ttl must be positive, got {default_ttl}")
        self._maxsize = maxsize
        self._default_ttl = default_ttl
        self._clock = clock
        self._store: OrderedDict[K, CacheEntry[V]] = OrderedDict()
        self._inflight: dict[K, asyncio.Future[V]] = {}
        self._lock = asyncio.Lock()
        self._total_hits = 0
        self._total_misses = 0
        self._total_evictions = 0

    async def get(self, key: K, default: V | None = None) -> V | None:
        now = self._clock()
        async with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._total_misses += 1
                return default
            if entry.expires_at <= now:
                del self._store[key]
                self._total_misses += 1
                return default
            entry.hits += 1
            self._total_hits += 1
            self._store.move_to_end(key)
            return entry.value

    async def set(self, key: K, value: V, ttl: float | None = None) -> None:
        now = self._clock()
        eff_ttl = self._default_ttl if ttl is None else ttl
        if eff_ttl <= 0:
            raise ValueError(f"ttl must be positive, got {eff_ttl}")
        async with self._lock:
            self._store[key] = CacheEntry(
                value=value,
                expires_at=now + eff_ttl,
                created_at=now,
            )
            self._store.move_to_end(key)
            while len(self._store) > self._maxsize:
                self._store.popitem(last=False)
                self._total_evictions += 1

    async def get_or_load(
        self,
        key: K,
        loader: Callable[[], Coroutine[Any, Any, V]],
        ttl: float | None = None,
    ) -> V:
        now = self._clock()
        async with self._lock:
            entry = self._store.get(key)
            if entry is not None and entry.expires_at > now:
                entry.hits += 1
                self._total_hits += 1
                self._store.move_to_end(key)
                return entry.value
            if entry is not None:
                del self._store[key]
            fut = self._inflight.get(key)
            if fut is None:
                self._total_misses += 1
                loop = asyncio.get_running_loop()
                fut = loop.create_future()
                self._inflight[key] = fut
                is_leader = True
            else:
                self._total_hits += 1
                is_leader = False

        if not is_leader:
            return await asyncio.shield(fut)

        try:
            val = await loader()
        except BaseException as exc:
            async with self._lock:
                self._inflight.pop(key, None)
                if not fut.done():
                    fut.set_exception(exc)
            raise
        else:
            await self.set(key, val, ttl=ttl)
            async with self._lock:
                self._inflight.pop(key, None)
                if not fut.done():
                    fut.set_result(val)
            return val

    def stats(self) -> dict[str, int]:
        return {
            "size": len(self._store),
            "hits": self._total_hits,
            "misses": self._total_misses,
            "evictions": self._total_evictions,
        }
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=default_api_url())
    ap.add_argument(
        "--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview"
    )
    ap.add_argument("--decode-tokens", type=int, default=256, help="Standard decode max_tokens (256, matching spark-ernie55/tools/bench_ernie.py)")
    ap.add_argument("--prefill-max-tokens", type=int, default=8, help="Max tokens on prefill probes (8, matching spark-ernie55/tools/bench_ernie.py)")
    ap.add_argument("--cool-nodes", default="", help="Comma-separated SSH hosts to thermally gate (e.g. spark-head,spark-worker)")
    ap.add_argument("--max-gpu-temp", type=float, default=60.0)
    ap.add_argument("--max-cpu-temp", type=float, default=70.0)
    ap.add_argument("--cool-poll-s", type=float, default=3.0)
    ap.add_argument("--cool-timeout-s", type=float, default=180.0)
    ap.add_argument(
        "--reasoning-effort",
        default="none",
        help="none | low | high | max | default",
    )
    ap.add_argument(
        "--suite",
        choices=("all", "decode", "prefill"),
        default="all",
        help="Benchmark subset to run",
    )
    ap.add_argument(
        "--dump-parity-json",
        default="",
        help="Optional path to dump T=0 outputs for lossless KL=0 parity verification",
    )
    ap.add_argument(
        "--skip-features",
        action="store_true",
        help="Skip Pixtral vision & tool-calling checks",
    )
    args = ap.parse_args()
    base = args.url.rstrip("/")
    eff = args.reasoning_effort
    cool_nodes = [n.strip() for n in args.cool_nodes.split(",") if n.strip()]
    cool = (
        CooldownConfig(
            cooldown_s=0.0,
            phase_cooldown_s=0.0,
            cool_nodes=cool_nodes,
            max_gpu_temp=args.max_gpu_temp,
            max_cpu_temp=args.max_cpu_temp,
            cool_poll_s=args.cool_poll_s,
            cool_timeout_s=args.cool_timeout_s,
        )
        if cool_nodes
        else None
    )

    # Warmup
    _ = run_req(
        base,
        [{"role": "user", "content": "Say ok"}],
        model=args.model,
        max_tokens=16,
        temperature=0.0,
        reasoning_effort=eff,
    )

    r_code = None
    r_code_edit = None
    r_ko0 = None
    r_en = None

    if args.suite in ("all", "decode"):
        wait_cooldown(cool, "decode-code", is_phase=True)
        r_code = run_req(
            base,
            [
                {
                    "role": "user",
                    "content": (
                        "Write a complete, production-ready Python implementation of an async LRU cache "
                        "with TTL expiration, per-key lock coalescing, and unit tests. Output code only."
                    ),
                }
            ],
            model=args.model,
            max_tokens=args.decode_tokens,
            temperature=0.0,
            reasoning_effort=eff,
        )
        show("decode-code T=0", r_code)

        wait_cooldown(cool, "decode-code-edit", is_phase=False)
        r_code_edit = run_req(
            base,
            [
                {
                    "role": "user",
                    "content": (
                        "Update the Python module below to add an `async def invalidate(self, key: K) -> bool` "
                        "method and include `"
                        'inflight": len(self._inflight)'
                        "` in `stats()`, returning the full updated module verbatim with no markdown prose:\n\n"
                        f"```python\n{CODE_EDIT_SOURCE}\n```"
                    ),
                }
            ],
            model=args.model,
            max_tokens=max(args.decode_tokens, 512),
            temperature=0.0,
            reasoning_effort=eff,
        )
        show("decode-code-edit", r_code_edit)

        ko_prompt = (
            "한국의 부가가치세법상 간이과세자와 일반과세자의 차이점, 세금계산서 발급 의무, "
            "매입세액공제 방식, 전환 기준을 실무 사례 중심으로 자세히 설명해 주세요."
        )
        wait_cooldown(cool, "decode-ko-T0", is_phase=False)
        r_ko0 = run_req(
            base,
            [{"role": "user", "content": ko_prompt}],
            model=args.model,
            max_tokens=args.decode_tokens,
            temperature=0.0,
            reasoning_effort=eff,
        )
        show("decode-ko T=0", r_ko0)

        wait_cooldown(cool, "decode-ko-T06", is_phase=False)
        r_ko6 = run_req(
            base,
            [{"role": "user", "content": ko_prompt}],
            model=args.model,
            max_tokens=args.decode_tokens,
            temperature=0.6,
            reasoning_effort=eff,
        )
        show("decode-ko T=0.6", r_ko6)

        wait_cooldown(cool, "decode-en-T0", is_phase=False)
        r_en = run_req(
            base,
            [
                {
                    "role": "user",
                    "content": "Write a short story about a lighthouse keeper who discovers an old brass astrolabe.",
                }
            ],
            model=args.model,
            max_tokens=args.decode_tokens,
            temperature=0.0,
            reasoning_effort=eff,
        )
        show("decode-en T=0", r_en)

        if args.suite == "all" and not args.skip_features:
            r_reason = run_req(
                base,
                [
                    {
                        "role": "user",
                        "content": "If 3x + 7 = 28, what is x^2 + 2?",
                    }
                ],
                model=args.model,
                max_tokens=256,
                temperature=0.0,
                reasoning_effort="low",
            )
            show("reasoning-low T=0", r_reason)

    if args.suite in ("all", "prefill"):
        wait_cooldown(cool, "prefill", is_phase=True)
        nonce = str(int(time.time()))
        block = (
            "The quick brown fox jumps over the lazy dog while analyzing distributed matrix "
            "multiplication, cache line alignment, memory bandwidth saturation, and tensor parallel "
            "synchronization across dual Grace Blackwell nodes. "
        )
        p1k = (
            f"Run {nonce}-1K: "
            + " ".join(f"[{i}] {block}" for i in range(28))
            + "\nSummarize the main technical theme in one short sentence."
        )
        r_pf1 = run_req(
            base,
            [{"role": "user", "content": p1k}],
            model=args.model,
            max_tokens=args.prefill_max_tokens,
            temperature=0.0,
            reasoning_effort=eff,
        )
        show("prefill-1k cold", r_pf1)

        p4k = (
            f"Run {nonce}-4K: "
            + " ".join(f"[{i}] {block}" for i in range(110))
            + "\nSummarize the main technical theme in one short sentence."
        )
        r_pf4_cold = run_req(
            base,
            [{"role": "user", "content": p4k}],
            model=args.model,
            max_tokens=args.prefill_max_tokens,
            temperature=0.0,
            reasoning_effort=eff,
        )
        show("prefill-4k cold", r_pf4_cold)

        r_pf4_warm = run_req(
            base,
            [{"role": "user", "content": p4k}],
            model=args.model,
            max_tokens=args.prefill_max_tokens,
            temperature=0.0,
            reasoning_effort=eff,
        )
        show("prefill-4k warm", r_pf4_warm)

        p8k = (
            f"Run {nonce}-8K: "
            + " ".join(f"[{i}] {block}" for i in range(220))
            + "\nSummarize the main technical theme in one short sentence."
        )
        r_pf8_cold = run_req(
            base,
            [{"role": "user", "content": p8k}],
            model=args.model,
            max_tokens=args.prefill_max_tokens,
            temperature=0.0,
            reasoning_effort=eff,
        )
        show("prefill-8k cold", r_pf8_cold)

        r_pf8_warm = run_req(
            base,
            [{"role": "user", "content": p8k}],
            model=args.model,
            max_tokens=args.prefill_max_tokens,
            temperature=0.0,
            reasoning_effort=eff,
        )
        show("prefill-8k warm", r_pf8_warm)

        p16k = (
            f"Run {nonce}-16K: "
            + " ".join(f"[{i}] {block}" for i in range(425))
            + "\nSummarize the main technical theme in one short sentence."
        )
        r_pf16_cold = run_req(
            base,
            [{"role": "user", "content": p16k}],
            model=args.model,
            max_tokens=args.prefill_max_tokens,
            temperature=0.0,
            reasoning_effort=eff,
        )
        show("prefill-16k cold", r_pf16_cold)

        r_pf16_warm = run_req(
            base,
            [{"role": "user", "content": p16k}],
            model=args.model,
            max_tokens=args.prefill_max_tokens,
            temperature=0.0,
            reasoning_effort=eff,
        )
        show("prefill-16k warm", r_pf16_warm)

    if args.suite == "all" and not args.skip_features:
        img_url = _make_test_png_data_url()
        r_vis = run_req(
            base,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_url}},
                        {
                            "type": "text",
                            "text": "What pattern and two main colors are shown in this image? Reply in one sentence.",
                        },
                    ],
                }
            ],
            model=args.model,
            max_tokens=64,
            temperature=0.0,
            reasoning_effort=eff,
        )
        show("pixtral-vision", r_vis)
        print("  vision reply:", (r_vis["content"] or r_vis["reasoning"]).strip())

        r_tool = run_req(
            base,
            [
                {
                    "role": "user",
                    "content": "Call get_cluster_temp for node 'spark-head' in celsius.",
                }
            ],
            model=args.model,
            max_tokens=64,
            temperature=0.0,
            reasoning_effort=eff,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_cluster_temp",
                        "description": "Read GPU thermal sensor for a cluster node.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "node": {"type": "string"},
                                "unit": {
                                    "type": "string",
                                    "enum": ["celsius", "fahrenheit"],
                                },
                            },
                            "required": ["node", "unit"],
                        },
                    },
                }
            ],
        )
        show("tool-calling", r_tool)
        print("  tool_calls:", r_tool["tool_calls"][:200])

    if args.dump_parity_json and r_code is not None:
        with open(args.dump_parity_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "decode_code": {
                        "reasoning": r_code["reasoning"],
                        "content": r_code["content"],
                    },
                    "decode_code_edit": {
                        "reasoning": r_code_edit["reasoning"],
                        "content": r_code_edit["content"],
                    },
                    "decode_ko": {
                        "reasoning": r_ko0["reasoning"],
                        "content": r_ko0["content"],
                    },
                    "decode_en": {
                        "reasoning": r_en["reasoning"],
                        "content": r_en["content"],
                    },
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    if r_code is not None:
        print("\n--- Sample code output (decode-code T=0, first 300 chars) ---")
        print((r_code["content"] or r_code["reasoning"])[:300])
    if r_ko0 is not None:
        print("\n--- Sample KO output (decode-ko T=0, first 300 chars) ---")
        print((r_ko0["content"] or r_ko0["reasoning"])[:300])


if __name__ == "__main__":
    main()
