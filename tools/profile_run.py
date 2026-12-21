#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Profile one prefill or decode run on a vLLM server started with --profiler-config torch.

    profile_run.py --mode prefill [--words 2700] [--concurrency 1]
    profile_run.py --mode decode [--prompt-kind prose|code|structured] [--max-tokens 128] [--concurrency 1]

prefill: a fresh filler prompt (no prefix-cache hit) of about --words words, max_tokens 1.
decode: a bench prompt prompt (DECODE_PROMPTS) of --max-tokens, default 128 tokens.
Brackets all concurrent requests with /start_profile and /stop_profile; traces land in each
rank's torch_profiler_dir. Read them with trace_top.py.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_sparkdash_protocol import (  # noqa: E402
    DECODE_PROMPTS,
    DEFAULT_MODEL,
    default_api_url,
)

WORDS = "ledger invoice audit river maple quarter tax harbor signal copper lantern meadow falcon orbit".split()


def post(url: str, body: dict | None = None, timeout: float = 1800.0) -> bytes:
    req = urllib.request.Request(
        url,
        json.dumps(body or {}).encode("utf-8"),
        {"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def chat(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }
    if reasoning_effort and reasoning_effort != "default":
        payload["reasoning_effort"] = reasoning_effort
    return json.loads(post(url + "/v1/chat/completions", payload))


def build_prefill_prompt(words: int, rng: random.Random) -> str:
    salt = rng.randrange(10**9)
    unit_words = len(WORDS)
    chunks = [
        " ".join(rng.choice(WORDS) for _ in range(unit_words))
        for _ in range(max(1, words // unit_words))
    ]
    return f"Document {salt}. " + " ".join(chunks) + "\n\nQuestion: how many words?"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=["prefill", "decode"], required=True)
    ap.add_argument("--url", default=default_api_url())
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--words", type=int, default=2700, help="Filler prompt size in words for prefill mode")
    ap.add_argument("--prompt-kind", choices=sorted(DECODE_PROMPTS.keys()), default="prose")
    ap.add_argument("--max-tokens", type=int, default=None, help="Default: 1 for prefill, 128 for decode")
    ap.add_argument("--concurrency", type=int, default=1, help="Concurrent requests during the profiled window")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--warmup-tokens", type=int, default=4)
    a = ap.parse_args()

    max_tokens = a.max_tokens if a.max_tokens is not None else (1 if a.mode == "prefill" else 128)
    rng = random.Random()

    # Warm up the engine before the profiler window (short prompt, not profiled).
    chat(a.url, a.model, "warm up", a.warmup_tokens, 0.0, 0.95, a.reasoning_effort)

    if a.mode == "prefill":
        prompts = [build_prefill_prompt(a.words, rng) for _ in range(a.concurrency)]
    else:
        base = DECODE_PROMPTS[a.prompt_kind]
        prompts = [f"[profile-{a.prompt_kind}-{i}-{time.time_ns()}] {base}" for i in range(a.concurrency)]

    post(a.url + "/start_profile")
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        results = list(
            ex.map(
                lambda p: chat(
                    a.url,
                    a.model,
                    p,
                    max_tokens,
                    a.temperature,
                    a.top_p,
                    a.reasoning_effort,
                ),
                prompts,
            )
        )
    dt = time.perf_counter() - t0
    post(a.url + "/stop_profile")

    usages = [r.get("usage") or {} for r in results]
    print(
        json.dumps(
            {
                "mode": a.mode,
                "concurrency": a.concurrency,
                "prompt_kind": a.prompt_kind if a.mode == "decode" else None,
                "words": a.words if a.mode == "prefill" else None,
                "max_tokens": max_tokens,
                "seconds": round(dt, 3),
                "prompt_tokens": [u.get("prompt_tokens") for u in usages],
                "completion_tokens": [u.get("completion_tokens") for u in usages],
            }
        )
    )


if __name__ == "__main__":
    main()
