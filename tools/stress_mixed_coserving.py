#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Mixed concurrent stress test for spark-m5nano co-serving.

Exercises simultaneous combinations of:
  - Base (stock) and GLP-steered (weightless) model aliases
  - Thinking ON (reasoning_effort=low/medium) and Thinking OFF (reasoning_effort=none)
  - Long SP/chunked prefill prompts (2K-6K tokens) and short decode prompts
  - Greedy (T=0.0) and stochastic (T=1.0, top_p=0.95) sampling

Also checks pre- vs post-stress stock greedy invariance and repetition-loop absence.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_sparkdash_protocol import DEFAULT_MODEL, default_api_url


def _has_repetition_loop(text: str) -> bool:
    if not text:
        return False
    norm = re.sub(r"\s+", " ", text).strip()
    if len(norm) < 64:
        return False
    m = re.search(r"(.{8,120}?)(?:\s*\1){3,}", norm)
    if m and len(m.group(1).strip()) >= 6:
        return True
    for n in (28, 48):
        for i in range(0, len(norm) - 3 * n, 4):
            sub = norm[i : i + n]
            if len(sub.strip()) >= 20 and norm[i:].count(sub) >= 4:
                return True
    return False


def _http_json(url: str, payload: dict | None = None, timeout: int = 300) -> dict:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _discover_models(base_url: str, base_model: str, weightless_model: str | None) -> tuple[str, str | None]:
    data = _http_json(f"{base_url.rstrip('/')}/v1/models", timeout=30)
    ids = [row["id"] for row in (data.get("data") or []) if isinstance(row, dict) and row.get("id")]
    resolved_base = base_model if base_model in ids else (ids[0] if ids else base_model)
    resolved_wl = weightless_model
    if not resolved_wl:
        for mid in ids:
            if mid != resolved_base and ("weightless" in mid.lower() or "glp" in mid.lower()):
                resolved_wl = mid
                break
    elif resolved_wl not in ids:
        resolved_wl = None
    return resolved_base, resolved_wl


def _make_long_prompt(target_words: int, tag: str) -> str:
    para = (
        "Distributed tensor-parallel inference splits projection weights across GPUs while "
        "maintaining exact numerical consistency across attention, state-space recurrence, "
        "and sparse Mixture-of-Experts routing layers. "
    )
    reps = max(1, target_words // len(para.split()))
    body = " ".join(f"[{tag}:{i}] {para}" for i in range(reps))
    return (
        f"Read the technical notes below (marker {tag}) and summarize the three main subsystems "
        f"mentioned in 3 concise bullet points.\n\n{body}"
    )


def _run_one_request(base_url: str, spec: dict, timeout: int = 300) -> dict:
    payload: dict = {
        "model": spec["model"],
        "messages": [{"role": "user", "content": spec["prompt"]}],
        "max_tokens": spec["max_tokens"],
        "temperature": spec["temperature"],
    }
    if spec["temperature"] > 0.0:
        payload["top_p"] = spec.get("top_p", 0.95)
    if spec.get("reasoning_effort"):
        payload["reasoning_effort"] = spec["reasoning_effort"]

    t0 = time.monotonic()
    try:
        resp = _http_json(f"{base_url.rstrip('/')}/v1/chat/completions", payload=payload, timeout=timeout)
        elapsed = time.monotonic() - t0
        choice = resp["choices"][0]
        msg = choice["message"]
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        usage = resp.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        full_text = (reasoning + "\n" + content).strip()
        loop = _has_repetition_loop(content)
        think_expected = spec.get("expect_thinking", False)
        think_ok = (not think_expected) or (len(reasoning.strip()) > 0)
        ok = (ct > 0) and (not loop) and (len(full_text) > 0) and think_ok
        return {
            "name": spec["name"],
            "model": spec["model"],
            "ok": ok,
            "error": None if ok else (
                "missing_reasoning" if not think_ok else ("repetition_loop" if loop else "empty_output")
            ),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "reasoning_chars": len(reasoning),
            "content_chars": len(content),
            "elapsed_s": round(elapsed, 2),
            "tps": round(ct / max(elapsed, 1e-6), 1),
            "preview": (content or reasoning)[:100].replace("\n", " "),
            "content": content,
        }
    except Exception as exc:
        elapsed = time.monotonic() - t0
        return {
            "name": spec["name"],
            "model": spec["model"],
            "ok": False,
            "error": str(exc)[:200],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_chars": 0,
            "content_chars": 0,
            "elapsed_s": round(elapsed, 2),
            "tps": 0.0,
            "preview": "",
            "content": "",
        }


def _build_wave_specs(base_model: str, wl_model: str | None, wave_idx: int) -> list[dict]:
    wl = wl_model or base_model
    wl_tag = "wl" if wl_model else "base2"
    long_2k = _make_long_prompt(1700, f"W{wave_idx}L2K")
    long_6k = _make_long_prompt(4500, f"W{wave_idx}L6K")
    return [
        {
            "name": f"w{wave_idx}_base_thinkOFF_short_T0",
            "model": base_model,
            "prompt": "Write a clean Python function for binary search on a sorted list. Output only code.",
            "max_tokens": 256,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "expect_thinking": False,
        },
        {
            "name": f"w{wave_idx}_{wl_tag}_thinkOFF_short_T1",
            "model": wl,
            "prompt": "Explain three key trade-offs between TCP and QUIC in concise bullet points.",
            "max_tokens": 256,
            "temperature": 1.0,
            "top_p": 0.95,
            "reasoning_effort": "none",
            "expect_thinking": False,
        },
        {
            "name": f"w{wave_idx}_base_thinkON_low_T0",
            "model": base_model,
            "prompt": "A train travels 120 km at 60 km/h and returns 120 km at 40 km/h. What is the average speed?",
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": "low",
            "expect_thinking": True,
        },
        {
            "name": f"w{wave_idx}_{wl_tag}_thinkON_high_T1",
            "model": wl,
            "prompt": "Design a lock-free ring buffer for single-producer single-consumer telemetry. List invariants.",
            "max_tokens": 512,
            "temperature": 1.0,
            "top_p": 0.95,
            "reasoning_effort": "high",
            "expect_thinking": True,
        },
        {
            "name": f"w{wave_idx}_base_prefill2K_thinkOFF_T1",
            "model": base_model,
            "prompt": long_2k,
            "max_tokens": 192,
            "temperature": 1.0,
            "top_p": 0.95,
            "reasoning_effort": "none",
            "expect_thinking": False,
        },
        {
            "name": f"w{wave_idx}_{wl_tag}_prefill2K_thinkON_T1",
            "model": wl,
            "prompt": long_2k,
            "max_tokens": 384,
            "temperature": 1.0,
            "top_p": 0.95,
            "reasoning_effort": "low",
            "expect_thinking": True,
        },
        {
            "name": f"w{wave_idx}_base_prefill6K_thinkON_T0",
            "model": base_model,
            "prompt": long_6k,
            "max_tokens": 384,
            "temperature": 0.0,
            "reasoning_effort": "low",
            "expect_thinking": True,
        },
        {
            "name": f"w{wave_idx}_{wl_tag}_prefill6K_thinkOFF_T1",
            "model": wl,
            "prompt": long_6k,
            "max_tokens": 192,
            "temperature": 1.0,
            "top_p": 0.95,
            "reasoning_effort": "none",
            "expect_thinking": False,
        },
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Mixed co-serving stress test (thinking ON/OFF + prefill + base/weightless).")
    ap.add_argument("--url", default=default_api_url())
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--weightless-model", default=None)
    ap.add_argument("--require-weightless", action="store_true")
    ap.add_argument("--waves", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base_model, wl_model = _discover_models(args.url, args.model, args.weightless_model)
    print(f"Target URL       : {args.url}")
    print(f"Base model       : {base_model}")
    print(f"Weightless model : {wl_model or '(not active; running base-only)'}")
    if args.require_weightless and not wl_model:
        print("ERROR: --require-weightless set but no weightless alias found in /v1/models", file=sys.stderr)
        sys.exit(2)

    canary_spec = {
        "name": "stock_canary_greedy",
        "model": base_model,
        "prompt": "Compute 37 * 43 step by step and give the final integer on the last line.",
        "max_tokens": 128,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "expect_thinking": False,
    }
    pre = _run_one_request(args.url, canary_spec, timeout=args.timeout)
    print(f"\n[Pre-stress canary] ok={pre['ok']} ct={pre['completion_tokens']} tps={pre['tps']} | {pre['preview']}")
    if not pre["ok"]:
        print(f"FAIL: pre-stress canary failed: {pre['error']}", file=sys.stderr)
        sys.exit(1)

    all_wave_results = []
    total_ok = 0
    total_reqs = 0
    for w in range(1, args.waves + 1):
        specs = _build_wave_specs(base_model, wl_model, w)
        t_wave = time.monotonic()
        print(f"\n=== Mixed Stress Wave {w}/{args.waves} (C={len(specs)}: base+wl, think ON/OFF, prefill 2K/6K, T=0/1.0) ===")
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(specs)) as ex:
            futs = [ex.submit(_run_one_request, args.url, s, args.timeout) for s in specs]
            results = [f.result() for f in futs]
        wave_s = time.monotonic() - t_wave
        for r in results:
            total_reqs += 1
            if r["ok"]:
                total_ok += 1
            status = "PASS" if r["ok"] else f"FAIL({r['error']})"
            print(
                f"  [{status:12s}] {r['name']:34s} pt={r['prompt_tokens']:5d} ct={r['completion_tokens']:4d} "
                f"rc={r['reasoning_chars']:4d} cc={r['content_chars']:4d} {r['elapsed_s']:5.2f}s ({r['tps']:5.1f} tok/s)"
            )
        all_wave_results.append({"wave": w, "wall_s": round(wave_s, 2), "results": results})
        print(f"  Wave {w} wall={wave_s:.2f}s, passed={sum(1 for r in results if r['ok'])}/{len(results)}")

    post = _run_one_request(args.url, canary_spec, timeout=args.timeout)
    canary_exact = bool(post["ok"] and pre["content"] == post["content"])
    canary_correct = bool(post["ok"] and "1591" in pre["content"] and "1591" in post["content"])
    print(
        f"\n[Post-stress canary] ok={post['ok']} answer_1591_ok={canary_correct} "
        f"exact_match_vs_pre={canary_exact} ct={post['completion_tokens']} tps={post['tps']} | {post['preview']}"
    )

    health_ok = True
    try:
        with urllib.request.urlopen(f"{args.url.rstrip('/')}/health", timeout=15) as r:
            health_ok = (r.status == 200)
    except Exception:
        health_ok = False

    passed = (total_ok == total_reqs) and canary_correct and health_ok
    print(
        f"\nMixed Co-Serving Stress Summary: {'PASS' if passed else 'FAIL'} "
        f"(streams={total_ok}/{total_reqs}, canary_exact={canary_exact}, health={health_ok}, "
        f"weightless_active={bool(wl_model)})"
    )

    if args.out:
        out_payload = {
            "url": args.url,
            "base_model": base_model,
            "weightless_model": wl_model,
            "passed": passed,
            "total_ok": total_ok,
            "total_reqs": total_reqs,
            "canary_exact": canary_exact,
            "health_ok": health_ok,
            "waves": all_wave_results,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
        print(f"Saved stress report to {args.out}")

    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
