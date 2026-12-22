#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Quantitative quality gate for Mistral 5 Nano (greedy text + logprobs + bounded KL/PPL diff + teacher-forced Prompt NLL).

Usage:
  python3 quality_gate.py collect --url http://127.0.0.1:8000 --out opt.json
  python3 quality_gate.py compare base.json opt.json
  python3 quality_gate.py --compare base.json --url http://127.0.0.1:8000 --out opt.json
  python3 quality_gate.py fidelity --url http://127.0.0.1:8000 --corpus /tmp/sparkmodelbench/fidelity_corpus.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_sparkdash_protocol import (
    DEFAULT_MODEL,
    CooldownConfig,
    default_api_url,
    resolve_cool_nodes,
    wait_cooldown,
)

DEFAULT_TOP_LOGPROBS = 20
DEFAULT_NLL_REFERENCE = Path(__file__).resolve().parent.parent / "docs" / "nll_reference.json"
DEFAULT_FIDELITY_MAX_DNLL = 0.00005  # rounds to 0.0000 at 4 decimal places

PROMPTS = [
    ("ko_short_1", "한국 부가가치세 간이과세자와 일반과세자의 핵심 차이 3가지를 간단히 정리해줘."),
    ("ko_short_2", "법인세법상 접대비(기업업무추진비) 손금불산입 한도 계산 구조를 설명해줘."),
    ("ko_long_1", "다음 상황을 검토하고 회계·세무 처리를 설명해줘. " + "주식회사 성지는 2026년 1월 1일 기계장치를 1억원에 취득하고 내용연수 5년 정액법으로 상각하기로 했다. " * 4 + "1차년도 말 감가상각비와 세무조정 가능성을 정리해줘."),
    ("ko_long_2", "대한민국 부가가치세법에서 간이과세자와 일반과세자의 차이를 세금계산서 발급 의무, 매입세액공제 방식, 과세유형 전환 기준, 그리고 실무 적용 시 주의할 사례를 중심으로 체계적으로 설명해줘. " * 2),
    ("en_short_1", "Explain the difference between TCP and UDP in 4 bullet points."),
    ("en_short_2", "What is the time complexity of quicksort in the average and worst case, and how do you avoid the worst case?"),
    ("en_long_1", "Consider a distributed database using Raft consensus. " + "A leader replicates log entries to followers before committing them to the state machine. " * 6 + "Explain what happens during a network partition separating the leader from the majority."),
    ("code_1", "Write a clean Python function implementing binary search on a sorted list. Output only the code."),
    ("code_2", "Write a Python class for an LRU Cache with O(1) get and put using OrderedDict. Output only the code."),
    ("code_3", "Write a SQL query to find the top 3 customers by total order amount in 2026 from tables customers(id, name) and orders(id, customer_id, amount, order_date)."),
]


def _logaddexp(a: float, b: float) -> float:
    hi, lo = (a, b) if a >= b else (b, a)
    if not math.isfinite(lo):
        return hi
    return min(0.0, hi + math.log1p(math.exp(lo - hi)))


def _extract_step_top_logprobs(top_items: list[dict]) -> dict[str, float]:
    """Merge duplicate surface-token strings via logaddexp instead of overwriting."""
    merged: dict[str, float] = {}
    for item in top_items:
        tok = item["token"]
        lp = float(item["logprob"])
        if tok in merged:
            merged[tok] = _logaddexp(merged[tok], lp)
        else:
            merged[tok] = lp
    return merged


def has_repetition_loop(text: str) -> bool:
    if not text:
        return False
    norm = re.sub(r"\s+", " ", text).strip()
    if len(norm) < 64:
        return False
    # 1) Consecutive repetition of an 8..120 char span >= 4 times
    m = re.search(r"(.{8,120}?)(?:\s*\1){3,}", norm)
    if m and len(m.group(1).strip()) >= 6:
        return True
    # 2) Longer phrase (>= 28 chars) repeating >= 4 times anywhere
    for n in (28, 48):
        for i in range(0, len(norm) - 3 * n, 4):
            sub = norm[i : i + n]
            if len(sub.strip()) >= 20 and norm[i:].count(sub) >= 4:
                return True
    return False


def _post_chat_completion(url: str, payload: dict) -> dict:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def collect(
    url: str,
    model: str,
    out_path: str,
    max_tokens: int,
    reasoning_effort: str = "none",
    cool: CooldownConfig | None = None,
    top_logprobs: int = DEFAULT_TOP_LOGPROBS,
) -> None:
    if top_logprobs < 1 or top_logprobs > 20:
        raise ValueError(f"--top-logprobs must be in [1, 20], got {top_logprobs}")
    active_top_k = top_logprobs
    results = []
    loops = 0
    if cool is not None:
        wait_cooldown(cool, "quality_gate", is_phase=True)
    for pid, prompt in PROMPTS:
        if cool is not None:
            wait_cooldown(cool, f"qg:{pid}", is_phase=False)
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": active_top_k,
        }
        if reasoning_effort and reasoning_effort != "default":
            payload["reasoning_effort"] = reasoning_effort
        try:
            resp = _post_chat_completion(url, payload)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode(errors="replace")
            except Exception:
                pass
            if exc.code == 400 and active_top_k > 5 and "logprob" in err_body.lower():
                print(
                    f"[warn] server rejected top_logprobs={active_top_k} (HTTP 400); "
                    f"falling back to top_logprobs=5",
                    file=sys.stderr,
                )
                active_top_k = 5
                payload["top_logprobs"] = active_top_k
                resp = _post_chat_completion(url, payload)
            else:
                raise
        choice = resp["choices"][0]
        msg = choice["message"]
        r_txt = msg.get("reasoning_content") or msg.get("reasoning") or ""
        c_txt = msg.get("content") or ""
        text = (r_txt + "\n---\n" + c_txt) if r_txt else c_txt
        lp_items = (choice.get("logprobs") or {}).get("content") or []
        toks = [x["token"] for x in lp_items]
        lps = [float(x["logprob"]) for x in lp_items]
        top_lps = [
            _extract_step_top_logprobs(x.get("top_logprobs") or [])
            for x in lp_items
        ]
        ppl = math.exp(-sum(lps) / max(len(lps), 1)) if lps else float("nan")
        loop = has_repetition_loop(text)
        if loop:
            loops += 1
        results.append({
            "id": pid,
            "prompt_tokens": resp["usage"]["prompt_tokens"],
            "completion_tokens": resp["usage"]["completion_tokens"],
            "top_logprobs_k": active_top_k,
            "ppl": ppl,
            "loop": loop,
            "tokens": toks,
            "logprobs": lps,
            "top_logprobs": top_lps,
            "preview": text[:200].replace("\n", " "),
        })
        flag = " [LOOP!]" if loop else ""
        print(
            f"[{pid:10s}] pt={resp['usage']['prompt_tokens']:3d} "
            f"ct={resp['usage']['completion_tokens']:3d} k={active_top_k:2d} "
            f"ppl={ppl:.3f}{flag} | {text[:90].replace(chr(10), ' ')}"
        )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\nSaved {len(results)} results to {out_path} "
        f"(top_logprobs={active_top_k}, loops={loops}/{len(results)})"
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


def compute_step_kl(
    pb: dict[str, float],
    po: dict[str, float],
    legacy_floor: float = -20.0,
) -> tuple[float, float, int, int, float]:
    """Compute truncation-free k-floor bounded KLD and legacy -20 cliff KLD.

    For any candidate token in `pb` that slipped below top-k in `po`, its true
    logprob in `opt` is bounded above by `k_floor = min(po.values())` (the k-th
    rank logprob returned by `opt`) rather than an arbitrary `-20.0` cliff.
    When `opt` leaves > 0.1% probability mass outside top-k (`sum_po < 0.999`),
    missing tokens are further constrained by `rem_po = 1 - sum_po` via the
    log-sum inequality, and the `(K+1)`-th remainder bucket `V \\ S_b` is added
    so the `(K+1)`-event partition remains a valid normalized distribution.
    """
    if not pb:
        return 0.0, 0.0, 0, 0, 0.0

    k_floor = min(po.values()) if po else legacy_floor
    sum_po = sum(math.exp(v) for v in po.values()) if po else 0.0
    rem_po = max(0.0, 1.0 - sum_po)

    missing = [tok for tok in pb if tok not in po]
    oov_count = len(missing)
    miss_base_mass = sum(math.exp(pb[tok]) for tok in missing)

    use_tail_cap = (
        oov_count > 0
        and sum_po < 0.999
        and rem_po > 1e-9
        and miss_base_mass > 0.0
    )
    log_tail_scale = (
        math.log(rem_po) - math.log(miss_base_mass) if use_tail_cap else 0.0
    )

    kl_bounded = 0.0
    kl_legacy = 0.0
    sum_pb = 0.0
    sum_po_on_sb = 0.0

    for tok, lb in pb.items():
        p_b = math.exp(lb)
        sum_pb += p_b

        lo_leg = po.get(tok, legacy_floor)
        kl_legacy += p_b * (lb - lo_leg)

        if tok in po:
            lo_bnd = po[tok]
        else:
            lo_bnd = k_floor
            if use_tail_cap:
                lo_bnd = min(lo_bnd, lb + log_tail_scale)
        kl_bounded += p_b * (lb - lo_bnd)
        sum_po_on_sb += math.exp(lo_bnd)

    rem_pb = 1.0 - sum_pb
    rem_po_sb = 1.0 - sum_po_on_sb
    if rem_pb > 1e-4 and rem_po_sb > 1e-9:
        kl_bounded += rem_pb * (math.log(rem_pb) - math.log(rem_po_sb))

    return (
        max(kl_bounded, 0.0),
        max(kl_legacy, 0.0),
        oov_count,
        len(pb),
        min(sum_pb, 1.0),
    )


def _infer_top_k(records: dict[str, dict]) -> int:
    declared = [int(r["top_logprobs_k"]) for r in records.values() if "top_logprobs_k" in r]
    if declared:
        return max(declared)
    observed = [
        len(step)
        for r in records.values()
        for step in (r.get("top_logprobs") or [])
        if step
    ]
    return max(observed, default=0)


def compare(base_path: str, opt_path: str) -> None:
    base = {r["id"]: r for r in json.loads(Path(base_path).read_text(encoding="utf-8"))}
    opt = {r["id"]: r for r in json.loads(Path(opt_path).read_text(encoding="utf-8"))}
    kb = _infer_top_k(base)
    ko = _infer_top_k(opt)

    exact_matches = 0
    total_ppl_base, total_ppl_opt = [], []
    all_kls_bounded: list[float] = []
    all_kls_legacy: list[float] = []
    all_base_masses: list[float] = []
    total_oov = 0
    total_cands = 0

    for pid, b in base.items():
        o = opt[pid]
        bt, ot = b["tokens"], o["tokens"]
        first_diff = next((i for i, (x, y) in enumerate(zip(bt, ot)) if x != y), min(len(bt), len(ot)))
        same = bt == ot
        if same:
            exact_matches += 1

        kls_bnd: list[float] = []
        kls_leg: list[float] = []
        prompt_oov = 0
        prompt_cands = 0
        for i in range(first_diff):
            pb = b["top_logprobs"][i]
            po = o["top_logprobs"][i]
            kl_b, kl_l, oov_c, cand_c, b_mass = compute_step_kl(pb, po)
            kls_bnd.append(kl_b)
            kls_leg.append(kl_l)
            all_base_masses.append(b_mass)
            prompt_oov += oov_c
            prompt_cands += cand_c

        all_kls_bounded.extend(kls_bnd)
        all_kls_legacy.extend(kls_leg)
        total_oov += prompt_oov
        total_cands += prompt_cands

        mean_kl = sum(kls_bnd) / max(len(kls_bnd), 1)
        kl_p50 = percentile(kls_bnd, 0.50)
        kl_p95 = percentile(kls_bnd, 0.95)
        kl_max = max(kls_bnd, default=0.0)
        dppl = (o["ppl"] - b["ppl"]) / max(b["ppl"], 1e-9) * 100.0
        total_ppl_base.append(b["ppl"])
        total_ppl_opt.append(o["ppl"])
        print(
            f"[{pid:10s}] exact={str(same):5s} first_diff={first_diff:3d}/{len(bt):3d} "
            f"kl(mean/p50/p95/max)={mean_kl:.5f}/{kl_p50:.5f}/{kl_p95:.5f}/{kl_max:.5f} "
            f"oov={prompt_oov:2d}/{prompt_cands:4d} "
            f"dPPL={dppl:+6.2f}% loop(b/o)={int(b['loop'])}/{int(o['loop'])}"
        )

    mb = sum(total_ppl_base) / max(len(total_ppl_base), 1)
    mo = sum(total_ppl_opt) / max(len(total_ppl_opt), 1)
    mean_bnd = sum(all_kls_bounded) / max(len(all_kls_bounded), 1)
    p50_bnd = percentile(all_kls_bounded, 0.50)
    p95_bnd = percentile(all_kls_bounded, 0.95)
    max_bnd = max(all_kls_bounded, default=0.0)

    mean_leg = sum(all_kls_legacy) / max(len(all_kls_legacy), 1)
    p50_leg = percentile(all_kls_legacy, 0.50)
    p95_leg = percentile(all_kls_legacy, 0.95)
    max_leg = max(all_kls_legacy, default=0.0)

    mean_mass_pct = (sum(all_base_masses) / max(len(all_base_masses), 1)) * 100.0
    print(
        f"\nSummary: exact={exact_matches}/{len(base)}, "
        f"mean_ppl base={mb:.4f} opt={mo:.4f} (dPPL={(mo - mb) / max(mb, 1e-9) * 100:+.2f}%), "
        f"KL(mean/p50/p95/max)={mean_bnd:.5f}/{p50_bnd:.5f}/{p95_bnd:.5f}/{max_bnd:.5f} "
        f"(k_floor, top_k={kb}/{ko}, n={len(all_kls_bounded)} tok, "
        f"oov={total_oov}/{total_cands}, mass={mean_mass_pct:.2f}%)"
    )
    print(
        f"Legacy -20 cliff: "
        f"KL_m20(mean/p50/p95/max)={mean_leg:.5f}/{p50_leg:.5f}/{p95_leg:.5f}/{max_leg:.5f}"
    )


def _post_completion(url: str, payload: dict, timeout: int = 900) -> dict:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _resolve_fidelity_corpus(corpus_path: str | None) -> Path:
    candidates: list[Path] = []
    if corpus_path:
        candidates.append(Path(corpus_path))
    env_corpus = os.environ.get("SPARKMODELBENCH_FIDELITY_CORPUS")
    if env_corpus:
        candidates.append(Path(env_corpus))
    env_dir = os.environ.get("SPARKMODELBENCH_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / "fidelity_corpus.json")
    candidates.append(Path("/tmp/sparkmodelbench/fidelity_corpus.json"))
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "Could not locate sparkmodelbench fidelity_corpus.json. "
        "Pass --corpus /path/to/fidelity_corpus.json or set SPARKMODELBENCH_DIR."
    )


def _score_fidelity_once(
    url: str,
    model: str,
    corpus_file: Path,
    timeout: int = 900,
) -> dict:
    raw_bytes = corpus_file.read_bytes()
    corpus_sha = hashlib.sha256(raw_bytes).hexdigest()
    corpus = json.loads(raw_bytes.decode("utf-8"))
    skip_tokens = int(corpus.get("skip_tokens", 32))

    short_rows: list[dict] = []
    long_rows: list[dict] = []
    all_rows: list[dict] = []

    items = list(corpus.get("short", []))
    long_item = corpus.get("long_32k")
    if isinstance(long_item, dict):
        items.append(long_item)
    elif isinstance(long_item, list):
        items.extend(long_item)

    for idx, item in enumerate(items):
        text = item["text"]
        bucket = item.get("bucket") or ("long_32k" if idx >= len(corpus.get("short", [])) else "short")
        t0 = time.monotonic()
        resp = _post_completion(
            url,
            {
                "model": model,
                "prompt": text,
                "max_tokens": 1,
                "temperature": 0,
                "echo": True,
                "logprobs": 1,
            },
            timeout=timeout,
        )
        elapsed = time.monotonic() - t0
        choice = resp["choices"][0]
        raw_lps = (choice.get("logprobs") or {}).get("token_logprobs") or []
        prompt_tokens = int((resp.get("usage") or {}).get("prompt_tokens") or max(len(raw_lps) - 1, 0))
        prompt_lps = raw_lps[:prompt_tokens] if len(raw_lps) >= prompt_tokens else raw_lps[:-1]
        tail = prompt_lps[skip_tokens:]

        nll_sum = 0.0
        scored = 0
        non_finite = 0
        for val in tail:
            if val is None:
                continue
            if not isinstance(val, (int, float)) or not math.isfinite(val) or val > 0.01:
                non_finite += 1
                continue
            nll_sum += -min(0.0, float(val))
            scored += 1

        mean_nll = nll_sum / max(scored, 1)
        row = {
            "id": item.get("id", f"chunk_{idx}"),
            "bucket": bucket,
            "prompt_tokens": prompt_tokens,
            "scored_tokens": scored,
            "nll_sum": round(nll_sum, 6),
            "mean_nll": round(mean_nll, 6),
            "ppl": round(math.exp(min(mean_nll, 50.0)), 4),
            "non_finite": non_finite,
            "wall_s": round(elapsed, 3),
        }
        all_rows.append(row)
        if bucket == "long_32k":
            long_rows.append(row)
        else:
            short_rows.append(row)

    def _agg(rows: list[dict]) -> dict:
        scored = sum(r["scored_tokens"] for r in rows)
        nll_sum = sum(r["nll_sum"] for r in rows)
        non_finite = sum(r["non_finite"] for r in rows)
        wall_s = sum(r["wall_s"] for r in rows)
        mean_nll = nll_sum / max(scored, 1)
        return {
            "chunks": len(rows),
            "scored_tokens": scored,
            "mean_nll": round(mean_nll, 6),
            "ppl": round(math.exp(min(mean_nll, 50.0)), 4),
            "non_finite": non_finite,
            "wall_s": round(wall_s, 2),
        }

    return {
        "corpus_sha256": corpus_sha,
        "skip_tokens": skip_tokens,
        "short": _agg(short_rows),
        "long_32k": _agg(long_rows),
        "overall": _agg(all_rows),
        "chunks": all_rows,
    }


def fidelity_gate(
    url: str,
    model: str,
    reference_path: str | Path = DEFAULT_NLL_REFERENCE,
    reference_key: str = "vanilla_vllm_fp8_kv",
    corpus_path: str | None = None,
    max_dnll: float = DEFAULT_FIDELITY_MAX_DNLL,
    repeats: int = 1,
    out_path: str | None = None,
    timeout: int = 900,
) -> bool:
    """Run teacher-forced Prompt NLL fidelity gate against docs/nll_reference.json."""
    ref_doc = json.loads(Path(reference_path).read_text(encoding="utf-8"))
    ref = ref_doc["references"][reference_key]
    corpus_file = _resolve_fidelity_corpus(corpus_path)

    runs = []
    for rep in range(max(1, repeats)):
        res = _score_fidelity_once(url, model, corpus_file, timeout=timeout)
        runs.append(res)
        tag = f"run {rep + 1}/{repeats}" if repeats > 1 else "fidelity"
        print(f"=== Prompt NLL Fidelity Gate ({tag}, ref={reference_key}) ===")
        for bucket in ("short", "long_32k", "overall"):
            obs = res[bucket]["mean_nll"]
            exp = float(ref[bucket]["mean_nll"])
            dnll = obs - exp
            nf = res[bucket]["non_finite"]
            print(
                f"  {bucket:8s}: nll={obs:.6f} ref={exp:.6f} "
                f"dNLL={dnll:+.6f} (4dp={dnll:+.4f}) "
                f"ppl={res[bucket]['ppl']:.4f} non_finite={nf}"
            )

    last = runs[-1]
    overall_dnll = last["overall"]["mean_nll"] - float(ref["overall"]["mean_nll"])
    total_non_finite = last["overall"]["non_finite"]

    max_rep_chunk_diff = 0.0
    if len(runs) >= 2:
        c0 = runs[0]["chunks"]
        c1 = runs[-1]["chunks"]
        chunk_diffs = [abs(a["mean_nll"] - b["mean_nll"]) for a, b in zip(c0, c1)]
        max_rep_chunk_diff = max(chunk_diffs, default=0.0)
        mean_rep_chunk_diff = sum(chunk_diffs) / max(len(chunk_diffs), 1)
        rep_overall_diff = abs(runs[-1]["overall"]["mean_nll"] - runs[0]["overall"]["mean_nll"])
        print(
            f"  repeatability ({len(runs)} runs): overall_diff={rep_overall_diff:.6f}, "
            f"chunk_diff(mean/max)={mean_rep_chunk_diff:.6f}/{max_rep_chunk_diff:.6f}"
        )

    passed = (
        (total_non_finite == 0)
        and (-0.01 <= overall_dnll <= max_dnll)
        and (len(runs) < 2 or max_rep_chunk_diff <= 1e-6)
    )
    status = "PASS" if passed else "FAIL"
    print(
        f"Fidelity Gate [{status}]: overall dNLL={overall_dnll:+.6f} "
        f"(degradation limit <= +{max_dnll:.6f}, non_finite={total_non_finite}"
        + (f", max_rep_chunk_diff={max_rep_chunk_diff:.6f}" if len(runs) >= 2 else "")
        + ")"
    )

    if out_path:
        payload = {
            "reference_key": reference_key,
            "max_dnll": max_dnll,
            "passed": passed,
            "overall_dnll": round(overall_dnll, 6),
            "max_rep_chunk_diff": round(max_rep_chunk_diff, 6),
            "runs": runs,
        }
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved fidelity report to {out_path}")

    return passed


def _add_collect_args(parser: argparse.ArgumentParser, out_required: bool = True) -> None:
    parser.add_argument("--url", default=default_api_url())
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", required=out_required, default=None)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument(
        "--top-logprobs",
        type=int,
        default=DEFAULT_TOP_LOGPROBS,
        help="Number of top logprobs per generated token (1..20, default: 20)",
    )
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument(
        "--cool-nodes",
        default="",
        help="Comma-separated SSH hosts to thermally gate ('none' to disable; defaults to HEAD,WORKER from .env.local or 'local')",
    )
    parser.add_argument("--max-gpu-temp", type=float, default=60.0)
    parser.add_argument("--max-cpu-temp", type=float, default=70.0)
    parser.add_argument("--cool-poll-s", type=float, default=3.0)
    parser.add_argument("--cool-timeout-s", type=float, default=180.0)


def _build_cooldown(args: argparse.Namespace) -> CooldownConfig | None:
    cool_nodes = resolve_cool_nodes(args.cool_nodes)
    if not cool_nodes:
        return None
    return CooldownConfig(
        cooldown_s=0.0,
        phase_cooldown_s=0.0,
        cool_nodes=cool_nodes,
        max_gpu_temp=args.max_gpu_temp,
        max_cpu_temp=args.max_cpu_temp,
        cool_poll_s=args.cool_poll_s,
        cool_timeout_s=args.cool_timeout_s,
    )


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] not in ("collect", "compare", "fidelity", "-h", "--help"):
        # Shorthand mode: `python3 quality_gate.py --compare base.json [--out opt.json]`
        ap_short = argparse.ArgumentParser(
            description="Collect greedy logprobs and immediately compare against a baseline JSON."
        )
        ap_short.add_argument(
            "--compare",
            required=True,
            metavar="BASE_JSON",
            help="Baseline quality_gate JSON to compare against after collecting",
        )
        _add_collect_args(ap_short, out_required=False)
        args = ap_short.parse_args(raw_argv)
        cool = _build_cooldown(args)
        if args.out:
            collect(
                args.url,
                args.model,
                args.out,
                args.max_tokens,
                args.reasoning_effort,
                cool=cool,
                top_logprobs=args.top_logprobs,
            )
            compare(args.compare, args.out)
        else:
            with tempfile.NamedTemporaryFile(prefix="quality_gate_opt_", suffix=".json", delete=True) as tf:
                collect(
                    args.url,
                    args.model,
                    tf.name,
                    args.max_tokens,
                    args.reasoning_effort,
                    cool=cool,
                    top_logprobs=args.top_logprobs,
                )
                compare(args.compare, tf.name)
        return

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    _add_collect_args(c, out_required=True)
    d = sub.add_parser("compare")
    d.add_argument("base")
    d.add_argument("opt")
    f = sub.add_parser(
        "fidelity",
        help="Run teacher-forced Prompt NLL fidelity gate against docs/nll_reference.json",
    )
    f.add_argument("--url", default=default_api_url())
    f.add_argument("--model", default=DEFAULT_MODEL)
    f.add_argument("--reference", default=str(DEFAULT_NLL_REFERENCE))
    f.add_argument("--reference-key", default="vanilla_vllm_fp8_kv")
    f.add_argument("--corpus", default=None)
    f.add_argument(
        "--max-dnll",
        type=float,
        default=DEFAULT_FIDELITY_MAX_DNLL,
        help="Maximum allowed NLL degradation dNLL <= +max_dnll vs reference (default: 0.00005, i.e. <= +0.0000 at 4dp; lower/negative dNLL is better)",
    )
    f.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of consecutive runs to also measure run-to-run repeatability",
    )
    f.add_argument("--out", default=None)
    f.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args(raw_argv)
    if args.cmd == "collect":
        cool = _build_cooldown(args)
        collect(
            args.url,
            args.model,
            args.out,
            args.max_tokens,
            args.reasoning_effort,
            cool=cool,
            top_logprobs=args.top_logprobs,
        )
    elif args.cmd == "fidelity":
        ok = fidelity_gate(
            url=args.url,
            model=args.model,
            reference_path=args.reference,
            reference_key=args.reference_key,
            corpus_path=args.corpus,
            max_dnll=args.max_dnll,
            repeats=args.repeats,
            out_path=args.out,
            timeout=args.timeout,
        )
        if not ok:
            sys.exit(1)
    else:
        compare(args.base, args.opt)


if __name__ == "__main__":
    main()