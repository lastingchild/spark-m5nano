#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Quantitative quality gate for Mistral 5 Nano:
- Greedy rollout text + logprobs + bounded KL / TVD / sqrt(JSD) / First-Flip Regret
- Teacher-forced Prompt NLL fidelity gate + cancellation-free token |dNLL| (MAE/RMSE/p95/p99)
  and 32K context position-quartile drift profile
- Truncation-free Teacher-Forced distribution audit (Bounded KL, TVD, JSD, sqrt(JSD),
  Top-1 Flip Rate, Top-1 Probability Regret, and token |dNLL| across 100% of positions)

Usage:
  # 1. Greedy rollout quality gate (existing workflow + TVD / sqrt_JSD / first-flip regret)
  python3 quality_gate.py collect --url http://127.0.0.1:8000 --out base.json
  python3 quality_gate.py compare base.json opt.json
  python3 quality_gate.py --compare base.json --url http://127.0.0.1:8000 --out opt.json

  # 2. Prompt NLL fidelity + zero-extra-cost token-wise |dNLL| (MAE/p95/p99 & 32K drift)
  python3 quality_gate.py fidelity --url http://127.0.0.1:8000 --save-tokens lossless_nll.json
  python3 quality_gate.py fidelity --url http://127.0.0.1:8000 --max-dnll 0.015 --compare-tokens lossless_nll.json --save-tokens fast_nll.json
  python3 quality_gate.py fidelity-diff lossless_nll.json fast_nll.json

  # 3. Path-truncation-free Teacher-Forced distribution audit (TVD, JSD, Top-1 Flip/Regret)
  python3 quality_gate.py tf-collect --url http://127.0.0.1:8000 --out lossless_tf.json
  python3 quality_gate.py tf-compare lossless_tf.json fast_tf.json
  python3 quality_gate.py --tf-compare lossless_tf.json --url http://127.0.0.1:8000 --out fast_tf.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request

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


def _extract_step_top_logprobs(top_items: list[dict] | dict[str, float] | None) -> dict[str, float]:
    """Normalize chat/completions list[dict] or completions dict[str, float] top_logprobs."""
    merged: dict[str, float] = {}
    if not top_items:
        return merged
    if isinstance(top_items, dict):
        iterator = top_items.items()
    else:
        iterator = ((item["token"], item["logprob"]) for item in top_items)
    for tok, raw_lp in iterator:
        if raw_lp is None:
            continue
        lp = float(raw_lp)
        if not math.isfinite(lp):
            continue
        lp = min(0.0, lp)
        if tok in merged:
            merged[tok] = _logaddexp(merged[tok], lp)
        else:
            merged[tok] = lp
    return merged


def _kth_floor_logprob(
    lp_map: dict[str, float],
    top_k: int | None = None,
    legacy_floor: float = -20.0,
) -> float:
    """Return the true k-th rank logprob ceiling for unseen tokens.

    When /v1/completions runs with echo=True and logprobs=K, vLLM returns the
    top-K tokens plus (when outside top-K) a (K+1)-th entry for the ground-truth
    prompt token. Taking sorted_desc[top_k - 1] prevents a rare ground-truth
    prompt token from artificially lowering the rank-K threshold.
    """
    if not lp_map:
        return legacy_floor
    vals = sorted(lp_map.values(), reverse=True)
    if top_k is not None and top_k > 0 and len(vals) >= top_k:
        return float(vals[top_k - 1])
    return float(vals[-1])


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
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "logprobs": True,
            "top_logprobs": active_top_k,
        }
        if reasoning_effort and reasoning_effort != "default":
            payload["reasoning_effort"] = reasoning_effort
        try:
            resp = _post_chat_completion(url, payload)
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and "reasoning_effort" in payload.get("chat_template_kwargs", {}):
                payload.pop("chat_template_kwargs", None)
                try:
                    resp = _post_chat_completion(url, payload)
                except urllib.error.HTTPError as exc2:
                    if exc2.code == 400 and active_top_k > 5:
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
            elif exc.code == 400 and active_top_k > 5:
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
        ch = resp["choices"][0]
        text = ch["message"].get("content") or ""
        lp_items = ch["logprobs"]["content"]
        toks = [x["token"] for x in lp_items]
        lps = [x["logprob"] for x in lp_items]
        top_lps = [
            _extract_step_top_logprobs(x.get("top_logprobs") or [])
            for x in lp_items
        ]
        mean_nll = -sum(lps) / max(len(lps), 1)
        ppl = math.exp(min(mean_nll, 20.0))
        loop = has_repetition_loop(text)
        loops += int(loop)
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
    top_k_o: int | None = None,
) -> tuple[float, float, int, int, float]:
    """Compute truncation-free k-floor bounded KLD and legacy -20 cliff KLD."""
    if not pb:
        return 0.0, 0.0, 0, 0, 0.0

    k_floor = _kth_floor_logprob(po, top_k=top_k_o, legacy_floor=legacy_floor)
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


def compute_step_dist_metrics(
    pb: dict[str, float],
    po: dict[str, float],
    top_k_b: int | None = None,
    top_k_o: int | None = None,
    legacy_floor: float = -20.0,
) -> dict[str, float | bool]:
    """Compute bounded normalized TVD, JSD, sqrt(JSD), Top-1 Flip, and Top-1 Probability Regret.

    Constructs strictly normalized probability distributions (P_tilde, Q_tilde)
    over S = (S_b union S_o) plus a single remainder bucket REST = V \\ S, bounded
    by each distribution's rank-K ceiling and unallocated tail mass.

    Guarantees:
    - Exact zero when pb == po (TVD = 0, JSD = 0, sqrt_JSD = 0, flip = False, regret = 0).
    - Exact symmetry for TVD(P, Q) == TVD(Q, P) and JSD(P || Q) == JSD(Q || P).
    - Strict mathematical bounds: 0 <= TVD <= 1, 0 <= JSD <= ln(2), 0 <= regret <= 1.
    """
    if not pb or not po:
        return {
            "kl_bounded": 0.0,
            "kl_legacy": 0.0,
            "tvd": 0.0,
            "jsd": 0.0,
            "sqrt_jsd": 0.0,
            "top1_flip": False,
            "top1_regret": 0.0,
            "base_mass": 0.0,
            "opt_mass": 0.0,
        }

    kl_b, kl_l, _oov, _ncand, _bmass = compute_step_kl(
        pb, po, legacy_floor=legacy_floor, top_k_o=top_k_o
    )

    raw_p = {t: math.exp(lp) for t, lp in pb.items()}
    raw_q = {t: math.exp(lp) for t, lp in po.items()}

    sum_p = sum(raw_p.values())
    if sum_p > 1.0:
        inv_p = 1.0 / sum_p
        raw_p = {t: v * inv_p for t, v in raw_p.items()}
        sum_p = 1.0
    rem_p = max(0.0, 1.0 - sum_p)

    sum_q = sum(raw_q.values())
    if sum_q > 1.0:
        inv_q = 1.0 / sum_q
        raw_q = {t: v * inv_q for t, v in raw_q.items()}
        sum_q = 1.0
    rem_q = max(0.0, 1.0 - sum_q)

    cap_p = math.exp(_kth_floor_logprob(pb, top_k=top_k_b, legacy_floor=legacy_floor))
    cap_q = math.exp(_kth_floor_logprob(po, top_k=top_k_o, legacy_floor=legacy_floor))

    union_toks = set(raw_p.keys()) | set(raw_q.keys())
    only_in_q = [t for t in raw_q if t not in raw_p]
    only_in_p = [t for t in raw_p if t not in raw_q]

    mass_only_q = sum(raw_q[t] for t in only_in_q)
    mass_only_p = sum(raw_p[t] for t in only_in_p)

    p_tilde: dict[str, float] = dict(raw_p)
    for t in only_in_q:
        if rem_p > 0.0 and mass_only_q > 0.0:
            p_tilde[t] = min(cap_p, rem_p * (raw_q[t] / mass_only_q))
        else:
            p_tilde[t] = 0.0

    q_tilde: dict[str, float] = dict(raw_q)
    for t in only_in_p:
        if rem_q > 0.0 and mass_only_p > 0.0:
            q_tilde[t] = min(cap_q, rem_q * (raw_p[t] / mass_only_p))
        else:
            q_tilde[t] = 0.0

    p_rest = max(0.0, 1.0 - sum(p_tilde.values()))
    q_rest = max(0.0, 1.0 - sum(q_tilde.values()))

    l1_sum = abs(p_rest - q_rest)
    jsd_sum = 0.0

    def _jsd_term(px: float, qx: float) -> float:
        mx = 0.5 * (px + qx)
        if mx <= 0.0:
            return 0.0
        acc = 0.0
        if px > 0.0:
            acc += px * math.log(px / mx)
        if qx > 0.0:
            acc += qx * math.log(qx / mx)
        return 0.5 * acc

    jsd_sum += _jsd_term(p_rest, q_rest)
    for t in union_toks:
        pt = p_tilde[t]
        qt = q_tilde[t]
        l1_sum += abs(pt - qt)
        jsd_sum += _jsd_term(pt, qt)

    tvd = min(1.0, max(0.0, 0.5 * l1_sum))
    jsd = min(math.log(2.0), max(0.0, jsd_sum))
    sqrt_jsd = math.sqrt(jsd)

    # Top-1 greedy token & decision-theoretic probability regret under P
    vp_star = max(pb.items(), key=lambda kv: (kv[1], kv[0]))[0]
    vq_star = max(po.items(), key=lambda kv: (kv[1], kv[0]))[0]
    if vp_star == vq_star or (
        vq_star in pb and abs(pb[vq_star] - pb[vp_star]) <= 1e-12
    ):
        top1_flip = False
        top1_regret = 0.0
    else:
        top1_flip = True
        p_of_vq = p_tilde.get(vq_star, min(cap_p, rem_p))
        top1_regret = min(1.0, max(0.0, p_tilde[vp_star] - p_of_vq))

    return {
        "kl_bounded": kl_b,
        "kl_legacy": kl_l,
        "tvd": tvd,
        "jsd": jsd,
        "sqrt_jsd": sqrt_jsd,
        "top1_flip": top1_flip,
        "top1_regret": top1_regret,
        "base_mass": sum_p,
        "opt_mass": sum_q,
    }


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


def compare(base_path: str, opt_path: str) -> dict:
    base = {r["id"]: r for r in json.loads(Path(base_path).read_text(encoding="utf-8"))}
    opt = {r["id"]: r for r in json.loads(Path(opt_path).read_text(encoding="utf-8"))}
    kb = _infer_top_k(base)
    ko = _infer_top_k(opt)

    exact_matches = 0
    total_ppl_base, total_ppl_opt = [], []
    all_kls_bounded: list[float] = []
    all_kls_legacy: list[float] = []
    all_tvds: list[float] = []
    all_sqrt_jsds: list[float] = []
    all_base_masses: list[float] = []
    first_flip_regrets: list[float] = []
    total_oov = 0
    total_cands = 0

    for pid, b in base.items():
        o = opt[pid]
        bt, ot = b["tokens"], o["tokens"]
        min_len = min(len(bt), len(ot))
        first_diff = next((i for i, (x, y) in enumerate(zip(bt, ot)) if x != y), min_len)
        same = bt == ot
        if same:
            exact_matches += 1

        kls_bnd: list[float] = []
        kls_leg: list[float] = []
        tvds_p: list[float] = []
        sjsds_p: list[float] = []
        prompt_oov = 0
        prompt_cands = 0
        for i in range(first_diff):
            pb = _extract_step_top_logprobs(b["top_logprobs"][i])
            po = _extract_step_top_logprobs(o["top_logprobs"][i])
            kl_b, kl_l, oov_c, cand_c, b_mass = compute_step_kl(pb, po, top_k_o=ko)
            dm = compute_step_dist_metrics(pb, po, top_k_b=kb, top_k_o=ko)
            kls_bnd.append(kl_b)
            kls_leg.append(kl_l)
            tvds_p.append(float(dm["tvd"]))
            sjsds_p.append(float(dm["sqrt_jsd"]))
            all_base_masses.append(b_mass)
            prompt_oov += oov_c
            prompt_cands += cand_c

        flip_regret_str = "-"
        if first_diff < min_len and first_diff < len(b["top_logprobs"]) and first_diff < len(o["top_logprobs"]):
            pb_flip = _extract_step_top_logprobs(b["top_logprobs"][first_diff])
            po_flip = _extract_step_top_logprobs(o["top_logprobs"][first_diff])
            dm_flip = compute_step_dist_metrics(pb_flip, po_flip, top_k_b=kb, top_k_o=ko)
            # Measure exact probability gap between base chosen token and opt chosen token at divergence
            p_base_tok = math.exp(pb_flip[bt[first_diff]]) if bt[first_diff] in pb_flip else 0.0
            if ot[first_diff] in pb_flip:
                p_opt_in_base = math.exp(pb_flip[ot[first_diff]])
            else:
                cap_b = math.exp(_kth_floor_logprob(pb_flip, top_k=kb))
                rem_b = max(0.0, 1.0 - sum(math.exp(v) for v in pb_flip.values()))
                p_opt_in_base = min(cap_b, rem_b)
            f_regret = max(0.0, p_base_tok - p_opt_in_base)
            first_flip_regrets.append(f_regret)
            tvds_p.append(float(dm_flip["tvd"]))
            sjsds_p.append(float(dm_flip["sqrt_jsd"]))
            flip_regret_str = f"{f_regret * 100:.2f}%p"

        all_kls_bounded.extend(kls_bnd)
        all_kls_legacy.extend(kls_leg)
        all_tvds.extend(tvds_p)
        all_sqrt_jsds.extend(sjsds_p)
        total_oov += prompt_oov
        total_cands += prompt_cands

        mean_kl = sum(kls_bnd) / max(len(kls_bnd), 1)
        kl_p50 = percentile(kls_bnd, 0.50)
        kl_p95 = percentile(kls_bnd, 0.95)
        kl_max = max(kls_bnd, default=0.0)
        mean_tvd = sum(tvds_p) / max(len(tvds_p), 1)
        dppl = (o["ppl"] - b["ppl"]) / max(b["ppl"], 1e-9) * 100.0
        total_ppl_base.append(b["ppl"])
        total_ppl_opt.append(o["ppl"])
        print(
            f"[{pid:10s}] exact={str(same):5s} first_diff={first_diff:3d}/{len(bt):3d} "
            f"kl(mean/p50/p95/max)={mean_kl:.5f}/{kl_p50:.5f}/{kl_p95:.5f}/{kl_max:.5f} "
            f"tvd={mean_tvd * 100:5.2f}% flip_regret={flip_regret_str:>7s} "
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

    mean_tvd = sum(all_tvds) / max(len(all_tvds), 1)
    p50_tvd = percentile(all_tvds, 0.50)
    p95_tvd = percentile(all_tvds, 0.95)
    max_tvd = max(all_tvds, default=0.0)

    mean_sjsd = sum(all_sqrt_jsds) / max(len(all_sqrt_jsds), 1)
    p50_sjsd = percentile(all_sqrt_jsds, 0.50)
    p95_sjsd = percentile(all_sqrt_jsds, 0.95)
    max_sjsd = max(all_sqrt_jsds, default=0.0)

    mean_freg = sum(first_flip_regrets) / max(len(first_flip_regrets), 1)
    max_freg = max(first_flip_regrets, default=0.0)

    mean_mass_pct = (sum(all_base_masses) / max(len(all_base_masses), 1)) * 100.0
    print(
        f"\nSummary: exact={exact_matches}/{len(base)}, "
        f"mean_ppl base={mb:.4f} opt={mo:.4f} (dPPL={(mo - mb) / max(mb, 1e-9) * 100:+.2f}%), "
        f"KL(mean/p50/p95/max)={mean_bnd:.5f}/{p50_bnd:.5f}/{p95_bnd:.5f}/{max_bnd:.5f} "
        f"(k_floor, top_k={kb}/{ko}, n={len(all_kls_bounded)} tok, "
        f"oov={total_oov}/{total_cands}, mass={mean_mass_pct:.2f}%)"
    )
    print(
        f"Distribution Distance: "
        f"TVD(mean/p50/p95/max)={mean_tvd:.5f}/{p50_tvd:.5f}/{p95_tvd:.5f}/{max_tvd:.5f} "
        f"({mean_tvd * 100:.2f}% coupled mismatch), "
        f"sqrt_JSD(mean/p50/p95/max)={mean_sjsd:.5f}/{p50_sjsd:.5f}/{p95_sjsd:.5f}/{max_sjsd:.5f}, "
        f"first_flip_regret(n={len(first_flip_regrets)}, mean/max)={mean_freg * 100:.3f}%p/{max_freg * 100:.3f}%p"
    )
    print(
        f"Legacy -20 cliff: "
        f"KL_m20(mean/p50/p95/max)={mean_leg:.5f}/{p50_leg:.5f}/{p95_leg:.5f}/{max_leg:.5f}"
    )
    return {
        "exact_matches": exact_matches,
        "num_prompts": len(base),
        "kl_mean": mean_bnd,
        "kl_p50": p50_bnd,
        "kl_p95": p95_bnd,
        "tvd_mean": mean_tvd,
        "tvd_p50": p50_tvd,
        "tvd_p95": p95_tvd,
        "sqrt_jsd_mean": mean_sjsd,
        "first_flip_count": len(first_flip_regrets),
        "first_flip_regret_mean": mean_freg,
        "first_flip_regret_max": max_freg,
    }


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
    keep_token_nlls: bool = False,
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
        tok_nlls: list[float | None] = []
        for val in tail:
            if val is None:
                if keep_token_nlls:
                    tok_nlls.append(None)
                continue
            if not isinstance(val, (int, float)) or not math.isfinite(val) or val > 0.01:
                non_finite += 1
                if keep_token_nlls:
                    tok_nlls.append(None)
                continue
            nll_v = -min(0.0, float(val))
            nll_sum += nll_v
            scored += 1
            if keep_token_nlls:
                tok_nlls.append(round(nll_v, 7))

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
        if keep_token_nlls:
            row["token_nlls"] = tok_nlls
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


def _summarize_dnll_array(diffs: list[float]) -> dict[str, float | int]:
    """Compute signed dNLL, cancellation-free |dNLL| (MAE/RMSE/p50/p95/p99/max), and cancellation ratio."""
    n = len(diffs)
    if n == 0:
        return {
            "count": 0,
            "signed_mean": 0.0,
            "mae": 0.0,
            "rmse": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
            "cancel_ratio": 0.0,
            "degraded_pct": 0.0,
            "boosted_pct": 0.0,
        }
    signed_mean = sum(diffs) / n
    abs_diffs = [abs(d) for d in diffs]
    mae = sum(abs_diffs) / n
    rmse = math.sqrt(sum(d * d for d in diffs) / n)
    degraded = sum(1 for d in diffs if d > 1e-6)
    boosted = sum(1 for d in diffs if d < -1e-6)
    cancel_ratio = max(0.0, 1.0 - abs(signed_mean) / max(mae, 1e-12)) if mae > 1e-12 else 0.0
    return {
        "count": n,
        "signed_mean": signed_mean,
        "mae": mae,
        "rmse": rmse,
        "p50": percentile(abs_diffs, 0.50),
        "p95": percentile(abs_diffs, 0.95),
        "p99": percentile(abs_diffs, 0.99),
        "max": max(abs_diffs),
        "cancel_ratio": cancel_ratio,
        "degraded_pct": (degraded / n) * 100.0,
        "boosted_pct": (boosted / n) * 100.0,
    }


def _extract_fidelity_run(doc: dict) -> dict:
    if "chunks" in doc and isinstance(doc["chunks"], list):
        return doc
    if "runs" in doc and isinstance(doc["runs"], list) and doc["runs"]:
        return doc["runs"][-1]
    raise ValueError("Invalid fidelity token file: expected 'chunks' or non-empty 'runs'.")


def compare_fidelity_tokens(base_run_or_path: dict | str | Path, opt_run_or_path: dict | str | Path) -> dict:
    """Compare per-token NLL vectors between two fidelity runs without signed cancellation."""
    base_doc = (
        json.loads(Path(base_run_or_path).read_text(encoding="utf-8"))
        if isinstance(base_run_or_path, (str, Path))
        else base_run_or_path
    )
    opt_doc = (
        json.loads(Path(opt_run_or_path).read_text(encoding="utf-8"))
        if isinstance(opt_run_or_path, (str, Path))
        else opt_run_or_path
    )
    base_run = _extract_fidelity_run(base_doc)
    opt_run = _extract_fidelity_run(opt_doc)

    base_chunks = {c["id"]: c for c in base_run["chunks"]}
    opt_chunks = {c["id"]: c for c in opt_run["chunks"]}

    short_diffs: list[float] = []
    long_diffs: list[float] = []
    all_diffs: list[float] = []
    long_pos_diffs: list[float] = []

    for cid, bc in base_chunks.items():
        if cid not in opt_chunks:
            continue
        oc = opt_chunks[cid]
        btoks = bc.get("token_nlls")
        otoks = oc.get("token_nlls")
        if btoks is None or otoks is None:
            raise ValueError(
                f"Chunk '{cid}' does not contain 'token_nlls'. "
                "Re-run fidelity with --save-tokens <file.json>."
            )
        bucket = bc.get("bucket", "short")
        for bv, ov in zip(btoks, otoks):
            if bv is None or ov is None:
                continue
            d = float(ov) - float(bv)
            all_diffs.append(d)
            if bucket == "long_32k":
                long_diffs.append(d)
                long_pos_diffs.append(d)
            else:
                short_diffs.append(d)

    summary = {
        "short": _summarize_dnll_array(short_diffs),
        "long_32k": _summarize_dnll_array(long_diffs),
        "overall": _summarize_dnll_array(all_diffs),
        "long_32k_quartiles": [],
    }

    print("=== Token-Wise Cancellation-Free |dNLL| Audit (opt - base) ===")
    for bname in ("short", "long_32k", "overall"):
        s = summary[bname]
        if s["count"] == 0:
            continue
        print(
            f"  {bname:8s} (n={s['count']:5d}): signed_dNLL={s['signed_mean']:+.6f} | "
            f"|dNLL| MAE={s['mae']:.6f} RMSE={s['rmse']:.6f} "
            f"p50/p95/p99/max={s['p50']:.5f}/{s['p95']:.5f}/{s['p99']:.5f}/{s['max']:.5f} | "
            f"cancel={s['cancel_ratio'] * 100:5.1f}% "
            f"(deg={s['degraded_pct']:4.1f}% / boost={s['boosted_pct']:4.1f}%)"
        )

    if len(long_pos_diffs) >= 16:
        n_long = len(long_pos_diffs)
        print("  long_32k Context-Depth Drift (4 position quartiles):")
        for q_idx in range(4):
            lo = (n_long * q_idx) // 4
            hi = (n_long * (q_idx + 1)) // 4
            qs = _summarize_dnll_array(long_pos_diffs[lo:hi])
            q_entry = {"quartile": q_idx + 1, "start_tok": lo, "end_tok": hi, **qs}
            summary["long_32k_quartiles"].append(q_entry)
            print(
                f"    Q{q_idx + 1} [tok {lo:5d}..{hi:5d}]: "
                f"signed_dNLL={qs['signed_mean']:+.6f} | "
                f"MAE={qs['mae']:.6f} p95={qs['p95']:.5f} p99={qs['p99']:.5f} max={qs['max']:.5f}"
            )

    return summary


def fidelity_gate(
    url: str,
    model: str,
    reference_path: str | Path = DEFAULT_NLL_REFERENCE,
    reference_key: str = "vanilla_vllm_fp8_kv",
    corpus_path: str | None = None,
    max_dnll: float = DEFAULT_FIDELITY_MAX_DNLL,
    repeats: int = 1,
    out_path: str | None = None,
    save_tokens_path: str | None = None,
    compare_tokens_path: str | None = None,
    timeout: int = 900,
) -> bool:
    """Run teacher-forced Prompt NLL fidelity gate against docs/nll_reference.json."""
    ref_doc = json.loads(Path(reference_path).read_text(encoding="utf-8"))
    ref = ref_doc["references"][reference_key]
    corpus_file = _resolve_fidelity_corpus(corpus_path)
    need_tokens = bool(save_tokens_path or compare_tokens_path)

    runs = []
    for rep in range(max(1, repeats)):
        res = _score_fidelity_once(
            url,
            model,
            corpus_file,
            timeout=timeout,
            keep_token_nlls=need_tokens,
        )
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

    token_diff_summary = None
    if compare_tokens_path:
        token_diff_summary = compare_fidelity_tokens(compare_tokens_path, last)

    if save_tokens_path:
        Path(save_tokens_path).parent.mkdir(parents=True, exist_ok=True)
        Path(save_tokens_path).write_text(json.dumps(last, indent=2), encoding="utf-8")
        print(f"Saved per-token NLL vectors to {save_tokens_path}")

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
        # Strip bulky token_nlls from --out summary unless save_tokens_path == out_path
        clean_runs = runs
        if need_tokens and (not save_tokens_path or Path(save_tokens_path) != Path(out_path)):
            clean_runs = [
                {
                    **r,
                    "chunks": [
                        {k: v for k, v in ch.items() if k != "token_nlls"}
                        for ch in r["chunks"]
                    ],
                }
                for r in runs
            ]
        payload = {
            "reference_key": reference_key,
            "max_dnll": max_dnll,
            "passed": passed,
            "overall_dnll": round(overall_dnll, 6),
            "max_rep_chunk_diff": round(max_rep_chunk_diff, 6),
            "runs": clean_runs,
        }
        if token_diff_summary is not None:
            payload["token_dnll_audit"] = token_diff_summary
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved fidelity report to {out_path}")

    return passed


def _load_tf_eval_items(
    corpus_path: str | None = None,
    use_prompts: bool = False,
    max_chunks: int = 0,
    include_long: bool = False,
) -> tuple[list[dict], int, str]:
    """Load evaluation chunks for path-truncation-free Teacher-Forced distribution audit."""
    if not use_prompts:
        try:
            cfile = _resolve_fidelity_corpus(corpus_path)
            raw = cfile.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            doc = json.loads(raw.decode("utf-8"))
            skip_tokens = int(doc.get("skip_tokens", 32))
            items: list[dict] = []
            for idx, it in enumerate(doc.get("short", [])):
                items.append({
                    "id": it.get("id", f"short_{idx}"),
                    "bucket": it.get("bucket", "short"),
                    "text": it["text"],
                })
            if max_chunks > 0:
                items = items[:max_chunks]
            if include_long:
                long_item = doc.get("long_32k")
                if isinstance(long_item, dict):
                    items.append({
                        "id": long_item.get("id", "long_32k"),
                        "bucket": "long_32k",
                        "text": long_item["text"],
                    })
                elif isinstance(long_item, list):
                    for idx, li in enumerate(long_item):
                        items.append({
                            "id": li.get("id", f"long_32k_{idx}"),
                            "bucket": "long_32k",
                            "text": li["text"],
                        })
            return items, skip_tokens, f"fidelity_corpus:{sha[:12]}"
        except FileNotFoundError:
            if corpus_path:
                raise
            print(
                "[info] fidelity_corpus.json not found; using built-in PROMPTS for tf-collect.",
                file=sys.stderr,
            )

    items = [
        {"id": pid, "bucket": "prompts", "text": text}
        for pid, text in PROMPTS
    ]
    if max_chunks > 0:
        items = items[:max_chunks]
    raw_s = json.dumps(items, ensure_ascii=False).encode("utf-8")
    return items, 4, f"builtin_prompts:{hashlib.sha256(raw_s).hexdigest()[:12]}"


def tf_collect(
    url: str,
    model: str,
    out_path: str,
    corpus_path: str | None = None,
    use_prompts: bool = False,
    max_chunks: int = 0,
    include_long: bool = False,
    long_tail_tokens: int = 4096,
    top_logprobs: int = DEFAULT_TOP_LOGPROBS,
    cool: CooldownConfig | None = None,
    timeout: int = 900,
) -> dict:
    """Collect truncation-free Teacher-Forced top-K logprob distributions via /v1/completions echo=True."""
    if top_logprobs < 1 or top_logprobs > 20:
        raise ValueError(f"--top-logprobs must be in [1, 20], got {top_logprobs}")
    active_top_k = top_logprobs
    items, skip_tokens, source_tag = _load_tf_eval_items(
        corpus_path=corpus_path,
        use_prompts=use_prompts,
        max_chunks=max_chunks,
        include_long=include_long,
    )
    if cool is not None:
        wait_cooldown(cool, "tf_collect", is_phase=True)

    chunks_out: list[dict] = []
    total_scored = 0
    t_start = time.monotonic()

    for idx, item in enumerate(items):
        payload = {
            "model": model,
            "prompt": item["text"],
            "max_tokens": 1,
            "temperature": 0.0,
            "echo": True,
            "logprobs": active_top_k,
        }
        t0 = time.monotonic()
        try:
            resp = _post_completion(url, payload, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and active_top_k > 5:
                print(
                    f"[warn] server rejected logprobs={active_top_k} (HTTP 400); "
                    f"falling back to logprobs=5",
                    file=sys.stderr,
                )
                active_top_k = 5
                payload["logprobs"] = active_top_k
                resp = _post_completion(url, payload, timeout=timeout)
            else:
                raise
        elapsed = time.monotonic() - t0
        choice = resp["choices"][0]
        lp_obj = choice.get("logprobs") or {}
        raw_lps = lp_obj.get("token_logprobs") or []
        raw_tops = lp_obj.get("top_logprobs") or []
        prompt_tokens = int((resp.get("usage") or {}).get("prompt_tokens") or max(len(raw_lps) - 1, 0))

        prompt_lps = raw_lps[:prompt_tokens] if len(raw_lps) >= prompt_tokens else raw_lps[:-1]
        prompt_tops = raw_tops[:prompt_tokens] if len(raw_tops) >= prompt_tokens else raw_tops[:-1]

        start_pos = min(skip_tokens, len(prompt_lps))
        if item["bucket"] == "long_32k" and long_tail_tokens > 0 and (len(prompt_lps) - start_pos) > long_tail_tokens:
            start_pos = len(prompt_lps) - long_tail_tokens

        steps: list[dict] = []
        nll_sum = 0.0
        for pos in range(start_pos, len(prompt_lps)):
            gt_lp = prompt_lps[pos]
            top_entry = prompt_tops[pos] if pos < len(prompt_tops) else None
            if gt_lp is None or not isinstance(gt_lp, (int, float)) or not math.isfinite(gt_lp):
                continue
            norm_top = _extract_step_top_logprobs(top_entry)
            if not norm_top:
                continue
            nll_v = -min(0.0, float(gt_lp))
            nll_sum += nll_v
            steps.append({
                "pos": pos,
                "nll": round(nll_v, 7),
                "top": {k: round(v, 6) for k, v in norm_top.items()},
            })

        mean_nll = nll_sum / max(len(steps), 1)
        total_scored += len(steps)
        chunks_out.append({
            "id": item["id"],
            "bucket": item["bucket"],
            "prompt_tokens": prompt_tokens,
            "start_pos": start_pos,
            "scored_tokens": len(steps),
            "mean_nll": round(mean_nll, 6),
            "steps": steps,
        })
        print(
            f"[tf {idx + 1:2d}/{len(items):2d} {item['id']:16s}] "
            f"bucket={item['bucket']:8s} pt={prompt_tokens:5d} scored={len(steps):5d} "
            f"k={active_top_k:2d} mean_nll={mean_nll:.6f} ({elapsed:.2f}s)"
        )

    doc_out = {
        "schema": "tf_dist_v1",
        "source": source_tag,
        "model": model,
        "top_logprobs_k": active_top_k,
        "skip_tokens": skip_tokens,
        "total_scored_tokens": total_scored,
        "wall_s": round(time.monotonic() - t_start, 2),
        "chunks": chunks_out,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(doc_out, ensure_ascii=False), encoding="utf-8")
    print(
        f"\nSaved Teacher-Forced distribution snapshot to {out_path} "
        f"(chunks={len(chunks_out)}, scored_tokens={total_scored}, top_k={active_top_k})"
    )
    return doc_out


def tf_compare(base_path: str | Path, opt_path: str | Path, out_path: str | None = None) -> dict:
    """Compare two Teacher-Forced snapshots across 100% of positions with zero trajectory truncation."""
    base_doc = json.loads(Path(base_path).read_text(encoding="utf-8"))
    opt_doc = json.loads(Path(opt_path).read_text(encoding="utf-8"))

    kb = int(base_doc.get("top_logprobs_k", DEFAULT_TOP_LOGPROBS))
    ko = int(opt_doc.get("top_logprobs_k", DEFAULT_TOP_LOGPROBS))

    base_chunks = {c["id"]: c for c in base_doc["chunks"]}
    opt_chunks = {c["id"]: c for c in opt_doc["chunks"]}

    dnlls: list[float] = []
    kls: list[float] = []
    tvds: list[float] = []
    jsds: list[float] = []
    sjsds: list[float] = []
    regrets_all: list[float] = []
    regrets_flip: list[float] = []
    base_masses: list[float] = []
    flips = 0
    paired = 0

    for cid, bc in base_chunks.items():
        if cid not in opt_chunks:
            continue
        oc = opt_chunks[cid]
        b_by_pos = {int(s["pos"]): s for s in bc["steps"]}
        o_by_pos = {int(s["pos"]): s for s in oc["steps"]}
        shared_positions = sorted(set(b_by_pos.keys()) & set(o_by_pos.keys()))
        for pos in shared_positions:
            bs = b_by_pos[pos]
            os_ = o_by_pos[pos]
            dnlls.append(float(os_["nll"]) - float(bs["nll"]))
            dm = compute_step_dist_metrics(
                bs["top"], os_["top"], top_k_b=kb, top_k_o=ko
            )
            kls.append(float(dm["kl_bounded"]))
            tvds.append(float(dm["tvd"]))
            jsds.append(float(dm["jsd"]))
            sjsds.append(float(dm["sqrt_jsd"]))
            reg = float(dm["top1_regret"])
            regrets_all.append(reg)
            base_masses.append(float(dm["base_mass"]))
            if bool(dm["top1_flip"]):
                flips += 1
                regrets_flip.append(reg)
            paired += 1

    if paired == 0:
        raise ValueError("No overlapping teacher-forced token positions found between base and opt.")

    dnll_stats = _summarize_dnll_array(dnlls)

    def _dist_summary(arr: list[float]) -> dict[str, float]:
        return {
            "mean": sum(arr) / max(len(arr), 1),
            "p50": percentile(arr, 0.50),
            "p95": percentile(arr, 0.95),
            "p99": percentile(arr, 0.99),
            "max": max(arr, default=0.0),
        }

    kl_s = _dist_summary(kls)
    tvd_s = _dist_summary(tvds)
    jsd_s = _dist_summary(jsds)
    sjsd_s = _dist_summary(sjsds)
    reg_all_s = _dist_summary(regrets_all)
    reg_flip_s = _dist_summary(regrets_flip)
    flip_rate = flips / paired
    mean_mass_pct = (sum(base_masses) / paired) * 100.0

    print(
        f"=== Teacher-Forced Distribution Drift Audit "
        f"(paired={paired} tok, 0% trajectory truncation, top_k={kb}/{ko}, mass={mean_mass_pct:.2f}%) ==="
    )
    print(
        f"  1. Token |dNLL|     : signed={dnll_stats['signed_mean']:+.6f} | "
        f"MAE={dnll_stats['mae']:.6f} RMSE={dnll_stats['rmse']:.6f} "
        f"p50/p95/p99/max={dnll_stats['p50']:.5f}/{dnll_stats['p95']:.5f}/{dnll_stats['p99']:.5f}/{dnll_stats['max']:.5f} "
        f"(cancel={dnll_stats['cancel_ratio'] * 100:.1f}%)"
    )
    print(
        f"  2. Bounded KLD      : mean={kl_s['mean']:.6f} | "
        f"p50/p95/p99/max={kl_s['p50']:.6f}/{kl_s['p95']:.6f}/{kl_s['p99']:.6f}/{kl_s['max']:.6f} nats"
    )
    print(
        f"  3. TVD (L1/2)       : mean={tvd_s['mean']:.6f} ({tvd_s['mean'] * 100:.2f}% sample diff) | "
        f"p50/p95/p99/max={tvd_s['p50'] * 100:.2f}%/{tvd_s['p95'] * 100:.2f}%/{tvd_s['p99'] * 100:.2f}%/{tvd_s['max'] * 100:.2f}%"
    )
    print(
        f"  4. JSD / sqrt(JSD)  : JSD_mean={jsd_s['mean']:.6f} | "
        f"sqrt_JSD mean/p50/p95/p99/max={sjsd_s['mean']:.5f}/{sjsd_s['p50']:.5f}/{sjsd_s['p95']:.5f}/{sjsd_s['p99']:.5f}/{sjsd_s['max']:.5f}"
    )
    print(
        f"  5. Top-1 Flip/Regret: flips={flips}/{paired} ({flip_rate * 100:.2f}%, agree={(1.0 - flip_rate) * 100:.2f}%) | "
        f"Regret(all mean/p99/max)={reg_all_s['mean'] * 100:.3f}%p/{reg_all_s['p99'] * 100:.3f}%p/{reg_all_s['max'] * 100:.3f}%p | "
        f"Regret(on-flip mean/p50/p95)={reg_flip_s['mean'] * 100:.2f}%p/{reg_flip_s['p50'] * 100:.2f}%p/{reg_flip_s['p95'] * 100:.2f}%p"
    )

    report = {
        "paired_tokens": paired,
        "top_k_base": kb,
        "top_k_opt": ko,
        "mean_base_top_k_mass": mean_mass_pct / 100.0,
        "token_dnll": dnll_stats,
        "kl_bounded": kl_s,
        "tvd": tvd_s,
        "jsd": jsd_s,
        "sqrt_jsd": sjsd_s,
        "top1_flips": flips,
        "top1_flip_rate": flip_rate,
        "top1_regret_all": reg_all_s,
        "top1_regret_on_flip": reg_flip_s,
    }
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved Teacher-Forced drift report to {out_path}")
    return report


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


def _add_tf_collect_args(parser: argparse.ArgumentParser, out_required: bool = True) -> None:
    parser.add_argument("--url", default=default_api_url())
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", required=out_required, default=None)
    parser.add_argument(
        "--corpus",
        default=None,
        help="Optional path to fidelity_corpus.json (auto-detected if present; falls back to built-in PROMPTS)",
    )
    parser.add_argument(
        "--use-prompts",
        action="store_true",
        help="Force using built-in 10 PROMPTS instead of fidelity_corpus.json",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=0,
        help="Cap number of short chunks evaluated (0 = all chunks)",
    )
    parser.add_argument(
        "--include-long",
        action="store_true",
        help="Also include long_32k chunk(s) from fidelity_corpus.json",
    )
    parser.add_argument(
        "--long-tail-tokens",
        type=int,
        default=4096,
        help="Score the final N tokens of long_32k chunks when --include-long is set (0 = all tokens)",
    )
    parser.add_argument(
        "--top-logprobs",
        type=int,
        default=DEFAULT_TOP_LOGPROBS,
        help="Number of prompt top logprobs per position (1..20, default: 20)",
    )
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--cool-nodes", default="")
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


SUBCOMMANDS = (
    "collect",
    "compare",
    "fidelity",
    "fidelity-diff",
    "tf-collect",
    "tf-compare",
)


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] not in (*SUBCOMMANDS, "-h", "--help"):
        if "--tf-compare" in raw_argv:
            ap_tf = argparse.ArgumentParser(
                description="Collect Teacher-Forced top-logprobs and compare against a baseline TF snapshot."
            )
            ap_tf.add_argument(
                "--tf-compare",
                required=True,
                metavar="BASE_TF_JSON",
                help="Baseline tf-collect JSON to compare against",
            )
            ap_tf.add_argument(
                "--report-out",
                default=None,
                help="Optional path to write JSON summary report",
            )
            _add_tf_collect_args(ap_tf, out_required=False)
            args = ap_tf.parse_args(raw_argv)
            cool = _build_cooldown(args)
            if args.out:
                tf_collect(
                    url=args.url,
                    model=args.model,
                    out_path=args.out,
                    corpus_path=args.corpus,
                    use_prompts=args.use_prompts,
                    max_chunks=args.max_chunks,
                    include_long=args.include_long,
                    long_tail_tokens=args.long_tail_tokens,
                    top_logprobs=args.top_logprobs,
                    cool=cool,
                    timeout=args.timeout,
                )
                tf_compare(args.tf_compare, args.out, out_path=args.report_out)
            else:
                with tempfile.NamedTemporaryFile(prefix="quality_gate_tf_", suffix=".json", delete=True) as tf:
                    tf_collect(
                        url=args.url,
                        model=args.model,
                        out_path=tf.name,
                        corpus_path=args.corpus,
                        use_prompts=args.use_prompts,
                        max_chunks=args.max_chunks,
                        include_long=args.include_long,
                        long_tail_tokens=args.long_tail_tokens,
                        top_logprobs=args.top_logprobs,
                        cool=cool,
                        timeout=args.timeout,
                    )
                    tf_compare(args.tf_compare, tf.name, out_path=args.report_out)
            return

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

    c = sub.add_parser("collect", help="Collect greedy rollout tokens and top-K logprobs")
    _add_collect_args(c, out_required=True)

    d = sub.add_parser("compare", help="Compare two greedy rollout JSONs (KL, TVD, sqrt_JSD, First-Flip Regret)")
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
        help="Maximum allowed NLL degradation dNLL <= +max_dnll vs reference (default: 0.00005, i.e. <= +0.0000 at 4dp)",
    )
    f.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of consecutive runs to also measure run-to-run repeatability",
    )
    f.add_argument(
        "--save-tokens",
        default=None,
        help="Save per-token NLL vectors to JSON for cancellation-free |dNLL| comparison",
    )
    f.add_argument(
        "--compare-tokens",
        default=None,
        help="Compare per-token NLL vectors against a saved baseline (e.g. lossless_nll.json)",
    )
    f.add_argument("--out", default=None)
    f.add_argument("--timeout", type=int, default=900)

    fd = sub.add_parser(
        "fidelity-diff",
        help="Offline cancellation-free token |dNLL| (MAE/RMSE/p95/p99 & 32K quartile drift) between two --save-tokens files",
    )
    fd.add_argument("base_tokens")
    fd.add_argument("opt_tokens")

    tfc = sub.add_parser(
        "tf-collect",
        help="Collect truncation-free Teacher-Forced top-K logprobs across fixed prompts/corpus",
    )
    _add_tf_collect_args(tfc, out_required=True)

    tfd = sub.add_parser(
        "tf-compare",
        help="Compare two tf-collect snapshots (Token |dNLL|, Bounded KL, TVD, JSD, Top-1 Flip/Regret)",
    )
    tfd.add_argument("base_tf")
    tfd.add_argument("opt_tf")
    tfd.add_argument("--out", default=None, help="Optional JSON report output path")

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
            save_tokens_path=args.save_tokens,
            compare_tokens_path=args.compare_tokens,
            timeout=args.timeout,
        )
        if not ok:
            sys.exit(1)
    elif args.cmd == "fidelity-diff":
        compare_fidelity_tokens(args.base_tokens, args.opt_tokens)
    elif args.cmd == "tf-collect":
        cool = _build_cooldown(args)
        tf_collect(
            url=args.url,
            model=args.model,
            out_path=args.out,
            corpus_path=args.corpus,
            use_prompts=args.use_prompts,
            max_chunks=args.max_chunks,
            include_long=args.include_long,
            long_tail_tokens=args.long_tail_tokens,
            top_logprobs=args.top_logprobs,
            cool=cool,
            timeout=args.timeout,
        )
    elif args.cmd == "tf-compare":
        tf_compare(args.base_tf, args.opt_tf, out_path=args.out)
    else:
        compare(args.base, args.opt)


if __name__ == "__main__":
    main()
