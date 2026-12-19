#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Quantitative quality gate for Mistral 5 Nano (greedy text + logprobs + KL/PPL diff).

Usage:
  python3 quality_gate.py collect --url http://127.0.0.1:8000 --out opt.json
  python3 quality_gate.py compare base.json opt.json
"""
import argparse
import json
import math
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_sparkdash_protocol import DEFAULT_MODEL, CooldownConfig, default_api_url, wait_cooldown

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


def collect(
    url: str,
    model: str,
    out_path: str,
    max_tokens: int,
    reasoning_effort: str = "none",
    cool: CooldownConfig | None = None,
) -> None:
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
            "top_logprobs": 5,
        }
        if reasoning_effort and reasoning_effort != "default":
            payload["reasoning_effort"] = reasoning_effort
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{url.rstrip('/')}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.loads(r.read().decode())
        choice = resp["choices"][0]
        msg = choice["message"]
        r_txt = msg.get("reasoning_content") or msg.get("reasoning") or ""
        c_txt = msg.get("content") or ""
        text = (r_txt + "\n---\n" + c_txt) if r_txt else c_txt
        lp_items = (choice.get("logprobs") or {}).get("content") or []
        toks = [x["token"] for x in lp_items]
        lps = [x["logprob"] for x in lp_items]
        top_lps = [
            {t["token"]: t["logprob"] for t in (x.get("top_logprobs") or [])}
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
            "ppl": ppl,
            "loop": loop,
            "tokens": toks,
            "logprobs": lps,
            "top_logprobs": top_lps,
            "preview": text[:200].replace("\n", " "),
        })
        flag = " [LOOP!]" if loop else ""
        print(f"[{pid:10s}] pt={resp['usage']['prompt_tokens']:3d} ct={resp['usage']['completion_tokens']:3d} ppl={ppl:.3f}{flag} | {text[:90].replace(chr(10), ' ')}")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {len(results)} results to {out_path} (loops={loops}/{len(results)})")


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


def compare(base_path: str, opt_path: str) -> None:
    base = {r["id"]: r for r in json.loads(Path(base_path).read_text(encoding="utf-8"))}
    opt = {r["id"]: r for r in json.loads(Path(opt_path).read_text(encoding="utf-8"))}
    exact_matches = 0
    total_ppl_base, total_ppl_opt = [], []
    all_kls = []
    for pid, b in base.items():
        o = opt[pid]
        bt, ot = b["tokens"], o["tokens"]
        first_diff = next((i for i, (x, y) in enumerate(zip(bt, ot)) if x != y), min(len(bt), len(ot)))
        same = bt == ot
        if same:
            exact_matches += 1
        # Top-5 KL on shared prefix
        kls = []
        for i in range(first_diff):
            pb = b["top_logprobs"][i]
            po = o["top_logprobs"][i]
            kl = 0.0
            for tok, lb in pb.items():
                lo = po.get(tok, -20.0)
                kl += math.exp(lb) * (lb - lo)
            kls.append(max(kl, 0.0))
        all_kls.extend(kls)
        mean_kl = sum(kls) / max(len(kls), 1)
        kl_p50 = percentile(kls, 0.50)
        kl_p95 = percentile(kls, 0.95)
        dppl = (o["ppl"] - b["ppl"]) / max(b["ppl"], 1e-9) * 100.0
        total_ppl_base.append(b["ppl"])
        total_ppl_opt.append(o["ppl"])
        print(
            f"[{pid:10s}] exact={str(same):5s} first_diff={first_diff:3d}/{len(bt):3d} "
            f"kl(mean/p50/p95)={mean_kl:.5f}/{kl_p50:.5f}/{kl_p95:.5f} "
            f"dPPL={dppl:+6.2f}% loop(b/o)={int(b['loop'])}/{int(o['loop'])}"
        )
    mb = sum(total_ppl_base) / len(total_ppl_base)
    mo = sum(total_ppl_opt) / len(total_ppl_opt)
    print(
        f"\nSummary: exact={exact_matches}/{len(base)}, "
        f"mean_ppl base={mb:.4f} opt={mo:.4f} (dPPL={(mo-mb)/mb*100:+.2f}%), "
        f"KL(p50/p95/max)={percentile(all_kls, 0.50):.5f}/{percentile(all_kls, 0.95):.5f}/{max(all_kls, default=0.0):.5f} (n={len(all_kls)} tok)"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--url", default=default_api_url())
    c.add_argument("--model", default=DEFAULT_MODEL)
    c.add_argument("--out", required=True)
    c.add_argument("--max-tokens", type=int, default=256)
    c.add_argument("--reasoning-effort", default="none")
    c.add_argument("--cool-nodes", default="", help="Comma-separated SSH hosts to thermally gate (e.g. head,worker)")
    c.add_argument("--max-gpu-temp", type=float, default=60.0)
    c.add_argument("--max-cpu-temp", type=float, default=70.0)
    c.add_argument("--cool-poll-s", type=float, default=3.0)
    c.add_argument("--cool-timeout-s", type=float, default=180.0)
    d = sub.add_parser("compare")
    d.add_argument("base")
    d.add_argument("opt")
    args = ap.parse_args()
    if args.cmd == "collect":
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
        collect(args.url, args.model, args.out, args.max_tokens, reasoning_effort=args.reasoning_effort, cool=cool)
    else:
        compare(args.base, args.opt)
