#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""GPU kernel time by name from a torch profiler trace (vLLM --profiler-config torch).

    trace_top.py <trace.json[.gz]> [--top 40] [--steps N]

Sums the durations of CUDA kernel events, prints the top names with their share and calls, and
groups them into Mistral Large 5 SM121 kernel families so a prefill or decode step shows where
the time goes. --steps divides totals per step.
"""

import argparse
import gzip
import json
import re
from collections import defaultdict

FAMILIES = [
    ("comm-roce", r"nccl|oneshot|sparknet|allreduce|all_reduce|allgather"),
    ("moe-mxfp4", r"sm121_moe|moe_mxfp4"),
    ("moe-router", r"router|sigmoid_bias_topk|gate"),
    ("gdp", r"cake_gdp|gdp_prefill|conv1d|log_decay"),
    ("sparse-mqa", r"sparse_mqa|flash_attn"),
    ("dsa-indexer", r"indexer|mqa_logits|top_k_per_row"),
    ("dense-mxfp8", r"b12x|mm_mxfp8|mxfp8"),
    ("wide-res", r"wide_write_read|wide_read"),
    ("mtp-head", r"mxfp4_linear|bf16_rescore|tail_copy|vp_greedy"),
    ("sampler/verify", r"verify|gumbel|sample|reject"),
    ("norm/quant", r"rms_norm|rmsnorm|norm|quant"),
    ("elementwise/copy", r"elementwise|copy|memcpy|memset|cat|fill|index|reduce|scatter|gather"),
]


def family(name):
    low = name.lower()
    for fam, pat in FAMILIES:
        if re.search(pat, low):
            return fam
    return "other"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--steps", type=int, default=1)
    a = ap.parse_args()
    opener = gzip.open if a.trace.endswith(".gz") else open
    with opener(a.trace, "rt") as f:
        events = json.load(f)["traceEvents"]
    total, by_name, by_fam = 0.0, defaultdict(lambda: [0.0, 0]), defaultdict(float)
    for e in events:
        if e.get("ph") != "X" or e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        d = float(e.get("dur", 0))
        total += d
        rec = by_name[e["name"]]
        rec[0] += d
        rec[1] += 1
        by_fam[family(e["name"])] += d
    s = a.steps
    print(f"GPU kernel time {total / s / 1000:.1f} ms per step ({s} steps)\n")
    for fam, d in sorted(by_fam.items(), key=lambda kv: -kv[1]):
        print(f"  {fam:18} {d / s / 1000:9.1f} ms  {d / total:6.1%}")
    print()
    for name, (d, n) in sorted(by_name.items(), key=lambda kv: -kv[1][0])[: a.top]:
        print(f"  {d / total:6.1%} {d / s / 1000:9.2f} ms {n / s:7.1f}x  [{family(name)}] {name[:120]}")


if __name__ == "__main__":
    main()
