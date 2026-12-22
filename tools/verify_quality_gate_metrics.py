#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Unit and mock-HTTP integration verifier for tools/quality_gate.py drift metrics:
- Exact identity (0), symmetry, Pinsker bound (TVD <= sqrt(KL / 2)), and triangle inequality of sqrt(JSD)
- Immunity of rank-K floor to (K+1)-th echo=True rare ground-truth prompt token
- Decision-theoretic separation of near-tie Top-1 flip (0.1%p regret) vs confidence collapse (70%p regret)
- Signed cancellation detection (signed_dNLL == 0.000000 while MAE > 0.04 and cancel_ratio == 100%)
- End-to-end CLI verification of compare, fidelity (--save-tokens / --compare-tokens), fidelity-diff,
  tf-collect, tf-compare, and --tf-compare against a local mock OpenAI/vLLM HTTP server.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import sys
import tempfile
import threading

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
import quality_gate as qg


def _softmax_logprobs(logits: dict[str, float]) -> dict[str, float]:
    m = max(logits.values())
    exps = {k: math.exp(v - m) for k, v in logits.items()}
    z = sum(exps.values())
    return {k: math.log(v / z) for k, v in exps.items()}


def test_math_axioms_and_bounds() -> None:
    p = _softmax_logprobs({"a": 3.2, "b": 2.1, "c": 0.7, "d": -1.0, "e": -2.5})
    q = _softmax_logprobs({"a": 3.05, "b": 2.25, "c": 0.65, "d": -0.9, "e": -2.4})
    r = _softmax_logprobs({"a": 2.7, "b": 2.6, "c": 0.9, "d": -0.5, "e": -2.0})

    # 1. Identity == 0
    m_id = qg.compute_step_dist_metrics(p, p, top_k_b=5, top_k_o=5)
    assert m_id["tvd"] < 1e-12
    assert m_id["jsd"] < 1e-12
    assert m_id["sqrt_jsd"] < 1e-12
    assert m_id["top1_flip"] is False
    assert m_id["top1_regret"] == 0.0

    # 2. Symmetry of TVD and JSD
    m_pq = qg.compute_step_dist_metrics(p, q, top_k_b=5, top_k_o=5)
    m_qp = qg.compute_step_dist_metrics(q, p, top_k_b=5, top_k_o=5)
    assert abs(float(m_pq["tvd"]) - float(m_qp["tvd"])) < 1e-12
    assert abs(float(m_pq["jsd"]) - float(m_qp["jsd"])) < 1e-12

    # 3. Pinsker inequality: TVD <= sqrt(KL / 2)
    pinsker_rhs = math.sqrt(0.5 * float(m_pq["kl_bounded"]))
    assert float(m_pq["tvd"]) <= pinsker_rhs + 1e-12

    # 4. Triangle inequality of sqrt(JSD): d(P, R) <= d(P, Q) + d(Q, R)
    m_pr = qg.compute_step_dist_metrics(p, r, top_k_b=5, top_k_o=5)
    m_qr = qg.compute_step_dist_metrics(q, r, top_k_b=5, top_k_o=5)
    assert float(m_pr["sqrt_jsd"]) <= float(m_pq["sqrt_jsd"]) + float(m_qr["sqrt_jsd"]) + 1e-12

    # 5. (K+1)-th rare ground-truth token immunity in echo=True
    po_with_rare_gt = {"a": -0.2, "b": -1.8, "c": -3.1, "rare_gt": -15.0}
    assert abs(qg._kth_floor_logprob(po_with_rare_gt, top_k=3) - (-3.1)) < 1e-12

    # 6. Near-tie flip vs catastrophic confidence collapse
    p_tie = {"x": math.log(0.499), "y": math.log(0.498), "z": math.log(0.003)}
    q_tie = {"x": math.log(0.497), "y": math.log(0.500), "z": math.log(0.003)}
    m_tie = qg.compute_step_dist_metrics(p_tie, q_tie, top_k_b=3, top_k_o=3)
    assert m_tie["top1_flip"] is True
    assert abs(float(m_tie["top1_regret"]) - 0.001) < 1e-9

    p_conf = {"x": math.log(0.85), "y": math.log(0.10), "z": math.log(0.05)}
    q_bug = {"x": math.log(0.12), "y": math.log(0.83), "z": math.log(0.05)}
    m_bug = qg.compute_step_dist_metrics(p_conf, q_bug, top_k_b=3, top_k_o=3)
    assert m_bug["top1_flip"] is True
    assert abs(float(m_bug["top1_regret"]) - 0.75) < 1e-9

    # 7. Signed cancellation detection
    diffs = [0.05, -0.05, 0.04, -0.04] * 25
    st = qg._summarize_dnll_array(diffs)
    assert abs(float(st["signed_mean"])) < 1e-12
    assert abs(float(st["mae"]) - 0.045) < 1e-12
    assert abs(float(st["cancel_ratio"]) - 1.0) < 1e-9
    print("[PASS] Gate 1: Mathematical axioms, Pinsker/triangle bounds, (K+1) floor, regret, and cancellation verified.")


def test_cli_end_to_end() -> None:
    mode_state = {"fast": False}

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(ln).decode("utf-8"))
            is_fast = mode_state["fast"]
            if self.path.endswith("/v1/completions"):
                n_tok = max(40, min(120, len(req["prompt"]) // 4 + 40))
                k = int(req.get("logprobs") or 1)
                tok_lps: list[float | None] = [None]
                top_lps: list[dict[str, float] | None] = [None]
                for i in range(1, n_tok):
                    # Alternating +-delta in fast mode to test signed cancellation vs |dNLL|
                    base_z = {"t0": 2.2, "t1": 1.6 if i % 7 != 0 else 2.195, "t2": 0.3, "t3": -0.8}
                    if is_fast:
                        shift = 0.06 if (i % 2 == 0) else -0.06
                        opt_z = {
                            "t0": base_z["t0"] - shift,
                            "t1": base_z["t1"] + shift,
                            "t2": base_z["t2"],
                            "t3": base_z["t3"],
                        }
                        dist = _softmax_logprobs(opt_z)
                    else:
                        dist = _softmax_logprobs(base_z)
                    gt_tok = "t0" if (i % 5 != 0) else "t1"
                    tok_lps.append(dist[gt_tok])
                    sorted_top = dict(sorted(dist.items(), key=lambda kv: kv[1], reverse=True)[:k])
                    sorted_top[gt_tok] = dist[gt_tok]
                    top_lps.append(sorted_top)
                resp = {
                    "usage": {"prompt_tokens": n_tok, "completion_tokens": 1},
                    "choices": [{
                        "text": "x",
                        "logprobs": {
                            "token_logprobs": tok_lps + [-0.2],
                            "top_logprobs": top_lps + [top_lps[-1]],
                        },
                    }],
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    url = f"http://127.0.0.1:{port}"

    try:
        with tempfile.TemporaryDirectory(prefix="qg_test_") as td:
            tdp = Path(td)
            corpus = {
                "skip_tokens": 8,
                "short": [
                    {"id": "s0", "bucket": "short", "text": "alpha " * 30},
                    {"id": "s1", "bucket": "short", "text": "beta " * 35},
                ],
                "long_32k": {"id": "l0", "bucket": "long_32k", "text": "gamma " * 120},
            }
            cpath = tdp / "corpus.json"
            cpath.write_text(json.dumps(corpus), encoding="utf-8")

            ref_doc = {
                "references": {
                    "mock_ref": {
                        "short": {"mean_nll": 0.60},
                        "long_32k": {"mean_nll": 0.60},
                        "overall": {"mean_nll": 0.60},
                    }
                }
            }
            rpath = tdp / "ref.json"
            rpath.write_text(json.dumps(ref_doc), encoding="utf-8")

            # A. Fidelity --save-tokens (lossless) + --compare-tokens (fast) + fidelity-diff
            mode_state["fast"] = False
            base_tok = tdp / "base_tok.json"
            qg.fidelity_gate(
                url=url,
                model="mock",
                reference_path=rpath,
                reference_key="mock_ref",
                corpus_path=str(cpath),
                max_dnll=1.0,
                save_tokens_path=str(base_tok),
            )
            mode_state["fast"] = True
            fast_tok = tdp / "fast_tok.json"
            fast_out = tdp / "fast_report.json"
            qg.fidelity_gate(
                url=url,
                model="mock",
                reference_path=rpath,
                reference_key="mock_ref",
                corpus_path=str(cpath),
                max_dnll=1.0,
                save_tokens_path=str(fast_tok),
                compare_tokens_path=str(base_tok),
                out_path=str(fast_out),
            )
            fdiff = qg.compare_fidelity_tokens(base_tok, fast_tok)
            assert fdiff["overall"]["count"] > 50
            assert fdiff["overall"]["mae"] > 0.01
            assert len(fdiff["long_32k_quartiles"]) == 4

            # B. tf-collect (lossless) + --tf-compare shorthand (fast)
            mode_state["fast"] = False
            base_tf = tdp / "base_tf.json"
            qg.main([
                "tf-collect",
                "--url", url,
                "--model", "mock",
                "--corpus", str(cpath),
                "--include-long",
                "--top-logprobs", "4",
                "--cool-nodes", "none",
                "--out", str(base_tf),
            ])
            mode_state["fast"] = True
            rep_tf = tdp / "tf_report.json"
            qg.main([
                "--tf-compare", str(base_tf),
                "--url", url,
                "--model", "mock",
                "--corpus", str(cpath),
                "--include-long",
                "--top-logprobs", "4",
                "--cool-nodes", "none",
                "--report-out", str(rep_tf),
            ])
            rep = json.loads(rep_tf.read_text(encoding="utf-8"))
            assert rep["paired_tokens"] == fdiff["overall"]["count"]
            assert 0.0 < rep["tvd"]["mean"] < 0.15
            assert rep["top1_flips"] > 0
            assert rep["top1_regret_on_flip"]["mean"] < 0.05

            # C. Legacy greedy compare backward-compatibility + TVD / first_flip_regret
            b_roll = [{
                "id": "p0",
                "ppl": 1.25,
                "loop": False,
                "top_logprobs_k": 3,
                "tokens": ["a", "b", "x"],
                "top_logprobs": [
                    {"a": -0.1, "b": -2.5, "c": -4.0},
                    {"b": -0.2, "a": -1.9, "c": -3.8},
                    {"x": math.log(0.501), "y": math.log(0.498), "z": math.log(0.001)},
                ],
            }]
            o_roll = [{
                "id": "p0",
                "ppl": 1.26,
                "loop": False,
                "top_logprobs_k": 3,
                "tokens": ["a", "b", "y"],
                "top_logprobs": [
                    {"a": -0.11, "b": -2.45, "c": -4.0},
                    {"b": -0.21, "a": -1.88, "c": -3.8},
                    {"y": math.log(0.502), "x": math.log(0.497), "z": math.log(0.001)},
                ],
            }]
            bp = tdp / "b_roll.json"
            op = tdp / "o_roll.json"
            bp.write_text(json.dumps(b_roll), encoding="utf-8")
            op.write_text(json.dumps(o_roll), encoding="utf-8")
            cmp_res = qg.compare(str(bp), str(op))
            assert cmp_res["first_flip_count"] == 1
            assert abs(cmp_res["first_flip_regret_mean"] - 0.003) < 1e-6
    finally:
        srv.shutdown()
    print("[PASS] Gate 2: End-to-end mock-HTTP CLI (fidelity --save/compare-tokens, tf-collect/tf-compare, compare) verified.")


if __name__ == "__main__":
    test_math_axioms_and_bounds()
    test_cli_end_to_end()
    print("ALL QUALITY_GATE DRIFT METRICS VERIFICATION GATES PASSED!")
