#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Offline CUDA kernel register-spill and resource-usage checker for sm_121a.

Inspects compiled `.cubin` artifacts (e.g., TileLang or Triton caches) using
`cuobjdump --dump-resource-usage`, and optionally `.ptx`/`.cu` files using
`ptxas --gpu-name=sm_121a --verbose`. Exits non-zero when any matching kernel
exceeds `--max-spills` bytes of stack/local spill memory.

Examples:
    # Check local TileLang cache
    python3 tools/check_spills.py $HOME/.cache/spark-m5nano-jit/tilelang --max-spills 0

    # Check only vocab / sampling / oneshot kernels inside running container
    python3 tools/check_spills.py /root/.cache/tilelang --docker m5nano-tp2 \\
        --filter 'vocab|markov|gumbel|oneshot|vha|dsa|mhc' --max-spills 0

    # Check a specific PTX file with ptxas
    python3 tools/check_spills.py path/to/kernel.ptx --max-spills 0
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


FUNC_RE = re.compile(r"^\s*Function\s+(.+?):\s*$")
RES_RE = re.compile(
    r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)"
)
PTXAS_FUNC_RE = re.compile(r"Compiling entry function '([^']+)'")
PTXAS_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)
PTXAS_REG_RE = re.compile(r"Used\s+(\d+)\s+registers")


@dataclass
class KernelReport:
    path: str
    function: str
    registers: int
    stack_bytes: int
    local_bytes: int
    shared_bytes: int
    spill_stores: int = 0
    spill_loads: int = 0
    source: str = "cubin"

    @property
    def spill_bytes(self) -> int:
        if self.source == "ptx":
            return max(self.spill_stores, self.spill_loads, self.stack_bytes)
        return self.stack_bytes + self.local_bytes


def find_tool(explicit: str | None, name: str) -> str:
    if explicit:
        return explicit
    candidates = [
        f"/usr/local/cuda-13.5/bin/{name}",
        f"/usr/local/cuda-13/bin/{name}",
        f"/usr/local/cuda/bin/{name}",
        shutil.which(name) or "",
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return name


def run_cmd(cmd: list[str], docker: str | None = None) -> tuple[int, str, str]:
    full = ["docker", "exec", docker, *cmd] if docker else cmd
    proc = subprocess.run(full, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def discover_files(
    targets: list[str],
    docker: str | None,
    exts: tuple[str, ...],
) -> list[str]:
    found: list[str] = []
    if docker:
        for t in targets:
            rc, out, err = run_cmd(
                [
                    "python3",
                    "-c",
                    (
                        "import os, sys\n"
                        "root = sys.argv[1]\n"
                        "exts = tuple(sys.argv[2].split(','))\n"
                        "if os.path.isfile(root):\n"
                        "    print(root)\n"
                        "else:\n"
                        "    for d, _, fs in os.walk(root):\n"
                        "        for f in sorted(fs):\n"
                        "            if f.endswith(exts):\n"
                        "                print(os.path.join(d, f))\n"
                    ),
                    t,
                    ",".join(exts),
                ],
                docker=docker,
            )
            if rc != 0:
                raise RuntimeError(f"Failed to scan {t} in container {docker}: {err.strip()}")
            found.extend(line.strip() for line in out.splitlines() if line.strip())
    else:
        for t in targets:
            p = Path(t)
            if p.is_file():
                found.append(str(p))
            elif p.is_dir():
                for root, _, files in os.walk(p):
                    for fn in sorted(files):
                        if fn.endswith(exts):
                            found.append(os.path.join(root, fn))
            else:
                raise FileNotFoundError(f"Target not found: {t}")
    return sorted(set(found))


def inspect_cubin(
    path: str,
    cuobjdump: str,
    docker: str | None,
) -> list[KernelReport]:
    rc, out, err = run_cmd([cuobjdump, "--dump-resource-usage", path], docker=docker)
    if rc != 0:
        if "does not contain device code" in (err + out):
            return []
        raise RuntimeError(f"cuobjdump failed for {path}: {err.strip()}")
    reports: list[KernelReport] = []
    cur_fn: str | None = None
    for line in out.splitlines():
        m_fn = FUNC_RE.match(line)
        if m_fn:
            cur_fn = m_fn.group(1).strip()
            continue
        m_res = RES_RE.search(line)
        if m_res and cur_fn:
            reg, stk, shm, loc = map(int, m_res.groups())
            reports.append(
                KernelReport(
                    path=path,
                    function=cur_fn,
                    registers=reg,
                    stack_bytes=stk,
                    local_bytes=loc,
                    shared_bytes=shm,
                    source="cubin",
                )
            )
    return reports


def inspect_ptx(
    path: str,
    ptxas: str,
    arch: str,
    docker: str | None,
) -> list[KernelReport]:
    rc, out, err = run_cmd(
        [ptxas, f"--gpu-name={arch}", "--verbose", path, "-o", "/dev/null"],
        docker=docker,
    )
    combined = f"{out}\n{err}"
    if rc != 0:
        raise RuntimeError(f"ptxas failed for {path}: {combined.strip()}")
    reports: list[KernelReport] = []
    cur_fn = Path(path).stem
    stk = stores = loads = regs = 0
    for line in combined.splitlines():
        m_fn = PTXAS_FUNC_RE.search(line)
        if m_fn:
            if regs or stk or stores or loads:
                reports.append(
                    KernelReport(
                        path=path,
                        function=cur_fn,
                        registers=regs,
                        stack_bytes=stk,
                        local_bytes=0,
                        shared_bytes=0,
                        spill_stores=stores,
                        spill_loads=loads,
                        source="ptx",
                    )
                )
            cur_fn = m_fn.group(1)
            stk = stores = loads = regs = 0
        m_sp = PTXAS_SPILL_RE.search(line)
        if m_sp:
            stk, stores, loads = map(int, m_sp.groups())
        m_reg = PTXAS_REG_RE.search(line)
        if m_reg:
            regs = int(m_reg.group(1))
    if regs or stk or stores or loads:
        reports.append(
            KernelReport(
                path=path,
                function=cur_fn,
                registers=regs,
                stack_bytes=stk,
                local_bytes=0,
                shared_bytes=0,
                spill_stores=stores,
                spill_loads=loads,
                source="ptx",
            )
        )
    return reports


def inspect_many(
    files: Iterable[str],
    cuobjdump: str,
    ptxas: str,
    arch: str,
    docker: str | None,
    jobs: int,
) -> list[KernelReport]:
    file_list = list(files)
    if docker:
        # Execute inside one container invocation to avoid spawning hundreds of `docker exec` processes.
        cubin_files = [f for f in file_list if not f.endswith(".ptx")]
        ptx_files = [f for f in file_list if f.endswith(".ptx")]
        helper = r"""
import concurrent.futures, json, re, subprocess, sys
cfg = json.loads(sys.stdin.read())
FUNC_RE = re.compile(r"^\s*Function\s+(.+?):\s*$")
RES_RE = re.compile(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)")
PTX_FN = re.compile(r"Compiling entry function '([^']+)'")
PTX_SP = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
PTX_RG = re.compile(r"Used\s+(\d+)\s+registers")

def do_cubin(p):
    pr = subprocess.run([cfg["cuobjdump"], "--dump-resource-usage", p], capture_output=True, text=True)
    if pr.returncode != 0:
        if "does not contain device code" in (pr.stderr + pr.stdout):
            return []
        raise RuntimeError(f"cuobjdump failed for {p}: {pr.stderr.strip()}")
    res, fn = [], None
    for ln in pr.stdout.splitlines():
        m = FUNC_RE.match(ln)
        if m: fn = m.group(1).strip(); continue
        m2 = RES_RE.search(ln)
        if m2 and fn:
            r, s, sh, lo = map(int, m2.groups())
            res.append({"path": p, "function": fn, "registers": r, "stack_bytes": s, "local_bytes": lo, "shared_bytes": sh, "spill_stores": 0, "spill_loads": 0, "source": "cubin"})
    return res

def do_ptx(p):
    pr = subprocess.run([cfg["ptxas"], f"--gpu-name={cfg['arch']}", "--verbose", p, "-o", "/dev/null"], capture_output=True, text=True)
    comb = pr.stdout + "\n" + pr.stderr
    if pr.returncode != 0:
        raise RuntimeError(f"ptxas failed for {p}: {comb.strip()}")
    res, fn, stk, st, ld, rg = [], p, 0, 0, 0, 0
    for ln in comb.splitlines():
        m = PTX_FN.search(ln)
        if m:
            if rg or stk or st or ld:
                res.append({"path": p, "function": fn, "registers": rg, "stack_bytes": stk, "local_bytes": 0, "shared_bytes": 0, "spill_stores": st, "spill_loads": ld, "source": "ptx"})
            fn, stk, st, ld, rg = m.group(1), 0, 0, 0, 0
        ms = PTX_SP.search(ln)
        if ms: stk, st, ld = map(int, ms.groups())
        mr = PTX_RG.search(ln)
        if mr: rg = int(mr.group(1))
    if rg or stk or st or ld:
        res.append({"path": p, "function": fn, "registers": rg, "stack_bytes": stk, "local_bytes": 0, "shared_bytes": 0, "spill_stores": st, "spill_loads": ld, "source": "ptx"})
    return res

out = []
with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, cfg["jobs"])) as ex:
    for r in ex.map(do_cubin, cfg["cubins"]):
        out.extend(r)
    for r in ex.map(do_ptx, cfg["ptxs"]):
        out.extend(r)
print(json.dumps(out))
"""
        proc = subprocess.run(
            ["docker", "exec", "-i", docker, "python3", "-c", helper],
            input=json.dumps(
                {
                    "cubins": cubin_files,
                    "ptxs": ptx_files,
                    "cuobjdump": cuobjdump,
                    "ptxas": ptxas,
                    "arch": arch,
                    "jobs": jobs,
                }
            ),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Container inspection failed: {proc.stderr.strip()}")
        return [KernelReport(**row) for row in json.loads(proc.stdout)]

    def _one(path: str) -> list[KernelReport]:
        if path.endswith(".ptx"):
            return inspect_ptx(path, ptxas, arch, None)
        return inspect_cubin(path, cuobjdump, None)

    all_reports: list[KernelReport] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        for res in ex.map(_one, file_list):
            all_reports.extend(res)
    return all_reports


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Check CUDA cubin/ptx kernels for register spills and resource usage."
    )
    ap.add_argument("targets", nargs="+", help="Files or directories containing .cubin or .ptx kernels")
    ap.add_argument("--docker", default=None, help="Run inspection inside the given Docker container name")
    ap.add_argument("--cuobjdump", default=None, help="Explicit path to cuobjdump binary")
    ap.add_argument("--ptxas", default=None, help="Explicit path to ptxas binary")
    ap.add_argument("--arch", default="sm_121a", help="Target GPU arch for ptxas (default: sm_121a)")
    ap.add_argument("--filter", default=None, help="Regex filter on kernel function name")
    ap.add_argument("--exclude", default=None, help="Regex exclusion on kernel function name")
    ap.add_argument("--max-spills", type=int, default=0, help="Max allowed spill/stack bytes per kernel (default: 0)")
    ap.add_argument("--jobs", type=int, default=8, help="Parallel worker threads (default: 8)")
    ap.add_argument("--all", action="store_true", help="Print every matching artifact instead of per-function worst case")
    ap.add_argument("--json", dest="json_out", default=None, help="Optional path to write JSON summary")
    args = ap.parse_args()

    cuobjdump = args.cuobjdump or (
        "/usr/local/cuda-13.5/bin/cuobjdump" if args.docker else find_tool(None, "cuobjdump")
    )
    ptxas = args.ptxas or (
        "/usr/local/cuda-13.5/bin/ptxas" if args.docker else find_tool(None, "ptxas")
    )
    inc_re = re.compile(args.filter) if args.filter else None
    exc_re = re.compile(args.exclude) if args.exclude else None

    files = discover_files(args.targets, args.docker, (".cubin", ".ptx", ".so"))
    if not files:
        print("No .cubin, .ptx, or .so files found.", file=sys.stderr)
        return 2

    reports = inspect_many(files, cuobjdump, ptxas, args.arch, args.docker, args.jobs)
    filtered = []
    for r in reports:
        if inc_re and not inc_re.search(r.function):
            continue
        if exc_re and exc_re.search(r.function):
            continue
        filtered.append(r)

    violations = [r for r in filtered if r.spill_bytes > args.max_spills]

    if args.all:
        rows = sorted(filtered, key=lambda r: (-r.spill_bytes, -r.registers, r.function, r.path))
    else:
        worst: dict[str, KernelReport] = {}
        for r in filtered:
            prev = worst.get(r.function)
            if prev is None or (r.spill_bytes, r.registers, r.shared_bytes) > (
                prev.spill_bytes,
                prev.registers,
                prev.shared_bytes,
            ):
                worst[r.function] = r
        rows = sorted(worst.values(), key=lambda r: (-r.spill_bytes, -r.registers, r.function))

    print(
        f"Scanned {len(files)} files -> {len(filtered)} matching kernels "
        f"({len(set(r.function for r in filtered))} unique functions), "
        f"{len(violations)} exceeding --max-spills {args.max_spills} B"
    )
    for r in rows:
        tag = "FAIL" if r.spill_bytes > args.max_spills else "OK  "
        short = Path(r.path).parent.name[:12] + "/" + Path(r.path).name
        print(
            f"  [{tag}] {r.function:54s} REG={r.registers:3d} "
            f"SPILL={r.spill_bytes:5d} (STK={r.stack_bytes:4d} LOC={r.local_bytes:4d}) "
            f"SHM={r.shared_bytes:6d}  {short}"
        )

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "files_scanned": len(files),
                    "matching_kernels": len(filtered),
                    "max_spills": args.max_spills,
                    "violations": [asdict(v) for v in violations],
                    "summary": [asdict(r) for r in rows],
                },
                indent=2,
            )
            + "\n"
        )

    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
