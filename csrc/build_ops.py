#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Offline AOT compiler and zero-spill verifier for spark-m5nano SM121 ops (`m5nano_sm121_ops.so`)."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

_FUNC_RE = re.compile(r"^\s*Function\s+([^\s:]+)\s*:")
_RES_RE = re.compile(
    r"REG\s*:\s*(\d+)\s+STACK\s*:\s*(\d+)\s+SHARED\s*:\s*(\d+)\s+LOCAL\s*:\s*(\d+)"
)


def resolve_cuobjdump(nvcc: str) -> str:
    override = os.environ.get("CUOBJDUMP")
    if override:
        return override
    sibling = Path(nvcc).with_name("cuobjdump")
    if sibling.is_file():
        return str(sibling)
    found = shutil.which("cuobjdump")
    if found:
        return found
    return "/usr/local/cuda/bin/cuobjdump"


def parse_cuobjdump_resources(text: str) -> list[dict[str, int | str]]:
    kernels: list[dict[str, int | str]] = []
    cur_func: str | None = None
    for line in text.splitlines():
        m_fn = _FUNC_RE.match(line)
        if m_fn:
            cur_func = m_fn.group(1)
            continue
        if cur_func is not None:
            m_res = _RES_RE.search(line)
            if m_res:
                kernels.append(
                    {
                        "name": cur_func,
                        "reg": int(m_res.group(1)),
                        "stack": int(m_res.group(2)),
                        "shared": int(m_res.group(3)),
                        "local": int(m_res.group(4)),
                    }
                )
                cur_func = None
    return kernels


def verify_zero_spills(
    so_path: Path,
    *,
    cuobjdump_bin: str | None = None,
    allow_spills: bool = False,
) -> list[dict[str, int | str]]:
    if cuobjdump_bin is None:
        cuobjdump_bin = resolve_cuobjdump(
            os.environ.get("NVCC", "/usr/local/cuda/bin/nvcc")
        )
    out = subprocess.check_output(
        [cuobjdump_bin, "--dump-resource-usage", str(so_path)],
        text=True,
    )
    kernels = parse_cuobjdump_resources(out)
    if not kernels:
        raise RuntimeError(
            f"cuobjdump reported 0 SM121 kernels in {so_path}; refusing unverified binary."
        )

    spilling: list[dict[str, int | str]] = []
    max_reg = 0
    max_smem = 0
    print(
        f"SM121 resource audit for {so_path.name} ({len(kernels)} kernel symbols):",
        flush=True,
    )
    for k in kernels:
        reg = int(k["reg"])
        stack = int(k["stack"])
        shared = int(k["shared"])
        local = int(k["local"])
        max_reg = max(max_reg, reg)
        max_smem = max(max_smem, shared)
        flag = " [SPILL!]" if (stack > 0 or local > 0) else ""
        print(
            f"  REG={reg:3d} SHARED={shared:6d} STACK={stack:4d} LOCAL={local:4d}  {k['name']}{flag}",
            flush=True,
        )
        if stack > 0 or local > 0:
            spilling.append(k)

    print(
        f"Summary: kernels={len(kernels)}, max_reg={max_reg}, max_static_smem={max_smem} B, "
        f"spilling={len(spilling)}",
        flush=True,
    )
    if spilling and not allow_spills:
        bad = ", ".join(
            f"{k['name']}(STACK={k['stack']},LOCAL={k['local']})" for k in spilling
        )
        raise RuntimeError(
            f"SM121 zero-spill gate failed ({len(spilling)} spilling kernel(s)): {bad}"
        )
    return kernels


def build(src: Path, out_so: Path) -> None:
    import torch
    from torch.utils import cpp_extension

    out_so.parent.mkdir(parents=True, exist_ok=True)
    nvcc = os.environ.get("NVCC", "/usr/local/cuda/bin/nvcc")
    inc_paths = cpp_extension.include_paths(device_type="cuda")
    lib_paths = cpp_extension.library_paths(device_type="cuda")
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)

    cmd = [
        nvcc,
        "-O3",
        "-std=c++20",
        "--expt-relaxed-constexpr",
        "--shared",
        "-Xcompiler",
        f"-fPIC,-D_GLIBCXX_USE_CXX11_ABI={abi},-Wall,-Wextra,-Wno-unused-parameter",
        "-gencode=arch=compute_121a,code=sm_121a",
        "-DTORCH_API_INCLUDE_EXTENSION_H",
        *(f"-I{p}" for p in inc_paths),
        str(src),
        *(f"-L{p}" for p in lib_paths),
        *(f"-Xlinker=-rpath={p}" for p in lib_paths),
        "-ltorch",
        "-ltorch_cpu",
        "-ltorch_cuda",
        "-lc10",
        "-lc10_cuda",
        "-lcudart",
        "-o",
        str(out_so),
    ]
    print("Compiling:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)
    print(f"Built {out_so} ({out_so.stat().st_size} bytes)", flush=True)

    allow_spills = os.environ.get("SPARK_M5_ALLOW_SPILLS", "0") == "1"
    verify_zero_spills(
        out_so,
        cuobjdump_bin=resolve_cuobjdump(nvcc),
        allow_spills=allow_spills,
    )


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    if len(sys.argv) >= 2 and sys.argv[1] == "--check-only":
        target_so = (
            Path(sys.argv[2])
            if len(sys.argv) > 2
            else Path("/opt/spark-ernie55/native/m5nano_sm121_ops.so")
        )
        verify_zero_spills(
            target_so,
            allow_spills=os.environ.get("SPARK_M5_ALLOW_SPILLS", "0") == "1",
        )
        sys.exit(0)

    src_path = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "m5nano_sm121_ops.cu"
    dst_path = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else Path("/opt/spark-ernie55/native/m5nano_sm121_ops.so")
    )
    build(src_path, dst_path)
