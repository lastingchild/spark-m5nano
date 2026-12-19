#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline AOT compiler for spark-m5nano SM121 PyTorch custom ops (`m5nano_sm121_ops.so`)."""

import os
import subprocess
import sys
from pathlib import Path

import torch
from torch.utils import cpp_extension


def build(src: Path, out_so: Path) -> None:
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


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    src_path = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "m5nano_sm121_ops.cu"
    dst_path = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else Path("/opt/spark-ernie55/native/m5nano_sm121_ops.so")
    )
    build(src_path, dst_path)
