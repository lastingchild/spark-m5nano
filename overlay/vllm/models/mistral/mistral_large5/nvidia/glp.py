# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""GLP (GGUF Layer Projection) weightless steering for Mistral 5 Nano.

Implements per-request symmetric rank-k projection on NemoChonk's learned
wide-residual read right before RMSNorm (layers N in glp.layer_ids_zero_based ->
steers layer N+1's learned wide-residual read(s) before input_layernorm /
shortcut_norm, leaving hyperstream writes and MTP draft weights untouched).

Follows the same env-var contract as spark-ds41f (`vllm.envs` & `vllm.weightless`):
  - WEIGHTLESS_STEER_PATH: path to GLP GGUF file (e.g. nemochonk-read-rank3-v3.gguf)
  - WEIGHTLESS_STEER_MODEL: second served model name steered by the GLP file
  - WEIGHTLESS_STEER_ALPHA: optional positive finite override for glp.alpha_default

When unset, `build_glp_steering()` returns None and forward is completely unchanged.
When enabled, requests to the stock model name receive 0-ULP identical bits to
steering off, while requests to WEIGHTLESS_STEER_MODEL are steered per-row with
separate KV prefix-cache hashes (`vllm.weightless.BLOCK_HASH_KEY`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
import struct

import numpy as np
import torch
from torch import nn

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

HOOK_POINT = "residual_stream_post_layer"
SUPPORTED_SPEC_VERSIONS = (1, 2, 3)
UNIT_NORM_TOLERANCE = 1e-3

_GGUF_MAGIC = b"GGUF"
_GGUF_VERSION = 3
_GGUF_F32 = 0
_GGUF_STRING = 8
_GGUF_ARRAY = 9
_GGUF_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_DIRECTION_RE = re.compile(r"^direction\.(\d+)(?:\.(\d+))?$")


@dataclass(frozen=True)
class GLPSpec:
    """Validated GLP v1-v4 payload for Mistral 5 Nano wide-residual read steering."""

    directions: dict[int, np.ndarray]  # layer -> [rank, hidden_size] float32
    alphas: dict[int, np.ndarray]  # layer -> [rank] float32 effective alpha
    alpha_default: float
    alpha_served: float
    rank: int
    width: int
    hook_point: str
    spec_version: int
    file_sha256: str
    content_sha256: str | None


class _GGUFReader:
    def __init__(self, path: str, data: bytes) -> None:
        self.path = path
        self.data = data
        self.pos = 0

    def take_bytes(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.data):
            raise ValueError(f"{self.path}: unexpected EOF at byte {self.pos}")
        out = self.data[self.pos : end]
        self.pos = end
        return out

    def take(self, fmt: str):
        sz = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take_bytes(sz))

    def string(self) -> str:
        (n,) = self.take("<Q")
        return self.take_bytes(n).decode("utf-8")

    def value(self, kind: int):
        if kind == _GGUF_STRING:
            return self.string()
        if kind == _GGUF_ARRAY:
            ekind, count = self.take("<IQ")
            return [self.value(ekind) for _ in range(count)]
        fmt = _GGUF_SCALARS.get(kind)
        if fmt is None:
            raise ValueError(f"{self.path}: unsupported GGUF value type {kind}")
        return self.take(fmt)[0]


def _read_gguf(path: str) -> tuple[dict[str, object], dict[str, np.ndarray], str]:
    raw = Path(path).read_bytes()
    file_sha256 = hashlib.sha256(raw).hexdigest()
    r = _GGUFReader(path, raw)
    if r.take_bytes(4) != _GGUF_MAGIC:
        raise ValueError(f"{path}: not a GGUF file")
    version, n_tensors, n_kv = r.take("<IQQ")
    if version != _GGUF_VERSION:
        raise ValueError(f"{path}: unsupported GGUF version {version}")

    meta: dict[str, object] = {}
    for _ in range(n_kv):
        k = r.string()
        (vtype,) = r.take("<I")
        meta[k] = r.value(vtype)

    tinfos: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        name = r.string()
        (ndims,) = r.take("<I")
        dims = tuple(r.take(f"<{ndims}Q"))
        ttype, offset = r.take("<IQ")
        tinfos.append((name, dims, ttype, offset))

    align = int(meta.get("general.alignment", 32))
    data_start = ((r.pos + align - 1) // align) * align

    tensors: dict[str, np.ndarray] = {}
    for name, dims, ttype, offset in tinfos:
        if ttype != _GGUF_F32:
            raise ValueError(f"{path}: tensor {name!r} has non-F32 type {ttype}")
        numel = 1
        for d in dims:
            numel *= int(d)
        start = data_start + offset
        end = start + numel * 4
        if end > len(raw):
            raise ValueError(f"{path}: tensor {name!r} extends past EOF")
        arr = np.frombuffer(raw, dtype="<f4", count=numel, offset=start).copy()
        tensors[name] = arr.reshape(dims)
    return meta, tensors, file_sha256


def _parse_int_csv(val: object, what: str) -> list[int]:
    if isinstance(val, (list, tuple)):
        return [int(x) for x in val]
    if isinstance(val, str):
        return [int(x.strip()) for x in val.split(",") if x.strip()]
    raise ValueError(f"Invalid {what}: {val!r}")


def _parse_float_csv(val: object, what: str) -> list[float]:
    if isinstance(val, (list, tuple)):
        return [float(x) for x in val]
    if isinstance(val, str):
        return [float(x.strip()) for x in val.split(",") if x.strip()]
    raise ValueError(f"Invalid {what}: {val!r}")


def _parse_alpha_override(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"WEIGHTLESS_STEER_ALPHA is not a number: {raw!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"WEIGHTLESS_STEER_ALPHA must be a positive finite number, got {raw!r}"
        )
    return val


def read_glp(
    path: str,
    *,
    num_layers: int,
    hidden_size: int,
    alpha_override: float | None = None,
) -> GLPSpec:
    """Load and strictly validate a GLP v1-v4 GGUF file for Mistral 5 Nano."""
    meta, tensors, file_sha256 = _read_gguf(path)

    arch = meta.get("general.architecture")
    if arch != "controlvector":
        raise ValueError(f"{path}: expected general.architecture='controlvector', got {arch!r}")

    spec_version = int(meta.get("glp.spec_version", 1))
    if spec_version not in SUPPORTED_SPEC_VERSIONS:
        raise ValueError(f"{path}: unsupported glp.spec_version={spec_version}")

    mode = str(meta.get("glp.mode", "project"))
    if mode != "project":
        raise ValueError(f"{path}: unsupported glp.mode={mode!r} (only 'project' supported)")

    hook_point = str(meta.get("glp.hook_point", HOOK_POINT))
    if hook_point != HOOK_POINT:
        raise ValueError(
            f"{path}: unsupported glp.hook_point={hook_point!r} (expected {HOOK_POINT!r})"
        )

    clamp = str(meta.get("glp.clamp", "none"))
    if clamp != "none":
        raise ValueError(f"{path}: unsupported glp.clamp={clamp!r} (only 'none' supported)")

    rank = int(meta.get("glp.rank", 1))
    if rank < 1 or rank > 8:
        raise ValueError(f"{path}: unsupported glp.rank={rank}")

    if rank > 1 and not bool(meta.get("glp.orthonormal", False)):
        raise ValueError(
            f"{path}: rank={rank} requires glp.orthonormal=true, got {meta.get('glp.orthonormal')!r}"
        )

    alpha_default = float(meta.get("glp.alpha_default", 1.0))
    if not math.isfinite(alpha_default) or alpha_default <= 0.0:
        raise ValueError(f"{path}: invalid glp.alpha_default={alpha_default!r}")
    alpha_served = alpha_override if alpha_override is not None else alpha_default

    dir_scales = (
        _parse_float_csv(meta["glp.dir_scales"], "glp.dir_scales")
        if "glp.dir_scales" in meta
        else [1.0] * rank
    )
    if len(dir_scales) != rank:
        raise ValueError(
            f"{path}: glp.dir_scales length {len(dir_scales)} != glp.rank {rank}"
        )
    if any(not math.isfinite(s) or s <= 0.0 for s in dir_scales):
        raise ValueError(f"{path}: glp.dir_scales must be positive finite floats: {dir_scales!r}")

    layer_scales_map: dict[int, float] = {}
    if "glp.layer_scales" in meta:
        raw_ls = meta["glp.layer_scales"]
        if isinstance(raw_ls, str) and ":" in raw_ls:
            for item in raw_ls.split(","):
                item = item.strip()
                if not item:
                    continue
                k_s, v_s = item.split(":", 1)
                layer_scales_map[int(k_s.strip())] = float(v_s.strip())

    by_layer: dict[int, dict[int, np.ndarray]] = {}
    for name, arr in tensors.items():
        m = _DIRECTION_RE.match(name)
        if not m:
            if name.startswith("probe."):
                raise ValueError(f"{path}: oblique probe tensor {name!r} not supported")
            continue
        layer_idx = int(m.group(1))
        dir_idx = int(m.group(2)) if m.group(2) is not None else 0
        if arr.ndim != 1 or int(arr.shape[0]) != hidden_size:
            raise ValueError(
                f"{path}: tensor {name!r} has shape {arr.shape}, expected ({hidden_size},)"
            )
        if layer_idx < 0 or layer_idx >= num_layers:
            raise ValueError(
                f"{path}: layer {layer_idx} out of range [0, {num_layers - 1}] for post-layer read"
            )
        if dir_idx < 0 or dir_idx >= rank:
            raise ValueError(f"{path}: direction index {dir_idx} >= rank {rank}")
        if dir_idx in by_layer.setdefault(layer_idx, {}):
            raise ValueError(f"{path}: duplicate direction tensor for layer {layer_idx} dir {dir_idx}")
        by_layer[layer_idx][dir_idx] = arr.astype(np.float32, copy=False)

    if "glp.layer_ids_zero_based" in meta:
        declared = sorted(_parse_int_csv(meta["glp.layer_ids_zero_based"], "glp.layer_ids_zero_based"))
        if declared != sorted(by_layer.keys()):
            raise ValueError(
                f"{path}: glp.layer_ids_zero_based {declared} != tensor layers {sorted(by_layer.keys())}"
            )

    if not by_layer:
        raise ValueError(f"{path}: no direction.* tensors found")

    directions: dict[int, np.ndarray] = {}
    alphas: dict[int, np.ndarray] = {}
    for layer_idx in sorted(by_layer.keys()):
        dmap = by_layer[layer_idx]
        if len(dmap) != rank:
            raise ValueError(
                f"{path}: layer {layer_idx} has {len(dmap)} directions, expected {rank}"
            )
        mat = np.stack([dmap[j] for j in range(rank)], axis=0)  # [rank, hidden_size]
        gram = mat @ mat.T
        err = float(np.max(np.abs(gram - np.eye(rank, dtype=np.float32))))
        if err > UNIT_NORM_TOLERANCE:
            raise ValueError(
                f"{path}: layer {layer_idx} directions not orthonormal (max |G - I| = {err:.6f})"
            )
        lscale = layer_scales_map.get(layer_idx, 1.0)
        directions[layer_idx] = mat
        alphas[layer_idx] = np.array(
            [alpha_served * dir_scales[j] * lscale for j in range(rank)],
            dtype=np.float32,
        )

    content_sha = meta.get("glp.content_sha256")
    return GLPSpec(
        directions=directions,
        alphas=alphas,
        alpha_default=alpha_default,
        alpha_served=alpha_served,
        rank=rank,
        width=hidden_size,
        hook_point=hook_point,
        spec_version=spec_version,
        file_sha256=file_sha256,
        content_sha256=str(content_sha) if content_sha is not None else None,
    )


class MistralLarge5GLPSteering(nn.Module):
    """Per-row GLP projection state for Mistral 5 Nano wide-residual reads."""

    def __init__(
        self,
        spec: GLPSpec,
        *,
        num_layers: int,
        max_tokens: int,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.num_layers = int(num_layers)
        self.rank = int(spec.rank)
        self.width = int(spec.width)
        self.layers = frozenset(spec.directions.keys())

        dirs = torch.zeros((num_layers, spec.rank, spec.width), dtype=torch.float32)
        alphas = torch.zeros((num_layers, spec.rank), dtype=torch.float32)
        for layer_idx, mat in spec.directions.items():
            dirs[layer_idx].copy_(torch.from_numpy(mat))
            alphas[layer_idx].copy_(torch.from_numpy(spec.alphas[layer_idx]))

        if device is not None:
            dirs = dirs.to(device)
            alphas = alphas.to(device)

        self.register_buffer("dirs", dirs, persistent=False)
        self.register_buffer("alphas", alphas, persistent=False)
        self.register_buffer(
            "rows",
            torch.zeros((max_tokens,), dtype=torch.int32, device=dirs.device),
            persistent=False,
        )

    def get_post_layer_tensors(
        self,
        post_layer_idx: int,
        start: int = 0,
        end: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return (dirs[L], alphas[L], rows[start:end]) for post-layer L, or None."""
        if post_layer_idx not in self.layers:
            return None
        if start == 0 and end is None:
            row_slice = self.rows
        elif end is not None:
            row_slice = self.rows[start:end]
        else:
            row_slice = self.rows[start:]
        return (self.dirs[post_layer_idx], self.alphas[post_layer_idx], row_slice)


def build_glp_steering(
    *,
    num_layers: int,
    hidden_size: int,
    max_tokens: int,
    device: torch.device | str | None = None,
) -> MistralLarge5GLPSteering | None:
    """Build MistralLarge5GLPSteering from WEIGHTLESS_STEER_* env vars, or None."""
    path = getattr(envs, "WEIGHTLESS_STEER_PATH", None)
    model_name = getattr(envs, "WEIGHTLESS_STEER_MODEL", None)
    if not path and not model_name:
        return None
    if not path or not model_name:
        raise ValueError(
            "GLP steering requires both WEIGHTLESS_STEER_PATH and WEIGHTLESS_STEER_MODEL, "
            f"got WEIGHTLESS_STEER_PATH={path!r}, WEIGHTLESS_STEER_MODEL={model_name!r}"
        )
    alpha_override = _parse_alpha_override(getattr(envs, "WEIGHTLESS_STEER_ALPHA", None))
    spec = read_glp(
        path,
        num_layers=num_layers,
        hidden_size=hidden_size,
        alpha_override=alpha_override,
    )
    steering = MistralLarge5GLPSteering(
        spec,
        num_layers=num_layers,
        max_tokens=max_tokens,
        device=device,
    )
    logger.info(
        "Mistral 5 Nano GLP steering active (model=%s, file=%s, spec_v%d, rank=%d, "
        "layers=%d..%d [%d], alpha=%.4g, sha256=%s)",
        model_name,
        Path(path).name,
        spec.spec_version,
        spec.rank,
        min(spec.directions),
        max(spec.directions),
        len(spec.directions),
        spec.alpha_served,
        spec.file_sha256[:12],
    )
    return steering
