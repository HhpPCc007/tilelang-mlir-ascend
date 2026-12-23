"""Manifest expansion and independent CPU oracles for the Ascend quantization examples."""

import torch
import torch.nn.functional as F

from tileops.manifest import load_workloads
from tileops.ops.quantization import NAMES


def cases():
    for name in NAMES:
        for spec in load_workloads(name):
            for case in spec.get("dtype_cases", [{}]):
                yield name, spec, case.get("T", spec.get("out_dtype"))


def inputs(name, spec, dtype, device="cpu"):
    dtype = getattr(torch, dtype)
    if name == "FP8QuantFwdOp":
        shape = tuple(spec[key] for key in ("batch", "seq_len_kv", "kv_group", "index_dim"))
        return (torch.randn(shape, device=device, dtype=dtype),)
    m, k = spec.get("M", spec.get("N")), spec["K"]
    if "Dequant" in name:
        shape = (1,) if "Tensor" in name else (m,) if "Channel" in name else (m, (k + 127) // 128)
        return (
            torch.randint(-127, 128, (m, k), device=device, dtype=torch.int8),
            torch.rand(shape, device=device) * 0.01 + 1e-4,
        )
    x = torch.randn(m, k, device=device, dtype=dtype)
    if name.startswith("Smooth"):
        return x, torch.rand(k, device=device) + 0.5
    return (x,)


def reference(name, args, group_size=128, out_dtype=torch.float16):
    x = args[0].float()
    if name == "FP8QuantFwdOp":
        scale = x.abs().amax(-1).clamp_min(1e-4) / 448
        return scale, (x / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    m, k = x.shape
    if "Dequant" in name:
        scale = args[1]
        if "Channel" in name:
            scale = scale[:, None]
        if "Block" in name:
            scale = scale.repeat_interleave(128, 1)[:, :k]
        return (x * scale).to(out_dtype)
    if name.startswith("INT4"):
        groups = x.reshape(-1, group_size)
        lo, hi = torch.aminmax(groups, dim=1)
        mult = torch.where(lo == hi, 1.0, 16.0 / (hi - lo))
        mid = (lo + hi) * 0.5
        codes = (
            ((groups - mid[:, None]) * mult[:, None])
            .round()
            .clamp(-8, 7)
            .to(torch.int8)
            .reshape(m, k)
        )
        return (codes[:, ::2] << 4) | (codes[:, 1::2] & 15), torch.stack((1 / mult, mid), 1)
    if name.startswith("Smooth"):
        x = x / args[1]
    fp8 = name.startswith("FP8")
    if fp8:
        tiles = F.pad(x, (0, -k % 128, 0, -m % 128)).reshape((m + 127) // 128, 128, -1, 128)
        peak = tiles.abs().amax((1, 3))
    elif "Block" in name:
        peak = F.pad(x, (0, -k % 128)).reshape(m, -1, 128).abs().amax(-1)
    elif "Tensor" in name:
        peak = x.abs().amax().reshape(1)
    else:
        peak = x.abs().amax(1)
    scale = torch.where(peak > 0, peak / (448 if fp8 else 127), 1.0)
    if "Block" in name:
        full = scale.repeat_interleave(128, 1)[:, :k]
        if fp8:
            full = full.repeat_interleave(128, 0)[:m]
    else:
        full = scale[:, None]
    if fp8:
        return (x / full).clamp(-448, 448).to(torch.float8_e4m3fn), scale
    return (x / full).round().clamp(-127, 127).to(torch.int8), scale
