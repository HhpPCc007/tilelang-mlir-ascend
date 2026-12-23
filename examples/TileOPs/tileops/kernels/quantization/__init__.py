"""Grouped NPUIR quantization with device-side PyTorch for cross-tile operations."""

import torch
import torch.nn.functional as F

from tileops.kernels import Kernel


def _chunks(groups, asymmetric=False):
    # Repeat an actual element for asymmetric groups so padding never changes min/max.
    _, length = groups.shape
    width = 32 if length <= 32 else 64 if length <= 64 else 128
    tail = -length % width
    if tail:
        groups = (
            torch.cat((groups, groups[:, :1].expand(-1, tail)), 1)
            if asymmetric
            else F.pad(groups, (0, tail))
        )
    chunks = groups.reshape(-1, width)
    extra = -chunks.size(0) % 16
    if extra:
        chunks = F.pad(chunks, (0, 0, 0, extra))
    return chunks.contiguous(), groups.size(1) // width


def _broadcast(values, repeats, rows):
    flat = values.reshape(-1, 1).expand(-1, repeats).reshape(-1, 1).contiguous()
    if flat.size(0) < rows:
        flat = F.pad(flat, (0, 0, 0, rows - flat.size(0)), value=1.0)
    return flat


def _apply(builder, args, *tensors):
    # Bound the launch grid even for a full weight matrix.
    limit = 16 * 32768
    results = []
    for parts in zip(*(t.split(limit) for t in tensors), strict=True):
        results.append(builder(*parts[0].shape, *args)(*parts))
    if len(results) == 1:
        return results[0]
    if isinstance(results[0], torch.Tensor):
        return torch.cat(results)
    return tuple(torch.cat(parts) for parts in zip(*results, strict=True))


class GroupKernel(Kernel):
    """One scale per logical group, independent of the number of UB chunks."""

    ascend_mode = "Developer"

    def forward(self, groups, mode, scale=None):
        from . import vector

        count, length = groups.shape
        x, repeats = _chunks(groups, mode == "int4")
        rows = x.size(0)

        def expand(values):
            return _broadcast(values, repeats, rows)

        def restore(y):
            return y[: count * repeats].reshape(count, -1)[:, :length].contiguous()

        if mode == "decode":
            return restore(_apply(vector.decode, (), x, expand(scale)))
        low, high = _apply(vector.extrema, (), x)
        lo = low[: count * repeats].reshape(count, repeats).amin(1)
        hi = high[: count * repeats].reshape(count, repeats).amax(1)
        if mode == "int4":
            factor = torch.where(hi == lo, 1.0, 16.0 / (hi - lo))
            offset = (hi + lo) * 0.5
            q = restore(_apply(vector.encode, (4,), x, expand(factor), expand(offset)))
            high_bits = torch.bitwise_left_shift(q[:, ::2].int(), 4)
            low_bits = torch.bitwise_and(q[:, 1::2].int(), 15)
            packed = torch.bitwise_or(high_bits, low_bits).to(torch.int8)
            return packed, torch.stack((factor.reciprocal(), offset), 1)

        peak = torch.maximum(lo.abs(), hi.abs())
        if mode == "token":
            scale = peak.clamp_min(1e-4) / 448
        else:
            scale = torch.where(peak > 0, peak / (127 if mode == "int8" else 448), 1.0)
        factors = expand(scale)
        bits = 8 if mode == "int8" else 0
        q = restore(_apply(vector.encode, (bits,), x, factors, factors))
        return q, scale
