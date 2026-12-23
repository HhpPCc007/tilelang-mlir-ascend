"""FP8 E4M3FN block and token layouts. Encoding stays on the input device."""

import torch
import torch.nn.functional as F

from .common import GroupKernel

BLOCK = 128


def _encode_e4m3fn(values: torch.Tensor) -> torch.Tensor:
    """Pack clamped FP32 values into E4M3FN with round-to-nearest, ties-to-even."""
    flat = values.contiguous().view(-1)
    packed = torch.empty(flat.shape, dtype=torch.uint8, device=values.device)
    # Bound temporary storage for large weight matrices.
    for start in range(0, flat.numel(), 1 << 22):
        x = flat[start : start + (1 << 22)].float()
        bits = x.view(torch.int32)
        mag = bits & 0x7FFFFFFF
        # Keep three fraction bits. At a tie add one only for an odd LSB.
        rounded = mag + 0x7FFFF + ((mag >> 20) & 1)
        normal = (rounded >> 20) - ((127 - 7) << 3)
        # Subnormal spacing is 2**-9. Preserve NaNs from the input.
        small = torch.round(x.abs() * 512).int()
        code = torch.where(mag < 0x3C800000, small, normal)
        code = torch.where(mag > 0x7F800000, 127, code)
        packed[start : start + x.numel()] = (code + (bits < 0).int() * 128).byte()
    return packed.view(values.shape).view(torch.float8_e4m3fn)


def _to_fp8(values: torch.Tensor) -> torch.Tensor:
    try:
        return values.to(torch.float8_e4m3fn)
    except RuntimeError as exc:
        if "Float8_e4m3fn has not been supported" not in str(exc):
            raise
        return _encode_e4m3fn(values)


def block_shape(rows: int, cols: int) -> tuple[int, int]:
    return (rows + BLOCK - 1) // BLOCK, (cols + BLOCK - 1) // BLOCK


def split_tiles(w: torch.Tensor) -> torch.Tensor:
    """Flatten a row-major grid of 128x128 tiles, not consecutive 16K strips."""
    m, k = w.shape
    height, width = block_shape(m, k)
    padded = F.pad(w.float(), (0, -k % BLOCK, 0, -m % BLOCK))
    tiles = padded.view(height, BLOCK, width, BLOCK).transpose(1, 2)
    return tiles.reshape(-1, BLOCK * BLOCK)


def merge_tiles(q: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    height, width = block_shape(rows, cols)
    tiles = q.view(height, width, BLOCK, BLOCK).transpose(1, 2)
    y = tiles.reshape(height * BLOCK, width * BLOCK)
    return y[:rows, :cols].contiguous()


def quantize_blocks(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shape = block_shape(*w.shape)
    if not w.numel():
        return _to_fp8(w), w.new_empty(shape, dtype=torch.float32)
    q, scale = GroupKernel()(split_tiles(w), "fp8")
    values = merge_tiles(q, *w.shape)
    return _to_fp8(values), scale.view(shape)


def quantize_tokens(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Token mode returns scale first and floors the peak magnitude at 1e-4."""
    if not x.numel():
        return x.new_empty(x.shape[:-1], dtype=torch.float32), _to_fp8(x)
    codes, scale = GroupKernel()(x.float().reshape(-1, x.shape[-1]), "token")
    return scale.reshape(x.shape[:-1]), _to_fp8(codes.reshape(x.shape))
