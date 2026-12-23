"""Separate return orders and scale rules for token and 2D FP8 modes."""

import pytest
import torch

if __name__ == "__main__":
    if __package__:
        from ._test_runner import run_file
    else:
        from _test_runner import run_file

    raise SystemExit(run_file(__file__))

from . import FP8QuantFwdOp, FP8QuantPerBlockFwdOp
from .fp8_quant import block_shape, merge_tiles, split_tiles
from .reference import reference
from .verification import check, check_codes


@pytest.mark.parametrize(
    "m,k", [(1, 1), (127, 129), (128, 128), (129, 259), (256, 384)]
)
def test_tile_roundtrip(m, k):
    x = torch.arange(m * k).view(m, k).float()
    tiles = split_tiles(x)
    assert tiles.size(1) == 128 * 128
    height, width = block_shape(m, k)
    assert tiles.size(0) == height * width
    for i in range(height):
        for j in range(width):
            assert tiles[i * width + j, 0] == x[128 * i, 128 * j]
    torch.testing.assert_close(merge_tiles(tiles, m, k), x)


def test_rank_specific_contracts():
    with pytest.raises(ValueError, match="rank 4"):
        FP8QuantFwdOp()(torch.zeros(1, 128))
    with pytest.raises(ValueError, match="rank 2"):
        FP8QuantPerBlockFwdOp()(torch.zeros(1, 1, 1, 128))


def test_token_zero_floor():
    x = torch.zeros(1, 2, 3, 32)
    scale, codes = reference("FP8QuantFwdOp", (x,))
    assert codes.dtype == torch.float8_e4m3fn
    assert scale.shape == (1, 2, 3)
    torch.testing.assert_close(
        scale, torch.full_like(scale, 1e-4 / 448), rtol=1e-6, atol=0
    )


def test_block_zero_scale():
    x = torch.zeros(129, 129)
    codes, scale = reference("FP8QuantPerBlockFwdOp", (x,))
    assert codes.shape == x.shape
    assert torch.equal(scale, torch.ones(2, 2))


def test_reject_nonfinite_adjacent_code():
    with pytest.raises(AssertionError):
        check_codes(
            torch.tensor([127], dtype=torch.uint8).view(torch.float8_e4m3fn),
            torch.tensor([126], dtype=torch.uint8).view(torch.float8_e4m3fn),
            1,
        )


@pytest.mark.parametrize("width", [32, 64, 128, 137])
def test_token_tail(width, npu):
    check(FP8QuantFwdOp(), torch.randn(2, 9, 3, width))


def test_tile_boundaries(npu):
    check(FP8QuantPerBlockFwdOp(), torch.randn(129, 259))


def test_block_scale_order(npu):
    x = torch.zeros(129, 129)
    x[0, 0] = 448
    x[0, -1] = -896
    x[-1, 0] = 1792
    x[-1, -1] = -3584
    check(FP8QuantPerBlockFwdOp(), x)


def test_fp8_encoding_boundaries():
    from .fp8_quant import _encode_e4m3fn

    levels = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    mid = (levels[1:] + levels[:-1]) / 2
    values = torch.cat(
        [
            levels,
            mid,
            torch.nextafter(mid, levels[:-1]),
            torch.nextafter(mid, levels[1:]),
            torch.tensor([float("nan")]),
        ]
    )
    x = torch.stack([values, -values]).T
    expected = x.to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(_encode_e4m3fn(x).view(torch.uint8), expected)


def test_unsupported_fp8_cast(monkeypatch):
    from .fp8_quant import _to_fp8

    original = torch.Tensor.to
    x = torch.randn(13, 7)
    expected = x.to(torch.float8_e4m3fn).view(torch.uint8)
    message = "Float8_e4m3fn has not been supported"

    def reject(self, *args, **kwargs):
        if args == (torch.float8_e4m3fn,):
            raise RuntimeError(message)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", reject)
    assert torch.equal(_to_fp8(x).view(torch.uint8), expected)
    assert _to_fp8(x[:0]).shape == (0, 7)
    message = "out of memory"
    with pytest.raises(RuntimeError, match=message):
        _to_fp8(x)
