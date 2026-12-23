"""Small NPU checks by default. Set TILEOPS_QUANT_FULL=1 for the 71 PR cases."""

import os

import pytest
import torch

from tileops.device import get_device_backend
from tileops.ops.quantization import NAMES, QuantizationOp
from tileops.workloads.quantization import cases, inputs, reference


def _check_codes(got, ref, allowance):
    # TileOPs 8febb6ed, workloads/numerics.py::assert_quantized. Widen
    # before subtracting to avoid byte wraparound at signed boundaries.
    if got.dtype == torch.float8_e4m3fn:
        assert torch.isfinite(got.float()).all() and torch.isfinite(ref.float()).all()
        got, ref = got.view(torch.uint8), ref.view(torch.uint8)
    if not allowance:
        torch.testing.assert_close(got, ref)
        return
    worst = 0
    for a, b in zip(got.flatten().split(1 << 22), ref.flatten().split(1 << 22), strict=True):
        if a.numel():
            worst = max(worst, (a.short() - b.short()).abs().max().item())
    print(f"max code delta={worst}")
    assert worst <= allowance, f"code delta {worst} exceeds {allowance}"


def check(name, args, *, manifest=False, **kwargs):
    expected = reference(name, args, **kwargs)
    device = get_device_backend().name
    if device != "npu":
        pytest.skip("requires Ascend and torch_npu")
    actual = QuantizationOp(name, **kwargs)(*(x.to(device) for x in args))
    if isinstance(expected, torch.Tensor):
        actual, expected = (actual,), (expected,)
    assert len(actual) == len(expected)
    for got, ref in zip(actual, expected, strict=True):
        assert got.dtype == ref.dtype and got.shape == ref.shape
        if got.dtype in (torch.int8, torch.float8_e4m3fn) and not name.startswith("INT4"):
            allowance = int(manifest and os.getenv("TILEOPS_STRICT_CODES") != "1")
            _check_codes(got.cpu(), ref, allowance)
        elif got.dtype == torch.float32 and "Dequant" not in name and not name.startswith("INT4"):
            torch.testing.assert_close(got.cpu(), ref, rtol=1e-6, atol=0)
        else:
            torch.testing.assert_close(got.cpu(), ref)


@pytest.mark.parametrize("name", NAMES)
def test_smoke(name):
    spec = dict(
        M=5,
        K=258 if name.startswith("INT4") else 131,
        batch=1,
        seq_len_kv=5,
        kv_group=2,
        index_dim=64,
    )
    args = inputs(name, spec, "float16")
    args[0][0].zero_()
    check(name, args, group_size=86)


@pytest.mark.parametrize("width", [32, 64, 128, 137])
def test_token_tail(width):
    check("FP8QuantFwdOp", (torch.randn(2, 9, 3, width),))


def test_tile_boundaries():
    check("FP8QuantPerBlockFwdOp", (torch.randn(129, 259),))


def test_half_even():
    check("INT8QuantPerChannelFwdOp", (torch.tensor([[127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5]]),))


def test_constant_positive_and_negative_groups():
    x = torch.stack((torch.full((8194,), 2.0), torch.full((8194,), -3.0)))
    check("INT4QuantPerGroupFwdOp", (x,), group_size=8194)


def test_odd_group():
    with pytest.raises(ValueError, match="even"):
        QuantizationOp("INT4QuantPerGroupFwdOp", group_size=3)


def test_manifest():
    assert len(list(cases())) == 71


if os.getenv("TILEOPS_QUANT_FULL") == "1":

    @pytest.mark.parametrize("name,spec,dtype", list(cases()))
    def test_manifest_accuracy(name, spec, dtype):
        check(
            name,
            inputs(name, spec, dtype),
            manifest=True,
            group_size=spec.get("group_size", 128),
            out_dtype=getattr(torch, dtype),
        )


def test_wide_smooth():
    x = torch.randn(3, 32769, dtype=torch.bfloat16)
    x[1].zero_()
    check("SmoothQuantFwdOp", (x, torch.rand(x.size(1)) + 0.5))


def test_tiny_scale():
    check("INT8QuantPerChannelFwdOp", (torch.tensor([[1e-37, -5e-38, 0.0]]),))


def test_asymmetric_padding():
    from tileops.kernels.quantization import _chunks

    groups = torch.tensor([[1.0, 2.0], [-3.0, -4.0]])
    chunks, repeats = _chunks(groups, asymmetric=True)
    assert repeats == 1 and chunks.shape == (16, 32)
    torch.testing.assert_close(chunks[:2].amin(1), groups.amin(1))
    torch.testing.assert_close(chunks[:2].amax(1), groups.amax(1))


def test_empty_rows():
    q, scale = QuantizationOp("INT8QuantPerBlockFwdOp")(torch.empty(0, 129))
    assert q.shape == (0, 129) and scale.shape == (0, 2)


def test_quantization_code_limits():
    _check_codes(torch.tensor([10], dtype=torch.int8), torch.tensor([11], dtype=torch.int8), 1)
    for a, b, limit in [(-128, 127, 1), (0, 2, 1), (0, 1, 0)]:
        with pytest.raises(AssertionError):
            _check_codes(
                torch.tensor([a], dtype=torch.int8), torch.tensor([b], dtype=torch.int8), limit
            )
    with pytest.raises(AssertionError):
        _check_codes(
            torch.tensor([127], dtype=torch.uint8).view(torch.float8_e4m3fn),
            torch.tensor([126], dtype=torch.uint8).view(torch.float8_e4m3fn),
            1,
        )


def test_normalized_int8_operands():
    from tileops.kernels.quantization import _int8_operands

    x = torch.tensor([[1e-37, -5e-38, 0.0], [0.0, 0.0, 0.0], [1.0, -0.5, 0.0], [0.0, 0.0, 0.0]])
    x[3].view(torch.int32).copy_(torch.tensor([190, -2147483553, 0], dtype=torch.int32))
    q, scale = reference("INT8QuantPerChannelFwdOp", (x,))
    peak = x.abs().amax(1)
    peak[3] = 0.0  # Simulate a device that flushed the subnormal inputs.
    adjusted, divisor, actual = _int8_operands(x, peak, torch.where(peak > 0, peak / 127, 1.0))
    assert torch.equal(actual.view(torch.int32), scale.view(torch.int32))
    assert torch.equal((adjusted / divisor[:, None]).round().clamp(-127, 127).to(torch.int8), q)
