"""Compare device results to an independent CPU oracle for each contract."""

import os
import torch

from .reference import reference


def check_codes(got: torch.Tensor, ref: torch.Tensor, allowance: int):
    """Compare signed INT8 or E4M3FN byte encodings, widening before subtraction."""
    if got.dtype == torch.float8_e4m3fn:
        assert torch.isfinite(got.float()).all() and torch.isfinite(ref.float()).all()
        got, ref = got.view(torch.uint8), ref.view(torch.uint8)
    if not allowance:
        torch.testing.assert_close(got, ref)
        return
    worst = 0
    for a, b in zip(
        got.flatten().split(1 << 22), ref.flatten().split(1 << 22), strict=True
    ):
        if a.numel():
            worst = max(worst, (a.short() - b.short()).abs().max().item())
    print(f"max code delta={worst}")
    assert worst <= allowance, f"code delta {worst} exceeds {allowance}"


def compare(name, actual, expected, *, manifest=False):
    """One adjacent code is permitted only for full-size INT8 and FP8 workloads."""
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        actual, expected = (actual,), (expected,)
    else:
        assert isinstance(actual, tuple)
    assert len(actual) == len(expected)
    for got, ref in zip(actual, expected, strict=True):
        assert got.dtype == ref.dtype and got.shape == ref.shape
        if got.dtype in (torch.int8, torch.float8_e4m3fn) and not name.startswith(
            "INT4"
        ):
            allowance = int(manifest and os.getenv("TILEOPS_STRICT_CODES") != "1")
            if got.dtype == torch.float8_e4m3fn:
                # Transfer bytes without requiring an FP8 copy kernel on A3.
                got = got.view(torch.uint8).cpu().view(torch.float8_e4m3fn)
            check_codes(got.cpu(), ref, allowance)
        elif (
            got.dtype == torch.float32
            and "Dequant" not in name
            and not name.startswith("INT4")
        ):
            torch.testing.assert_close(got.cpu(), ref, rtol=1e-6, atol=0)
        else:
            torch.testing.assert_close(got.cpu(), ref)


def check(op, *args, manifest=False):
    """Build the reference from host tensors before moving inputs to the NPU."""
    name = type(op).__name__
    expected = reference(
        name,
        args,
        group_size=getattr(op, "group_size", 128),
        out_dtype=getattr(op, "out_dtype", torch.float16),
    )
    actual = op(*(x.to("npu") for x in args))
    outputs = (actual,) if isinstance(actual, torch.Tensor) else actual
    assert all(x.device.type == "npu" for x in outputs)
    compare(name, actual, expected, manifest=manifest)
