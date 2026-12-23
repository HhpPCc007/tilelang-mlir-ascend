"""Synchronized end-to-end timings including PyTorch stages, excluding compilation."""

from statistics import median
from time import perf_counter

import pytest
import torch

from tileops.device import get_device_backend
from tileops.ops.quantization import QuantizationOp
from tileops.workloads.quantization import cases, inputs


@pytest.mark.parametrize("name,spec,dtype", list(cases()))
def test_latency(name, spec, dtype):
    device = get_device_backend()
    if device.name != "npu":
        pytest.skip("Ascend required")
    args = inputs(name, spec, dtype, device.name)
    op = QuantizationOp(
        name, group_size=spec.get("group_size", 128), out_dtype=getattr(torch, dtype)
    )
    for _ in range(3):
        op(*args)
    device.synchronize()
    samples = []
    for _ in range(15):
        start = perf_counter()
        op(*args)
        device.synchronize()
        samples.append((perf_counter() - start) * 1e6)
    print(f"{name} {spec['label']} {dtype} median_us={median(samples):.2f}")
