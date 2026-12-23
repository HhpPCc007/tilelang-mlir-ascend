#!/usr/bin/env bash
# Run from a CANN environment with this branch's TileLang build installed.
# Migration of https://github.com/yyttt6/TileOPs/pull/31 (8febb6ed).
# Results include device-side torch grouping, cross-tile scale math, smoothing,
# INT4 packing and FP8 conversion. They are not isolated kernel timings.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TILELANG_ASCEND_MODE=Developer
unset TILEOPS_QUANT_FULL
case "${1:-smoke}" in
    smoke) suite=tests/ops/test_quantization.py ;;
    full) suite=tests/ops/test_quantization.py; export TILEOPS_QUANT_FULL=1 ;;
    bench) suite=benchmarks/ops/bench_quantization.py ;;
    *) echo "usage: bash run_quantization.sh [smoke|full|bench] [pytest options]" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
python - <<'PY'
import inspect
import torch
import torch_npu
import tilelang
import tilelang.language as T

print("tilelang", tilelang.__file__, "torch", torch.__version__, "torch_npu", torch_npu.__version__)
if "is_npu" not in inspect.signature(T.Kernel).parameters or not hasattr(T, "vcast"):
    raise SystemExit("Expected the NPUIR main API. Build/install TileLang from this checkout.")
if not torch.npu.is_available():
    raise SystemExit("No Ascend device visible")
print("device", torch.npu.get_device_name(torch.npu.current_device()))
PY
python -m pytest -vs "$suite" "$@"
