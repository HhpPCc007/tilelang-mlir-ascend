#!/usr/bin/env bash
# Run from a CANN environment with this branch's TileLang build installed.
# Migration of https://github.com/yyttt6/TileOPs/pull/31 (8febb6ed).
# Results include device-side torch grouping, cross-tile scale math, smoothing,
# INT4 packing and FP8 conversion. They are not isolated kernel timings.
set -euo pipefail
# bash run_quantization.sh --162 full uses the prebuilt Ascend 950 stack.
here=$(cd "$(dirname "$0")" && pwd)
python_bin=python
profile=default
if [[ ${1:-} == --162 ]]; then
    shift
    profile=162
    umask 077
    log=$(mktemp /tmp/quant-162.XXXXXXXX.log)
    echo "Log: $log"
    exec > >(tee -a "$log") 2>&1
    if [[ ! -f "$here/tests/ops/test_quantization.py" ]]; then
        here=/home/h30086250/tilelang-mlir-quant-162/examples/TileOPs
    fi
    cann=/home/CANN/9.3.0.weekly.20260930/cann-9.3.0
    tl=/home/d00957057/tilelang-mlir-ascend/build/lib.linux-x86_64-cpython-311
    bindings=/home/f00959234/shared/bishengir/77f5b06/install
    python_bin=/usr/local/python3.11.0/bin/python3
    if [[ ${ASCEND_HOME_PATH:-} != "$cann" && ${ASCEND_HOME_PATH:-} != "$cann/" ]]; then
        set +u
        set +o pipefail
        source "$cann/set_env.sh"
        set -u -o pipefail
    fi
    export ACL_OP_INIT_MODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
    unset PYTEST_ADDOPTS TVM_LIBRARY_PATH TVM_IMPORT_PYTHON_PATH TILELANG_NPU_COMPILER_PATH
    export TL_ROOT="$tl" BISHENGIR_ROOT="$bindings"
    # Use the shared Python bindings, but keep CANN's compiler paired with its hivmc-a5.
    export PYTHONPATH="$tl:$bindings/python_packages/mlir_core:$bindings/python_packages/bishengir${PYTHONPATH:+:$PYTHONPATH}"
    export PATH="$cann/bin:$cann/tools/bishengir/bin:$cann/x86_64-linux/bin:$PATH"
    export LD_LIBRARY_PATH="$cann/lib64:$cann/tools/bishengir/lib:$cann/x86_64-linux/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    for tool in bishengir-compile hivmc-a5; do
        location=$(command -v "$tool" || true)
        if [[ "$location" != "$cann/"* ]]; then
            echo "Expected $tool under $cann, found ${location:-nothing}" >&2
            exit 1
        fi
        echo "$tool: $location"
    done
fi
cd "$here"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TILELANG_ASCEND_MODE=Developer
unset TILEOPS_QUANT_FULL
case "${1:-smoke}" in
    smoke) suite=tests/ops/test_quantization.py ;;
    full) suite=tests/ops/test_quantization.py; export TILEOPS_QUANT_FULL=1 ;;
    bench) suite=benchmarks/ops/bench_quantization.py ;;
    *) echo "usage: bash run_quantization.sh [--162] [smoke|full|bench] [pytest options]" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
"$python_bin" - "$profile" <<'PY'
import os
import sys
from pathlib import Path
import inspect
import torch
import torch_npu
import tilelang
import tilelang.language as T

print("tilelang", tilelang.__file__, "torch", torch.__version__, "torch_npu", torch_npu.__version__)
if "is_npu" not in inspect.signature(T.Kernel).parameters or not hasattr(T, "vcast"):
    raise SystemExit("Expected the NPUIR main API. Check the selected prebuilt TileLang environment.")
if not torch.npu.is_available():
    raise SystemExit("No Ascend device visible")
if sys.argv[1] == "162":
    from tileops.kernels.quantization import vector

    if Path(tilelang.__file__).resolve().parent != (Path(os.environ["TL_ROOT"]) / "tilelang").resolve():
        raise SystemExit("Unexpected TileLang import")
    if not Path(vector.__file__).resolve().is_relative_to(Path.cwd()):
        raise SystemExit("Unexpected TileOPs import")
    print("Kernel:", vector.__file__)
    if torch.ones(1, device="npu").cpu().item() != 1:
        raise SystemExit("NPU copy failed")
print("device", torch.npu.get_device_name(torch.npu.current_device()))
PY
"$python_bin" -m pytest -vs "$suite" "$@"
