#!/bin/bash
# Build a spconv wheel for AMD GPUs (ROCm).
#
# Needs, in the Python that runs this script: a ROCm SDK (for example the
# ROCm Python packages "rocm[libraries,devel]"), a ROCm build of cumm
# installed (the wheel is named after its ROCm version, for example
# spconv-rocm102 for cumm-rocm102), pccm, ccimport, pybind11 and wheel.
#
# GPU targets come from CUMM_HIP_ARCH_LIST, for example "gfx90a;gfx942;gfx1100".
#
# Usage: tools/build-wheels-rocm.sh [output dir]   (default: dist)
# PYTHON selects the interpreter (default: python).

set -e -u -x

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
ROOT=$(dirname "$SCRIPT_DIR")
PYTHON=${PYTHON:-python}
OUT=${1:-$ROOT/dist}

export SPCONV_DISABLE_JIT="1"
# no run path to the build machine's ROCm: cumm loads the ROCm libraries of
# the ROCm Python packages at import.
export CUMM_DISABLE_JIT="1"

"$PYTHON" -c "from cumm.constants import CUMM_HIP_BUILD; assert CUMM_HIP_BUILD, 'cumm is not a ROCm build'"
# the ROCm runtime comes from the ROCm packages, so the wheel isn't repaired
# with auditwheel (that would bundle the HIP runtime).
"$PYTHON" -m pip wheel "$ROOT" -v --no-deps --no-build-isolation -w "$OUT"
