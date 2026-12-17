# remove previous cloned cumm first.

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

export CUMM_DISABLE_JIT=1
export SPCONV_DISABLE_JIT=1

CMAKE_ARGS=()
if [ "$(python -c 'import cumm.constants as c; print(int(getattr(c, "CUMM_HIP_BUILD", False)))')" = "1" ]; then
    # AMD GPUs: cumm headers and the ROCm installation come from the installed
    # ROCm build of cumm, GPU targets from CUMM_HIP_ARCH_LIST (for example "gfx942").
    ROCM_ROOT=$(python -c 'from cumm.constants import CUMM_ROCM_PATH; print(CUMM_ROCM_PATH or "")')
    if [ -z "$ROCM_ROOT" ]; then
        echo "error: cumm is a ROCm build, but cumm.constants.CUMM_ROCM_PATH is not set: no ROCm installation of the version cumm was built with was found. Set ROCM_PATH to that ROCm root (with include/hip/hip_runtime.h and lib/llvm/bin/clang++), or install the ROCm SDK (rocm[devel]) in this Python environment." >&2
        exit 1
    fi
    CUMM_INCLUDE=$(python -c 'from cumm.constants import TENSORVIEW_INCLUDE_PATH; print(TENSORVIEW_INCLUDE_PATH)')
    HIP_ARCHS=$(python -c 'from cumm.common import get_hip_archs; print(";".join(get_hip_archs()))')
    HIP_CLANG="$ROCM_ROOT/lib/llvm/bin/clang++"
    if [ "$(python -c 'import sys; print(sys.platform)')" = "win32" ]; then
        # Windows (from a Visual Studio developer shell, tools/msvc_setup.ps1):
        # the Visual Studio generators have no HIP language, and the ROCm clang
        # compiles the C++ files too. The build type is set at configure time
        # because the default is Debug, with the debug C runtime.
        ROCM_ROOT=$(python -c 'from cumm.constants import CUMM_ROCM_PATH; print(CUMM_ROCM_PATH.as_posix())')
        HIP_CLANG="$ROCM_ROOT/lib/llvm/bin/clang++.exe"
        CMAKE_ARGS=(-DCMAKE_CXX_COMPILER="$HIP_CLANG" -DCMAKE_BUILD_TYPE=Release)
        if [ -z "${CMAKE_GENERATOR:-}" ]; then
            CMAKE_ARGS+=(-G Ninja)
        fi
    fi
    CMAKE_ARGS+=(-DSPCONV_USE_HIP=ON -DCUMM_INCLUDE_PATH="$CUMM_INCLUDE" -DCMAKE_PREFIX_PATH="$ROCM_ROOT" -DCMAKE_HIP_COMPILER="$HIP_CLANG" -DCMAKE_HIP_ARCHITECTURES="$HIP_ARCHS")
else
    git clone https://github.com/FindDefinition/cumm.git $SCRIPT_DIR/cumm
    export CUMM_CUDA_VERSION=11.4 # cuda version, required but only used for flag selection when build libspconv.
    export CUMM_CUDA_ARCH_LIST="7.5;8.6" # cuda arch flags
fi

export CUMM_INCLUDE_PATH="\${CUMM_INCLUDE_PATH}" # if you use cumm as a subdirectory, you need this to find cumm includes.

python -m spconv.gencode --include=$SCRIPT_DIR/spconv/include --src=$SCRIPT_DIR/spconv/src --inference_only=True


mkdir -p $SCRIPT_DIR/build
cd $SCRIPT_DIR/build
cmake .. "${CMAKE_ARGS[@]}"
cmake --build $SCRIPT_DIR/build --config Release -j 8 # --verbose
