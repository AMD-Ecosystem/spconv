# remove previous cloned cumm first.

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

git clone https://github.com/FindDefinition/cumm.git $SCRIPT_DIR/cumm

export CUMM_DISABLE_JIT=1
export SPCONV_DISABLE_JIT=1
export CUMM_INCLUDE_PATH="\${CUMM_INCLUDE_PATH}" # if you use cumm as a subdirectory, you need this to find cumm includes.

CMAKE_ARGS=()
if [ "$(python -c 'from cumm.constants import CUMM_HIP_BUILD; print(int(CUMM_HIP_BUILD))')" = "1" ]; then
    # AMD GPUs: GPU targets come from CUMM_HIP_ARCH_LIST (for example "gfx942"),
    # the ROCm installation from the cumm build.
    ROCM_ROOT=$(python -c 'from cumm.constants import CUMM_ROCM_PATH; print(CUMM_ROCM_PATH)')
    CMAKE_ARGS=(-DSPCONV_USE_HIP=ON -DCMAKE_PREFIX_PATH="$ROCM_ROOT" -DCMAKE_HIP_COMPILER="$ROCM_ROOT/lib/llvm/bin/clang++")
else
    export CUMM_CUDA_VERSION=11.4 # cuda version, required but only used for flag selection when build libspconv.
    export CUMM_CUDA_ARCH_LIST="7.5;8.6" # cuda arch flags
fi

python -m spconv.gencode --include=$SCRIPT_DIR/spconv/include --src=$SCRIPT_DIR/spconv/src --inference_only=True


mkdir -p $SCRIPT_DIR/build
cd $SCRIPT_DIR/build
cmake .. "${CMAKE_ARGS[@]}"
cmake --build $SCRIPT_DIR/build --config Release -j 8 # --verbose
