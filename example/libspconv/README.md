# libspconv

libspconv + pybindings = "core_cc.so" in spconv python package.

## libspconv Example

run ```run_build.sh``` to get ```libspconv.so```.

see [inference code example](main.cu)

On AMD GPUs, run ```run_build.sh``` with a ROCm build of cumm installed; it takes the cumm headers and the ROCm installation from that cumm instead of cloning cumm, and the GPU targets come from ```CUMM_HIP_ARCH_LIST``` (for example ```gfx942```). It builds ```libspconv.so``` only: the example uses ```SimpleExternalSpconvMatmul``` (cuBLASLt), which is not generated for ROCm.

## libspconv API

currently not available, but you can check python code to understand how to use C++ apis, spconv python and libspconv use same c++ code.