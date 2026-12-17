# libspconv

libspconv + pybindings = "core_cc.so" in spconv python package.

## libspconv Example

run ```run_build.sh``` to get ```libspconv.so```.

see [inference code example](main.cu)

On AMD GPUs, run ```run_build.sh``` with a ROCm build of cumm installed; it takes the cumm headers and the ROCm installation from that cumm instead of cloning cumm, and the GPU targets come from ```CUMM_HIP_ARCH_LIST``` (for example ```gfx942```). The example's ```SimpleExternalSpconvMatmul``` uses hipBLASLt on ROCm.

On Windows, run ```run_build.sh``` with Git Bash from a Visual Studio developer shell (```tools/msvc_setup.ps1```), with CMake and Ninja installed; the ROCm clang compiles both the HIP and the C++ files. ```spconv.dll``` is written next to ```main.exe```, which finds the ROCm libraries when the ROCm SDK's ```bin``` directory (```rocm-sdk path --bin```) is on ```PATH```.

## libspconv API

currently not available, but you can check python code to understand how to use C++ apis, spconv python and libspconv use same c++ code.