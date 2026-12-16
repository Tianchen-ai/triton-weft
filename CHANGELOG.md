# Changelog

## 0.2.1

- Bundle oneDNN 3.13.4 (`SEQ` CPU runtime, experimental BRGeMM ukernels) in x86-64 Linux `weft-core` wheels and auto-discover the packaged headers and `libdnnl.so.3` without requiring `WEFT_ONEDNN_ROOT`.
- Consume pre-packed 3D BF16 VNNI panels directly in x86 AMX `MatrixBFloat` contractions and skip subnormal input guards when `allow_subnormal_ftz` is enabled.
- Isolate Weft's OpenMP runtime (`libwmp.so` distinct `DT_SONAME` and link-time symbol redirection) so preloaded `RTLD_GLOBAL` `libomp.so.5` libraries (such as PyTorch's OpenMP runtime) cannot hijack `__kmpc_*` symbol resolution or fail on `__kmpc_dispatch_deinit`, and auto-discover matching `omp.h`/`libomp` for external `WEFT_CORE_CC` compilers.
- Strip staged toolchain/runtime ELF binaries, prune non-target Clang resource headers, and trim non-ukernel oneDNN GEMM archives so both `x86_64` (with oneDNN) and `riscv64` `weft-core` wheels stay well within PyPI's 100 MiB distribution limit.

## 0.2.0

### Independent `triton_weft` Namespace & Shared `weft-core`
- Move the CPU kernel frontend, `@triton_weft.jit` runtime, and language primitives into the standalone `triton_weft` namespace so upstream GPU `triton` and CPU `triton-weft` coexist in the same virtual environment and Python process without import collisions.
- Expose `weft_core.compile_weftir` over the opaque `libweft_compiler` C ABI so downstream compilers (such as IntentDSL's Weft exit) compile `.weftir` modules directly through `weft-core` with LLVM/MLIR symbols kept private.

### Direct `pip install` & Cross-Architecture Wheels
- Publish `triton-weft` (`py3-none-any`) and `weft-core` prebuilt wheels bundling Clang 23 and the matching OpenMP runtime:
  - **x86_64**: `manylinux_2_28_x86_64` wheels for CPython 3.10, 3.11, 3.12, and 3.13 (`GLIBC <= 2.28`).
  - **RISC-V (`riscv64`)**: native `manylinux_2_38_riscv64` wheels built and `auditwheel`-verified on SG2044 for CPython 3.10 and 3.11 (install with `pip >= 24.2`).
- Adopt clean release versions (`0.2.0`) for published distributions and `+git<sha>` local versions (`0.2.0+git<sha8>`) in development cache keys.

### In-Place Target Execution
- Compile, tune, cache, and execute x86 SIMD/AMX and RISC-V RVV/IME kernels directly on the target host through `weft-core`'s native C/C++ runtime (`libweft_runtime.so`).
