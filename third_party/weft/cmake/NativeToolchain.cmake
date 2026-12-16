set(WEFT_CLANG_ROOT "" CACHE PATH "Native Clang 23 distribution bundled with the shared SDK")
set(WEFT_OPENMP_LIBRARY "" CACHE FILEPATH "OpenMP library matching the bundled Clang")
set(WEFT_OPENMP_INCLUDE_DIR "" CACHE PATH "Public OpenMP headers")
if(NOT WEFT_STANDALONE)
  set(WEFT_CLANG_ROOT "${TRITON_WEFT_CLANG_ROOT}")
  set(WEFT_OPENMP_LIBRARY "${TRITON_WEFT_OPENMP_LIBRARY}")
  set(WEFT_OPENMP_INCLUDE_DIR "${TRITON_WEFT_OPENMP_INCLUDE_DIR}")
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  set(WEFT_NATIVE_ARCH "x86_64")
  set(WEFT_NATIVE_CODEGEN "x86-64")
  set(WEFT_NATIVE_RESOURCE_HEADER "immintrin.h")
elseif(CMAKE_SYSTEM_PROCESSOR STREQUAL "riscv64")
  set(WEFT_NATIVE_ARCH "riscv64")
  set(WEFT_NATIVE_CODEGEN "riscv64")
  set(WEFT_NATIVE_RESOURCE_HEADER "riscv_vector.h")
elseif(WEFT_CLANG_ROOT OR WEFT_OPENMP_LIBRARY)
  message(FATAL_ERROR "No bundled Weft native toolchain contract for ${CMAKE_SYSTEM_PROCESSOR}")
endif()
if(WEFT_CLANG_ROOT)
  if(NOT EXISTS "${WEFT_CLANG_ROOT}/bin/clang" OR NOT EXISTS "${WEFT_CLANG_ROOT}/LICENSE.TXT")
    message(FATAL_ERROR "WEFT_CLANG_ROOT must contain bin/clang and LLVM LICENSE.TXT")
  endif()
  file(GLOB WEFT_NATIVE_HEADERS "${WEFT_CLANG_ROOT}/lib/clang/*/include/${WEFT_NATIVE_RESOURCE_HEADER}")
  if(NOT WEFT_NATIVE_HEADERS)
    message(FATAL_ERROR "Bundled Clang is missing ${WEFT_NATIVE_RESOURCE_HEADER}")
  endif()
  if(NOT CMAKE_CROSSCOMPILING)
    execute_process(COMMAND "${WEFT_CLANG_ROOT}/bin/clang" --version
      OUTPUT_VARIABLE WEFT_CLANG_VERSION COMMAND_ERROR_IS_FATAL ANY)
    if(NOT WEFT_CLANG_VERSION MATCHES "clang version 23\\.")
      message(FATAL_ERROR "The shared SDK requires native Clang 23")
    endif()
    execute_process(COMMAND "${WEFT_CLANG_ROOT}/bin/clang" --print-targets
      OUTPUT_VARIABLE WEFT_CLANG_TARGETS COMMAND_ERROR_IS_FATAL ANY)
    if(NOT WEFT_CLANG_TARGETS MATCHES "${WEFT_NATIVE_CODEGEN}")
      message(FATAL_ERROR "Bundled Clang lacks native ${WEFT_NATIVE_CODEGEN} codegen")
    endif()
  endif()
  get_filename_component(WEFT_CLANG_BINARY "${WEFT_CLANG_ROOT}/bin/clang" REALPATH)

  # Stage a stripped compiler and target-pruned resource headers in the build
  # directory so WEFT_CLANG_ROOT is never mutated in place.
  set(_weft_stage_root "${CMAKE_CURRENT_BINARY_DIR}/staged-toolchain")
  file(REMOVE_RECURSE "${_weft_stage_root}")
  file(MAKE_DIRECTORY "${_weft_stage_root}/bin" "${_weft_stage_root}/lib")
  configure_file("${WEFT_CLANG_BINARY}" "${_weft_stage_root}/bin/clang" COPYONLY)
  execute_process(COMMAND chmod 0755 "${_weft_stage_root}/bin/clang" COMMAND_ERROR_IS_FATAL ANY)
  if(CMAKE_STRIP AND EXISTS "${CMAKE_STRIP}")
    execute_process(COMMAND "${CMAKE_STRIP}" --strip-unneeded "${_weft_stage_root}/bin/clang"
      COMMAND_ERROR_IS_FATAL ANY)
  endif()
  file(COPY "${WEFT_CLANG_ROOT}/lib/clang" DESTINATION "${_weft_stage_root}/lib")
  file(GLOB _weft_staged_inc_dirs "${_weft_stage_root}/lib/clang/*/include")
  foreach(_inc_dir ${_weft_staged_inc_dirs})
    foreach(_unused_subdir
        cuda_wrappers llvm_libc_wrappers llvm_offload_wrappers ppc_wrappers zos_wrappers hlsl)
      file(REMOVE_RECURSE "${_inc_dir}/${_unused_subdir}")
    endforeach()
    set(_prune_globs
      "__clang_cuda_*" "__clang_hip_*" "__clang_spirv_*"
      "amdgpu*" "amdhsa*" "gpuintrin.h" "nvptx*" "spirv*" "opencl*" "hlsl*"
      "arm*" "aarch64*" "altivec*" "ppc*" "htm*" "s390*" "vecintrin.h"
      "hexagon*" "hvx*" "veintrin*" "velintrin*" "amo.h"
      "msa.h" "lasx*" "lsx*" "larch*" "wasm*" "ptrauth.h"
      "vadefs.h" "yvals_core.h" "intrin.h" "intrin0.h")
    if(WEFT_NATIVE_ARCH STREQUAL "x86_64")
      list(APPEND _prune_globs "riscv*" "sifive*" "andes*")
    elseif(WEFT_NATIVE_ARCH STREQUAL "riscv64")
      list(APPEND _prune_globs
        "__wmmintrin*" "*mmintrin.h" "mm3dnow.h" "mm_malloc.h"
        "*avx*" "*amx*" "*sse*" "x86*" "ia32*"
        "adcintrin.h" "adxintrin.h" "bmi*" "cet*"
        "cldemote*" "clflush*" "clwb*" "clzero*" "cmpccxadd*" "cpuid.h" "crc32intrin.h"
        "enqcmd*" "f16c*" "fma*" "fxsr*" "gfni*" "hreset*" "invpcid*" "keylocker*"
        "lwp*" "lzcnt*" "movdir*" "movrs*" "mwaitx*" "pconfig*" "pku*" "popcnt*"
        "prfch*" "ptwrite*" "raoint*" "rdpru*" "rdseed*" "rtm*" "serialize*" "sgx*"
        "sha*" "sm3*" "sm4*" "tbm*" "tsxldtrk*" "uintr*" "usermsr*" "vaes*" "vpclmul*"
        "waitpkg*" "wbnoinvd*" "wideint*" "xop*" "xsave*" "xtest*")
    endif()
    foreach(_pat ${_prune_globs})
      file(GLOB _dead "${_inc_dir}/${_pat}")
      if(_dead)
        file(REMOVE ${_dead})
      endif()
    endforeach()
  endforeach()

  install(PROGRAMS "${_weft_stage_root}/bin/clang" DESTINATION ${WEFT_INSTALL_ROOT}/bin RENAME clang)
  install(DIRECTORY "${_weft_stage_root}/lib/clang" DESTINATION ${WEFT_INSTALL_ROOT}/lib)
  install(FILES "${WEFT_CLANG_ROOT}/LICENSE.TXT" DESTINATION ${WEFT_INSTALL_ROOT}/licenses/llvm)
  if(WEFT_WHEEL_ROOT)
    configure_file("${_weft_stage_root}/bin/clang" "${WEFT_WHEEL_ROOT}/bin/clang" COPYONLY)
    file(REMOVE_RECURSE "${WEFT_WHEEL_ROOT}/lib/clang")
    file(COPY "${_weft_stage_root}/lib/clang" DESTINATION "${WEFT_WHEEL_ROOT}/lib")
    file(COPY "${WEFT_CLANG_ROOT}/LICENSE.TXT" DESTINATION "${WEFT_WHEEL_ROOT}/licenses/llvm")
  endif()
endif()
if(WEFT_OPENMP_LIBRARY)
  if(NOT EXISTS "${WEFT_OPENMP_INCLUDE_DIR}/omp.h")
    message(FATAL_ERROR "Bundled OpenMP requires its public omp.h")
  endif()
  execute_process(COMMAND "${CMAKE_NM}" -D --defined-only "${WEFT_OPENMP_LIBRARY}"
    OUTPUT_VARIABLE WEFT_OPENMP_SYMBOLS COMMAND_ERROR_IS_FATAL ANY)
  foreach(WEFT_OPENMP_ENTRY __kmpc_fork_call __kmpc_for_static_init_8 __kmpc_dispatch_deinit)
    if(NOT WEFT_OPENMP_SYMBOLS MATCHES "[ \t][TW][ \t]+(__kmp|__wmp)${WEFT_OPENMP_ENTRY}"
       AND NOT WEFT_OPENMP_SYMBOLS MATCHES "[ \t][TW][ \t]+${WEFT_OPENMP_ENTRY}(@@[^\r\n ]+)?([\r\n]|$)")
      message(FATAL_ERROR "Bundled OpenMP lacks ${WEFT_OPENMP_ENTRY}; use the Clang 23 runtime")
    endif()
  endforeach()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(_weft_omp_stage "${CMAKE_CURRENT_BINARY_DIR}/staged-openmp/lib")
  file(REMOVE_RECURSE "${_weft_omp_stage}")
  if(WEFT_CLANG_ROOT AND NOT CMAKE_CROSSCOMPILING)
    set(_weft_omp_cc "${WEFT_CLANG_BINARY}")
  elseif(DEFINED LLVM_TOOLS_BINARY_DIR AND EXISTS "${LLVM_TOOLS_BINARY_DIR}/clang" AND NOT CMAKE_CROSSCOMPILING)
    set(_weft_omp_cc "${LLVM_TOOLS_BINARY_DIR}/clang")
  else()
    set(_weft_omp_cc "${CMAKE_C_COMPILER}")
  endif()
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -I "${WEFT_SOURCE_DIR}/python/weft_core/openmp.py"
      "${WEFT_OPENMP_LIBRARY}" "${_weft_omp_stage}" "${_weft_omp_cc}" "${WEFT_NATIVE_ARCH}" "${CMAKE_STRIP}"
    COMMAND_ERROR_IS_FATAL ANY)
  file(GLOB _weft_isolated_omp_files "${_weft_omp_stage}/*")
  install(FILES ${_weft_isolated_omp_files} DESTINATION ${WEFT_INSTALL_ROOT}/lib)
  install(FILES "${WEFT_OPENMP_INCLUDE_DIR}/omp.h" DESTINATION ${WEFT_INSTALL_ROOT}/include)
endif()
if(WEFT_WHEEL_ROOT)
  file(GLOB WEFT_PREVIOUS_OPENMP
    "${WEFT_WHEEL_ROOT}/lib/libomp.so*" "${WEFT_WHEEL_ROOT}/lib/libomp-*.so*"
    "${WEFT_WHEEL_ROOT}/lib/libwmp.so*" "${WEFT_WHEEL_ROOT}/lib/libwmp_stubs.o")
  if(WEFT_PREVIOUS_OPENMP)
    file(REMOVE ${WEFT_PREVIOUS_OPENMP})
  endif()
  if(WEFT_OPENMP_LIBRARY)
    file(COPY ${_weft_isolated_omp_files} DESTINATION "${WEFT_WHEEL_ROOT}/lib")
    file(COPY "${WEFT_OPENMP_INCLUDE_DIR}/omp.h" DESTINATION "${WEFT_WHEEL_ROOT}/include")
  endif()
endif()
