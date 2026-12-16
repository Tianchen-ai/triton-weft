# The generated C launcher uses the same ukernel headers and DSO as the
# compiler probe. Install both relative to the SDK so wheels can move.
set(WEFT_ONEDNN_HEADER_AVAILABLE 0)
option(WEFT_ENABLE_ONEDNN "Bundle the oneDNN BRGeMM ukernels on x86-64 Linux" ON)
if(NOT WEFT_ENABLE_ONEDNN OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux"
    OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  return()
endif()
set(WEFT_ONEDNN_ROOT "$ENV{WEFT_ONEDNN_ROOT}" CACHE PATH "Prebuilt oneDNN ukernel SDK with SEQ runtime")
if(WEFT_ONEDNN_ROOT)
  set(_dnnl_root "${WEFT_ONEDNN_ROOT}")
else()
  find_path(_dnnl_include oneapi/dnnl/dnnl_ukernel.h)
  if(_dnnl_include)
    get_filename_component(_dnnl_root "${_dnnl_include}" DIRECTORY)
  endif()
endif()
if(_dnnl_root)
  unset(_dnnl_so CACHE)
  find_file(_dnnl_so libdnnl.so.3 PATHS "${_dnnl_root}" PATH_SUFFIXES lib lib64
    "lib/${CMAKE_LIBRARY_ARCHITECTURE}" NO_DEFAULT_PATH)
  set(_headers "${_dnnl_root}/include/oneapi/dnnl")
  # Upstream installs both notices. Distribution packages combine them in
  # their copyright file; a repackaged Weft SDK keeps them under licenses.
  file(GLOB _dnnl_copyright "${_dnnl_root}/share/doc/libdnnl*/copyright")
  foreach(_dir "${_dnnl_root}/share/doc/dnnl" "${_dnnl_root}/licenses/onednn")
    if(EXISTS "${_dir}/LICENSE" AND EXISTS "${_dir}/THIRD-PARTY-PROGRAMS")
      set(_dnnl_notices "${_dir}/LICENSE" "${_dir}/THIRD-PARTY-PROGRAMS")
      break()
    endif()
  endforeach()
  if(NOT _dnnl_notices AND _dnnl_copyright)
    list(GET _dnnl_copyright 0 _dnnl_notices)
  endif()
  if(EXISTS "${_headers}/dnnl_ukernel.h" AND _dnnl_so)
    file(STRINGS "${_headers}/dnnl_version.h" _major REGEX "^#define DNNL_VERSION_MAJOR 3$")
    file(STRINGS "${_headers}/dnnl_version.h" _minor REGEX "^#define DNNL_VERSION_MINOR [0-9]+$")
    string(REGEX REPLACE ".* " "" _minor "${_minor}")
    file(STRINGS "${_headers}/dnnl_config.h" _seq REGEX "^#define DNNL_CPU_RUNTIME DNNL_RUNTIME_SEQ$")
    file(STRINGS "${_headers}/dnnl_config.h" _ukernel REGEX "^#define DNNL_EXPERIMENTAL_UKERNEL")
  endif()
  if(NOT (_seq AND _ukernel AND _major AND _minor GREATER_EQUAL 13 AND _dnnl_notices))
    if(WEFT_ONEDNN_ROOT)
      message(FATAL_ERROR "WEFT_ONEDNN_ROOT must provide oneDNN 3.13+ with SEQ, experimental ukernels and distribution notices")
    endif()
    unset(_dnnl_root)
  endif()
endif()
if(NOT _dnnl_root)
  include(ExternalProject)
  set(_dnnl_root "${WEFT_BINARY_DIR}/onednn")
  set(WEFT_ONEDNN_CACHE_DIR "" CACHE PATH "Persistent directory for oneDNN source, build and install")
  if(WEFT_ONEDNN_CACHE_DIR)
    file(SHA256 "${CMAKE_CURRENT_LIST_FILE}" _recipe)
    string(SHA256 _key "${_recipe};${CMAKE_SYSTEM_PROCESSOR};${CMAKE_CXX_COMPILER};${CMAKE_CXX_COMPILER_VERSION}")
    set(_prefix PREFIX "${WEFT_ONEDNN_CACHE_DIR}/${_key}")
    set(_dnnl_root "${WEFT_ONEDNN_CACHE_DIR}/${_key}/install")
  endif()
  ExternalProject_Add(weft_onednn
    ${_prefix}
    URL https://codeload.github.com/uxlfoundation/oneDNN/tar.gz/refs/tags/v3.13.4
    URL_HASH SHA256=1e9a4d8dbca13260344931540ad6f0f67dad781d6ca5b75d942fbf6fc3397696
    CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=${_dnnl_root} -DCMAKE_INSTALL_LIBDIR=lib
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
      -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
      -DDNNL_CPU_RUNTIME=SEQ -DDNNL_GPU_RUNTIME=NONE -DDNNL_EXPERIMENTAL_UKERNEL=ON
      -DONEDNN_BUILD_GRAPH=OFF -DDNNL_BUILD_TESTS=OFF -DDNNL_BUILD_EXAMPLES=OFF
      -DDNNL_ARCH_OPT_FLAGS= -DDNNL_ENABLE_PRIMITIVE=MATMUL
      -DDNNL_ENABLE_WORKLOAD=INFERENCE -DONEDNN_ENABLE_GEMM_KERNELS_ISA=NONE
      -DDNNL_ENABLE_JIT_PROFILING=OFF -DDNNL_ENABLE_ITT_TASKS=OFF
      "-DCMAKE_C_FLAGS=-ffunction-sections -fdata-sections"
      "-DCMAKE_CXX_FLAGS=-ffunction-sections -fdata-sections"
      -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--gc-sections)
  set(_dnnl_so "${_dnnl_root}/lib/libdnnl.so.3")
  set(_dnnl_notices "${_dnnl_root}/share/doc/dnnl/LICENSE" "${_dnnl_root}/share/doc/dnnl/THIRD-PARTY-PROGRAMS")
endif()
set(WEFT_ONEDNN_HEADER_AVAILABLE 1)
set(WEFT_ONEDNN_INCLUDE "${_dnnl_root}/include")
# Dereference the SONAME symlink and strip unneeded symbol tables in the staged copy.
install(CODE "file(REAL_PATH \"${_dnnl_so}\" dso)
  set(_dst \"\${CMAKE_INSTALL_PREFIX}/${WEFT_INSTALL_ROOT}/lib\")
  file(INSTALL DESTINATION \"\${_dst}\" TYPE FILE RENAME libdnnl.so.3 FILES \"\${dso}\")
  if(NOT \"${CMAKE_STRIP}\" STREQUAL \"\" AND EXISTS \"${CMAKE_STRIP}\")
    execute_process(COMMAND \"${CMAKE_STRIP}\" --strip-unneeded \"\${_dst}/libdnnl.so.3\" COMMAND_ERROR_IS_FATAL ANY)
  endif()")
install(DIRECTORY "${WEFT_ONEDNN_INCLUDE}/oneapi/dnnl" DESTINATION "${WEFT_INSTALL_ROOT}/include/oneapi")
install(FILES ${_dnnl_notices} DESTINATION "${WEFT_INSTALL_ROOT}/licenses/onednn")
