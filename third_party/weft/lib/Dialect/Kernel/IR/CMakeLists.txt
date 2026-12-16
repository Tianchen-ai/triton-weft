set(_weft_kernel_dialect_install)
if(NOT WEFT_CANONICAL_ONLY)
  set(_weft_kernel_dialect_install DISABLE_INSTALL)
endif()

add_mlir_dialect_library(WeftKernelDialect
  ${_weft_kernel_dialect_install}
  KernelDialect.cpp
  KernelTypes.cpp
  KernelInterface.cpp
  TypeQueries.cpp
  Verification.cpp
  EncodingOps.cpp
  ControlOps.cpp
  MemoryOps.cpp
  NumericOps.cpp

  DEPENDS
  WeftKernelIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRIR
  MLIRSideEffectInterfaces
)
