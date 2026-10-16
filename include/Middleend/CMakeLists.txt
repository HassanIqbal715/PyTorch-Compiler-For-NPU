include_directories(
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${LLVM_INCLUDE_DIRS}
  ${MLIR_INCLUDE_DIRS}
  ${TORCH_MLIR_INCLUDE_DIRS}
)

set(LLVM_TARGET_DEFINITIONS Dialects/NPUDialect.td)
mlir_tablegen(NPUDialect.h.inc -gen-dialect-decls)
mlir_tablegen(NPUDialect.cpp.inc -gen-dialect-defs)

set(LLVM_TARGET_DEFINITIONS Dialects/NPUOps.td)
mlir_tablegen(NPUOps.h.inc -gen-op-decls)
mlir_tablegen(NPUOps.cpp.inc -gen-op-defs)

add_public_tablegen_target(NPUOpsIncGen)
