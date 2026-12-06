set (SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src/Utils/File/File.cpp
  Kernels.cpp
  NPUDialect.cpp
  NPUOps.cpp
  LowerLinalgToNPU.cpp
  LowerNPUToFlow.cpp
)

add_library(npu-lib STATIC ${SOURCES})

set_target_properties(npu-lib PROPERTIES LINKER_LANGUAGE CXX)

find_package(LLVM REQUIRED CONFIG)
find_package(MLIR REQUIRED CONFIG)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-rtti -fno-exceptions")

list(APPEND CMAKE_MODULE_PATH 
  ${LLVM_CMAKE_DIR}
  ${MLIR_CMAKE_DIR}
)

include(TableGen)
include(AddLLVM)
include(AddMLIR)

target_include_directories(npu-lib PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_BINARY_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../../include
  ${MLIR_INCLUDE_DIRS}
  ${LLVM_INCLUDE_DIRS}
  ${IREE_INCLUDE_DIRS}
)

add_definitions(${LLVM_DEFINITIONS})

include_directories(
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${LLVM_INCLUDE_DIRS}
  ${MLIR_INCLUDE_DIRS}
  ${IREE_INCLUDE_DIRS}
)

set(LLVM_TARGET_DEFINITIONS NPUDialect.td)
mlir_tablegen(NPUDialect.h.inc -gen-dialect-decls)
mlir_tablegen(NPUDialect.cpp.inc -gen-dialect-defs)

set(LLVM_TARGET_DEFINITIONS NPUOps.td)
mlir_tablegen(NPUOps.h.inc -gen-op-decls)
mlir_tablegen(NPUOps.cpp.inc -gen-op-defs)

add_public_tablegen_target(NPUOpsIncGen)

llvm_map_components_to_libnames(Support Core OrcJIT JITLink native 
                                IRReader)

target_link_directories(npu-lib PUBLIC
  "${IREECompiler_DIR}/../.."
)

target_link_libraries(npu-lib
  PUBLIC
  iree_compiler_defs
  PRIVATE
  -Wl,--start-group
  iree_compiler_Codegen_Dialect_Codegen_IR_IREECodegenDialect
  iree_compiler_Codegen_Utils_CodegenOptions
  iree_compiler_Dialect_HAL_IR_HALDialect
  iree_compiler_Dialect_HAL_IR_IR
  iree_compiler_Dialect_HAL_Analysis_Analysis
  iree_compiler_Dialect_HAL_Analysis_Attributes_Attributes
  iree_compiler_Dialect_HAL_Conversion_HALToVM_HALToVM
  iree_compiler_Dialect_HAL_hal_imports
  iree_compiler_Dialect_Flow_IR_IR
  iree_compiler_Dialect_Stream_IR_IR
  iree_compiler_Dialect_TensorExt_IR_IR
  iree_compiler_Dialect_Encoding_IR_IR
  iree_compiler_Dialect_Encoding_Utils_Utils
  iree_compiler_Dialect_LinalgExt_Utils_Utils
  iree_compiler_Dialect_VM_Conversion_Conversion
  iree_compiler_Dialect_VM_IR_IR
  iree_compiler_Dialect_Util_Analysis_Analysis
  iree_compiler_Dialect_Util_Analysis_DFX_DFX
  iree_compiler_Dialect_Util_IR_IR
  iree_compiler_Utils_Utils
  -Wl,--end-group

  MLIRSparseTensorDialect
  MLIRAffineDialect
  MLIRArithDialect
  MLIRArithTransforms
  MLIRBufferizationTransforms
  MLIRBufferizationDialect
  MLIRFuncDialect
  MLIRFuncTransforms
  MLIRLinalgDialect
  MLIRLinalgTransforms
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRSCFTransforms
  MLIRTensorDialect
  MLIRTensorTransforms
  MLIRTransformDialect
  MLIRSMT
  MLIRCastInterfaces
  MLIRCallInterfaces
  MLIRDialectUtils
  MLIRParser
  MLIRSupport
  PUBLIC
  MLIRIR
)

add_executable(npu-opt main.cpp)
set_target_properties(npu-opt PROPERTIES ENABLE_EXPORTS ON)

add_dependencies(npu-lib NPUOpsIncGen)

target_link_libraries(npu-opt PRIVATE npu-lib)