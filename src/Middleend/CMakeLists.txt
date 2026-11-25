set (SOURCES
  Dialects/Registry.cpp
  Dialects/NPUDialect.cpp
  Dialects/NPUOps.cpp
  Passes/BufferizeNPU.cpp
  Passes/LowerLinalgToNPU.cpp
  Passes/LowerTorchToNPU.cpp
  Passes/LowerTorchToTensor.cpp
)

add_library(middleend STATIC ${SOURCES})

find_package(LLVM REQUIRED CONFIG)
find_package(MLIR REQUIRED CONFIG)
find_package(TorchMLIR REQUIRED CONFIG)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-rtti -fno-exceptions")

list(APPEND CMAKE_MODULE_PATH 
  ${LLVM_CMAKE_DIR}
  ${MLIR_CMAKE_DIR}
)

include(TableGen)
include(AddLLVM)
include(AddMLIR)

set(TORCH_MLIR_BUILD_DIR
    ${TorchMLIR_DIR}/../../..
)

set(TORCH_MLIR_LIBS
  ${TORCH_MLIR_BUILD_DIR}/lib/libTorchMLIRTorchDialect.a
  ${TORCH_MLIR_BUILD_DIR}/lib/libTorchMLIRTorchToArith.a
  ${TORCH_MLIR_BUILD_DIR}/lib/libTorchMLIRTorchToLinalg.a
  ${TORCH_MLIR_BUILD_DIR}/lib/libTorchMLIRTorchToTensor.a
  ${TORCH_MLIR_BUILD_DIR}/lib/libTorchMLIRConversionUtils.a
  ${TORCH_MLIR_BUILD_DIR}/lib/libTorchMLIRConversionPasses.a
  ${TORCH_MLIR_BUILD_DIR}/lib/libTorchMLIRTorchConversionPasses.a
  ${TORCH_MLIR_BUILD_DIR}/lib/libTorchMLIRTorchConversionDialect.a
  ${TORCH_MLIR_BUILD_DIR}/lib/libTorchMLIRTorchUtils.a
)

target_include_directories(middleend PUBLIC
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_BINARY_DIR}/include
  ${MLIR_INCLUDE_DIRS}
  ${LLVM_INCLUDE_DIRS}
  ${TORCH_MLIR_INCLUDE_DIRS}
  ${TORCH_MLIR_BUILD_DIR}/include
)

add_definitions(${LLVM_DEFINITIONS})

add_subdirectory(
  ${CMAKE_CURRENT_SOURCE_DIR}/../../include/Middleend 
  ${CMAKE_BINARY_DIR}/include/Middleend
)

llvm_map_components_to_libnames(Support Core OrcJIT JITLink native 
                                IRReader)

target_link_libraries(middleend
  PRIVATE utils
  PUBLIC MLIRIR
  PRIVATE 
  ${TORCH_MLIR_LIBS}
  MLIRSparseTensorDialect

  MLIRAffineDialect
  MLIRArithDialect
  MLIRArithTransforms
  MLIRBufferizationTransforms
  MLIRBufferizationPipelines
  MLIRBufferizationDialect
  MLIRControlFlowTransforms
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
  MLIRCastInterfaces
  MLIRCallInterfaces
  MLIRParser
  MLIRSupport
)

add_executable(middleend-tool main.cpp)

add_dependencies(middleend NPUOpsIncGen)

target_link_libraries(middleend-tool PRIVATE middleend)