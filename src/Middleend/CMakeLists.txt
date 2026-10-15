set (SOURCES
  Dialects/Registry.cpp
  Dialects/NPUDialect.cpp
)

add_library(middleend STATIC ${SOURCES})

find_package(LLVM REQUIRED CONFIG)
find_package(MLIR REQUIRED CONFIG)

message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-rtti -fno-exceptions")

list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}" "${MLIR_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)

target_include_directories(middleend PUBLIC
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_BINARY_DIR}/include
  ${MLIR_INCLUDE_DIRS}
  ${LLVM_INCLUDE_DIRS}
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
  MLIRAffineDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRCastInterfaces
  MLIRCallInterfaces
  MLIRIR
  MLIRParser
  MLIRSupport
)

add_executable(middleend-tool main.cpp)

add_dependencies(middleend-tool NPUOpsIncGen)

target_link_libraries(middleend-tool PRIVATE middleend)