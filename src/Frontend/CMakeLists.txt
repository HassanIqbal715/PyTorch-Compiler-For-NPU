add_library(frontend STATIC frontend.cpp)

add_executable(frontend-tool main.cpp)add_definitions(${LLVM_DEFINITIONS})

add_library(frontend STATIC
  frontend.cpp
)

target_compile_options(frontend PRIVATE -fno-rtti -fno-exceptions)

target_compile_definitions(frontend PRIVATE
  TORCH_MLIR_FRONTEND_SCRIPT="${PROJECT_SOURCE_DIR}/python/TorchMLIR/torch.py"
)

target_include_directories(frontend
  PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${LLVM_INCLUDE_DIRS}
    ${MLIR_INCLUDE_DIRS}
)

target_link_libraries(frontend
  PUBLIC
    MLIRIR
  PRIVATE
    utils
    MLIRParser
    LLVMSupport
)

add_executable(frontend-tool
  main.cpp
)

target_compile_options(frontend-tool PRIVATE -fno-rtti -fno-exceptions)

target_link_libraries(frontend-tool
  PRIVATE
    frontend
    middleend
    utils
    MLIRIR
    MLIRParser
    LLVMSupport
)