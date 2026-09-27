add_library(utils STATIC
  File/File.cpp
)

target_include_directories(utils PUBLIC
  ${PROJECT_SOURCE_DIR}/include
)

target_include_directories(utils PRIVATE
  ${LLVM_INCLUDE_DIRS}
  ${MLIR_INCLUDE_DIRS}
)

target_link_libraries(utils PRIVATE
  LLVMSupport
  MLIRParser
  MLIRIR
)