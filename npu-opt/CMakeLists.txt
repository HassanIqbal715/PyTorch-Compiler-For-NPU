cmake_minimum_required(VERSION 3.14)
project(NpuOptMvp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

find_package(Threads REQUIRED)
find_package(LLVM REQUIRED CONFIG)
find_package(MLIR REQUIRED CONFIG)
find_package(IREECompiler REQUIRED CONFIG)

get_target_property(IREE_INCLUDE_DIRS iree_compiler_defs INTERFACE_INCLUDE_DIRECTORIES)

add_subdirectory(compiler)