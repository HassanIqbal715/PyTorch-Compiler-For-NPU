cmake_minimum_required(VERSION 3.14)
project(PyTorchCompilerForNPU)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include_directories(include)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

find_package(LLVM REQUIRED CONFIG)
find_package(MLIR REQUIRED CONFIG)

add_subdirectory(src/Utils)
add_subdirectory(src/Frontend)
add_subdirectory(src/Middleend)

add_executable(compiler src/main.cpp)

target_link_libraries(compiler PRIVATE frontend middleend utils)

target_include_directories(compiler PRIVATE ${CMAKE_BINARY_DIR}/include
  ${CMAKE_CURRENT_BINARY_DIR})
