cmake_minimum_required(VERSION 3.16)
project(emunpu_plugin C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(emunpu_plugin SHARED emunpu_plugin.c)
target_include_directories(emunpu_plugin PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../emunpu-sim/include
)
target_link_directories(emunpu_plugin PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../emunpu-sim/build
)
target_link_libraries(emunpu_plugin PRIVATE emunpu)
set_target_properties(emunpu_plugin PROPERTIES
  BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/../emunpu-sim/build"
)