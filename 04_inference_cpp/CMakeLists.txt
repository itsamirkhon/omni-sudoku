cmake_minimum_required(VERSION 3.20)
project(sudoku_diffusion_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(SDIF_ENABLE_OPENMP "Enable OpenMP parallel GEMM" ON)
option(SDIF_MARCH_NATIVE "Enable -march=native in Release builds" ON)

if(SDIF_ENABLE_OPENMP)
    find_package(OpenMP)
endif()

add_library(sdif_core STATIC
    core/ops.cpp
    model/sdif_loader.cpp
    model/sudoku_dit.cpp
    diffusion/rules.cpp
    diffusion/samplers.cpp
)

target_include_directories(sdif_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

target_compile_options(sdif_core PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    $<$<CONFIG:Release>:-O3>
)

if(SDIF_MARCH_NATIVE)
    target_compile_options(sdif_core PRIVATE $<$<CONFIG:Release>:-march=native>)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(sdif_core PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(sdif_core PUBLIC SDIF_HAS_OPENMP=1)
else()
    target_compile_definitions(sdif_core PUBLIC SDIF_HAS_OPENMP=0)
endif()

add_executable(sudoku-cli cli/cli_main.cpp)
target_link_libraries(sudoku-cli PRIVATE sdif_core)
target_compile_options(sudoku-cli PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)

add_executable(sudoku-server server/server_main.cpp)
target_link_libraries(sudoku-server PRIVATE sdif_core)
target_compile_options(sudoku-server PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)

enable_testing()

add_executable(sdif_tests tests/test_main.cpp)
target_link_libraries(sdif_tests PRIVATE sdif_core)
target_compile_options(sdif_tests PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
target_compile_definitions(sdif_tests PRIVATE
    SDIF_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/.."
)

add_test(NAME sdif_unit_and_parity_tests COMMAND sdif_tests)
