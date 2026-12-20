cmake_minimum_required(VERSION 3.16)
project(su2_lattice_gauge_theory LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(SU2_ENABLE_NATIVE "Enable -march=native for Release builds" OFF)
option(SU2_ENABLE_SANITIZERS "Enable Address/UndefinedBehavior sanitizers" OFF)

find_package(OpenMP REQUIRED)

add_library(su2_headers INTERFACE)
target_include_directories(su2_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(su2_headers INTERFACE OpenMP::OpenMP_CXX)
target_compile_options(su2_headers INTERFACE
    -Wall -Wextra -Wpedantic
    $<$<AND:$<BOOL:${SU2_ENABLE_NATIVE}>,$<CONFIG:Release>>:-march=native>
    $<$<BOOL:${SU2_ENABLE_SANITIZERS}>:-fsanitize=address,undefined -fno-omit-frame-pointer>
)
target_link_options(su2_headers INTERFACE
    $<$<BOOL:${SU2_ENABLE_SANITIZERS}>:-fsanitize=address,undefined>
)

add_executable(su2_sim src/main.cpp)
target_link_libraries(su2_sim PRIVATE su2_headers)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_physics tests/test_physics.cpp)
    target_link_libraries(test_physics PRIVATE su2_headers)
    add_test(NAME physics_invariants COMMAND test_physics)

    add_executable(test_statistics tests/test_statistics.cpp)
    target_link_libraries(test_statistics PRIVATE su2_headers)
    add_test(NAME statistics_estimators COMMAND test_statistics)

    add_executable(test_rng tests/test_rng.cpp)
    target_link_libraries(test_rng PRIVATE su2_headers)
    add_test(NAME rng_streams COMMAND test_rng)

    add_executable(test_hpc_soa tests/test_hpc_soa.cpp)
    target_link_libraries(test_hpc_soa PRIVATE su2_headers)
    add_test(NAME hpc_soa_layout COMMAND test_hpc_soa)
endif()
