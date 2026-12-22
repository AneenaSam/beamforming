cmake_minimum_required(VERSION 3.20)
project(SyclCylindricalUCA VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4 /permissive-)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -O3)
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

option(BEAMFORMING_ENABLE_SYCL "Build SYCL CPU/GPU implementations" OFF)
option(BEAMFORMING_USE_ADAPTIVECPP "Use AdaptiveCpp compiler wrapper" OFF)

set(SYCL_UCA_SOURCES
    src/common/configuration.cpp
    src/common/device_manager.cpp
    src/array/sensor_array.cpp
    src/signal/signal_generator.cpp
    src/beamforming/covariance.cpp
    src/beamforming/bartlett.cpp
    src/beamforming/mvdr.cpp
    src/beamforming/music.cpp
    src/cpu/cpu_pipeline.cpp
    src/gpu/gpu_pipeline.cpp
    src/gpu/gpu_memory.cpp
    src/benchmark/benchmark.cpp
)

add_executable(sycl_uca src/main.cpp ${SYCL_UCA_SOURCES})

if(BEAMFORMING_ENABLE_SYCL)
    target_compile_definitions(sycl_uca PRIVATE BEAMFORMING_ENABLE_SYCL)
    if(BEAMFORMING_USE_ADAPTIVECPP)
        if(NOT CMAKE_CXX_COMPILER MATCHES "acpp(\\.exe)?$")
            find_package(AdaptiveCpp REQUIRED)
            add_sycl_to_target(TARGET sycl_uca)
        endif()
    else()
        target_compile_options(sycl_uca PRIVATE -fsycl)
        target_link_options(sycl_uca PRIVATE -fsycl)
    endif()
endif()

add_executable(test_geometry
    tests/test_geometry.cpp
    src/common/configuration.cpp
    src/array/sensor_array.cpp
)

add_executable(test_beamformers
    tests/test_beamformers.cpp
    src/common/configuration.cpp
    src/array/sensor_array.cpp
    src/signal/signal_generator.cpp
    src/beamforming/covariance.cpp
    src/beamforming/bartlett.cpp
    src/beamforming/mvdr.cpp
    src/beamforming/music.cpp
)

enable_testing()
add_test(NAME test_geometry COMMAND test_geometry)
add_test(NAME test_beamformers COMMAND test_beamformers)

file(MAKE_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/data)
file(MAKE_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/results)
