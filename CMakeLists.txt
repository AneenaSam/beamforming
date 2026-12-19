cmake_minimum_required(VERSION 3.20)
project(CircularArrayBeamforming VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler optimization and warnings
if(MSVC)
    add_compile_options(/W4 /permissive-)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -O3)
endif()

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Core Signal Processing Sources
set(BEAMFORMING_SOURCES
    src/circular_array.cpp
    src/signal_generator.cpp
    src/steering_vector.cpp
    src/covariance.cpp
    src/bartlett.cpp
    src/mvdr.cpp
)

option(BEAMFORMING_ENABLE_SYCL "Run signal generation, covariance, and beamforming kernels with SYCL" OFF)
option(BEAMFORMING_USE_ADAPTIVECPP "Use AdaptiveCpp instead of a -fsycl compiler flag" OFF)
if(BEAMFORMING_ENABLE_SYCL)
    list(APPEND BEAMFORMING_SOURCES
        src/sycl_delay.cpp
        src/sycl_processing.cpp
        src/sycl_mvdr.cpp
    )
endif()
if(BEAMFORMING_ENABLE_SYCL AND BEAMFORMING_USE_ADAPTIVECPP)
    find_package(AdaptiveCpp REQUIRED)
endif()

# Main Executable
add_executable(beamforming_app
    src/main.cpp
    ${BEAMFORMING_SOURCES}
)

function(configure_sycl_target target_name)
    target_compile_definitions(${target_name} PRIVATE BEAMFORMING_ENABLE_SYCL)
    if(BEAMFORMING_USE_ADAPTIVECPP)
        add_sycl_to_target(TARGET ${target_name})
    else()
        target_compile_options(${target_name} PRIVATE -fsycl)
        target_link_options(${target_name} PRIVATE -fsycl)
    endif()
endfunction()

if(BEAMFORMING_ENABLE_SYCL)
    configure_sycl_target(beamforming_app)
endif()

# Geometry Unit Test
add_executable(test_geometry
    tests/test_geometry.cpp
    src/circular_array.cpp
)

# Beamformer unit tests
add_executable(test_beamformers
    tests/test_beamformers.cpp
    src/circular_array.cpp
    src/steering_vector.cpp
    src/covariance.cpp
    src/bartlett.cpp
    src/mvdr.cpp
)
if(BEAMFORMING_ENABLE_SYCL)
    target_sources(test_beamformers PRIVATE
        src/sycl_processing.cpp
        src/sycl_mvdr.cpp
    )
    configure_sycl_target(test_beamformers)
endif()

# Output data directory
file(MAKE_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/data)
