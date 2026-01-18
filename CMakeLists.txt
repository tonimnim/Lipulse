cmake_minimum_required(VERSION 3.20)
project(Lipulse
    VERSION 0.1.0
    DESCRIPTION "Real-Time Risk & Compliance Engine for Financial Infrastructure"
    LANGUAGES CXX
)

# C++20 for modern features (concepts, ranges, coroutines)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Compiler-specific flags
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # Base optimization flags
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
    set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -DDEBUG")

    # AVX-512 SIMD support (for Intel processors with AVX-512)
    # Fallback to AVX2 if AVX-512 not available
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mavx512f" COMPILER_SUPPORTS_AVX512F)
    check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)

    # Note: AVX-512 disabled by default - most consumer CPUs don't support it
    # Uncomment the block below if you have an AVX-512 capable CPU
    # if(COMPILER_SUPPORTS_AVX512F)
    #     message(STATUS "AVX-512 support enabled")
    #     add_compile_options(-mavx512f -mavx512dq -mavx512bw -mavx512vl)
    #     add_compile_definitions(LIPULSE_AVX512=1)
    # elseif
    if(COMPILER_SUPPORTS_AVX2)
        message(STATUS "AVX2 support enabled (AVX-512 not available)")
        add_compile_options(-mavx2 -mfma)
        add_compile_definitions(LIPULSE_AVX2=1)
    endif()

    # Additional performance flags
    # Note: -march=native removed to avoid illegal instruction errors
    # on CPUs without full AVX-512 support
    add_compile_options(
        -mtune=generic         # Generic tuning for portability
        -funroll-loops         # Unroll loops for performance
        -ftree-vectorize       # Auto-vectorization
    )

    # Warning flags for development
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        add_compile_options(-Wall -Wextra -Wpedantic -Werror)
    endif()

elseif(MSVC)
    # MSVC flags
    set(CMAKE_CXX_FLAGS_RELEASE "/O2 /DNDEBUG")
    add_compile_options(/arch:AVX512 /fp:fast)
    add_compile_definitions(LIPULSE_AVX512=1)
endif()

# Threading support
find_package(Threads REQUIRED)

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/include)

# Source files
set(LIPULSE_SOURCES
    src/core/transaction.cpp
    src/core/circular_buffer.cpp
    src/core/portfolio.cpp
    src/simd/simd_operations.cpp
    src/engine/risk_engine.cpp
    src/engine/var_calculator.cpp
    src/engine/exposure_tracker.cpp
    src/io/data_ingestor.cpp
)

# Main library
add_library(lipulse_core STATIC ${LIPULSE_SOURCES})
target_link_libraries(lipulse_core PRIVATE Threads::Threads)

# Main executable
add_executable(lipulse src/main.cpp)
target_link_libraries(lipulse PRIVATE lipulse_core Threads::Threads)

# Benchmark executable
add_executable(lipulse_bench benchmarks/benchmark_main.cpp)
target_link_libraries(lipulse_bench PRIVATE lipulse_core Threads::Threads)

# Enable testing
enable_testing()

# Test executable
add_executable(lipulse_tests tests/test_main.cpp)
target_link_libraries(lipulse_tests PRIVATE lipulse_core Threads::Threads)
add_test(NAME LipulseTests COMMAND lipulse_tests)

# Print configuration summary
message(STATUS "")
message(STATUS "========================================")
message(STATUS "  Lipulse Configuration Summary")
message(STATUS "========================================")
message(STATUS "  Version:      ${PROJECT_VERSION}")
message(STATUS "  Build Type:   ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "  Compiler:     ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "========================================")
message(STATUS "")
