#pragma once

#include <cstdint>
#include <chrono>
#include <array>
#include <atomic>

namespace lipulse {

// High-precision timestamp using nanoseconds
using Timestamp = std::chrono::time_point<std::chrono::high_resolution_clock>;
using Nanoseconds = std::chrono::nanoseconds;

// Fixed-point decimal for precise financial calculations (avoids floating-point errors)
// Stores value * 10^8 (8 decimal places)
struct FixedDecimal {
    int64_t raw_value;

    static constexpr int64_t SCALE = 100'000'000LL;  // 10^8

    constexpr FixedDecimal() : raw_value(0) {}
    constexpr explicit FixedDecimal(int64_t raw) : raw_value(raw) {}

    static FixedDecimal from_double(double val) {
        return FixedDecimal(static_cast<int64_t>(val * SCALE));
    }

    double to_double() const {
        return static_cast<double>(raw_value) / SCALE;
    }

    FixedDecimal operator+(const FixedDecimal& other) const {
        return FixedDecimal(raw_value + other.raw_value);
    }

    FixedDecimal operator-(const FixedDecimal& other) const {
        return FixedDecimal(raw_value - other.raw_value);
    }

    FixedDecimal operator*(const FixedDecimal& other) const {
        // Careful: need to divide by SCALE to maintain precision
        return FixedDecimal((raw_value * other.raw_value) / SCALE);
    }

    bool operator<(const FixedDecimal& other) const {
        return raw_value < other.raw_value;
    }

    bool operator>(const FixedDecimal& other) const {
        return raw_value > other.raw_value;
    }
};

// Client/Account identifier
using ClientId = uint64_t;
using PortfolioId = uint32_t;
using InstrumentId = uint32_t;

// Transaction types for the firehose
enum class TransactionType : uint8_t {
    BUY         = 0x01,
    SELL        = 0x02,
    TRANSFER_IN = 0x03,
    TRANSFER_OUT= 0x04,
    DIVIDEND    = 0x05,
    FEE         = 0x06
};

// Risk alert levels
enum class RiskLevel : uint8_t {
    NORMAL   = 0,
    ELEVATED = 1,
    HIGH     = 2,
    CRITICAL = 3,
    KILL     = 4   // Immediate kill switch
};

// Cache-line aligned for lock-free operations (64 bytes on x86)
constexpr size_t CACHE_LINE_SIZE = 64;

// SIMD alignment for AVX-512 (512 bits = 64 bytes)
constexpr size_t AVX512_ALIGNMENT = 64;

// Number of portfolios processed in parallel with AVX-512
#ifdef LIPULSE_AVX512
constexpr size_t SIMD_WIDTH = 8;  // 8 doubles in 512-bit register
#elif defined(LIPULSE_AVX2)
constexpr size_t SIMD_WIDTH = 4;  // 4 doubles in 256-bit register
#else
constexpr size_t SIMD_WIDTH = 1;  // Scalar fallback
#endif

}  // namespace lipulse
