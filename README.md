<div align="center">

```
  _     _             _
 | |   (_)_ __  _   _| |___  ___
 | |   | | '_ \| | | | / __|/ _ \
 | |___| | |_) | |_| | \__ \  __/
 |_____|_| .__/ \__,_|_|___/\___|
         |_|
```

# Lipulse

### Real-Time Risk & Compliance Engine

[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.cppreference.com/w/cpp/20)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-lightgrey.svg)]()

*High-performance financial infrastructure for the modern trading floor*

---

</div>

A high-performance, real-time risk and compliance engine for financial infrastructure.

## Overview

Lipulse is designed to process millions of transactions per second for fraud detection, VaR compliance, and real-time exposure analysis. Built with SIMD acceleration and lock-free data structures, it delivers sub-microsecond latency for pre-trade risk checks.

## Why Lipulse?

| Challenge | Lipulse Solution |
|-----------|------------------|
| Trades need approval in microseconds | Sub-μs risk checks with SIMD acceleration |
| Millions of transactions per second | Lock-free queues, zero-copy parsing |
| Complex VaR calculations | AVX2 vectorized batch processing |
| Real-time exposure monitoring | Concurrent data structures, O(1) updates |
| Regulatory compliance | Multi-level alerts with audit trail |

## Features

- **SIMD-Accelerated VaR** - AVX2 vectorized calculations for 16 portfolios in parallel
- **Lock-Free Queues** - MPMC bounded queue for high-throughput transaction ingestion
- **Real-Time Exposure Tracking** - Per-client and per-portfolio monitoring
- **Multi-Level Alerts** - WARNING → CRITICAL → EMERGENCY with automatic kill switch
- **Sliding Window Statistics** - O(1) mean, variance, min/max updates
- **Thread Pool** - Work-stealing scheduler for parallel processing

## Risk Metrics

| Metric | Description |
|--------|-------------|
| **VaR (Value at Risk)** | Maximum potential loss at a confidence level (95%, 99%) |
| **CVaR (Expected Shortfall)** | Average loss beyond VaR - measures tail risk |
| **Stressed VaR** | VaR under stressed market conditions (2.5x volatility) |
| **Concentration Risk** | Percentage of exposure in a single instrument |

## Architecture

```
Transactions ──► Data Ingestor ──► Risk Engine ──► Approved/Rejected
                      │                 │
                      │           ┌─────┴─────┐
                      │           │           │
                 MPMC Queue    VaR Calc   Exposure Tracker
                (lock-free)    (SIMD)      (concurrent)
                                  │
                            Alert System
                                  │
                            Kill Switch
```

## Building

### Requirements

- C++20 compiler (GCC 11+, Clang 13+, MSVC 2022)
- CMake 3.16+
- CPU with AVX2 support

### Build Instructions

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build .
```

### Running Tests

```bash
./lipulse_tests
```

### Running Benchmarks

```bash
./lipulse_bench
```

## Usage Example

```cpp
#include "lipulse/risk_engine.hpp"
#include "lipulse/risk_metrics.hpp"

using namespace lipulse;

// Configure risk limits
RiskLimits limits;
limits.max_single_trade_value = 1'000'000.0;    // $1M per trade
limits.max_client_exposure = 100'000'000.0;      // $100M per client
limits.var_99_limit_percent = 5.0;               // 5% VaR limit

// Create risk engine
RiskEngine engine(limits);

// Set up alerts
engine.set_alert_callback([](ClientId client, PortfolioId portfolio,
                             RiskLevel level, const char* reason) {
    std::cout << "ALERT: Client " << client << " - " << reason << "\n";
});

// Process a transaction
Transaction txn;
txn.client_id = 12345;
txn.portfolio_id = 1;
txn.type = TransactionType::BUY;
txn.quantity = 1000;
txn.price_raw = FixedDecimal::from_double(150.25).raw_value;

auto result = engine.check_transaction(txn);
if (result.approved) {
    // Execute trade
} else {
    // Reject with reason
    std::cout << "Rejected: " << result.reason << "\n";
}
```

## VaR Calculation Example

```cpp
#include "lipulse/risk_metrics.hpp"

using namespace lipulse;

// Parametric VaR
double var = EnhancedVarCalculator::parametric_var(
    1'000'000.0,  // $1M portfolio
    0.20,         // 20% annual volatility
    EnhancedVarCalculator::Z_99,  // 99% confidence
    1.0           // 1-day horizon
);
// Result: ~$29,300

// CVaR (Expected Shortfall)
double cvar = EnhancedVarCalculator::parametric_cvar(
    1'000'000.0, 0.20, 0.99, 1.0
);
// Result: ~$33,700 (always >= VaR)

// Comprehensive analysis
auto result = EnhancedVarCalculator::comprehensive_var_analysis(
    1'000'000.0, 0.20, 0.99, 1.0, 2.5
);
// Returns: var, cvar, stressed_var in one call
```

## Project Structure

```
Lipulse/
├── include/lipulse/
│   ├── types.hpp              # Core types (FixedDecimal, Timestamp)
│   ├── transaction.hpp        # Zero-copy transaction structure
│   ├── circular_buffer.hpp    # Lock-free circular buffer
│   ├── time_window.hpp        # Time-based sliding windows
│   ├── thread_pool.hpp        # Work-stealing thread pool
│   ├── concurrent.hpp         # MPMC queue, concurrent map
│   ├── simd_operations.hpp    # AVX2 vectorized operations
│   ├── risk_engine.hpp        # Main risk engine
│   └── risk_metrics.hpp       # VaR, CVaR, exposure tracking
├── src/
│   ├── core/                  # Core implementations
│   ├── engine/                # Risk engine, VaR calculator
│   ├── simd/                  # SIMD operations
│   └── main.cpp
├── tests/
│   └── test_main.cpp          # 52 unit tests
├── benchmarks/
│   └── benchmark_main.cpp     # Performance benchmarks
└── CMakeLists.txt
```

## Performance

| Operation | Throughput |
|-----------|------------|
| Transaction risk check | < 1 μs |
| Batch VaR (16 portfolios) | ~100 ns |
| SIMD sum (64 doubles) | ~8x faster than scalar |
| Sliding window update | O(1) |

## Target Applications

- **Investment Banks** - Pre-trade risk validation
- **Hedge Funds** - Real-time portfolio monitoring
- **Crypto Exchanges** - Exposure limits and margin calls
- **Market Makers** - Position concentration alerts
- **FinTech Platforms** - Compliance automation

## License

MIT License

---

<div align="center">

**Lipulse** — *Where microseconds matter*

Built for speed. Designed for scale. Ready for production.

</div>
