#include "lipulse/simd_operations.hpp"
#include "lipulse/risk_engine.hpp"
#include "lipulse/circular_buffer.hpp"

#include <iostream>
#include <iomanip>
#include <chrono>
#include <vector>
#include <random>
#include <cmath>

using namespace lipulse;

// Benchmark utilities
class Benchmark {
public:
    using Clock = std::chrono::high_resolution_clock;

    static void run(const char* name, size_t iterations, std::function<void()> fn) {
        // Warmup
        for (size_t i = 0; i < 100; ++i) {
            fn();
        }

        // Timed run
        auto start = Clock::now();
        for (size_t i = 0; i < iterations; ++i) {
            fn();
        }
        auto end = Clock::now();

        auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start);
        double ns_per_op = static_cast<double>(duration.count()) / iterations;

        std::cout << std::setw(40) << std::left << name
                  << std::setw(15) << std::right << std::fixed << std::setprecision(2)
                  << ns_per_op << " ns/op"
                  << std::setw(15) << std::right
                  << (1'000'000'000.0 / ns_per_op) << " ops/sec"
                  << std::endl;
    }
};

// Benchmark SIMD VaR calculation
void benchmark_simd_var() {
    std::cout << "\n=== SIMD VaR Benchmark ===" << std::endl;

    constexpr size_t NUM_PORTFOLIOS = 10000;

    // Allocate aligned buffers
    std::vector<double> values(NUM_PORTFOLIOS);
    std::vector<double> volatilities(NUM_PORTFOLIOS);
    std::vector<double> var_out(NUM_PORTFOLIOS);

    // Initialize with random data
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> value_dist(100000.0, 10000000.0);
    std::uniform_real_distribution<double> vol_dist(0.1, 0.5);

    for (size_t i = 0; i < NUM_PORTFOLIOS; ++i) {
        values[i] = value_dist(gen);
        volatilities[i] = vol_dist(gen);
    }

    constexpr double CONFIDENCE_Z = 2.33;
    constexpr double TIME_HORIZON = 1.0 / 252.0;

    Benchmark::run("SIMD batch VaR (10K portfolios)", 1000, [&]() {
        simd::batch_calculate_var(
            values.data(),
            volatilities.data(),
            NUM_PORTFOLIOS,
            CONFIDENCE_Z,
            TIME_HORIZON,
            var_out.data()
        );
    });

    // Scalar comparison
    Benchmark::run("Scalar VaR (10K portfolios)", 1000, [&]() {
        for (size_t i = 0; i < NUM_PORTFOLIOS; ++i) {
            var_out[i] = values[i] * volatilities[i] * CONFIDENCE_Z * std::sqrt(TIME_HORIZON);
        }
    });
}

// Benchmark sum operations
void benchmark_simd_sum() {
    std::cout << "\n=== SIMD Sum Benchmark ===" << std::endl;

    constexpr size_t SIZE = 100000;
    std::vector<double> data(SIZE);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dist(0.0, 1000.0);

    for (size_t i = 0; i < SIZE; ++i) {
        data[i] = dist(gen);
    }

    volatile double result = 0;  // Prevent optimization

    Benchmark::run("SIMD batch sum (100K elements)", 1000, [&]() {
        result = simd::batch_sum(data.data(), SIZE);
    });

    Benchmark::run("Scalar sum (100K elements)", 1000, [&]() {
        double sum = 0;
        for (size_t i = 0; i < SIZE; ++i) {
            sum += data[i];
        }
        result = sum;
    });
}

// Benchmark circular buffer
void benchmark_circular_buffer() {
    std::cout << "\n=== Circular Buffer Benchmark ===" << std::endl;

    CircularBuffer<double, 10000> buffer;

    Benchmark::run("CircularBuffer push", 100000, [&]() {
        buffer.push_evict(42.0);
    });

    SlidingWindowStats<1000> window;

    Benchmark::run("SlidingWindow add + stats", 100000, [&]() {
        window.add(42.0);
        volatile double m = window.mean();
        volatile double s = window.std_dev();
        (void)m; (void)s;
    });
}

// Benchmark risk engine throughput
void benchmark_risk_engine() {
    std::cout << "\n=== Risk Engine Throughput Benchmark ===" << std::endl;

    RiskLimits limits;
    limits.max_single_trade_value = 10'000'000.0;
    limits.max_portfolio_exposure = 100'000'000.0;
    limits.max_client_exposure = 1'000'000'000.0;
    limits.max_trades_per_second = 1'000'000;

    RiskEngine engine(limits);
    engine.start();

    // Generate transactions
    std::vector<Transaction> transactions;
    transactions.reserve(10000);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<uint64_t> client_dist(1, 100);
    std::uniform_int_distribution<uint32_t> portfolio_dist(1, 1000);

    for (size_t i = 0; i < 10000; ++i) {
        Transaction txn{};
        txn.sequence_number = i;
        txn.timestamp = std::chrono::high_resolution_clock::now();
        txn.client_id = client_dist(gen);
        txn.portfolio_id = portfolio_dist(gen);
        txn.instrument_id = 1;
        txn.type = TransactionType::BUY;
        txn.quantity = 100;
        txn.price_raw = FixedDecimal::from_double(100.0).raw_value;
        txn.notional_raw = 100 * txn.price_raw / FixedDecimal::SCALE;
        transactions.push_back(txn);
    }

    size_t idx = 0;
    Benchmark::run("Risk check (10K transactions)", 1000, [&]() {
        auto result = engine.check_transaction(transactions[idx++ % 10000]);
        (void)result;
    });

    engine.stop();

    std::cout << "\n  Average latency: " << engine.get_avg_latency_ns() << " ns" << std::endl;
}

int main() {
    std::cout << R"(
  _     _             _
 | |   (_)_ __  _   _| |___  ___
 | |   | | '_ \| | | | / __|/ _ \
 | |___| | |_) | |_| | \__ \  __/
 |_____|_| .__/ \__,_|_|___/\___|
         |_|

 Benchmark Suite v0.1.0
 ==========================================
)" << std::endl;

    std::cout << " SIMD Capability: " << simd::get_simd_info() << std::endl;

    benchmark_simd_var();
    benchmark_simd_sum();
    benchmark_circular_buffer();
    benchmark_risk_engine();

    std::cout << "\n Benchmark complete.\n" << std::endl;

    return 0;
}
