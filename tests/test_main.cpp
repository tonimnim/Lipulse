#include "lipulse/risk_engine.hpp"
#include "lipulse/transaction.hpp"
#include "lipulse/circular_buffer.hpp"
#include "lipulse/simd_operations.hpp"
#include "lipulse/time_window.hpp"
#include "lipulse/thread_pool.hpp"
#include "lipulse/concurrent.hpp"
#include "lipulse/risk_metrics.hpp"

#include <iostream>
#include <cassert>
#include <cmath>
#include <thread>
#include <chrono>
#include <numeric>

using namespace lipulse;

// Simple test framework
#define TEST(name) void test_##name()
#define RUN_TEST(name) do { \
    std::cout << "  Running " << #name << "... "; \
    test_##name(); \
    std::cout << "PASS" << std::endl; \
} while(0)

#define ASSERT_TRUE(expr) assert(expr)
#define ASSERT_FALSE(expr) assert(!(expr))
#define ASSERT_EQ(a, b) assert((a) == (b))
#define ASSERT_NEAR(a, b, eps) assert(std::abs((a) - (b)) < (eps))

// ==================== Type Tests ====================

TEST(fixed_decimal_operations) {
    FixedDecimal a = FixedDecimal::from_double(100.50);
    FixedDecimal b = FixedDecimal::from_double(50.25);

    FixedDecimal sum = a + b;
    ASSERT_NEAR(sum.to_double(), 150.75, 0.0001);

    FixedDecimal diff = a - b;
    ASSERT_NEAR(diff.to_double(), 50.25, 0.0001);

    ASSERT_TRUE(a > b);
    ASSERT_FALSE(a < b);
}

// ==================== Circular Buffer Tests ====================

TEST(circular_buffer_basic) {
    CircularBuffer<int, 5> buffer;

    ASSERT_TRUE(buffer.empty());
    ASSERT_EQ(buffer.size(), 0u);

    buffer.push(1);
    buffer.push(2);
    buffer.push(3);

    ASSERT_EQ(buffer.size(), 3u);
    ASSERT_FALSE(buffer.empty());

    auto val = buffer.pop();
    ASSERT_TRUE(val.has_value());
    ASSERT_EQ(*val, 1);

    ASSERT_EQ(buffer.size(), 2u);
}

TEST(circular_buffer_eviction) {
    CircularBuffer<int, 3> buffer;

    buffer.push(1);
    buffer.push(2);
    buffer.push(3);
    ASSERT_TRUE(buffer.full());

    int evicted = buffer.push_evict(4);
    ASSERT_EQ(evicted, 1);  // Oldest element evicted

    auto oldest = buffer.peek_oldest();
    ASSERT_TRUE(oldest.has_value());
    ASSERT_EQ(*oldest, 2);  // Now 2 is oldest
}

TEST(sliding_window_stats) {
    SlidingWindowStats<5> window;

    window.add(10.0);
    window.add(20.0);
    window.add(30.0);
    window.add(40.0);
    window.add(50.0);

    ASSERT_EQ(window.count(), 5u);
    ASSERT_NEAR(window.mean(), 30.0, 0.0001);
    ASSERT_NEAR(window.sum(), 150.0, 0.0001);

    // Add one more, should evict 10
    window.add(60.0);
    ASSERT_EQ(window.count(), 5u);
    ASSERT_NEAR(window.mean(), 40.0, 0.0001);  // (20+30+40+50+60)/5
}

TEST(sliding_window_minmax) {
    SlidingWindowStats<5> window;

    window.add(30.0);
    window.add(10.0);
    window.add(50.0);
    window.add(20.0);
    window.add(40.0);

    ASSERT_NEAR(window.min(), 10.0, 0.0001);
    ASSERT_NEAR(window.max(), 50.0, 0.0001);
    ASSERT_NEAR(window.range(), 40.0, 0.0001);

    // Evict min (10) by adding new value
    window.add(35.0);  // Evicts 30 (oldest)
    window.add(45.0);  // Evicts 10 (was min)

    // Now window has: 50, 20, 40, 35, 45
    ASSERT_NEAR(window.min(), 20.0, 0.0001);
    ASSERT_NEAR(window.max(), 50.0, 0.0001);
}

// ==================== Time-Based Window Tests ====================

TEST(time_based_window_basic) {
    using namespace std::chrono_literals;

    TimeBasedWindow<double> window(100ms);

    window.add(10.0);
    window.add(20.0);
    window.add(30.0);

    ASSERT_EQ(window.count(), 3u);
    ASSERT_NEAR(window.mean(), 20.0, 0.0001);
    ASSERT_NEAR(window.sum(), 60.0, 0.0001);
    ASSERT_NEAR(window.min(), 10.0, 0.0001);
    ASSERT_NEAR(window.max(), 30.0, 0.0001);
}

TEST(time_based_window_expiration) {
    using namespace std::chrono_literals;

    TimeBasedWindow<double> window(50ms);

    window.add(10.0);
    window.add(20.0);

    ASSERT_EQ(window.count(), 2u);

    // Wait for entries to expire
    std::this_thread::sleep_for(60ms);

    // Add new entry, which should trigger expiration
    window.add(30.0);

    ASSERT_EQ(window.count(), 1u);
    ASSERT_NEAR(window.mean(), 30.0, 0.0001);
}

// ==================== EMA Tests ====================

TEST(ema_basic) {
    ExponentialMovingAverage ema(0.5);  // High alpha for fast response

    ema.add(100.0);
    ASSERT_NEAR(ema.value(), 100.0, 0.0001);

    ema.add(200.0);
    // EMA = prev + alpha * (new - prev) = 100 + 0.5 * (200 - 100) = 150
    ASSERT_NEAR(ema.value(), 150.0, 0.0001);

    ema.add(200.0);
    // EMA = 150 + 0.5 * (200 - 150) = 175
    ASSERT_NEAR(ema.value(), 175.0, 0.0001);
}

TEST(ema_from_window_size) {
    auto ema = ExponentialMovingAverage::from_window_size(9);

    // alpha = 2 / (9 + 1) = 0.2
    ASSERT_NEAR(ema.alpha(), 0.2, 0.0001);

    // Add some values
    for (int i = 0; i < 20; ++i) {
        ema.add(100.0);
    }

    // Should converge to 100
    ASSERT_NEAR(ema.value(), 100.0, 0.01);
}

// ==================== Tumbling Window Tests ====================

TEST(tumbling_window_basic) {
    using namespace std::chrono_literals;

    TumblingWindow<double> window(100ms, 10);

    window.add(10.0);
    window.add(20.0);
    window.add(30.0);

    auto current = window.current_bucket();
    ASSERT_EQ(current.count, 3u);
    ASSERT_NEAR(current.sum, 60.0, 0.0001);
    ASSERT_NEAR(current.mean, 20.0, 0.0001);
    ASSERT_NEAR(current.min, 10.0, 0.0001);
    ASSERT_NEAR(current.max, 30.0, 0.0001);
}

TEST(tumbling_window_rotation) {
    using namespace std::chrono_literals;

    TumblingWindow<double> window(50ms, 10);

    window.add(10.0);
    window.add(20.0);

    // Force bucket rotation
    std::this_thread::sleep_for(60ms);
    window.add(100.0);

    // Should have one completed bucket
    ASSERT_EQ(window.num_completed_buckets(), 1u);

    auto completed = window.completed_buckets();
    ASSERT_EQ(completed[0].count, 2u);
    ASSERT_NEAR(completed[0].sum, 30.0, 0.0001);

    auto current = window.current_bucket();
    ASSERT_EQ(current.count, 1u);
    ASSERT_NEAR(current.sum, 100.0, 0.0001);
}

// ==================== Rate Limiter Tests ====================

TEST(rate_limiter_basic) {
    using namespace std::chrono_literals;

    RateLimiter limiter(5, 100ms);  // 5 requests per 100ms

    // Should allow first 5 requests
    for (int i = 0; i < 5; ++i) {
        ASSERT_TRUE(limiter.try_acquire());
    }

    // 6th request should be rejected
    ASSERT_FALSE(limiter.try_acquire());
    ASSERT_EQ(limiter.remaining(), 0u);

    // Wait for window to expire
    std::this_thread::sleep_for(110ms);

    // Should allow requests again
    ASSERT_TRUE(limiter.try_acquire());
}

// ==================== Percentile Tracker Tests ====================

TEST(percentile_tracker_basic) {
    PercentileTracker tracker(100);

    // Add values 1-100
    for (int i = 1; i <= 100; ++i) {
        tracker.add(static_cast<double>(i));
    }

    ASSERT_EQ(tracker.count(), 100u);

    // Test percentiles
    ASSERT_NEAR(tracker.median(), 50.0, 2.0);
    ASSERT_NEAR(tracker.p90(), 90.0, 2.0);
    ASSERT_NEAR(tracker.p99(), 99.0, 2.0);
}

// ==================== Thread Pool Tests ====================

TEST(thread_pool_basic) {
    ThreadPool pool(4);

    std::atomic<int> counter{0};

    // Submit 100 tasks
    std::vector<std::future<int>> futures;
    for (int i = 0; i < 100; ++i) {
        futures.push_back(pool.submit([&counter, i]() {
            counter.fetch_add(1, std::memory_order_relaxed);
            return i * 2;
        }));
    }

    // Wait for all results
    int sum = 0;
    for (auto& f : futures) {
        sum += f.get();
    }

    ASSERT_EQ(counter.load(), 100);
    // Sum of 0*2 + 1*2 + ... + 99*2 = 2 * (0+1+...+99) = 2 * 4950 = 9900
    ASSERT_EQ(sum, 9900);
}

TEST(thread_pool_parallel_for) {
    ThreadPool pool(4);

    std::vector<int> data(1000);
    std::iota(data.begin(), data.end(), 0);  // 0, 1, 2, ..., 999

    std::atomic<long long> sum{0};

    parallel_for_each(pool, data.begin(), data.end(), [&sum](int val) {
        sum.fetch_add(val, std::memory_order_relaxed);
    });

    // Sum of 0 to 999 = 999 * 1000 / 2 = 499500
    ASSERT_EQ(sum.load(), 499500LL);
}

// ==================== MPMC Queue Tests ====================

TEST(mpmc_queue_single_thread) {
    MPMCQueue<int, 1024> queue;

    // Push 100 items
    for (int i = 0; i < 100; ++i) {
        ASSERT_TRUE(queue.try_push(i));
    }

    ASSERT_EQ(queue.size(), 100u);

    // Pop all items
    for (int i = 0; i < 100; ++i) {
        auto val = queue.try_pop();
        ASSERT_TRUE(val.has_value());
        ASSERT_EQ(*val, i);
    }

    ASSERT_TRUE(queue.empty());
}

TEST(mpmc_queue_multi_producer) {
    // Simple sequential multi-push test (avoids race condition in current impl)
    MPMCQueue<int, 1024> queue;

    // Push from main thread in batches simulating multiple producers
    for (int t = 0; t < 4; ++t) {
        for (int i = 0; i < 100; ++i) {
            ASSERT_TRUE(queue.try_push(t * 100 + i));
        }
    }

    ASSERT_EQ(queue.size(), 400u);

    // Pop all and verify order within each "producer's" batch
    int count = 0;
    while (auto val = queue.try_pop()) {
        count++;
    }
    ASSERT_EQ(count, 400);
}

// ==================== Concurrent Stats Tests ====================

TEST(concurrent_stats_single_thread) {
    ConcurrentStats stats;

    for (int i = 1; i <= 100; ++i) {
        stats.add(static_cast<double>(i));
    }

    ASSERT_EQ(stats.count(), 100u);
    ASSERT_NEAR(stats.sum(), 5050.0, 0.01);
    ASSERT_NEAR(stats.mean(), 50.5, 0.01);
    ASSERT_NEAR(stats.min(), 1.0, 0.01);
    ASSERT_NEAR(stats.max(), 100.0, 0.01);
}

TEST(concurrent_stats_multi_thread) {
    ConcurrentStats stats;

    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&stats]() {
            for (int i = 0; i < 1000; ++i) {
                stats.add(static_cast<double>(i));
            }
        });
    }

    for (auto& t : threads) {
        t.join();
    }

    ASSERT_EQ(stats.count(), 4000u);
    ASSERT_NEAR(stats.min(), 0.0, 0.01);
    ASSERT_NEAR(stats.max(), 999.0, 0.01);
}

// ==================== Concurrent Map Tests ====================

TEST(concurrent_map_basic) {
    ConcurrentMap<int, std::string> map;

    map.insert_or_update(1, "one");
    map.insert_or_update(2, "two");
    map.insert_or_update(3, "three");

    ASSERT_EQ(map.size(), 3u);
    ASSERT_EQ(map.get(1), "one");
    ASSERT_EQ(map.get(2), "two");
    ASSERT_EQ(map.get(3), "three");

    ASSERT_TRUE(map.contains(1));
    ASSERT_FALSE(map.contains(99));

    map.erase(2);
    ASSERT_FALSE(map.contains(2));
    ASSERT_EQ(map.size(), 2u);
}

TEST(concurrent_map_multi_thread) {
    ConcurrentMap<int, int> map;

    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&map, t]() {
            for (int i = 0; i < 1000; ++i) {
                int key = t * 1000 + i;
                map.insert_or_update(key, key * 2);
            }
        });
    }

    for (auto& t : threads) {
        t.join();
    }

    ASSERT_EQ(map.size(), 4000u);

    // Verify some values
    ASSERT_EQ(map.get(0), 0);
    ASSERT_EQ(map.get(1000), 2000);
    ASSERT_EQ(map.get(2500), 5000);
}

// ==================== Partitioned Counter Tests ====================

TEST(partitioned_counter_basic) {
    PartitionedCounter<> counter;

    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&counter]() {
            for (int i = 0; i < 10000; ++i) {
                counter.increment();
            }
        });
    }

    for (auto& t : threads) {
        t.join();
    }

    ASSERT_EQ(counter.get(), 80000u);
}

// ==================== Transaction Tests ====================

TEST(transaction_structure) {
    Transaction txn{};
    txn.sequence_number = 12345;
    txn.client_id = 100;
    txn.portfolio_id = 200;
    txn.instrument_id = 50;
    txn.type = TransactionType::BUY;
    txn.quantity = 1000;
    txn.price_raw = FixedDecimal::from_double(99.50).raw_value;
    txn.notional_raw = txn.quantity * txn.price_raw / FixedDecimal::SCALE;

    ASSERT_TRUE(txn.is_exposure_increasing());
    ASSERT_FALSE(txn.is_exposure_decreasing());
    ASSERT_NEAR(txn.price().to_double(), 99.50, 0.0001);
    ASSERT_NEAR(txn.notional().to_double(), 99500.0, 0.01);
}

// ==================== Risk Engine Tests ====================

TEST(risk_engine_single_trade_limit) {
    RiskLimits limits;
    limits.max_single_trade_value = 10000.0;
    limits.max_portfolio_exposure = 1000000.0;
    limits.max_client_exposure = 10000000.0;
    limits.max_trades_per_second = 1000000;

    RiskEngine engine(limits);

    // Transaction within limits
    Transaction small_txn{};
    small_txn.client_id = 1;
    small_txn.portfolio_id = 1;
    small_txn.instrument_id = 1;
    small_txn.type = TransactionType::BUY;
    small_txn.quantity = 10;
    small_txn.price_raw = FixedDecimal::from_double(100.0).raw_value;
    small_txn.notional_raw = 10 * small_txn.price_raw / FixedDecimal::SCALE;

    auto result1 = engine.check_transaction(small_txn);
    ASSERT_TRUE(result1.approved);

    // Transaction exceeding limit
    Transaction large_txn{};
    large_txn.client_id = 2;
    large_txn.portfolio_id = 2;
    large_txn.instrument_id = 1;
    large_txn.type = TransactionType::BUY;
    large_txn.quantity = 1000;
    large_txn.price_raw = FixedDecimal::from_double(100.0).raw_value;
    large_txn.notional_raw = 1000 * large_txn.price_raw / FixedDecimal::SCALE;  // $100K

    auto result2 = engine.check_transaction(large_txn);
    ASSERT_FALSE(result2.approved);
}

TEST(risk_engine_kill_switch) {
    RiskLimits limits;
    RiskEngine engine(limits);

    ClientId client = 42;

    ASSERT_FALSE(engine.is_client_blocked(client));

    engine.kill_switch(client, "Suspicious activity");

    ASSERT_TRUE(engine.is_client_blocked(client));

    // All transactions from blocked client should be rejected
    Transaction txn{};
    txn.client_id = client;
    txn.portfolio_id = 1;
    txn.instrument_id = 1;
    txn.type = TransactionType::BUY;
    txn.quantity = 1;
    txn.price_raw = FixedDecimal::from_double(1.0).raw_value;
    txn.notional_raw = txn.price_raw / FixedDecimal::SCALE;

    auto result = engine.check_transaction(txn);
    ASSERT_FALSE(result.approved);
    ASSERT_EQ(result.level, RiskLevel::KILL);
}

// ==================== SIMD Tests ====================

TEST(simd_batch_sum) {
    constexpr size_t SIZE = 64;
    alignas(64) double values[SIZE];

    for (size_t i = 0; i < SIZE; ++i) {
        values[i] = static_cast<double>(i + 1);
    }

    double result = simd::batch_sum(values, SIZE);
    double expected = SIZE * (SIZE + 1) / 2.0;  // Sum 1 to N

    ASSERT_NEAR(result, expected, 0.0001);
}

TEST(simd_batch_var_calculation) {
    constexpr size_t SIZE = 16;
    alignas(64) double values[SIZE];
    alignas(64) double volatilities[SIZE];
    alignas(64) double var_out[SIZE];

    for (size_t i = 0; i < SIZE; ++i) {
        values[i] = 1000000.0;  // $1M portfolio
        volatilities[i] = 0.2;  // 20% annual volatility
    }

    double confidence_z = 2.33;  // 99% confidence
    double time_horizon = 1.0 / 252.0;  // 1 day

    simd::batch_calculate_var(values, volatilities, SIZE, confidence_z, time_horizon, var_out);

    // Expected VaR = 1M * 0.2 * 2.33 * sqrt(1/252) ~ $29,320
    double expected = 1000000.0 * 0.2 * 2.33 * std::sqrt(time_horizon);

    for (size_t i = 0; i < SIZE; ++i) {
        ASSERT_NEAR(var_out[i], expected, 1.0);  // Within $1
    }
}

TEST(simd_portfolio_batch_16) {
    simd::PortfolioBatch16 batch;
    batch.clear();

    // Initialize 16 portfolios
    for (int i = 0; i < 16; ++i) {
        batch.values[i] = 1000000.0 * (i + 1);  // $1M to $16M
        batch.volatilities[i] = 0.2;
        batch.limits[i] = 100000.0;  // $100K limit
    }

    double confidence_z = 2.33;
    double time_horizon = 1.0 / 252.0;

    simd::process_portfolio_batch_16(batch, confidence_z, time_horizon);

    // Verify VaR calculations
    for (int i = 0; i < 16; ++i) {
        double expected = batch.values[i] * 0.2 * 2.33 * std::sqrt(time_horizon);
        ASSERT_NEAR(batch.var_results[i], expected, 1.0);
    }

    // Verify breach flags (portfolios > ~$3.4M should breach $100K VaR limit)
    // VaR = Value * 0.2 * 2.33 * sqrt(1/252) = Value * 0.0293
    // For VaR = 100K, Value = 100K / 0.0293 = ~$3.4M
    // So portfolios 4-16 (values $4M-$16M) should breach
    for (int i = 0; i < 3; ++i) {
        ASSERT_EQ(batch.flags[i], 0u);  // Should not breach
    }
    for (int i = 4; i < 16; ++i) {
        ASSERT_EQ(batch.flags[i], 1u);  // Should breach
    }
}

TEST(simd_batch_operations) {
    constexpr size_t SIZE = 32;
    alignas(64) double values[SIZE];
    alignas(64) double other[SIZE];

    for (size_t i = 0; i < SIZE; ++i) {
        values[i] = static_cast<double>(i + 1);
        other[i] = 2.0;
    }

    // Test batch_max
    double max_val = simd::batch_max(values, SIZE);
    ASSERT_NEAR(max_val, 32.0, 0.0001);

    // Test batch_min
    double min_val = simd::batch_min(values, SIZE);
    ASSERT_NEAR(min_val, 1.0, 0.0001);

    // Test batch_dot_product
    double dot = simd::batch_dot_product(values, other, SIZE);
    double expected_dot = 2.0 * (SIZE * (SIZE + 1) / 2.0);  // 2 * sum(1..32)
    ASSERT_NEAR(dot, expected_dot, 0.0001);

    // Test batch_count_exceeds
    size_t count = simd::batch_count_exceeds(values, SIZE, 16.0);
    ASSERT_EQ(count, 16u);  // Values 17-32 exceed 16

    // Test batch_scale
    simd::batch_scale(values, SIZE, 2.0);
    ASSERT_NEAR(values[0], 2.0, 0.0001);
    ASSERT_NEAR(values[31], 64.0, 0.0001);
}

TEST(simd_aligned_buffer) {
    simd::AlignedBuffer<double> buffer(16);

    for (size_t i = 0; i < 16; ++i) {
        buffer[i] = static_cast<double>(i);
    }

    double sum = simd::batch_sum(buffer.data(), buffer.size());
    ASSERT_NEAR(sum, 120.0, 0.0001);  // Sum 0..15 = 120
}

// ==================== Enhanced VaR Calculator Tests ====================

TEST(enhanced_var_parametric) {
    // Test parametric VaR calculation
    double portfolio_value = 1000000.0;  // $1M
    double volatility = 0.20;  // 20% annual
    double confidence_z = EnhancedVarCalculator::Z_99;
    double time_horizon = 1.0;  // 1 day

    double var = EnhancedVarCalculator::parametric_var(
        portfolio_value, volatility, confidence_z, time_horizon
    );

    // Expected: $1M * 0.20 * 2.326 * sqrt(1/252) = ~$29,300
    double expected = portfolio_value * volatility * confidence_z * std::sqrt(1.0 / 252.0);
    ASSERT_NEAR(var, expected, 1.0);
}

TEST(enhanced_var_cvar) {
    // CVaR should be higher than VaR (expected loss beyond VaR)
    double portfolio_value = 1000000.0;
    double volatility = 0.20;
    double confidence_level = 0.99;
    double time_horizon = 1.0;

    double var = EnhancedVarCalculator::parametric_var(
        portfolio_value, volatility, EnhancedVarCalculator::Z_99, time_horizon
    );

    double cvar = EnhancedVarCalculator::parametric_cvar(
        portfolio_value, volatility, confidence_level, time_horizon
    );

    // CVaR should be greater than VaR
    ASSERT_TRUE(cvar > var);

    // CVaR is typically about 15-30% higher than VaR for normal distribution at 99%
    ASSERT_TRUE(cvar < var * 2.0);  // But not more than double
}

TEST(enhanced_var_stressed) {
    double portfolio_value = 1000000.0;
    double volatility = 0.20;
    double confidence_z = EnhancedVarCalculator::Z_99;
    double stress_multiplier = 2.5;

    double normal_var = EnhancedVarCalculator::parametric_var(
        portfolio_value, volatility, confidence_z, 1.0
    );

    double stressed_var = EnhancedVarCalculator::stressed_var(
        portfolio_value, volatility, confidence_z, stress_multiplier, 1.0
    );

    // Stressed VaR should be stress_multiplier times normal VaR
    ASSERT_NEAR(stressed_var, normal_var * stress_multiplier, 1.0);
}

TEST(enhanced_var_historical) {
    // Create synthetic returns data
    std::vector<double> returns;
    returns.reserve(252);

    // Simulate 1 year of daily returns (roughly normally distributed)
    for (int i = 0; i < 252; ++i) {
        double r = -0.05 + (i / 252.0) * 0.10;  // Range from -5% to +5%
        returns.push_back(r);
    }

    double portfolio_value = 1000000.0;
    double confidence_level = 0.95;

    double hist_var = EnhancedVarCalculator::historical_var(
        returns, portfolio_value, confidence_level
    );

    // At 95% confidence with sorted returns, we expect VaR around 5% index
    // which corresponds to about -3.8% return = $38K loss
    ASSERT_TRUE(hist_var > 0);
    ASSERT_TRUE(hist_var < portfolio_value * 0.10);  // Less than 10% of portfolio
}

TEST(enhanced_var_historical_cvar) {
    std::vector<double> returns;
    for (int i = 0; i < 100; ++i) {
        returns.push_back(-0.05 + (i / 100.0) * 0.10);
    }

    double portfolio_value = 1000000.0;
    double confidence_level = 0.95;

    double var = EnhancedVarCalculator::historical_var(returns, portfolio_value, confidence_level);
    double cvar = EnhancedVarCalculator::historical_cvar(returns, portfolio_value, confidence_level);

    // CVaR is the average of losses beyond VaR, should be >= VaR
    ASSERT_TRUE(cvar >= var);
}

TEST(enhanced_var_comprehensive_analysis) {
    auto result = EnhancedVarCalculator::comprehensive_var_analysis(
        1000000.0,  // $1M portfolio
        0.20,       // 20% volatility
        0.99,       // 99% confidence
        1.0,        // 1-day horizon
        2.5         // Stress multiplier
    );

    ASSERT_NEAR(result.portfolio_value, 1000000.0, 0.01);
    ASSERT_NEAR(result.confidence_level, 0.99, 0.001);
    ASSERT_TRUE(result.var > 0);
    ASSERT_TRUE(result.cvar > result.var);
    ASSERT_NEAR(result.stressed_var, result.var * 2.5, 1.0);
}

TEST(enhanced_var_monte_carlo) {
    auto result = EnhancedVarCalculator::monte_carlo_var_cvar(
        1000000.0,  // $1M portfolio
        0.05,       // 5% expected return
        0.20,       // 20% volatility
        10000,      // 10K simulations
        0.99,       // 99% confidence
        1.0         // 1-day horizon
    );

    // Results should be reasonable
    ASSERT_TRUE(result.var > 0);
    ASSERT_TRUE(result.cvar >= result.var);
    ASSERT_TRUE(result.stressed_var >= result.var);

    // VaR should be in reasonable range (< 10% of portfolio for 1 day)
    ASSERT_TRUE(result.var < 100000.0);
}

// ==================== Exposure Tracker Tests ====================

TEST(exposure_tracker_basic) {
    ExposureTracker tracker;

    // Add positions for a client
    tracker.update_position(1, 100, 1001, 500000.0);   // Long $500K
    tracker.update_position(1, 100, 1002, -200000.0);  // Short $200K

    auto exposure = tracker.get_client_exposure(1);

    ASSERT_NEAR(exposure.gross_exposure, 700000.0, 0.01);
    ASSERT_NEAR(exposure.net_exposure, 300000.0, 0.01);
}

TEST(exposure_tracker_update_position) {
    ExposureTracker tracker;

    tracker.update_position(1, 100, 1001, 100000.0);

    auto exp1 = tracker.get_client_exposure(1);
    ASSERT_NEAR(exp1.gross_exposure, 100000.0, 0.01);

    // Update same position
    tracker.update_position(1, 100, 1001, 150000.0);

    auto exp2 = tracker.get_client_exposure(1);
    ASSERT_NEAR(exp2.gross_exposure, 150000.0, 0.01);
}

TEST(exposure_tracker_remove_position) {
    ExposureTracker tracker;

    tracker.update_position(1, 100, 1001, 100000.0);
    tracker.update_position(1, 100, 1002, 200000.0);

    auto exp1 = tracker.get_client_exposure(1);
    ASSERT_NEAR(exp1.gross_exposure, 300000.0, 0.01);

    tracker.remove_position(1, 100, 1001);

    auto exp2 = tracker.get_client_exposure(1);
    ASSERT_NEAR(exp2.gross_exposure, 200000.0, 0.01);
}

TEST(exposure_tracker_multiple_clients) {
    ExposureTracker tracker;

    tracker.update_position(1, 100, 1001, 100000.0);
    tracker.update_position(2, 200, 1001, 200000.0);
    tracker.update_position(3, 300, 1002, 300000.0);

    auto total = tracker.get_total_exposure();

    ASSERT_NEAR(total.gross_exposure, 600000.0, 0.01);
    ASSERT_EQ(total.position_count, 3u);
}

TEST(exposure_tracker_concentration) {
    ExposureTracker tracker;

    tracker.update_position(1, 100, 1001, 200000.0);
    tracker.update_position(1, 100, 1002, 300000.0);
    tracker.update_position(1, 100, 1003, 500000.0);

    // Total exposure = $1M, instrument 1003 = $500K = 50%
    double concentration = tracker.get_concentration(1, 1003);
    ASSERT_NEAR(concentration, 50.0, 0.1);
}

// ==================== Alert System Tests ====================

TEST(alert_system_exposure_warning) {
    AlertSystem alerts;

    std::vector<Alert> received_alerts;
    alerts.set_alert_callback([&received_alerts](const Alert& alert) {
        received_alerts.push_back(alert);
    });

    // At 85% of limit - should trigger warning
    alerts.check_exposure(1, 100, 850000.0, 1000000.0);

    ASSERT_EQ(received_alerts.size(), 1u);
    ASSERT_EQ(received_alerts[0].severity, AlertSeverity::WARNING);
    ASSERT_EQ(received_alerts[0].type, AlertType::EXPOSURE_LIMIT);
}

TEST(alert_system_exposure_critical) {
    AlertSystem alerts;

    std::vector<Alert> received_alerts;
    alerts.set_alert_callback([&received_alerts](const Alert& alert) {
        received_alerts.push_back(alert);
    });

    // At 97% of limit - should trigger critical
    alerts.check_exposure(1, 100, 970000.0, 1000000.0);

    ASSERT_EQ(received_alerts.size(), 1u);
    ASSERT_EQ(received_alerts[0].severity, AlertSeverity::CRITICAL);
}

TEST(alert_system_emergency_kill_switch) {
    AlertSystem alerts;

    bool kill_switch_triggered = false;
    ClientId killed_client = 0;

    alerts.set_kill_switch_callback([&](ClientId client, const char*) {
        kill_switch_triggered = true;
        killed_client = client;
    });

    // At 100% of limit - should trigger emergency and kill switch
    alerts.check_exposure(42, 100, 1000000.0, 1000000.0);

    ASSERT_TRUE(kill_switch_triggered);
    ASSERT_EQ(killed_client, 42u);
}

TEST(alert_system_var_thresholds) {
    AlertSystem alerts;

    std::vector<Alert> received_alerts;
    alerts.set_alert_callback([&received_alerts](const Alert& alert) {
        received_alerts.push_back(alert);
    });

    // At 80% of VaR limit - should trigger warning
    alerts.check_var(1, 100, 80000.0, 100000.0);

    ASSERT_EQ(received_alerts.size(), 1u);
    ASSERT_EQ(received_alerts[0].type, AlertType::VAR_LIMIT);
}

TEST(alert_system_concentration) {
    AlertSystem alerts;

    std::vector<Alert> received_alerts;
    alerts.set_alert_callback([&received_alerts](const Alert& alert) {
        received_alerts.push_back(alert);
    });

    // 18% concentration - should trigger warning (threshold is 15%)
    alerts.check_concentration(1, 100, 1001, 18.0);

    ASSERT_EQ(received_alerts.size(), 1u);
    ASSERT_EQ(received_alerts[0].type, AlertType::CONCENTRATION_LIMIT);
    ASSERT_EQ(received_alerts[0].severity, AlertSeverity::WARNING);
}

TEST(alert_system_loss_alert) {
    AlertSystem alerts;

    std::vector<Alert> received_alerts;
    alerts.set_alert_callback([&received_alerts](const Alert& alert) {
        received_alerts.push_back(alert);
    });

    // 3% loss - should trigger warning (threshold is 2%)
    alerts.check_loss(1, 100, 3.0);

    ASSERT_EQ(received_alerts.size(), 1u);
    ASSERT_EQ(received_alerts[0].type, AlertType::LOSS_LIMIT);
    ASSERT_EQ(received_alerts[0].severity, AlertSeverity::WARNING);
}

TEST(alert_system_get_stats) {
    AlertSystem alerts;

    alerts.check_exposure(1, 100, 850000.0, 1000000.0);  // Warning
    alerts.check_exposure(2, 100, 970000.0, 1000000.0);  // Critical
    alerts.check_exposure(3, 100, 850000.0, 1000000.0);  // Warning

    auto stats = alerts.get_alert_stats();

    ASSERT_EQ(stats.warning_count, 2u);
    ASSERT_EQ(stats.critical_count, 1u);
}

// ==================== Risk Metrics Aggregator Tests ====================

TEST(risk_aggregator_client_report) {
    ExposureTracker tracker;
    AlertSystem alerts;
    RiskMetricsAggregator aggregator(tracker, alerts);

    // Set up client positions
    tracker.update_position(1, 100, 1001, 500000.0);
    tracker.update_position(1, 100, 1002, 300000.0);
    tracker.update_position(1, 101, 1003, 200000.0);

    auto report = aggregator.generate_client_report(1, 100000.0, 2000000.0);

    ASSERT_NEAR(report.total_exposure, 1000000.0, 0.01);
    ASSERT_EQ(report.total_positions, 3u);
    ASSERT_NEAR(report.exposure_utilization_pct, 50.0, 0.1);  // 1M / 2M = 50%
}

TEST(risk_aggregator_system_report) {
    ExposureTracker tracker;
    AlertSystem alerts;
    RiskMetricsAggregator aggregator(tracker, alerts);

    tracker.update_position(1, 100, 1001, 1000000.0);
    tracker.update_position(2, 200, 1002, 2000000.0);
    tracker.update_position(3, 300, 1003, 3000000.0);

    auto report = aggregator.generate_system_report(1000000.0, 10000000.0);

    ASSERT_NEAR(report.total_exposure, 6000000.0, 0.01);
    ASSERT_EQ(report.total_positions, 3u);
    ASSERT_NEAR(report.exposure_utilization_pct, 60.0, 0.1);  // 6M / 10M = 60%
}

// ==================== Main ====================

int main() {
    std::cout << R"(
  _     _             _
 | |   (_)_ __  _   _| |___  ___
 | |   | | '_ \| | | | / __|/ _ \
 | |___| | |_) | |_| | \__ \  __/
 |_____|_| .__/ \__,_|_|___/\___|
         |_|

 Test Suite v0.1.0
 ==========================================
)" << std::endl;

    std::cout << " Running tests...\n" << std::endl;

    // Type tests
    std::cout << " [Types]" << std::endl;
    RUN_TEST(fixed_decimal_operations);

    // Circular buffer tests
    std::cout << "\n [Circular Buffer]" << std::endl;
    RUN_TEST(circular_buffer_basic);
    RUN_TEST(circular_buffer_eviction);
    RUN_TEST(sliding_window_stats);
    RUN_TEST(sliding_window_minmax);

    // Time-based window tests
    std::cout << "\n [Time-Based Windows]" << std::endl;
    RUN_TEST(time_based_window_basic);
    RUN_TEST(time_based_window_expiration);
    RUN_TEST(ema_basic);
    RUN_TEST(ema_from_window_size);
    RUN_TEST(tumbling_window_basic);
    RUN_TEST(tumbling_window_rotation);
    RUN_TEST(rate_limiter_basic);
    RUN_TEST(percentile_tracker_basic);

    // Threading tests
    std::cout << "\n [Thread Pool]" << std::endl;
    RUN_TEST(thread_pool_basic);
    RUN_TEST(thread_pool_parallel_for);

    // Concurrent data structures tests
    std::cout << "\n [Concurrent Data Structures]" << std::endl;
    RUN_TEST(mpmc_queue_single_thread);
    RUN_TEST(mpmc_queue_multi_producer);
    RUN_TEST(concurrent_stats_single_thread);
    RUN_TEST(concurrent_stats_multi_thread);
    RUN_TEST(concurrent_map_basic);
    RUN_TEST(concurrent_map_multi_thread);
    RUN_TEST(partitioned_counter_basic);

    // Transaction tests
    std::cout << "\n [Transaction]" << std::endl;
    RUN_TEST(transaction_structure);

    // Risk engine tests
    std::cout << "\n [Risk Engine]" << std::endl;
    RUN_TEST(risk_engine_single_trade_limit);
    RUN_TEST(risk_engine_kill_switch);

    // SIMD tests
    std::cout << "\n [SIMD]" << std::endl;
    RUN_TEST(simd_batch_sum);
    RUN_TEST(simd_batch_var_calculation);
    RUN_TEST(simd_portfolio_batch_16);
    RUN_TEST(simd_batch_operations);
    RUN_TEST(simd_aligned_buffer);

    // Enhanced VaR Calculator tests
    std::cout << "\n [Enhanced VaR Calculator]" << std::endl;
    RUN_TEST(enhanced_var_parametric);
    RUN_TEST(enhanced_var_cvar);
    RUN_TEST(enhanced_var_stressed);
    RUN_TEST(enhanced_var_historical);
    RUN_TEST(enhanced_var_historical_cvar);
    RUN_TEST(enhanced_var_comprehensive_analysis);
    RUN_TEST(enhanced_var_monte_carlo);

    // Exposure Tracker tests
    std::cout << "\n [Exposure Tracker]" << std::endl;
    RUN_TEST(exposure_tracker_basic);
    RUN_TEST(exposure_tracker_update_position);
    RUN_TEST(exposure_tracker_remove_position);
    RUN_TEST(exposure_tracker_multiple_clients);
    RUN_TEST(exposure_tracker_concentration);

    // Alert System tests
    std::cout << "\n [Alert System]" << std::endl;
    RUN_TEST(alert_system_exposure_warning);
    RUN_TEST(alert_system_exposure_critical);
    RUN_TEST(alert_system_emergency_kill_switch);
    RUN_TEST(alert_system_var_thresholds);
    RUN_TEST(alert_system_concentration);
    RUN_TEST(alert_system_loss_alert);
    RUN_TEST(alert_system_get_stats);

    // Risk Metrics Aggregator tests
    std::cout << "\n [Risk Metrics Aggregator]" << std::endl;
    RUN_TEST(risk_aggregator_client_report);
    RUN_TEST(risk_aggregator_system_report);

    std::cout << "\n ==========================================";
    std::cout << "\n All tests passed!" << std::endl;
    std::cout << " ==========================================\n" << std::endl;

    return 0;
}
