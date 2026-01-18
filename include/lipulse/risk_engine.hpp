#pragma once

#include "types.hpp"
#include "transaction.hpp"
#include "portfolio.hpp"
#include "circular_buffer.hpp"
#include "simd_operations.hpp"
#include <queue>
#include <thread>
#include <atomic>
#include <functional>
#include <condition_variable>
#include <unordered_set>

namespace lipulse {

// Risk check result
struct RiskCheckResult {
    bool approved;
    RiskLevel level;
    const char* reason;
    uint64_t latency_ns;  // Processing latency in nanoseconds
};

// Risk limit configuration
struct RiskLimits {
    double max_portfolio_exposure = 10'000'000.0;      // $10M per portfolio
    double max_client_exposure = 100'000'000.0;        // $100M per client
    double max_single_trade_value = 1'000'000.0;       // $1M per trade
    double var_99_limit_percent = 5.0;                 // 5% VaR limit
    double concentration_limit_percent = 20.0;         // 20% max in single instrument
    size_t max_trades_per_second = 1000;               // Rate limit
};

// Alert callback type
using AlertCallback = std::function<void(ClientId, PortfolioId, RiskLevel, const char*)>;

// Main Risk Engine - The "Hot Path" Gatekeeper
class RiskEngine {
public:
    explicit RiskEngine(const RiskLimits& limits = RiskLimits{});
    ~RiskEngine();

    // Non-copyable
    RiskEngine(const RiskEngine&) = delete;
    RiskEngine& operator=(const RiskEngine&) = delete;

    // Start/stop the engine
    void start();
    void stop();

    // Process a single transaction (hot path)
    // Returns risk check result with nanosecond latency
    RiskCheckResult check_transaction(const Transaction& txn);

    // Batch process multiple transactions
    void process_batch(const Transaction* txns, size_t count);

    // Get current exposure for client
    double get_client_exposure(ClientId client_id) const;

    // Get current exposure for portfolio
    double get_portfolio_exposure(PortfolioId portfolio_id) const;

    // Get total system exposure
    double get_total_exposure() const;

    // Set alert callback
    void set_alert_callback(AlertCallback callback);

    // Update risk limits at runtime
    void update_limits(const RiskLimits& limits);

    // Get current limits
    const RiskLimits& get_limits() const { return limits_; }

    // Performance metrics
    uint64_t get_transactions_processed() const {
        return transactions_processed_.load(std::memory_order_relaxed);
    }

    double get_avg_latency_ns() const;
    double get_p99_latency_ns() const;

    // Trigger kill switch for a client
    void kill_switch(ClientId client_id, const char* reason);

    // Check if client is blocked
    bool is_client_blocked(ClientId client_id) const;

private:
    // Internal risk checks
    bool check_single_trade_limit(const Transaction& txn);
    bool check_portfolio_exposure(const Transaction& txn);
    bool check_client_exposure(const Transaction& txn);
    bool check_rate_limit(ClientId client_id);

    // Background processing thread
    void background_worker();

    // Recalculate VaR for all portfolios (SIMD accelerated)
    void recalculate_all_var();

    RiskLimits limits_;
    PortfolioManager portfolio_manager_;

    // Client exposure tracking
    std::unordered_map<ClientId, std::atomic<double>> client_exposures_;
    mutable std::shared_mutex exposure_mutex_;

    // Blocked clients (kill switch)
    std::unordered_set<ClientId> blocked_clients_;
    mutable std::shared_mutex blocked_mutex_;

    // Rate limiting
    std::unordered_map<ClientId, SlidingWindowStats<1000>> rate_limiters_;
    mutable std::shared_mutex rate_mutex_;

    // Alert callback
    AlertCallback alert_callback_;
    std::mutex alert_mutex_;

    // Performance tracking
    std::atomic<uint64_t> transactions_processed_{0};
    std::atomic<uint64_t> total_latency_ns_{0};
    CircularBuffer<uint64_t, 10000> latency_samples_;
    mutable std::mutex latency_mutex_;

    // Background processing
    std::atomic<bool> running_{false};
    std::thread background_thread_;
    std::condition_variable cv_;
    std::mutex cv_mutex_;
};

}  // namespace lipulse
