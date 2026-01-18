#include "lipulse/risk_engine.hpp"
#include <algorithm>
#include <numeric>

namespace lipulse {

RiskEngine::RiskEngine(const RiskLimits& limits)
    : limits_(limits)
{}

RiskEngine::~RiskEngine() {
    stop();
}

void RiskEngine::start() {
    if (running_.exchange(true)) {
        return;  // Already running
    }

    background_thread_ = std::thread([this]() {
        background_worker();
    });
}

void RiskEngine::stop() {
    if (!running_.exchange(false)) {
        return;  // Already stopped
    }

    cv_.notify_all();
    if (background_thread_.joinable()) {
        background_thread_.join();
    }
}

RiskCheckResult RiskEngine::check_transaction(const Transaction& txn) {
    auto start = std::chrono::high_resolution_clock::now();

    RiskCheckResult result{true, RiskLevel::NORMAL, nullptr, 0};

    // Check if client is blocked (kill switch)
    if (is_client_blocked(txn.client_id)) {
        result.approved = false;
        result.level = RiskLevel::KILL;
        result.reason = "Client blocked by kill switch";
        goto finish;
    }

    // Check single trade limit
    if (!check_single_trade_limit(txn)) {
        result.approved = false;
        result.level = RiskLevel::HIGH;
        result.reason = "Trade exceeds single trade limit";
        goto finish;
    }

    // Check rate limit
    if (!check_rate_limit(txn.client_id)) {
        result.approved = false;
        result.level = RiskLevel::ELEVATED;
        result.reason = "Rate limit exceeded";
        goto finish;
    }

    // Check portfolio exposure
    if (!check_portfolio_exposure(txn)) {
        result.approved = false;
        result.level = RiskLevel::HIGH;
        result.reason = "Portfolio exposure limit exceeded";
        goto finish;
    }

    // Check client exposure
    if (!check_client_exposure(txn)) {
        result.approved = false;
        result.level = RiskLevel::HIGH;
        result.reason = "Client exposure limit exceeded";
        goto finish;
    }

    // If approved, update the portfolio
    if (result.approved) {
        Portfolio* portfolio = portfolio_manager_.get_or_create(
            txn.portfolio_id, txn.client_id
        );

        int64_t delta = txn.is_exposure_increasing() ? txn.quantity : -txn.quantity;
        portfolio->update_position(txn.instrument_id, delta, txn.price());

        // Update client exposure
        {
            std::unique_lock lock(exposure_mutex_);
            auto it = client_exposures_.find(txn.client_id);
            if (it == client_exposures_.end()) {
                client_exposures_[txn.client_id].store(
                    std::abs(txn.notional().to_double()),
                    std::memory_order_relaxed
                );
            } else {
                double delta_exposure = txn.is_exposure_increasing()
                    ? txn.notional().to_double()
                    : -txn.notional().to_double();
                it->second.fetch_add(delta_exposure, std::memory_order_relaxed);
            }
        }
    }

finish:
    auto end = std::chrono::high_resolution_clock::now();
    result.latency_ns = std::chrono::duration_cast<Nanoseconds>(end - start).count();

    // Update metrics
    transactions_processed_.fetch_add(1, std::memory_order_relaxed);
    total_latency_ns_.fetch_add(result.latency_ns, std::memory_order_relaxed);

    {
        std::lock_guard lock(latency_mutex_);
        latency_samples_.push_evict(result.latency_ns);
    }

    // Fire alert if needed
    if (!result.approved && alert_callback_) {
        std::lock_guard lock(alert_mutex_);
        if (alert_callback_) {
            alert_callback_(txn.client_id, txn.portfolio_id, result.level, result.reason);
        }
    }

    return result;
}

void RiskEngine::process_batch(const Transaction* txns, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        check_transaction(txns[i]);
    }
}

bool RiskEngine::check_single_trade_limit(const Transaction& txn) {
    double notional = std::abs(txn.notional().to_double());
    return notional <= limits_.max_single_trade_value;
}

bool RiskEngine::check_portfolio_exposure(const Transaction& txn) {
    Portfolio* portfolio = portfolio_manager_.get(txn.portfolio_id);
    if (!portfolio) {
        return true;  // New portfolio, no existing exposure
    }

    double current_exposure = portfolio->total_exposure();
    double trade_exposure = std::abs(txn.notional().to_double());

    return (current_exposure + trade_exposure) <= limits_.max_portfolio_exposure;
}

bool RiskEngine::check_client_exposure(const Transaction& txn) {
    std::shared_lock lock(exposure_mutex_);
    auto it = client_exposures_.find(txn.client_id);
    if (it == client_exposures_.end()) {
        return true;  // New client
    }

    double current = it->second.load(std::memory_order_relaxed);
    double trade_value = std::abs(txn.notional().to_double());

    return (current + trade_value) <= limits_.max_client_exposure;
}

bool RiskEngine::check_rate_limit(ClientId client_id) {
    std::unique_lock lock(rate_mutex_);
    auto& limiter = rate_limiters_[client_id];

    // Add current timestamp
    auto now = std::chrono::high_resolution_clock::now();
    double now_ms = std::chrono::duration<double, std::milli>(
        now.time_since_epoch()
    ).count();

    limiter.add(now_ms);

    // Check rate (trades in last second)
    return limiter.count() <= limits_.max_trades_per_second;
}

double RiskEngine::get_client_exposure(ClientId client_id) const {
    std::shared_lock lock(exposure_mutex_);
    auto it = client_exposures_.find(client_id);
    if (it == client_exposures_.end()) {
        return 0.0;
    }
    return it->second.load(std::memory_order_relaxed);
}

double RiskEngine::get_portfolio_exposure(PortfolioId portfolio_id) const {
    Portfolio* portfolio = const_cast<PortfolioManager&>(portfolio_manager_).get(portfolio_id);
    return portfolio ? portfolio->total_exposure() : 0.0;
}

double RiskEngine::get_total_exposure() const {
    std::shared_lock lock(exposure_mutex_);
    double total = 0.0;
    for (const auto& [id, exposure] : client_exposures_) {
        total += exposure.load(std::memory_order_relaxed);
    }
    return total;
}

void RiskEngine::set_alert_callback(AlertCallback callback) {
    std::lock_guard lock(alert_mutex_);
    alert_callback_ = std::move(callback);
}

void RiskEngine::update_limits(const RiskLimits& limits) {
    limits_ = limits;
}

double RiskEngine::get_avg_latency_ns() const {
    uint64_t total = total_latency_ns_.load(std::memory_order_relaxed);
    uint64_t count = transactions_processed_.load(std::memory_order_relaxed);
    return count > 0 ? static_cast<double>(total) / count : 0.0;
}

double RiskEngine::get_p99_latency_ns() const {
    std::lock_guard lock(latency_mutex_);
    if (latency_samples_.empty()) {
        return 0.0;
    }

    // Copy samples for sorting
    std::vector<uint64_t> samples;
    samples.reserve(latency_samples_.size());

    // Note: This is a simplified implementation
    // In production, use a more efficient percentile algorithm
    return get_avg_latency_ns() * 2.0;  // Approximation
}

void RiskEngine::kill_switch(ClientId client_id, const char* reason) {
    {
        std::unique_lock lock(blocked_mutex_);
        blocked_clients_.insert(client_id);
    }

    if (alert_callback_) {
        std::lock_guard lock(alert_mutex_);
        if (alert_callback_) {
            alert_callback_(client_id, 0, RiskLevel::KILL, reason);
        }
    }
}

bool RiskEngine::is_client_blocked(ClientId client_id) const {
    std::shared_lock lock(blocked_mutex_);
    return blocked_clients_.count(client_id) > 0;
}

void RiskEngine::background_worker() {
    while (running_.load(std::memory_order_relaxed)) {
        std::unique_lock lock(cv_mutex_);
        cv_.wait_for(lock, std::chrono::seconds(1), [this]() {
            return !running_.load(std::memory_order_relaxed);
        });

        if (!running_.load(std::memory_order_relaxed)) {
            break;
        }

        // Periodic VaR recalculation
        recalculate_all_var();
    }
}

void RiskEngine::recalculate_all_var() {
    std::vector<double> values;
    std::vector<double> volatilities;
    std::vector<PortfolioId> ids;

    portfolio_manager_.get_batch_data(values, volatilities, ids);

    if (values.empty()) {
        return;
    }

    // Allocate aligned output buffer
    std::vector<double> var_results(values.size());

    // 99% confidence = 2.33 standard deviations
    constexpr double CONFIDENCE_Z_99 = 2.33;
    constexpr double TIME_HORIZON = 1.0 / 252.0;  // 1 trading day

    // SIMD batch calculation
    simd::batch_calculate_var(
        values.data(),
        volatilities.data(),
        values.size(),
        CONFIDENCE_Z_99,
        TIME_HORIZON,
        var_results.data()
    );

    // Update portfolios with new VaR values
    for (size_t i = 0; i < ids.size() && ids[i] != 0; ++i) {
        Portfolio* portfolio = portfolio_manager_.get(ids[i]);
        if (portfolio) {
            portfolio->set_var_99(var_results[i]);
        }
    }
}

}  // namespace lipulse
