#pragma once

#include "types.hpp"
#include "circular_buffer.hpp"
#include "concurrent.hpp"
#include "simd_operations.hpp"
#include <vector>
#include <array>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>
#include <functional>
#include <cstdio>
#include <unordered_map>

// Define PI if not available
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace lipulse {

// Helper function to get current timestamp
inline Timestamp current_timestamp() {
    return std::chrono::high_resolution_clock::now();
}

// =============================================================================
// Enhanced VaR Calculator with CVaR, Stressed VaR, and Component VaR
// =============================================================================

class EnhancedVarCalculator {
public:
    // Standard confidence levels (z-scores)
    static constexpr double Z_90 = 1.282;
    static constexpr double Z_95 = 1.645;
    static constexpr double Z_99 = 2.326;
    static constexpr double Z_99_5 = 2.576;
    static constexpr double Z_99_9 = 3.090;

    // Result structure for comprehensive VaR analysis
    struct VarResult {
        double var;              // Value at Risk
        double cvar;             // Conditional VaR (Expected Shortfall)
        double stressed_var;     // Stressed VaR (typically 2-3x normal VaR)
        double marginal_var;     // Marginal contribution to VaR
        double confidence_level;
        double portfolio_value;
    };

    // Calculate parametric VaR
    static double parametric_var(
        double portfolio_value,
        double volatility,
        double confidence_z,
        double time_horizon_days = 1.0
    ) {
        double time_factor = std::sqrt(time_horizon_days / 252.0);
        return portfolio_value * volatility * confidence_z * time_factor;
    }

    // Calculate Conditional VaR (Expected Shortfall) - parametric
    // CVaR = E[Loss | Loss > VaR]
    // For normal distribution: CVaR = σ * φ(z) / (1-α) where φ is PDF
    static double parametric_cvar(
        double portfolio_value,
        double volatility,
        double confidence_level,
        double time_horizon_days = 1.0
    ) {
        double z = confidence_to_z(confidence_level);
        double time_factor = std::sqrt(time_horizon_days / 252.0);

        // PDF of standard normal at z
        double phi_z = std::exp(-0.5 * z * z) / std::sqrt(2.0 * M_PI);

        // CVaR formula for normal distribution
        double cvar_factor = phi_z / (1.0 - confidence_level);

        return portfolio_value * volatility * cvar_factor * time_factor;
    }

    // Historical VaR calculation
    static double historical_var(
        const std::vector<double>& returns,
        double portfolio_value,
        double confidence_level = 0.99
    ) {
        if (returns.empty()) return 0.0;

        std::vector<double> sorted_returns = returns;
        std::sort(sorted_returns.begin(), sorted_returns.end());

        size_t var_index = static_cast<size_t>(
            (1.0 - confidence_level) * sorted_returns.size()
        );
        var_index = std::min(var_index, sorted_returns.size() - 1);

        return -portfolio_value * sorted_returns[var_index];
    }

    // Historical CVaR (Expected Shortfall) - average of losses beyond VaR
    static double historical_cvar(
        const std::vector<double>& returns,
        double portfolio_value,
        double confidence_level = 0.99
    ) {
        if (returns.empty()) return 0.0;

        std::vector<double> sorted_returns = returns;
        std::sort(sorted_returns.begin(), sorted_returns.end());

        size_t var_index = static_cast<size_t>(
            (1.0 - confidence_level) * sorted_returns.size()
        );
        var_index = std::max(var_index, static_cast<size_t>(1));

        // Average of all returns worse than VaR
        double sum = 0.0;
        for (size_t i = 0; i < var_index; ++i) {
            sum += sorted_returns[i];
        }

        return -portfolio_value * (sum / var_index);
    }

    // Stressed VaR - VaR under stressed market conditions
    // Uses a stress multiplier on volatility (typically 2-3x)
    static double stressed_var(
        double portfolio_value,
        double base_volatility,
        double confidence_z,
        double stress_multiplier = 2.5,
        double time_horizon_days = 1.0
    ) {
        return parametric_var(
            portfolio_value,
            base_volatility * stress_multiplier,
            confidence_z,
            time_horizon_days
        );
    }

    // Stressed VaR using historical stressed period data
    static double historical_stressed_var(
        const std::vector<double>& normal_returns,
        const std::vector<double>& stressed_returns,
        double portfolio_value,
        double confidence_level = 0.99
    ) {
        // Use the worse of the two
        double normal_var = historical_var(normal_returns, portfolio_value, confidence_level);
        double stressed_var = historical_var(stressed_returns, portfolio_value, confidence_level);
        return std::max(normal_var, stressed_var);
    }

    // Incremental VaR - marginal contribution of a position
    static double incremental_var(
        double portfolio_var,
        double position_value,
        double position_volatility,
        double correlation_with_portfolio,
        double portfolio_volatility
    ) {
        // iVaR ≈ position_beta * portfolio_var / portfolio_value
        // where position_beta = cov(position, portfolio) / var(portfolio)
        double beta = (position_volatility / portfolio_volatility) * correlation_with_portfolio;
        return beta * portfolio_var * (position_value / portfolio_var * portfolio_volatility);
    }

    // Component VaR - decomposition of VaR by position
    static void component_var(
        const double* position_values,
        const double* position_volatilities,
        const double* correlations_with_portfolio,
        size_t num_positions,
        double portfolio_var,
        double portfolio_volatility,
        double* component_var_out
    ) {
        for (size_t i = 0; i < num_positions; ++i) {
            double beta = (position_volatilities[i] / portfolio_volatility) *
                         correlations_with_portfolio[i];
            component_var_out[i] = beta * position_values[i] * portfolio_var;
        }
    }

    // Full VaR analysis returning comprehensive result
    static VarResult comprehensive_var_analysis(
        double portfolio_value,
        double volatility,
        double confidence_level = 0.99,
        double time_horizon_days = 1.0,
        double stress_multiplier = 2.5
    ) {
        double z = confidence_to_z(confidence_level);

        VarResult result;
        result.portfolio_value = portfolio_value;
        result.confidence_level = confidence_level;
        result.var = parametric_var(portfolio_value, volatility, z, time_horizon_days);
        result.cvar = parametric_cvar(portfolio_value, volatility, confidence_level, time_horizon_days);
        result.stressed_var = stressed_var(portfolio_value, volatility, z, stress_multiplier, time_horizon_days);
        result.marginal_var = 0.0;  // Requires position-level data

        return result;
    }

    // Monte Carlo VaR with CVaR
    static VarResult monte_carlo_var_cvar(
        double portfolio_value,
        double expected_return,
        double volatility,
        size_t num_simulations = 10000,
        double confidence_level = 0.99,
        double time_horizon_days = 1.0
    ) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<double> dist(0.0, 1.0);

        double dt = time_horizon_days / 252.0;
        double drift = (expected_return - 0.5 * volatility * volatility) * dt;
        double diffusion = volatility * std::sqrt(dt);

        std::vector<double> simulated_pnl(num_simulations);

        for (size_t i = 0; i < num_simulations; ++i) {
            double z = dist(gen);
            double return_rate = drift + diffusion * z;
            simulated_pnl[i] = portfolio_value * (std::exp(return_rate) - 1.0);
        }

        std::sort(simulated_pnl.begin(), simulated_pnl.end());

        size_t var_index = static_cast<size_t>((1.0 - confidence_level) * num_simulations);
        var_index = std::max(var_index, static_cast<size_t>(1));

        VarResult result;
        result.portfolio_value = portfolio_value;
        result.confidence_level = confidence_level;
        result.var = -simulated_pnl[var_index];

        // CVaR is average of all losses beyond VaR
        double sum = 0.0;
        for (size_t i = 0; i < var_index; ++i) {
            sum += simulated_pnl[i];
        }
        result.cvar = -sum / var_index;

        // Stressed VaR - use 1st percentile as proxy
        size_t stressed_index = static_cast<size_t>(0.01 * num_simulations);
        result.stressed_var = -simulated_pnl[std::max(stressed_index, static_cast<size_t>(1))];

        result.marginal_var = 0.0;

        return result;
    }

    // Batch VaR calculation using SIMD
    static void batch_var_analysis(
        const double* portfolio_values,
        const double* volatilities,
        size_t count,
        double confidence_level,
        double time_horizon_days,
        VarResult* results_out
    ) {
        double z = confidence_to_z(confidence_level);
        double stress_mult = 2.5;

        // SIMD-accelerated batch calculation
        alignas(64) double var_out[16];

        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            simd::batch_calculate_var(
                portfolio_values + i,
                volatilities + i,
                16,
                z,
                time_horizon_days / 252.0,
                var_out
            );

            for (size_t j = 0; j < 16; ++j) {
                results_out[i + j].portfolio_value = portfolio_values[i + j];
                results_out[i + j].confidence_level = confidence_level;
                results_out[i + j].var = var_out[j];
                results_out[i + j].cvar = parametric_cvar(
                    portfolio_values[i + j],
                    volatilities[i + j],
                    confidence_level,
                    time_horizon_days
                );
                results_out[i + j].stressed_var = var_out[j] * stress_mult;
                results_out[i + j].marginal_var = 0.0;
            }
        }

        // Handle remaining
        for (; i < count; ++i) {
            results_out[i] = comprehensive_var_analysis(
                portfolio_values[i],
                volatilities[i],
                confidence_level,
                time_horizon_days,
                stress_mult
            );
        }
    }

    // Convert confidence level to z-score
    static double confidence_to_z(double confidence) {
        // Approximate inverse normal CDF using Abramowitz and Stegun approximation
        if (confidence <= 0.5) return 0.0;
        if (confidence >= 0.9999) return 3.719;

        double p = 1.0 - confidence;
        double t = std::sqrt(-2.0 * std::log(p));

        // Coefficients for rational approximation
        constexpr double c0 = 2.515517;
        constexpr double c1 = 0.802853;
        constexpr double c2 = 0.010328;
        constexpr double d1 = 1.432788;
        constexpr double d2 = 0.189269;
        constexpr double d3 = 0.001308;

        return t - (c0 + c1 * t + c2 * t * t) /
                   (1.0 + d1 * t + d2 * t * t + d3 * t * t * t);
    }
};


// =============================================================================
// Exposure Tracker - Per-Client and Per-Portfolio Exposure Monitoring
// =============================================================================

struct ExposureSnapshot {
    double gross_exposure;      // Sum of absolute values
    double net_exposure;        // Sum of signed values
    double long_exposure;       // Sum of positive exposures
    double short_exposure;      // Sum of negative exposures (as positive number)
    double var_99;              // 99% VaR
    double cvar_99;             // 99% CVaR
    size_t position_count;
    Timestamp last_update;
};

// Position key for tracking individual positions
struct PositionKey {
    ClientId client_id;
    PortfolioId portfolio_id;
    InstrumentId instrument_id;

    bool operator==(const PositionKey& other) const {
        return client_id == other.client_id &&
               portfolio_id == other.portfolio_id &&
               instrument_id == other.instrument_id;
    }
};

}  // namespace lipulse

// Specialize std::hash for PositionKey
namespace std {
template<>
struct hash<lipulse::PositionKey> {
    size_t operator()(const lipulse::PositionKey& key) const {
        size_t h1 = hash<lipulse::ClientId>{}(key.client_id);
        size_t h2 = hash<lipulse::PortfolioId>{}(key.portfolio_id);
        size_t h3 = hash<lipulse::InstrumentId>{}(key.instrument_id);
        return h1 ^ (h2 << 1) ^ (h3 << 2);
    }
};
}  // namespace std

namespace lipulse {

class ExposureTracker {
public:
    ExposureTracker() = default;

    // Update exposure for a position
    void update_position(
        ClientId client_id,
        PortfolioId portfolio_id,
        InstrumentId instrument_id,
        double new_exposure
    ) {
        PositionKey key{client_id, portfolio_id, instrument_id};

        positions_.update(key, [&](double& old_exposure) {
            double delta = new_exposure - old_exposure;
            old_exposure = new_exposure;

            // Update aggregates
            update_client_exposure(client_id, delta, new_exposure > 0);
            update_portfolio_exposure(portfolio_id, delta, new_exposure > 0);
        });
    }

    // Remove a position
    void remove_position(
        ClientId client_id,
        PortfolioId portfolio_id,
        InstrumentId instrument_id
    ) {
        PositionKey key{client_id, portfolio_id, instrument_id};

        auto current = positions_.find(key);
        if (current) {
            update_client_exposure(client_id, -*current, false);
            update_portfolio_exposure(portfolio_id, -*current, false);
            positions_.erase(key);
        }
    }

    // Get client exposure snapshot
    ExposureSnapshot get_client_exposure(ClientId client_id) const {
        auto exp = client_exposures_.find(client_id);
        if (!exp) {
            return ExposureSnapshot{0, 0, 0, 0, 0, 0, 0, Timestamp{}};
        }
        return *exp;
    }

    // Get portfolio exposure snapshot
    ExposureSnapshot get_portfolio_exposure(PortfolioId portfolio_id) const {
        auto exp = portfolio_exposures_.find(portfolio_id);
        if (!exp) {
            return ExposureSnapshot{0, 0, 0, 0, 0, 0, 0, Timestamp{}};
        }
        return *exp;
    }

    // Get total system exposure
    ExposureSnapshot get_total_exposure() const {
        ExposureSnapshot total{0, 0, 0, 0, 0, 0, 0, current_timestamp()};

        client_exposures_.for_each([&](ClientId, const ExposureSnapshot& snap) {
            total.gross_exposure += snap.gross_exposure;
            total.net_exposure += snap.net_exposure;
            total.long_exposure += snap.long_exposure;
            total.short_exposure += snap.short_exposure;
            total.position_count += snap.position_count;
        });

        return total;
    }

    // Get exposure by instrument across all clients
    double get_instrument_exposure(InstrumentId instrument_id) const {
        double total = 0.0;
        positions_.for_each([&](const PositionKey& key, double exposure) {
            if (key.instrument_id == instrument_id) {
                total += exposure;
            }
        });
        return total;
    }

    // Calculate concentration risk (% of total in single instrument)
    double get_concentration(ClientId client_id, InstrumentId instrument_id) const {
        auto client_exp = get_client_exposure(client_id);
        if (client_exp.gross_exposure == 0) return 0.0;

        double instrument_exp = 0.0;
        positions_.for_each([&](const PositionKey& key, double exposure) {
            if (key.client_id == client_id && key.instrument_id == instrument_id) {
                instrument_exp = std::abs(exposure);
            }
        });

        return (instrument_exp / client_exp.gross_exposure) * 100.0;
    }

    // Recalculate VaR for all clients using provided volatilities
    void recalculate_all_var(
        const std::function<double(InstrumentId)>& get_volatility,
        double confidence_level = 0.99
    ) {
        // Group positions by client and calculate portfolio VaR
        std::unordered_map<ClientId, std::vector<std::pair<double, double>>> client_positions;

        positions_.for_each([&](const PositionKey& key, double exposure) {
            double vol = get_volatility(key.instrument_id);
            client_positions[key.client_id].push_back({std::abs(exposure), vol});
        });

        double z = EnhancedVarCalculator::confidence_to_z(confidence_level);

        for (auto& [client_id, positions] : client_positions) {
            double portfolio_var = calculate_portfolio_var(positions, z);
            double portfolio_cvar = portfolio_var * 1.25;  // Approximation

            client_exposures_.update(client_id, [&](ExposureSnapshot& snap) {
                snap.var_99 = portfolio_var;
                snap.cvar_99 = portfolio_cvar;
            });
        }
    }

private:
    void update_client_exposure(ClientId client_id, double delta, bool is_long) {
        client_exposures_.update(client_id, [&](ExposureSnapshot& snap) {
            snap.gross_exposure += std::abs(delta);
            snap.net_exposure += delta;
            if (delta > 0) {
                if (is_long) snap.long_exposure += delta;
                else snap.short_exposure += delta;
            } else {
                if (is_long) snap.long_exposure += delta;
                else snap.short_exposure += delta;
            }
            snap.last_update = current_timestamp();
        });
    }

    void update_portfolio_exposure(PortfolioId portfolio_id, double delta, bool is_long) {
        portfolio_exposures_.update(portfolio_id, [&](ExposureSnapshot& snap) {
            snap.gross_exposure += std::abs(delta);
            snap.net_exposure += delta;
            if (is_long) snap.long_exposure += delta;
            else snap.short_exposure += delta;
            snap.last_update = current_timestamp();
        });
    }

    double calculate_portfolio_var(
        const std::vector<std::pair<double, double>>& positions,  // (value, volatility)
        double z
    ) {
        // Simplified: assume uncorrelated positions
        // VaR = sqrt(sum of (value * vol * z)^2)
        double sum_var_sq = 0.0;
        for (const auto& [value, vol] : positions) {
            double pos_var = value * vol * z * std::sqrt(1.0 / 252.0);
            sum_var_sq += pos_var * pos_var;
        }
        return std::sqrt(sum_var_sq);
    }

    // Use concurrent maps for thread safety
    ConcurrentMap<PositionKey, double, 64> positions_;
    ConcurrentMap<ClientId, ExposureSnapshot, 32> client_exposures_;
    ConcurrentMap<PortfolioId, ExposureSnapshot, 32> portfolio_exposures_;
};


// =============================================================================
// Alert System - Multi-Level Threshold Alerting
// =============================================================================

enum class AlertSeverity : uint8_t {
    INFO = 0,
    WARNING = 1,
    CRITICAL = 2,
    EMERGENCY = 3  // Triggers kill switch
};

enum class AlertType : uint8_t {
    EXPOSURE_LIMIT,
    VAR_LIMIT,
    CONCENTRATION_LIMIT,
    RATE_LIMIT,
    LOSS_LIMIT,
    CUSTOM
};

struct Alert {
    AlertSeverity severity;
    AlertType type;
    ClientId client_id;
    PortfolioId portfolio_id;
    double current_value;
    double threshold_value;
    Timestamp timestamp;
    char message[256];
};

struct AlertThresholds {
    // Exposure thresholds (as % of limit)
    double exposure_warning = 80.0;      // 80% of limit
    double exposure_critical = 95.0;     // 95% of limit
    double exposure_emergency = 100.0;   // At or over limit

    // VaR thresholds (as % of limit)
    double var_warning = 75.0;
    double var_critical = 90.0;
    double var_emergency = 100.0;

    // Concentration thresholds (% in single instrument)
    double concentration_warning = 15.0;
    double concentration_critical = 20.0;
    double concentration_emergency = 25.0;

    // Loss thresholds (% of portfolio value)
    double loss_warning = 2.0;           // 2% loss
    double loss_critical = 5.0;          // 5% loss
    double loss_emergency = 10.0;        // 10% loss - halt trading
};

using RiskAlertCallback = std::function<void(const Alert&)>;
using KillSwitchCallback = std::function<void(ClientId, const char* reason)>;

class AlertSystem {
public:
    AlertSystem() = default;

    void set_thresholds(const AlertThresholds& thresholds) {
        std::lock_guard<std::mutex> lock(mutex_);
        thresholds_ = thresholds;
    }

    void set_alert_callback(RiskAlertCallback callback) {
        std::lock_guard<std::mutex> lock(mutex_);
        alert_callback_ = std::move(callback);
    }

    void set_kill_switch_callback(KillSwitchCallback callback) {
        std::lock_guard<std::mutex> lock(mutex_);
        kill_switch_callback_ = std::move(callback);
    }

    // Check exposure against limits and trigger alerts
    void check_exposure(
        ClientId client_id,
        PortfolioId portfolio_id,
        double current_exposure,
        double exposure_limit
    ) {
        double pct = (current_exposure / exposure_limit) * 100.0;

        AlertSeverity severity;
        if (pct >= thresholds_.exposure_emergency) {
            severity = AlertSeverity::EMERGENCY;
        } else if (pct >= thresholds_.exposure_critical) {
            severity = AlertSeverity::CRITICAL;
        } else if (pct >= thresholds_.exposure_warning) {
            severity = AlertSeverity::WARNING;
        } else {
            return;  // No alert needed
        }

        Alert alert;
        alert.severity = severity;
        alert.type = AlertType::EXPOSURE_LIMIT;
        alert.client_id = client_id;
        alert.portfolio_id = portfolio_id;
        alert.current_value = current_exposure;
        alert.threshold_value = exposure_limit;
        alert.timestamp = current_timestamp();
        snprintf(alert.message, sizeof(alert.message),
            "Exposure at %.1f%% of limit ($%.2f / $%.2f)",
            pct, current_exposure, exposure_limit);

        trigger_alert(alert);
    }

    // Check VaR against limits
    void check_var(
        ClientId client_id,
        PortfolioId portfolio_id,
        double current_var,
        double var_limit
    ) {
        double pct = (current_var / var_limit) * 100.0;

        AlertSeverity severity;
        if (pct >= thresholds_.var_emergency) {
            severity = AlertSeverity::EMERGENCY;
        } else if (pct >= thresholds_.var_critical) {
            severity = AlertSeverity::CRITICAL;
        } else if (pct >= thresholds_.var_warning) {
            severity = AlertSeverity::WARNING;
        } else {
            return;
        }

        Alert alert;
        alert.severity = severity;
        alert.type = AlertType::VAR_LIMIT;
        alert.client_id = client_id;
        alert.portfolio_id = portfolio_id;
        alert.current_value = current_var;
        alert.threshold_value = var_limit;
        alert.timestamp = current_timestamp();
        snprintf(alert.message, sizeof(alert.message),
            "VaR at %.1f%% of limit ($%.2f / $%.2f)",
            pct, current_var, var_limit);

        trigger_alert(alert);
    }

    // Check concentration
    void check_concentration(
        ClientId client_id,
        PortfolioId portfolio_id,
        InstrumentId instrument_id,
        double concentration_pct
    ) {
        AlertSeverity severity;
        if (concentration_pct >= thresholds_.concentration_emergency) {
            severity = AlertSeverity::EMERGENCY;
        } else if (concentration_pct >= thresholds_.concentration_critical) {
            severity = AlertSeverity::CRITICAL;
        } else if (concentration_pct >= thresholds_.concentration_warning) {
            severity = AlertSeverity::WARNING;
        } else {
            return;
        }

        Alert alert;
        alert.severity = severity;
        alert.type = AlertType::CONCENTRATION_LIMIT;
        alert.client_id = client_id;
        alert.portfolio_id = portfolio_id;
        alert.current_value = concentration_pct;
        alert.threshold_value = thresholds_.concentration_critical;
        alert.timestamp = current_timestamp();
        snprintf(alert.message, sizeof(alert.message),
            "Concentration %.1f%% in instrument %lu",
            concentration_pct, static_cast<unsigned long>(instrument_id));

        trigger_alert(alert);
    }

    // Check daily P&L loss
    void check_loss(
        ClientId client_id,
        PortfolioId portfolio_id,
        double loss_pct  // As positive percentage
    ) {
        AlertSeverity severity;
        if (loss_pct >= thresholds_.loss_emergency) {
            severity = AlertSeverity::EMERGENCY;
        } else if (loss_pct >= thresholds_.loss_critical) {
            severity = AlertSeverity::CRITICAL;
        } else if (loss_pct >= thresholds_.loss_warning) {
            severity = AlertSeverity::WARNING;
        } else {
            return;
        }

        Alert alert;
        alert.severity = severity;
        alert.type = AlertType::LOSS_LIMIT;
        alert.client_id = client_id;
        alert.portfolio_id = portfolio_id;
        alert.current_value = loss_pct;
        alert.threshold_value = thresholds_.loss_critical;
        alert.timestamp = current_timestamp();
        snprintf(alert.message, sizeof(alert.message),
            "Daily loss at %.2f%% - potential kill switch",
            loss_pct);

        trigger_alert(alert);
    }

    // Get recent alerts (thread-safe)
    std::vector<Alert> get_recent_alerts(size_t count = 100) const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<Alert> result;
        result.reserve(std::min(count, recent_alerts_.size()));

        size_t start = recent_alerts_.size() > count ?
                       recent_alerts_.size() - count : 0;
        for (size_t i = start; i < recent_alerts_.size(); ++i) {
            result.push_back(recent_alerts_[i]);
        }
        return result;
    }

    // Get alert counts by severity
    struct AlertStats {
        size_t info_count = 0;
        size_t warning_count = 0;
        size_t critical_count = 0;
        size_t emergency_count = 0;
    };

    AlertStats get_alert_stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        AlertStats stats;
        for (const auto& alert : recent_alerts_) {
            switch (alert.severity) {
                case AlertSeverity::INFO: stats.info_count++; break;
                case AlertSeverity::WARNING: stats.warning_count++; break;
                case AlertSeverity::CRITICAL: stats.critical_count++; break;
                case AlertSeverity::EMERGENCY: stats.emergency_count++; break;
            }
        }
        return stats;
    }

private:
    void trigger_alert(const Alert& alert) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            recent_alerts_.push_back(alert);

            // Keep only last 10000 alerts
            if (recent_alerts_.size() > 10000) {
                recent_alerts_.erase(recent_alerts_.begin(),
                                    recent_alerts_.begin() + 5000);
            }

            if (alert_callback_) {
                alert_callback_(alert);
            }
        }

        // Trigger kill switch for emergency alerts
        if (alert.severity == AlertSeverity::EMERGENCY) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (kill_switch_callback_) {
                kill_switch_callback_(alert.client_id, alert.message);
            }
        }
    }

    mutable std::mutex mutex_;
    AlertThresholds thresholds_;
    RiskAlertCallback alert_callback_;
    KillSwitchCallback kill_switch_callback_;
    std::vector<Alert> recent_alerts_;
};


// =============================================================================
// Risk Metrics Aggregator - Combines all risk metrics for reporting
// =============================================================================

struct RiskReport {
    // Portfolio metrics
    double total_exposure;
    double total_var_99;
    double total_cvar_99;
    double total_stressed_var;

    // Risk ratios
    double var_utilization_pct;      // VaR / VaR Limit
    double exposure_utilization_pct; // Exposure / Exposure Limit
    double sharpe_ratio;
    double max_drawdown_pct;

    // Position metrics
    size_t total_positions;
    double largest_position_pct;
    double avg_position_size;

    // Alert summary
    size_t active_warnings;
    size_t active_criticals;

    Timestamp generated_at;
};

class RiskMetricsAggregator {
public:
    RiskMetricsAggregator(
        ExposureTracker& exposure_tracker,
        AlertSystem& alert_system
    ) : exposure_tracker_(exposure_tracker)
      , alert_system_(alert_system)
    {}

    // Generate comprehensive risk report for a client
    RiskReport generate_client_report(
        ClientId client_id,
        double var_limit,
        double exposure_limit
    ) {
        RiskReport report;
        report.generated_at = current_timestamp();

        auto exposure = exposure_tracker_.get_client_exposure(client_id);

        report.total_exposure = exposure.gross_exposure;
        report.total_var_99 = exposure.var_99;
        report.total_cvar_99 = exposure.cvar_99;
        report.total_stressed_var = exposure.var_99 * 2.5;  // Approximation

        report.var_utilization_pct = var_limit > 0 ?
            (exposure.var_99 / var_limit) * 100.0 : 0.0;
        report.exposure_utilization_pct = exposure_limit > 0 ?
            (exposure.gross_exposure / exposure_limit) * 100.0 : 0.0;

        report.total_positions = exposure.position_count;
        report.avg_position_size = exposure.position_count > 0 ?
            exposure.gross_exposure / exposure.position_count : 0.0;

        // These would need historical data to calculate properly
        report.sharpe_ratio = 0.0;
        report.max_drawdown_pct = 0.0;
        report.largest_position_pct = 0.0;

        auto alert_stats = alert_system_.get_alert_stats();
        report.active_warnings = alert_stats.warning_count;
        report.active_criticals = alert_stats.critical_count + alert_stats.emergency_count;

        return report;
    }

    // Generate system-wide risk report
    RiskReport generate_system_report(
        double system_var_limit,
        double system_exposure_limit
    ) {
        RiskReport report;
        report.generated_at = current_timestamp();

        auto total_exposure = exposure_tracker_.get_total_exposure();

        report.total_exposure = total_exposure.gross_exposure;
        report.total_positions = total_exposure.position_count;

        // Would need to aggregate VaR across all clients
        report.total_var_99 = 0.0;
        report.total_cvar_99 = 0.0;
        report.total_stressed_var = 0.0;

        report.var_utilization_pct = 0.0;
        report.exposure_utilization_pct = system_exposure_limit > 0 ?
            (total_exposure.gross_exposure / system_exposure_limit) * 100.0 : 0.0;

        report.avg_position_size = total_exposure.position_count > 0 ?
            total_exposure.gross_exposure / total_exposure.position_count : 0.0;

        report.sharpe_ratio = 0.0;
        report.max_drawdown_pct = 0.0;
        report.largest_position_pct = 0.0;

        auto alert_stats = alert_system_.get_alert_stats();
        report.active_warnings = alert_stats.warning_count;
        report.active_criticals = alert_stats.critical_count + alert_stats.emergency_count;

        return report;
    }

private:
    ExposureTracker& exposure_tracker_;
    AlertSystem& alert_system_;
};

}  // namespace lipulse
