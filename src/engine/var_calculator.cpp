#include "lipulse/simd_operations.hpp"
#include "lipulse/types.hpp"
#include <cmath>
#include <random>
#include <vector>

namespace lipulse {

// Historical VaR calculation using Monte Carlo simulation
class VarCalculator {
public:
    // Standard confidence levels
    static constexpr double CONFIDENCE_95 = 1.645;
    static constexpr double CONFIDENCE_99 = 2.326;
    static constexpr double CONFIDENCE_99_5 = 2.576;

    // Calculate parametric VaR (normal distribution assumption)
    static double parametric_var(
        double portfolio_value,
        double volatility,
        double confidence_z,
        double time_horizon_days = 1.0
    ) {
        // VaR = Value * Volatility * Z * sqrt(T/252)
        double time_factor = std::sqrt(time_horizon_days / 252.0);
        return portfolio_value * volatility * confidence_z * time_factor;
    }

    // Calculate Historical VaR using past returns
    static double historical_var(
        const std::vector<double>& returns,
        double portfolio_value,
        double confidence_level = 0.99
    ) {
        if (returns.empty()) return 0.0;

        std::vector<double> sorted_returns = returns;
        std::sort(sorted_returns.begin(), sorted_returns.end());

        // Find the (1 - confidence) percentile
        size_t var_index = static_cast<size_t>(
            (1.0 - confidence_level) * sorted_returns.size()
        );
        var_index = std::min(var_index, sorted_returns.size() - 1);

        double var_return = sorted_returns[var_index];
        return -portfolio_value * var_return;  // Negative because we want loss
    }

    // Batch calculate VaR for multiple portfolios (SIMD accelerated)
    static void batch_parametric_var(
        const double* portfolio_values,
        const double* volatilities,
        size_t count,
        double confidence_z,
        double time_horizon_days,
        double* var_out
    ) {
        simd::batch_calculate_var(
            portfolio_values,
            volatilities,
            count,
            confidence_z,
            time_horizon_days / 252.0,  // Convert to years
            var_out
        );
    }

    // Monte Carlo VaR simulation
    static double monte_carlo_var(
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

        std::vector<double> simulated_values(num_simulations);

        for (size_t i = 0; i < num_simulations; ++i) {
            double z = dist(gen);
            double return_rate = drift + diffusion * z;
            simulated_values[i] = portfolio_value * (std::exp(return_rate) - 1.0);
        }

        // Sort to find percentile
        std::sort(simulated_values.begin(), simulated_values.end());

        size_t var_index = static_cast<size_t>(
            (1.0 - confidence_level) * num_simulations
        );

        return -simulated_values[var_index];  // Return as positive loss
    }
};

}  // namespace lipulse
