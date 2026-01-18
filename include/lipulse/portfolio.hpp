#pragma once

#include "types.hpp"
#include "circular_buffer.hpp"
#include <unordered_map>
#include <vector>
#include <mutex>
#include <shared_mutex>

namespace lipulse {

// Portfolio position for a single instrument
struct Position {
    InstrumentId instrument_id;
    int64_t quantity;           // Signed for long/short
    FixedDecimal avg_price;     // Average cost basis
    FixedDecimal current_price; // Latest market price
    FixedDecimal unrealized_pnl;

    double market_value() const {
        return quantity * current_price.to_double();
    }
};

// Complete portfolio state
class Portfolio {
public:
    explicit Portfolio(PortfolioId id, ClientId client_id)
        : id_(id)
        , client_id_(client_id)
        , total_value_(0.0)
        , total_exposure_(0.0)
        , volatility_(0.0)
        , var_99_(0.0)
    {}

    PortfolioId id() const { return id_; }
    ClientId client_id() const { return client_id_; }

    // Thread-safe position update
    void update_position(InstrumentId instrument, int64_t delta_quantity, FixedDecimal price) {
        std::unique_lock lock(mutex_);

        auto it = positions_.find(instrument);
        if (it == positions_.end()) {
            // New position
            positions_[instrument] = Position{
                instrument,
                delta_quantity,
                price,
                price,
                FixedDecimal(0)
            };
        } else {
            // Update existing position
            Position& pos = it->second;
            int64_t new_qty = pos.quantity + delta_quantity;

            if (new_qty == 0) {
                // Position closed
                positions_.erase(it);
            } else {
                // Update average price for additions
                if ((pos.quantity > 0 && delta_quantity > 0) ||
                    (pos.quantity < 0 && delta_quantity < 0)) {
                    // Adding to position - recalculate avg price
                    double old_value = pos.quantity * pos.avg_price.to_double();
                    double new_value = delta_quantity * price.to_double();
                    pos.avg_price = FixedDecimal::from_double(
                        (old_value + new_value) / new_qty
                    );
                }
                pos.quantity = new_qty;
                pos.current_price = price;
            }
        }

        recalculate_totals_locked();
    }

    // Get current values (thread-safe read)
    double total_value() const {
        std::shared_lock lock(mutex_);
        return total_value_;
    }

    double total_exposure() const {
        std::shared_lock lock(mutex_);
        return total_exposure_;
    }

    double volatility() const {
        std::shared_lock lock(mutex_);
        return volatility_;
    }

    double var_99() const {
        std::shared_lock lock(mutex_);
        return var_99_;
    }

    void set_volatility(double vol) {
        std::unique_lock lock(mutex_);
        volatility_ = vol;
    }

    void set_var_99(double var) {
        std::unique_lock lock(mutex_);
        var_99_ = var;
    }

    // Get position count
    size_t position_count() const {
        std::shared_lock lock(mutex_);
        return positions_.size();
    }

    // Get all positions (for reporting)
    std::vector<Position> get_positions() const {
        std::shared_lock lock(mutex_);
        std::vector<Position> result;
        result.reserve(positions_.size());
        for (const auto& [id, pos] : positions_) {
            result.push_back(pos);
        }
        return result;
    }

private:
    void recalculate_totals_locked() {
        total_value_ = 0.0;
        total_exposure_ = 0.0;

        for (const auto& [id, pos] : positions_) {
            double mv = pos.market_value();
            total_value_ += mv;
            total_exposure_ += std::abs(mv);
        }
    }

    PortfolioId id_;
    ClientId client_id_;
    std::unordered_map<InstrumentId, Position> positions_;

    double total_value_;
    double total_exposure_;
    double volatility_;
    double var_99_;

    mutable std::shared_mutex mutex_;
};

// Portfolio manager for batch operations
class PortfolioManager {
public:
    Portfolio* get_or_create(PortfolioId id, ClientId client_id) {
        std::unique_lock lock(mutex_);
        auto it = portfolios_.find(id);
        if (it == portfolios_.end()) {
            auto [inserted, success] = portfolios_.emplace(
                id, std::make_unique<Portfolio>(id, client_id)
            );
            return inserted->second.get();
        }
        return it->second.get();
    }

    Portfolio* get(PortfolioId id) {
        std::shared_lock lock(mutex_);
        auto it = portfolios_.find(id);
        return it != portfolios_.end() ? it->second.get() : nullptr;
    }

    size_t count() const {
        std::shared_lock lock(mutex_);
        return portfolios_.size();
    }

    // Get aligned arrays for SIMD batch operations
    void get_batch_data(
        std::vector<double>& values,
        std::vector<double>& volatilities,
        std::vector<PortfolioId>& ids
    ) {
        std::shared_lock lock(mutex_);

        size_t n = portfolios_.size();
        // Align to SIMD width
        size_t aligned_n = ((n + SIMD_WIDTH - 1) / SIMD_WIDTH) * SIMD_WIDTH;

        values.resize(aligned_n, 0.0);
        volatilities.resize(aligned_n, 0.0);
        ids.resize(aligned_n, 0);

        size_t i = 0;
        for (const auto& [id, portfolio] : portfolios_) {
            values[i] = portfolio->total_value();
            volatilities[i] = portfolio->volatility();
            ids[i] = id;
            ++i;
        }
    }

private:
    std::unordered_map<PortfolioId, std::unique_ptr<Portfolio>> portfolios_;
    mutable std::shared_mutex mutex_;
};

}  // namespace lipulse
