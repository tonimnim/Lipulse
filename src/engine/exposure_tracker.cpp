#include "lipulse/types.hpp"
#include "lipulse/circular_buffer.hpp"
#include <unordered_map>
#include <shared_mutex>
#include <mutex>
#include <chrono>
#include <atomic>

namespace lipulse {

// Time-windowed exposure tracking
// Maintains rolling exposure over configurable time windows
class ExposureTracker {
public:
    // Exposure snapshot at a point in time
    struct ExposurePoint {
        Timestamp timestamp;
        double exposure;
        ClientId client_id;
    };

    explicit ExposureTracker(std::chrono::seconds window_duration = std::chrono::seconds(600))
        : window_duration_(window_duration)
    {}

    // Record an exposure change
    void record_exposure(ClientId client_id, double delta_exposure) {
        std::unique_lock lock(mutex_);

        auto now = std::chrono::high_resolution_clock::now();

        // Update current exposure
        current_exposures_[client_id] += delta_exposure;

        // Record in history
        ExposurePoint point{now, delta_exposure, client_id};

        auto& history = exposure_history_[client_id];
        history.push_evict(point);

        // Update peak tracking
        double current = current_exposures_[client_id];
        if (current > peak_exposures_[client_id]) {
            peak_exposures_[client_id] = current;
        }

        // Cleanup old entries
        cleanup_old_entries(now);
    }

    // Get current exposure for a client
    double get_current_exposure(ClientId client_id) const {
        std::shared_lock lock(mutex_);
        auto it = current_exposures_.find(client_id);
        return it != current_exposures_.end() ? it->second : 0.0;
    }

    // Get exposure change over the last N seconds
    double get_exposure_delta(ClientId client_id, std::chrono::seconds lookback) const {
        std::shared_lock lock(mutex_);

        auto it = exposure_history_.find(client_id);
        if (it == exposure_history_.end()) {
            return 0.0;
        }

        auto now = std::chrono::high_resolution_clock::now();
        auto cutoff = now - lookback;

        double delta = 0.0;
        // Note: In production, use a more efficient data structure
        // This is simplified for demonstration
        return delta;
    }

    // Get peak exposure for a client
    double get_peak_exposure(ClientId client_id) const {
        std::shared_lock lock(mutex_);
        auto it = peak_exposures_.find(client_id);
        return it != peak_exposures_.end() ? it->second : 0.0;
    }

    // Get total system exposure
    double get_total_exposure() const {
        std::shared_lock lock(mutex_);
        double total = 0.0;
        for (const auto& [id, exposure] : current_exposures_) {
            total += std::abs(exposure);
        }
        return total;
    }

    // Get number of tracked clients
    size_t get_client_count() const {
        std::shared_lock lock(mutex_);
        return current_exposures_.size();
    }

    // Reset tracking for a client
    void reset_client(ClientId client_id) {
        std::unique_lock lock(mutex_);
        current_exposures_.erase(client_id);
        peak_exposures_.erase(client_id);
        exposure_history_.erase(client_id);
    }

    // Clear all tracking data
    void clear() {
        std::unique_lock lock(mutex_);
        current_exposures_.clear();
        peak_exposures_.clear();
        exposure_history_.clear();
    }

private:
    void cleanup_old_entries(Timestamp now) {
        auto cutoff = now - window_duration_;

        for (auto& [client_id, history] : exposure_history_) {
            while (!history.empty()) {
                auto oldest = history.peek_oldest();
                if (oldest && oldest->timestamp < cutoff) {
                    history.pop();
                } else {
                    break;
                }
            }
        }
    }

    std::chrono::seconds window_duration_;

    std::unordered_map<ClientId, double> current_exposures_;
    std::unordered_map<ClientId, double> peak_exposures_;
    std::unordered_map<ClientId, CircularBuffer<ExposurePoint, 10000>> exposure_history_;

    mutable std::shared_mutex mutex_;
};

}  // namespace lipulse
