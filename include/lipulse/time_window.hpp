#pragma once

#include "types.hpp"
#include <deque>
#include <chrono>
#include <optional>
#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <random>
#include <vector>

namespace lipulse {

// Value with associated timestamp for time-based expiration
template<typename T>
struct TimestampedValue {
    Timestamp timestamp;
    T value;

    TimestampedValue() : timestamp{}, value{} {}
    TimestampedValue(Timestamp ts, T val) : timestamp(ts), value(val) {}

    bool operator<(const TimestampedValue& other) const {
        return timestamp < other.timestamp;
    }
};


// Time-based sliding window with automatic expiration
// Maintains rolling statistics over a configurable time duration
template<typename T = double>
class TimeBasedWindow {
public:
    using Duration = std::chrono::nanoseconds;
    using Clock = std::chrono::high_resolution_clock;

    explicit TimeBasedWindow(Duration window_duration)
        : window_duration_(window_duration)
        , count_(0)
        , sum_(0.0)
        , mean_(0.0)
        , m2_(0.0)
        , min_(std::numeric_limits<double>::max())
        , max_(std::numeric_limits<double>::lowest())
    {}

    // Add value with current timestamp
    void add(T value) {
        add(value, Clock::now());
    }

    // Add value with explicit timestamp
    void add(T value, Timestamp timestamp) {
        std::unique_lock lock(mutex_);

        // Expire old entries first
        expire_old_entries(timestamp);

        // Add new entry
        double dval = static_cast<double>(value);
        entries_.emplace_back(timestamp, dval);
        add_to_stats(dval);

        // Update min/max
        if (dval < min_) min_ = dval;
        if (dval > max_) max_ = dval;
    }

    // Get current statistics (thread-safe)
    double sum() const {
        std::shared_lock lock(mutex_);
        return sum_;
    }

    double mean() const {
        std::shared_lock lock(mutex_);
        return count_ > 0 ? mean_ : 0.0;
    }

    double variance() const {
        std::shared_lock lock(mutex_);
        return count_ > 1 ? m2_ / (count_ - 1) : 0.0;
    }

    double std_dev() const {
        return std::sqrt(variance());
    }

    double min() const {
        std::shared_lock lock(mutex_);
        return count_ > 0 ? min_ : 0.0;
    }

    double max() const {
        std::shared_lock lock(mutex_);
        return count_ > 0 ? max_ : 0.0;
    }

    size_t count() const {
        std::shared_lock lock(mutex_);
        return count_;
    }

    bool empty() const { return count() == 0; }

    // Force expiration check with current time
    void expire() {
        std::unique_lock lock(mutex_);
        expire_old_entries(Clock::now());
    }

    // Clear all entries
    void clear() {
        std::unique_lock lock(mutex_);
        entries_.clear();
        count_ = 0;
        sum_ = 0.0;
        mean_ = 0.0;
        m2_ = 0.0;
        min_ = std::numeric_limits<double>::max();
        max_ = std::numeric_limits<double>::lowest();
    }

    // Get window duration
    Duration window_duration() const { return window_duration_; }

    // Get oldest entry timestamp (if any)
    std::optional<Timestamp> oldest_timestamp() const {
        std::shared_lock lock(mutex_);
        if (entries_.empty()) return std::nullopt;
        return entries_.front().timestamp;
    }

    // Get newest entry timestamp (if any)
    std::optional<Timestamp> newest_timestamp() const {
        std::shared_lock lock(mutex_);
        if (entries_.empty()) return std::nullopt;
        return entries_.back().timestamp;
    }

private:
    void expire_old_entries(Timestamp current_time) {
        auto cutoff = current_time - window_duration_;

        while (!entries_.empty() && entries_.front().timestamp < cutoff) {
            remove_from_stats(entries_.front().value);
            entries_.pop_front();
        }

        // Recalculate min/max if entries were removed
        if (entries_.size() != count_) {
            recalculate_minmax();
        }
    }

    void add_to_stats(double value) {
        count_++;
        sum_ += value;
        double delta = value - mean_;
        mean_ += delta / count_;
        double delta2 = value - mean_;
        m2_ += delta * delta2;
    }

    void remove_from_stats(double value) {
        if (count_ <= 1) {
            count_ = 0;
            sum_ = 0.0;
            mean_ = 0.0;
            m2_ = 0.0;
            return;
        }

        sum_ -= value;
        double old_mean = mean_;
        count_--;
        mean_ = (old_mean * (count_ + 1) - value) / count_;
        double delta = value - mean_;
        double delta2 = value - old_mean;
        m2_ -= delta * delta2;
    }

    void recalculate_minmax() {
        if (entries_.empty()) {
            min_ = std::numeric_limits<double>::max();
            max_ = std::numeric_limits<double>::lowest();
            return;
        }

        min_ = std::numeric_limits<double>::max();
        max_ = std::numeric_limits<double>::lowest();
        for (const auto& entry : entries_) {
            if (entry.value < min_) min_ = entry.value;
            if (entry.value > max_) max_ = entry.value;
        }
    }

    Duration window_duration_;
    std::deque<TimestampedValue<double>> entries_;

    size_t count_;
    double sum_;
    double mean_;
    double m2_;
    double min_;
    double max_;

    mutable std::shared_mutex mutex_;
};


// Exponential Moving Average - O(1) memory, no buffer needed
// Perfect for streaming data where only recent trend matters
class ExponentialMovingAverage {
public:
    // alpha = smoothing factor (0 < alpha <= 1)
    // Higher alpha = more weight on recent values
    // Common: alpha = 2 / (N + 1) where N is equivalent window size
    explicit ExponentialMovingAverage(double alpha = 0.1)
        : alpha_(std::clamp(alpha, 0.001, 1.0))
        , ema_(0.0)
        , ema_variance_(0.0)
        , initialized_(false)
        , count_(0)
    {}

    // Create with equivalent window size
    static ExponentialMovingAverage from_window_size(size_t window_size) {
        double alpha = 2.0 / (window_size + 1);
        return ExponentialMovingAverage(alpha);
    }

    void add(double value) {
        count_++;

        if (!initialized_) {
            ema_ = value;
            ema_variance_ = 0.0;
            initialized_ = true;
            return;
        }

        double delta = value - ema_;
        ema_ += alpha_ * delta;

        // EWMA variance: var_t = (1 - alpha) * (var_{t-1} + alpha * delta^2)
        ema_variance_ = (1.0 - alpha_) * (ema_variance_ + alpha_ * delta * delta);
    }

    double value() const { return initialized_ ? ema_ : 0.0; }
    double variance() const { return ema_variance_; }
    double std_dev() const { return std::sqrt(ema_variance_); }
    double alpha() const { return alpha_; }
    size_t count() const { return count_; }
    bool initialized() const { return initialized_; }

    void reset() {
        ema_ = 0.0;
        ema_variance_ = 0.0;
        initialized_ = false;
        count_ = 0;
    }

private:
    double alpha_;
    double ema_;
    double ema_variance_;
    bool initialized_;
    size_t count_;
};


// Tumbling Window - non-overlapping fixed time buckets
// Used for rate limiting, throughput counting, periodic aggregation
template<typename T = double>
class TumblingWindow {
public:
    using Duration = std::chrono::nanoseconds;
    using Clock = std::chrono::high_resolution_clock;

    struct BucketStats {
        double sum = 0.0;
        double mean = 0.0;
        double min = std::numeric_limits<double>::max();
        double max = std::numeric_limits<double>::lowest();
        size_t count = 0;
        Timestamp start_time;
        Timestamp end_time;
    };

    explicit TumblingWindow(Duration bucket_duration, size_t max_buckets = 60)
        : bucket_duration_(bucket_duration)
        , max_buckets_(max_buckets)
    {
        start_new_bucket(Clock::now());
    }

    void add(T value) {
        add(value, Clock::now());
    }

    void add(T value, Timestamp timestamp) {
        std::unique_lock lock(mutex_);

        // Check if we need to roll to new bucket
        auto bucket_end = current_bucket_.start_time + bucket_duration_;
        if (timestamp >= bucket_end) {
            finalize_current_bucket();
            start_new_bucket(timestamp);
        }

        // Add to current bucket
        double dval = static_cast<double>(value);
        current_bucket_.count++;
        current_bucket_.sum += dval;
        current_bucket_.mean = current_bucket_.sum / current_bucket_.count;
        if (dval < current_bucket_.min) current_bucket_.min = dval;
        if (dval > current_bucket_.max) current_bucket_.max = dval;
    }

    // Get current bucket stats
    BucketStats current_bucket() const {
        std::shared_lock lock(mutex_);
        return current_bucket_;
    }

    // Get completed bucket history
    std::vector<BucketStats> completed_buckets() const {
        std::shared_lock lock(mutex_);
        return completed_buckets_;
    }

    // Get rate (count per second) over last N buckets
    double rate_per_second(size_t num_buckets = 1) const {
        std::shared_lock lock(mutex_);

        if (completed_buckets_.empty()) {
            auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - current_bucket_.start_time
            ).count();
            if (elapsed <= 0) return 0.0;
            return current_bucket_.count * 1e9 / elapsed;
        }

        size_t buckets_to_use = std::min(num_buckets, completed_buckets_.size());
        size_t total_count = 0;

        for (size_t i = completed_buckets_.size() - buckets_to_use;
             i < completed_buckets_.size(); ++i) {
            total_count += completed_buckets_[i].count;
        }

        auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
            bucket_duration_
        ).count() * buckets_to_use;

        return total_count * 1e9 / duration;
    }

    // Force bucket rotation
    void rotate() {
        std::unique_lock lock(mutex_);
        finalize_current_bucket();
        start_new_bucket(Clock::now());
    }

    Duration bucket_duration() const { return bucket_duration_; }
    size_t num_completed_buckets() const {
        std::shared_lock lock(mutex_);
        return completed_buckets_.size();
    }

private:
    void finalize_current_bucket() {
        current_bucket_.end_time = current_bucket_.start_time + bucket_duration_;
        completed_buckets_.push_back(current_bucket_);

        // Maintain max bucket history
        while (completed_buckets_.size() > max_buckets_) {
            completed_buckets_.erase(completed_buckets_.begin());
        }
    }

    void start_new_bucket(Timestamp start_time) {
        current_bucket_ = BucketStats{};
        current_bucket_.start_time = start_time;
    }

    Duration bucket_duration_;
    size_t max_buckets_;
    BucketStats current_bucket_;
    std::vector<BucketStats> completed_buckets_;

    mutable std::shared_mutex mutex_;
};


// Rate Limiter using tumbling windows
// Provides token bucket-style rate limiting with sliding window accuracy
class RateLimiter {
public:
    using Duration = std::chrono::nanoseconds;
    using Clock = std::chrono::high_resolution_clock;

    RateLimiter(size_t max_requests, Duration window_duration)
        : max_requests_(max_requests)
        , window_duration_(window_duration)
        , window_(window_duration)
    {}

    // Attempt to acquire a permit, returns true if allowed
    bool try_acquire() {
        window_.expire();

        if (window_.count() >= max_requests_) {
            return false;
        }

        window_.add(1.0);
        return true;
    }

    // Get current request count in window
    size_t current_count() const {
        return window_.count();
    }

    // Get remaining permits
    size_t remaining() const {
        size_t current = window_.count();
        return current < max_requests_ ? max_requests_ - current : 0;
    }

    // Check if rate limit would be exceeded (without consuming)
    bool would_exceed() const {
        return window_.count() >= max_requests_;
    }

    double utilization() const {
        return static_cast<double>(window_.count()) / max_requests_;
    }

private:
    size_t max_requests_;
    Duration window_duration_;
    TimeBasedWindow<double> window_;
};


// Percentile tracker using reservoir sampling
// Memory-efficient approximate percentile calculation
class PercentileTracker {
public:
    explicit PercentileTracker(size_t reservoir_size = 1000)
        : reservoir_size_(reservoir_size)
        , count_(0)
    {
        reservoir_.reserve(reservoir_size);
    }

    void add(double value) {
        count_++;

        if (reservoir_.size() < reservoir_size_) {
            reservoir_.push_back(value);
        } else {
            // Reservoir sampling: replace with probability reservoir_size/count
            std::uniform_int_distribution<size_t> dist(0, count_ - 1);
            size_t j = dist(gen_);
            if (j < reservoir_size_) {
                reservoir_[j] = value;
            }
        }

        sorted_ = false;
    }

    double percentile(double p) {
        if (reservoir_.empty()) return 0.0;

        ensure_sorted();

        p = std::clamp(p, 0.0, 100.0);
        size_t idx = static_cast<size_t>((p / 100.0) * (reservoir_.size() - 1));
        return reservoir_[idx];
    }

    double median() { return percentile(50.0); }
    double p90() { return percentile(90.0); }
    double p95() { return percentile(95.0); }
    double p99() { return percentile(99.0); }

    size_t count() const { return count_; }
    size_t reservoir_size() const { return reservoir_.size(); }

    void clear() {
        reservoir_.clear();
        count_ = 0;
        sorted_ = false;
    }

private:
    void ensure_sorted() {
        if (!sorted_) {
            std::sort(reservoir_.begin(), reservoir_.end());
            sorted_ = true;
        }
    }

    size_t reservoir_size_;
    size_t count_;
    std::vector<double> reservoir_;
    bool sorted_ = false;
    std::mt19937 gen_{std::random_device{}()};
};

}  // namespace lipulse
