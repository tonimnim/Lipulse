#pragma once

#include "types.hpp"
#include <vector>
#include <atomic>
#include <optional>
#include <algorithm>
#include <cmath>
#include <limits>

namespace lipulse {

// Lock-free Single-Producer Single-Consumer circular buffer
// Used for sliding window calculations with O(1) operations
template<typename T, size_t Capacity>
class alignas(CACHE_LINE_SIZE) CircularBuffer {
public:
    CircularBuffer() : head_(0), tail_(0), size_(0) {
        data_.resize(Capacity);
    }

    // Push element to buffer, returns false if full
    bool push(const T& item) {
        size_t current_size = size_.load(std::memory_order_acquire);
        if (current_size >= Capacity) {
            return false;
        }

        size_t head = head_.load(std::memory_order_relaxed);
        data_[head] = item;
        head_.store((head + 1) % Capacity, std::memory_order_release);
        size_.fetch_add(1, std::memory_order_release);
        return true;
    }

    // Push element, evicting oldest if full (for sliding window)
    T push_evict(const T& item) {
        T evicted{};
        size_t current_size = size_.load(std::memory_order_acquire);

        if (current_size >= Capacity) {
            // Evict oldest element
            size_t tail = tail_.load(std::memory_order_relaxed);
            evicted = data_[tail];
            tail_.store((tail + 1) % Capacity, std::memory_order_release);
            size_.fetch_sub(1, std::memory_order_release);
        }

        push(item);
        return evicted;
    }

    // Pop oldest element
    std::optional<T> pop() {
        size_t current_size = size_.load(std::memory_order_acquire);
        if (current_size == 0) {
            return std::nullopt;
        }

        size_t tail = tail_.load(std::memory_order_relaxed);
        T item = data_[tail];
        tail_.store((tail + 1) % Capacity, std::memory_order_release);
        size_.fetch_sub(1, std::memory_order_release);
        return item;
    }

    // Peek at oldest element without removing
    std::optional<T> peek_oldest() const {
        if (size_.load(std::memory_order_acquire) == 0) {
            return std::nullopt;
        }
        return data_[tail_.load(std::memory_order_relaxed)];
    }

    // Peek at newest element
    std::optional<T> peek_newest() const {
        size_t current_size = size_.load(std::memory_order_acquire);
        if (current_size == 0) {
            return std::nullopt;
        }
        size_t head = head_.load(std::memory_order_relaxed);
        size_t newest_idx = (head + Capacity - 1) % Capacity;
        return data_[newest_idx];
    }

    size_t size() const { return size_.load(std::memory_order_acquire); }
    bool empty() const { return size() == 0; }
    bool full() const { return size() >= Capacity; }
    static constexpr size_t capacity() { return Capacity; }

    // Access element at index (0 = oldest)
    std::optional<T> at(size_t index) const {
        size_t current_size = size_.load(std::memory_order_acquire);
        if (index >= current_size) {
            return std::nullopt;
        }
        size_t tail = tail_.load(std::memory_order_relaxed);
        size_t actual_idx = (tail + index) % Capacity;
        return data_[actual_idx];
    }

    // Clear all elements
    void clear() {
        head_.store(0, std::memory_order_release);
        tail_.store(0, std::memory_order_release);
        size_.store(0, std::memory_order_release);
    }

private:
    std::vector<T> data_;
    alignas(CACHE_LINE_SIZE) std::atomic<size_t> head_;
    alignas(CACHE_LINE_SIZE) std::atomic<size_t> tail_;
    alignas(CACHE_LINE_SIZE) std::atomic<size_t> size_;
};


// Sliding window with running statistics (mean, variance, sum, min, max)
// Maintains O(1) updates using Welford's online algorithm
// Min/max tracking uses O(n) recalculation on eviction (acceptable for typical window sizes)
template<size_t WindowSize>
class SlidingWindowStats {
public:
    SlidingWindowStats()
        : count_(0)
        , sum_(0.0)
        , mean_(0.0)
        , m2_(0.0)
        , min_(std::numeric_limits<double>::max())
        , max_(std::numeric_limits<double>::lowest())
        , min_valid_(true)
        , max_valid_(true)
    {}

    // Add new value, returns evicted value if window is full
    std::optional<double> add(double value) {
        std::optional<double> evicted;

        if (buffer_.full()) {
            auto old = buffer_.peek_oldest();
            if (old) {
                evicted = *old;
                remove_from_stats(*old);

                // Check if evicted value was min or max
                if (*old <= min_) min_valid_ = false;
                if (*old >= max_) max_valid_ = false;
            }
        }

        buffer_.push_evict(value);
        add_to_stats(value);

        // Update min/max with new value
        if (value < min_) {
            min_ = value;
            min_valid_ = true;
        }
        if (value > max_) {
            max_ = value;
            max_valid_ = true;
        }

        return evicted;
    }

    // Current statistics
    double sum() const { return sum_; }
    double mean() const { return count_ > 0 ? mean_ : 0.0; }
    double variance() const {
        return count_ > 1 ? m2_ / (count_ - 1) : 0.0;
    }
    double std_dev() const {
        double var = variance();
        return var > 0 ? std::sqrt(var) : 0.0;
    }
    size_t count() const { return count_; }

    double min() {
        if (count_ == 0) return 0.0;
        if (!min_valid_) recalculate_minmax();
        return min_;
    }

    double max() {
        if (count_ == 0) return 0.0;
        if (!max_valid_) recalculate_minmax();
        return max_;
    }

    // Range (max - min)
    double range() {
        if (count_ == 0) return 0.0;
        return max() - min();
    }

    bool empty() const { return count_ == 0; }
    bool full() const { return buffer_.full(); }
    static constexpr size_t capacity() { return WindowSize; }

    void clear() {
        buffer_.clear();
        count_ = 0;
        sum_ = 0.0;
        mean_ = 0.0;
        m2_ = 0.0;
        min_ = std::numeric_limits<double>::max();
        max_ = std::numeric_limits<double>::lowest();
        min_valid_ = true;
        max_valid_ = true;
    }

private:
    // Welford's online algorithm for mean and variance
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
        min_ = std::numeric_limits<double>::max();
        max_ = std::numeric_limits<double>::lowest();

        // Iterate through buffer to find min/max
        // This is O(n) but only happens when the evicted value was min/max
        size_t sz = buffer_.size();
        for (size_t i = 0; i < sz; ++i) {
            auto val = buffer_.at(i);
            if (val) {
                if (*val < min_) min_ = *val;
                if (*val > max_) max_ = *val;
            }
        }

        min_valid_ = true;
        max_valid_ = true;
    }

    CircularBuffer<double, WindowSize> buffer_;
    size_t count_;
    double sum_;
    double mean_;
    double m2_;  // Sum of squared differences from mean
    double min_;
    double max_;
    bool min_valid_;
    bool max_valid_;
};

}  // namespace lipulse
