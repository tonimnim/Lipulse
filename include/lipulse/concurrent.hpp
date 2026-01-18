#pragma once

#include "types.hpp"
#include <atomic>
#include <vector>
#include <array>
#include <optional>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <functional>
#include <cmath>
#include <limits>
#include <cstring>
#include <thread>

namespace lipulse {

// =============================================================================
// MPMC Bounded Queue - Multi-Producer Multi-Consumer lock-free queue
// =============================================================================

template<typename T, size_t Capacity = 65536>
class MPMCQueue {
    static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be power of 2");

public:
    MPMCQueue() : head_(0), tail_(0) {
        for (size_t i = 0; i < Capacity; ++i) {
            slots_[i].sequence.store(i, std::memory_order_relaxed);
        }
    }

    // Try to push an item, returns false if queue is full
    bool try_push(const T& item) {
        Slot* slot;
        size_t pos = head_.load(std::memory_order_relaxed);

        while (true) {
            slot = &slots_[pos & MASK];
            size_t seq = slot->sequence.load(std::memory_order_acquire);
            intptr_t diff = static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos);

            if (diff == 0) {
                if (head_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                return false;  // Queue full
            } else {
                pos = head_.load(std::memory_order_relaxed);
            }
        }

        slot->data = item;
        slot->sequence.store(pos + 1, std::memory_order_release);
        return true;
    }

    // Try to pop an item, returns empty optional if queue is empty
    std::optional<T> try_pop() {
        Slot* slot;
        size_t pos = tail_.load(std::memory_order_relaxed);

        while (true) {
            slot = &slots_[pos & MASK];
            size_t seq = slot->sequence.load(std::memory_order_acquire);
            intptr_t diff = static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos + 1);

            if (diff == 0) {
                if (tail_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                return std::nullopt;  // Queue empty
            } else {
                pos = tail_.load(std::memory_order_relaxed);
            }
        }

        T result = std::move(slot->data);
        slot->sequence.store(pos + MASK + 1, std::memory_order_release);
        return result;
    }

    // Blocking push with spin
    void push(const T& item) {
        while (!try_push(item)) {
            std::this_thread::yield();
        }
    }

    // Blocking pop with spin
    T pop() {
        std::optional<T> result;
        while (!(result = try_pop())) {
            std::this_thread::yield();
        }
        return std::move(*result);
    }

    size_t size() const {
        size_t h = head_.load(std::memory_order_relaxed);
        size_t t = tail_.load(std::memory_order_relaxed);
        return h >= t ? h - t : 0;
    }

    bool empty() const { return size() == 0; }
    static constexpr size_t capacity() { return Capacity; }

private:
    static constexpr size_t MASK = Capacity - 1;

    struct alignas(CACHE_LINE_SIZE) Slot {
        std::atomic<size_t> sequence;
        T data;
    };

    std::array<Slot, Capacity> slots_;
    alignas(CACHE_LINE_SIZE) std::atomic<size_t> head_;
    alignas(CACHE_LINE_SIZE) std::atomic<size_t> tail_;
};


// =============================================================================
// Thread-Safe Aggregators - Lock-free atomic accumulators
// =============================================================================

// Atomic accumulator for doubles using CAS
class AtomicDouble {
public:
    AtomicDouble(double initial = 0.0) {
        value_.store(to_bits(initial), std::memory_order_relaxed);
    }

    double load() const {
        return from_bits(value_.load(std::memory_order_acquire));
    }

    void store(double val) {
        value_.store(to_bits(val), std::memory_order_release);
    }

    double fetch_add(double delta) {
        uint64_t old_bits = value_.load(std::memory_order_relaxed);
        uint64_t new_bits;
        do {
            double old_val = from_bits(old_bits);
            new_bits = to_bits(old_val + delta);
        } while (!value_.compare_exchange_weak(old_bits, new_bits,
                    std::memory_order_release, std::memory_order_relaxed));
        return from_bits(old_bits);
    }

    void add(double delta) {
        fetch_add(delta);
    }

    double exchange(double val) {
        return from_bits(value_.exchange(to_bits(val), std::memory_order_acq_rel));
    }

    // Atomically update to new value if it's less than current
    void update_min(double val) {
        uint64_t val_bits = to_bits(val);
        uint64_t old_bits = value_.load(std::memory_order_relaxed);
        while (val < from_bits(old_bits)) {
            if (value_.compare_exchange_weak(old_bits, val_bits,
                    std::memory_order_release, std::memory_order_relaxed)) {
                break;
            }
        }
    }

    // Atomically update to new value if it's greater than current
    void update_max(double val) {
        uint64_t val_bits = to_bits(val);
        uint64_t old_bits = value_.load(std::memory_order_relaxed);
        while (val > from_bits(old_bits)) {
            if (value_.compare_exchange_weak(old_bits, val_bits,
                    std::memory_order_release, std::memory_order_relaxed)) {
                break;
            }
        }
    }

private:
    static uint64_t to_bits(double val) {
        uint64_t bits;
        std::memcpy(&bits, &val, sizeof(val));
        return bits;
    }

    static double from_bits(uint64_t bits) {
        double val;
        std::memcpy(&val, &bits, sizeof(val));
        return val;
    }

    std::atomic<uint64_t> value_;
};


// Thread-safe running statistics aggregator
class ConcurrentStats {
public:
    ConcurrentStats()
        : count_(0)
        , sum_(0.0)
        , sum_sq_(0.0)
        , min_(std::numeric_limits<double>::max())
        , max_(std::numeric_limits<double>::lowest())
    {}

    void add(double value) {
        count_.fetch_add(1, std::memory_order_relaxed);
        sum_.add(value);
        sum_sq_.add(value * value);
        min_.update_min(value);
        max_.update_max(value);
    }

    size_t count() const { return count_.load(std::memory_order_relaxed); }
    double sum() const { return sum_.load(); }
    double mean() const {
        size_t n = count();
        return n > 0 ? sum() / n : 0.0;
    }
    double variance() const {
        size_t n = count();
        if (n < 2) return 0.0;
        double m = mean();
        return (sum_sq_.load() / n) - (m * m);
    }
    double std_dev() const { return std::sqrt(variance()); }
    double min() const { return min_.load(); }
    double max() const { return max_.load(); }

    void reset() {
        count_.store(0, std::memory_order_relaxed);
        sum_.store(0.0);
        sum_sq_.store(0.0);
        min_.store(std::numeric_limits<double>::max());
        max_.store(std::numeric_limits<double>::lowest());
    }

    // Merge another stats object into this one
    void merge(const ConcurrentStats& other) {
        count_.fetch_add(other.count(), std::memory_order_relaxed);
        sum_.add(other.sum());
        sum_sq_.add(other.sum_sq_.load());
        min_.update_min(other.min());
        max_.update_max(other.max());
    }

private:
    std::atomic<size_t> count_;
    AtomicDouble sum_;
    AtomicDouble sum_sq_;
    AtomicDouble min_;
    AtomicDouble max_;
};


// Partitioned counter for reduced contention
template<size_t NumPartitions = 16>
class PartitionedCounter {
public:
    PartitionedCounter() {
        for (auto& p : partitions_) {
            p.value.store(0, std::memory_order_relaxed);
        }
    }

    void increment(size_t delta = 1) {
        size_t idx = get_partition_index();
        partitions_[idx].value.fetch_add(delta, std::memory_order_relaxed);
    }

    void decrement(size_t delta = 1) {
        size_t idx = get_partition_index();
        partitions_[idx].value.fetch_sub(delta, std::memory_order_relaxed);
    }

    size_t get() const {
        size_t total = 0;
        for (const auto& p : partitions_) {
            total += p.value.load(std::memory_order_relaxed);
        }
        return total;
    }

    void reset() {
        for (auto& p : partitions_) {
            p.value.store(0, std::memory_order_relaxed);
        }
    }

private:
    size_t get_partition_index() const {
        // Use thread ID hash for distribution
        static thread_local size_t cached_idx =
            std::hash<std::thread::id>{}(std::this_thread::get_id()) % NumPartitions;
        return cached_idx;
    }

    struct alignas(CACHE_LINE_SIZE) Partition {
        std::atomic<size_t> value;
    };

    std::array<Partition, NumPartitions> partitions_;
};


// =============================================================================
// Concurrent Hash Map - Striped locking for scalable concurrent access
// =============================================================================

template<typename K, typename V, size_t NumStripes = 64>
class ConcurrentMap {
public:
    ConcurrentMap() = default;

    // Insert or update a value
    void insert_or_update(const K& key, const V& value) {
        size_t stripe = get_stripe(key);
        std::unique_lock lock(mutexes_[stripe]);
        maps_[stripe][key] = value;
    }

    // Insert or update using a function
    template<typename UpdateFn>
    void update(const K& key, UpdateFn&& fn) {
        size_t stripe = get_stripe(key);
        std::unique_lock lock(mutexes_[stripe]);
        fn(maps_[stripe][key]);
    }

    // Get a value, returns default if not found
    V get(const K& key, const V& default_val = V{}) const {
        size_t stripe = get_stripe(key);
        std::shared_lock lock(mutexes_[stripe]);
        auto it = maps_[stripe].find(key);
        return it != maps_[stripe].end() ? it->second : default_val;
    }

    // Get a value, returns empty optional if not found
    std::optional<V> find(const K& key) const {
        size_t stripe = get_stripe(key);
        std::shared_lock lock(mutexes_[stripe]);
        auto it = maps_[stripe].find(key);
        if (it != maps_[stripe].end()) {
            return it->second;
        }
        return std::nullopt;
    }

    // Check if key exists
    bool contains(const K& key) const {
        size_t stripe = get_stripe(key);
        std::shared_lock lock(mutexes_[stripe]);
        return maps_[stripe].find(key) != maps_[stripe].end();
    }

    // Remove a key
    bool erase(const K& key) {
        size_t stripe = get_stripe(key);
        std::unique_lock lock(mutexes_[stripe]);
        return maps_[stripe].erase(key) > 0;
    }

    // Get total size (approximate, due to concurrent modifications)
    size_t size() const {
        size_t total = 0;
        for (size_t i = 0; i < NumStripes; ++i) {
            std::shared_lock lock(mutexes_[i]);
            total += maps_[i].size();
        }
        return total;
    }

    // Clear all entries
    void clear() {
        for (size_t i = 0; i < NumStripes; ++i) {
            std::unique_lock lock(mutexes_[i]);
            maps_[i].clear();
        }
    }

    // Iterate over all entries (takes snapshot to avoid long locks)
    template<typename Fn>
    void for_each(Fn&& fn) const {
        for (size_t i = 0; i < NumStripes; ++i) {
            std::vector<std::pair<K, V>> snapshot;
            {
                std::shared_lock lock(mutexes_[i]);
                snapshot.reserve(maps_[i].size());
                for (const auto& [k, v] : maps_[i]) {
                    snapshot.emplace_back(k, v);
                }
            }
            for (const auto& [k, v] : snapshot) {
                fn(k, v);
            }
        }
    }

    // Get or create with factory function
    template<typename Factory>
    V& get_or_create(const K& key, Factory&& factory) {
        size_t stripe = get_stripe(key);
        std::unique_lock lock(mutexes_[stripe]);
        auto [it, inserted] = maps_[stripe].try_emplace(key);
        if (inserted) {
            it->second = factory();
        }
        return it->second;
    }

private:
    size_t get_stripe(const K& key) const {
        return std::hash<K>{}(key) % NumStripes;
    }

    mutable std::array<std::shared_mutex, NumStripes> mutexes_;
    std::array<std::unordered_map<K, V>, NumStripes> maps_;
};


// =============================================================================
// Spinlock - Low-latency lock for very short critical sections
// =============================================================================

class Spinlock {
public:
    void lock() {
        while (flag_.test_and_set(std::memory_order_acquire)) {
            // Spin with pause instruction hint
            #if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
            #endif
        }
    }

    bool try_lock() {
        return !flag_.test_and_set(std::memory_order_acquire);
    }

    void unlock() {
        flag_.clear(std::memory_order_release);
    }

private:
    std::atomic_flag flag_ = ATOMIC_FLAG_INIT;
};


// =============================================================================
// Seqlock - Reader-writer lock for frequently-read data
// =============================================================================

template<typename T>
class Seqlock {
public:
    Seqlock() : seq_(0) {}
    explicit Seqlock(const T& value) : data_(value), seq_(0) {}

    // Write (exclusive access required externally)
    void write(const T& value) {
        seq_.fetch_add(1, std::memory_order_release);
        data_ = value;
        seq_.fetch_add(1, std::memory_order_release);
    }

    // Read (lock-free, may retry on concurrent write)
    T read() const {
        T result;
        size_t seq0, seq1;
        do {
            seq0 = seq_.load(std::memory_order_acquire);
            result = data_;
            std::atomic_thread_fence(std::memory_order_acquire);
            seq1 = seq_.load(std::memory_order_relaxed);
        } while (seq0 != seq1 || (seq0 & 1));
        return result;
    }

private:
    T data_;
    mutable std::atomic<size_t> seq_;
};

}  // namespace lipulse
