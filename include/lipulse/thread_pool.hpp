#pragma once

#include "types.hpp"
#include <thread>
#include <vector>
#include <queue>
#include <functional>
#include <future>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <type_traits>

namespace lipulse {

// High-performance thread pool with task stealing
// Optimized for low-latency financial workloads
class ThreadPool {
public:
    explicit ThreadPool(size_t num_threads = 0)
        : running_(true)
        , active_tasks_(0)
    {
        if (num_threads == 0) {
            num_threads = std::thread::hardware_concurrency();
            if (num_threads == 0) num_threads = 4;  // Fallback
        }

        workers_.reserve(num_threads);
        for (size_t i = 0; i < num_threads; ++i) {
            workers_.emplace_back([this, i]() {
                worker_loop(i);
            });
        }
    }

    ~ThreadPool() {
        shutdown();
    }

    // Non-copyable, non-movable
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    // Submit a task and get a future for the result
    template<typename F, typename... Args>
    auto submit(F&& f, Args&&... args) -> std::future<std::invoke_result_t<F, Args...>> {
        using ReturnType = std::invoke_result_t<F, Args...>;

        auto task = std::make_shared<std::packaged_task<ReturnType()>>(
            std::bind(std::forward<F>(f), std::forward<Args>(args)...)
        );

        std::future<ReturnType> result = task->get_future();

        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (!running_) {
                throw std::runtime_error("ThreadPool is shutting down");
            }
            tasks_.emplace([task]() { (*task)(); });
        }

        condition_.notify_one();
        return result;
    }

    // Submit a task without caring about the result (fire-and-forget)
    template<typename F>
    void execute(F&& f) {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (!running_) return;
            tasks_.emplace(std::forward<F>(f));
        }
        condition_.notify_one();
    }

    // Submit multiple tasks in batch (more efficient for bulk work)
    template<typename Iterator>
    void execute_batch(Iterator begin, Iterator end) {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (!running_) return;
            for (auto it = begin; it != end; ++it) {
                tasks_.emplace(*it);
            }
        }
        condition_.notify_all();
    }

    // Wait for all queued tasks to complete
    void wait_all() {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        completion_.wait(lock, [this]() {
            return tasks_.empty() && active_tasks_.load() == 0;
        });
    }

    // Graceful shutdown - finish all queued tasks
    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (!running_) return;
            running_ = false;
        }
        condition_.notify_all();

        for (auto& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
        workers_.clear();
    }

    // Get number of worker threads
    size_t size() const { return workers_.size(); }

    // Get number of pending tasks
    size_t pending() const {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        return tasks_.size();
    }

    // Get number of currently executing tasks
    size_t active() const {
        return active_tasks_.load(std::memory_order_relaxed);
    }

    // Check if pool is running
    bool is_running() const { return running_; }

private:
    void worker_loop(size_t worker_id) {
        (void)worker_id;  // Can be used for per-thread affinity

        while (true) {
            std::function<void()> task;

            {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                condition_.wait(lock, [this]() {
                    return !running_ || !tasks_.empty();
                });

                if (!running_ && tasks_.empty()) {
                    return;
                }

                task = std::move(tasks_.front());
                tasks_.pop();
                active_tasks_.fetch_add(1, std::memory_order_relaxed);
            }

            // Execute task outside of lock
            task();

            active_tasks_.fetch_sub(1, std::memory_order_relaxed);
            completion_.notify_all();
        }
    }

    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> tasks_;

    mutable std::mutex queue_mutex_;
    std::condition_variable condition_;
    std::condition_variable completion_;

    std::atomic<bool> running_;
    std::atomic<size_t> active_tasks_;
};


// Parallel for-each with automatic work partitioning
template<typename Iterator, typename Func>
void parallel_for_each(ThreadPool& pool, Iterator begin, Iterator end, Func&& func) {
    size_t total = std::distance(begin, end);
    if (total == 0) return;

    size_t num_threads = pool.size();
    size_t chunk_size = (total + num_threads - 1) / num_threads;

    std::vector<std::future<void>> futures;
    futures.reserve(num_threads);

    Iterator chunk_begin = begin;
    for (size_t i = 0; i < num_threads && chunk_begin != end; ++i) {
        Iterator chunk_end = chunk_begin;
        size_t remaining = std::distance(chunk_begin, end);
        std::advance(chunk_end, std::min(chunk_size, remaining));

        futures.push_back(pool.submit([chunk_begin, chunk_end, &func]() {
            for (auto it = chunk_begin; it != chunk_end; ++it) {
                func(*it);
            }
        }));

        chunk_begin = chunk_end;
    }

    for (auto& f : futures) {
        f.get();
    }
}


// Parallel reduce with automatic work partitioning
template<typename Iterator, typename T, typename BinaryOp>
T parallel_reduce(ThreadPool& pool, Iterator begin, Iterator end, T init, BinaryOp&& op) {
    size_t total = std::distance(begin, end);
    if (total == 0) return init;

    size_t num_threads = pool.size();
    size_t chunk_size = (total + num_threads - 1) / num_threads;

    std::vector<std::future<T>> futures;
    futures.reserve(num_threads);

    Iterator chunk_begin = begin;
    for (size_t i = 0; i < num_threads && chunk_begin != end; ++i) {
        Iterator chunk_end = chunk_begin;
        size_t remaining = std::distance(chunk_begin, end);
        std::advance(chunk_end, std::min(chunk_size, remaining));

        futures.push_back(pool.submit([chunk_begin, chunk_end, &op]() {
            T local_result{};
            bool first = true;
            for (auto it = chunk_begin; it != chunk_end; ++it) {
                if (first) {
                    local_result = *it;
                    first = false;
                } else {
                    local_result = op(local_result, *it);
                }
            }
            return local_result;
        }));

        chunk_begin = chunk_end;
    }

    T result = init;
    for (auto& f : futures) {
        result = op(result, f.get());
    }
    return result;
}


// Work-stealing deque for advanced scheduling (per-thread work queue)
template<typename T>
class WorkStealingDeque {
public:
    WorkStealingDeque(size_t capacity = 4096)
        : buffer_(capacity)
        , capacity_(capacity)
        , top_(0)
        , bottom_(0)
    {}

    // Push to bottom (owner thread only)
    bool push(const T& item) {
        size_t b = bottom_.load(std::memory_order_relaxed);
        size_t t = top_.load(std::memory_order_acquire);

        if (b - t >= capacity_) {
            return false;  // Full
        }

        buffer_[b % capacity_] = item;
        std::atomic_thread_fence(std::memory_order_release);
        bottom_.store(b + 1, std::memory_order_relaxed);
        return true;
    }

    // Pop from bottom (owner thread only)
    std::optional<T> pop() {
        size_t b = bottom_.load(std::memory_order_relaxed) - 1;
        bottom_.store(b, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        size_t t = top_.load(std::memory_order_relaxed);

        if (t <= b) {
            T item = buffer_[b % capacity_];
            if (t == b) {
                // Last element - need CAS
                if (!top_.compare_exchange_strong(t, t + 1,
                    std::memory_order_seq_cst, std::memory_order_relaxed)) {
                    bottom_.store(b + 1, std::memory_order_relaxed);
                    return std::nullopt;
                }
                bottom_.store(b + 1, std::memory_order_relaxed);
            }
            return item;
        } else {
            bottom_.store(b + 1, std::memory_order_relaxed);
            return std::nullopt;
        }
    }

    // Steal from top (other threads)
    std::optional<T> steal() {
        size_t t = top_.load(std::memory_order_acquire);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        size_t b = bottom_.load(std::memory_order_acquire);

        if (t < b) {
            T item = buffer_[t % capacity_];
            if (!top_.compare_exchange_strong(t, t + 1,
                std::memory_order_seq_cst, std::memory_order_relaxed)) {
                return std::nullopt;  // Failed to steal
            }
            return item;
        }
        return std::nullopt;  // Empty
    }

    size_t size() const {
        size_t b = bottom_.load(std::memory_order_relaxed);
        size_t t = top_.load(std::memory_order_relaxed);
        return b > t ? b - t : 0;
    }

    bool empty() const { return size() == 0; }

private:
    std::vector<T> buffer_;
    size_t capacity_;
    alignas(CACHE_LINE_SIZE) std::atomic<size_t> top_;
    alignas(CACHE_LINE_SIZE) std::atomic<size_t> bottom_;
};

}  // namespace lipulse
