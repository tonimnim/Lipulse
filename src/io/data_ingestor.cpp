#include "lipulse/transaction.hpp"
#include "lipulse/types.hpp"
#include <vector>
#include <queue>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <fstream>
#include <sstream>
#include <functional>

namespace lipulse {

// Lock-free queue for high-performance transaction ingestion
template<typename T, size_t Capacity = 1024 * 1024>  // 1M transaction queue
class LockFreeQueue {
public:
    LockFreeQueue() : head_(0), tail_(0) {
        buffer_.resize(Capacity);
    }

    bool push(const T& item) {
        size_t head = head_.load(std::memory_order_relaxed);
        size_t next_head = (head + 1) % Capacity;

        if (next_head == tail_.load(std::memory_order_acquire)) {
            return false;  // Queue full
        }

        buffer_[head] = item;
        head_.store(next_head, std::memory_order_release);
        return true;
    }

    bool pop(T& item) {
        size_t tail = tail_.load(std::memory_order_relaxed);

        if (tail == head_.load(std::memory_order_acquire)) {
            return false;  // Queue empty
        }

        item = buffer_[tail];
        tail_.store((tail + 1) % Capacity, std::memory_order_release);
        return true;
    }

    size_t size() const {
        size_t head = head_.load(std::memory_order_acquire);
        size_t tail = tail_.load(std::memory_order_acquire);
        return (head >= tail) ? (head - tail) : (Capacity - tail + head);
    }

    bool empty() const { return size() == 0; }

private:
    std::vector<T> buffer_;
    alignas(CACHE_LINE_SIZE) std::atomic<size_t> head_;
    alignas(CACHE_LINE_SIZE) std::atomic<size_t> tail_;
};


// High-performance data ingestor
// Simulates receiving transactions from network or file
class DataIngestor {
public:
    using TransactionHandler = std::function<void(const Transaction&)>;

    DataIngestor() : running_(false), transactions_ingested_(0) {}

    ~DataIngestor() {
        stop();
    }

    void set_handler(TransactionHandler handler) {
        handler_ = std::move(handler);
    }

    void start(size_t num_worker_threads = 4) {
        if (running_.exchange(true)) {
            return;
        }

        for (size_t i = 0; i < num_worker_threads; ++i) {
            workers_.emplace_back([this]() {
                worker_loop();
            });
        }
    }

    void stop() {
        if (!running_.exchange(false)) {
            return;
        }

        cv_.notify_all();

        for (auto& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
        workers_.clear();
    }

    // Ingest from binary buffer (zero-copy path)
    void ingest_binary(const void* data, size_t size) {
        const Transaction* txn = static_cast<const Transaction*>(data);
        size_t count = size / sizeof(Transaction);

        for (size_t i = 0; i < count; ++i) {
            queue_.push(txn[i]);
        }

        cv_.notify_one();
    }

    // Generate synthetic transactions for testing/benchmarking
    void generate_synthetic(size_t count) {
        for (size_t i = 0; i < count; ++i) {
            Transaction txn{};
            txn.sequence_number = i;
            txn.timestamp = std::chrono::high_resolution_clock::now();
            txn.client_id = (i % 1000) + 1;  // 1000 clients
            txn.portfolio_id = (i % 10000) + 1;  // 10000 portfolios
            txn.instrument_id = (i % 500) + 1;  // 500 instruments
            txn.type = (i % 2 == 0) ? TransactionType::BUY : TransactionType::SELL;
            txn.quantity = 100 + (i % 1000);
            txn.price_raw = FixedDecimal::from_double(50.0 + (i % 100)).raw_value;
            txn.notional_raw = txn.quantity * txn.price_raw / FixedDecimal::SCALE;

            queue_.push(txn);
        }

        cv_.notify_all();
    }

    // Load transactions from CSV file
    size_t load_csv(const std::string& filename) {
        std::ifstream file(filename);
        if (!file.is_open()) {
            return 0;
        }

        std::string line;
        size_t count = 0;

        // Skip header
        std::getline(file, line);

        while (std::getline(file, line)) {
            Transaction txn = parse_csv_line(line);
            if (queue_.push(txn)) {
                ++count;
            }
        }

        cv_.notify_all();
        return count;
    }

    size_t get_transactions_ingested() const {
        return transactions_ingested_.load(std::memory_order_relaxed);
    }

    size_t get_queue_size() const {
        return queue_.size();
    }

private:
    void worker_loop() {
        while (running_.load(std::memory_order_relaxed)) {
            Transaction txn;
            if (queue_.pop(txn)) {
                if (handler_) {
                    handler_(txn);
                }
                transactions_ingested_.fetch_add(1, std::memory_order_relaxed);
            } else {
                std::unique_lock lock(mutex_);
                cv_.wait_for(lock, std::chrono::milliseconds(1), [this]() {
                    return !queue_.empty() || !running_.load(std::memory_order_relaxed);
                });
            }
        }
    }

    Transaction parse_csv_line(const std::string& line) {
        Transaction txn{};
        std::stringstream ss(line);
        std::string field;

        // Format: sequence,client_id,portfolio_id,instrument_id,type,quantity,price
        if (std::getline(ss, field, ',')) txn.sequence_number = std::stoull(field);
        if (std::getline(ss, field, ',')) txn.client_id = std::stoull(field);
        if (std::getline(ss, field, ',')) txn.portfolio_id = std::stoul(field);
        if (std::getline(ss, field, ',')) txn.instrument_id = std::stoul(field);
        if (std::getline(ss, field, ',')) {
            txn.type = (field == "BUY") ? TransactionType::BUY : TransactionType::SELL;
        }
        if (std::getline(ss, field, ',')) txn.quantity = std::stoll(field);
        if (std::getline(ss, field, ',')) {
            txn.price_raw = FixedDecimal::from_double(std::stod(field)).raw_value;
        }

        txn.timestamp = std::chrono::high_resolution_clock::now();
        txn.notional_raw = txn.quantity * txn.price_raw / FixedDecimal::SCALE;

        return txn;
    }

    LockFreeQueue<Transaction> queue_;
    TransactionHandler handler_;

    std::atomic<bool> running_;
    std::atomic<size_t> transactions_ingested_;

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable cv_;
};

}  // namespace lipulse
