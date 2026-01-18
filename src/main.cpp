#include "lipulse/risk_engine.hpp"
#include "lipulse/transaction.hpp"
#include "lipulse/types.hpp"
#include "lipulse/simd_operations.hpp"

#include <iostream>
#include <iomanip>
#include <chrono>
#include <thread>
#include <vector>
#include <random>

using namespace lipulse;

void print_banner() {
    std::cout << R"(
  _     _             _
 | |   (_)_ __  _   _| |___  ___
 | |   | | '_ \| | | | / __|/ _ \
 | |___| | |_) | |_| | \__ \  __/
 |_____|_| .__/ \__,_|_|___/\___|
         |_|

 Real-Time Risk & Compliance Engine v0.1.0
 ==========================================
)" << std::endl;
}

void print_simd_info() {
    std::cout << " SIMD Capability: " << simd::get_simd_info() << std::endl;
    std::cout << " SIMD Width:      " << SIMD_WIDTH << " doubles/operation" << std::endl;
    std::cout << " Cache Line:      " << CACHE_LINE_SIZE << " bytes" << std::endl;
    std::cout << std::endl;
}

// Generate synthetic transactions for demonstration
std::vector<Transaction> generate_test_transactions(size_t count) {
    std::vector<Transaction> transactions;
    transactions.reserve(count);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<uint64_t> client_dist(1, 100);
    std::uniform_int_distribution<uint32_t> portfolio_dist(1, 1000);
    std::uniform_int_distribution<uint32_t> instrument_dist(1, 50);
    std::uniform_int_distribution<int64_t> quantity_dist(1, 1000);
    std::uniform_real_distribution<double> price_dist(10.0, 500.0);

    for (size_t i = 0; i < count; ++i) {
        Transaction txn{};
        txn.sequence_number = i;
        txn.timestamp = std::chrono::high_resolution_clock::now();
        txn.client_id = client_dist(gen);
        txn.portfolio_id = portfolio_dist(gen);
        txn.instrument_id = instrument_dist(gen);
        txn.type = (i % 3 == 0) ? TransactionType::SELL : TransactionType::BUY;
        txn.quantity = quantity_dist(gen);
        txn.price_raw = FixedDecimal::from_double(price_dist(gen)).raw_value;
        txn.notional_raw = txn.quantity * txn.price_raw / FixedDecimal::SCALE;

        transactions.push_back(txn);
    }

    return transactions;
}

int main(int argc, char* argv[]) {
    print_banner();
    print_simd_info();

    // Parse arguments
    size_t num_transactions = 100000;
    if (argc > 1) {
        num_transactions = std::stoull(argv[1]);
    }

    std::cout << " Running with " << num_transactions << " transactions...\n" << std::endl;

    // Configure risk limits
    RiskLimits limits;
    limits.max_single_trade_value = 500'000.0;      // $500K per trade
    limits.max_portfolio_exposure = 5'000'000.0;    // $5M per portfolio
    limits.max_client_exposure = 50'000'000.0;      // $50M per client
    limits.max_trades_per_second = 10000;           // 10K TPS rate limit

    // Create risk engine
    RiskEngine engine(limits);

    // Set alert callback
    engine.set_alert_callback([](ClientId client, PortfolioId portfolio,
                                  RiskLevel level, const char* reason) {
        if (level >= RiskLevel::HIGH) {
            std::cerr << "[ALERT] Client " << client
                      << " Portfolio " << portfolio
                      << " - " << reason << std::endl;
        }
    });

    // Start engine
    engine.start();

    // Generate test transactions
    std::cout << " Generating test data..." << std::endl;
    auto transactions = generate_test_transactions(num_transactions);

    // Process transactions and measure performance
    std::cout << " Processing transactions..." << std::endl;

    auto start = std::chrono::high_resolution_clock::now();

    size_t approved = 0;
    size_t rejected = 0;

    for (const auto& txn : transactions) {
        auto result = engine.check_transaction(txn);
        if (result.approved) {
            ++approved;
        } else {
            ++rejected;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

    // Print results
    std::cout << "\n ==========================================\n";
    std::cout << " Results:\n";
    std::cout << " ==========================================\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << " Transactions Processed: " << num_transactions << std::endl;
    std::cout << " Approved:               " << approved << std::endl;
    std::cout << " Rejected:               " << rejected << std::endl;
    std::cout << " Total Time:             " << duration.count() / 1000.0 << " ms" << std::endl;
    std::cout << " Throughput:             "
              << (num_transactions * 1'000'000.0 / duration.count())
              << " transactions/sec" << std::endl;
    std::cout << " Avg Latency:            " << engine.get_avg_latency_ns() << " ns" << std::endl;
    std::cout << " Total Exposure:         $" << engine.get_total_exposure() / 1'000'000.0
              << " M" << std::endl;
    std::cout << " ==========================================\n" << std::endl;

    // Stop engine
    engine.stop();

    return 0;
}
