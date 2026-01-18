#pragma once

#include "types.hpp"
#include <cstring>

namespace lipulse {

// Zero-copy transaction structure - maps directly onto network buffer
// Packed to match binary wire format (no padding)
#pragma pack(push, 1)
struct alignas(CACHE_LINE_SIZE) Transaction {
    uint64_t    sequence_number;    // Monotonic sequence for ordering
    Timestamp   timestamp;          // Nanosecond precision
    ClientId    client_id;          // Client identifier
    PortfolioId portfolio_id;       // Portfolio within client
    InstrumentId instrument_id;     // Financial instrument
    TransactionType type;           // Buy/Sell/Transfer
    uint8_t     reserved[3];        // Alignment padding
    int64_t     quantity;           // Signed for short positions
    int64_t     price_raw;          // Price * 10^8 (FixedDecimal format)
    int64_t     notional_raw;       // Total value = quantity * price

    // Zero-copy parse from network buffer
    static Transaction* from_buffer(void* buffer) {
        return reinterpret_cast<Transaction*>(buffer);
    }

    // Getters for fixed-point values
    FixedDecimal price() const { return FixedDecimal(price_raw); }
    FixedDecimal notional() const { return FixedDecimal(notional_raw); }

    // Check if this is a position-increasing transaction
    bool is_exposure_increasing() const {
        return type == TransactionType::BUY ||
               type == TransactionType::TRANSFER_IN;
    }

    // Check if this is a position-decreasing transaction
    bool is_exposure_decreasing() const {
        return type == TransactionType::SELL ||
               type == TransactionType::TRANSFER_OUT;
    }
};
#pragma pack(pop)

static_assert(sizeof(Transaction) <= CACHE_LINE_SIZE,
              "Transaction should fit in cache line for optimal performance");

}  // namespace lipulse
