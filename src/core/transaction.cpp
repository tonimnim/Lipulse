#include "lipulse/transaction.hpp"

namespace lipulse {

// Static assertions to verify struct layout
static_assert(offsetof(Transaction, sequence_number) == 0);
static_assert(offsetof(Transaction, client_id) == 16);

}  // namespace lipulse
