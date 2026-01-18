#include "lipulse/circular_buffer.hpp"

namespace lipulse {

// Template instantiations for common types
template class CircularBuffer<double, 1000>;
template class CircularBuffer<double, 10000>;
template class CircularBuffer<uint64_t, 10000>;

template class SlidingWindowStats<100>;
template class SlidingWindowStats<1000>;
template class SlidingWindowStats<10000>;

}  // namespace lipulse
