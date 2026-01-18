#pragma once

#include "types.hpp"
#include <cmath>
#include <algorithm>
#include <array>
#include <cstdlib>

// Include SIMD intrinsics based on available instruction set
#if defined(LIPULSE_AVX512)
    #include <immintrin.h>
    #define LIPULSE_SIMD_WIDTH 8
    #define LIPULSE_SIMD_WIDTH_16 16
#elif defined(LIPULSE_AVX2)
    #include <immintrin.h>
    #define LIPULSE_SIMD_WIDTH 4
    #define LIPULSE_SIMD_WIDTH_16 16
#else
    #define LIPULSE_SIMD_WIDTH 1
    #define LIPULSE_SIMD_WIDTH_16 1
#endif

namespace lipulse::simd {

// =============================================================================
// Memory Alignment Utilities
// =============================================================================

// Aligned memory allocation for SIMD operations
inline void* aligned_alloc(size_t size) {
    #ifdef _WIN32
        return _aligned_malloc(size, AVX512_ALIGNMENT);
    #else
        return std::aligned_alloc(AVX512_ALIGNMENT, size);
    #endif
}

inline void aligned_free(void* ptr) {
    #ifdef _WIN32
        _aligned_free(ptr);
    #else
        std::free(ptr);
    #endif
}

// RAII wrapper for aligned memory
template<typename T>
class AlignedBuffer {
public:
    explicit AlignedBuffer(size_t count)
        : data_(static_cast<T*>(aligned_alloc(count * sizeof(T))))
        , size_(count)
    {}

    ~AlignedBuffer() {
        if (data_) aligned_free(data_);
    }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    T* data() { return data_; }
    const T* data() const { return data_; }
    size_t size() const { return size_; }
    T& operator[](size_t i) { return data_[i]; }
    const T& operator[](size_t i) const { return data_[i]; }

private:
    T* data_;
    size_t size_;
};

// =============================================================================
// Cache-Line Optimized Portfolio Batch (64-byte aligned)
// Processes 16 portfolios in parallel for maximum throughput
// =============================================================================

struct alignas(CACHE_LINE_SIZE) PortfolioBatch16 {
    alignas(64) double values[16];       // Portfolio values
    alignas(64) double volatilities[16]; // Portfolio volatilities
    alignas(64) double exposures[16];    // Current exposures
    alignas(64) double var_results[16];  // VaR calculation results
    alignas(64) double limits[16];       // Risk limits
    alignas(64) uint64_t flags[16];      // Status flags (1 = breach)

    void clear() {
        std::fill(std::begin(values), std::end(values), 0.0);
        std::fill(std::begin(volatilities), std::end(volatilities), 0.0);
        std::fill(std::begin(exposures), std::end(exposures), 0.0);
        std::fill(std::begin(var_results), std::end(var_results), 0.0);
        std::fill(std::begin(limits), std::end(limits), 0.0);
        std::fill(std::begin(flags), std::end(flags), 0);
    }
};


#if defined(LIPULSE_AVX512)

// ============================================================
// AVX-512 SIMD Operations - Process 8 doubles simultaneously
// ============================================================

// Prefetch hint for upcoming data access
inline void prefetch_l1(const void* addr) {
    _mm_prefetch(static_cast<const char*>(addr), _MM_HINT_T0);
}

inline void prefetch_l2(const void* addr) {
    _mm_prefetch(static_cast<const char*>(addr), _MM_HINT_T1);
}

// Calculate sum of 8 portfolio values at once
inline double sum_8_doubles(const double* values) {
    __m512d vec = _mm512_load_pd(values);
    return _mm512_reduce_add_pd(vec);
}

// Calculate sum of 16 portfolio values (two AVX-512 registers)
inline double sum_16_doubles(const double* values) {
    __m512d vec0 = _mm512_load_pd(values);
    __m512d vec1 = _mm512_load_pd(values + 8);
    __m512d sum = _mm512_add_pd(vec0, vec1);
    return _mm512_reduce_add_pd(sum);
}

// Calculate VaR for 8 portfolios simultaneously using FMA
inline void calculate_var_8(
    const double* portfolio_values,
    const double* volatilities,
    double confidence_z,
    double time_horizon,
    double* var_out
) {
    __m512d values = _mm512_load_pd(portfolio_values);
    __m512d vols = _mm512_load_pd(volatilities);

    double sqrt_time = std::sqrt(time_horizon);
    __m512d z_sqrt_t = _mm512_set1_pd(confidence_z * sqrt_time);

    // VaR = Value * Volatility * Z * sqrt(T)
    __m512d var = _mm512_mul_pd(values, vols);
    var = _mm512_mul_pd(var, z_sqrt_t);

    _mm512_store_pd(var_out, var);
}

// Calculate VaR for 16 portfolios simultaneously (two AVX-512 registers)
inline void calculate_var_16(
    const double* portfolio_values,
    const double* volatilities,
    double confidence_z,
    double time_horizon,
    double* var_out
) {
    // Prefetch next batch
    prefetch_l1(portfolio_values + 16);
    prefetch_l1(volatilities + 16);

    // Load 16 values using two registers
    __m512d values0 = _mm512_load_pd(portfolio_values);
    __m512d values1 = _mm512_load_pd(portfolio_values + 8);
    __m512d vols0 = _mm512_load_pd(volatilities);
    __m512d vols1 = _mm512_load_pd(volatilities + 8);

    double sqrt_time = std::sqrt(time_horizon);
    __m512d z_sqrt_t = _mm512_set1_pd(confidence_z * sqrt_time);

    // Calculate VaR for all 16
    __m512d var0 = _mm512_mul_pd(values0, vols0);
    __m512d var1 = _mm512_mul_pd(values1, vols1);
    var0 = _mm512_mul_pd(var0, z_sqrt_t);
    var1 = _mm512_mul_pd(var1, z_sqrt_t);

    _mm512_store_pd(var_out, var0);
    _mm512_store_pd(var_out + 8, var1);
}

// Process entire PortfolioBatch16 structure
inline void process_portfolio_batch_16(
    PortfolioBatch16& batch,
    double confidence_z,
    double time_horizon
) {
    calculate_var_16(batch.values, batch.volatilities,
                     confidence_z, time_horizon, batch.var_results);

    // Check limit breaches
    __m512d limits0 = _mm512_load_pd(batch.limits);
    __m512d limits1 = _mm512_load_pd(batch.limits + 8);
    __m512d var0 = _mm512_load_pd(batch.var_results);
    __m512d var1 = _mm512_load_pd(batch.var_results + 8);

    __mmask8 breach0 = _mm512_cmp_pd_mask(var0, limits0, _CMP_GT_OQ);
    __mmask8 breach1 = _mm512_cmp_pd_mask(var1, limits1, _CMP_GT_OQ);

    // Store breach flags
    for (int i = 0; i < 8; ++i) {
        batch.flags[i] = (breach0 >> i) & 1;
        batch.flags[i + 8] = (breach1 >> i) & 1;
    }
}

// Sum exposure across 8 portfolios
inline double sum_exposure_8(const double* exposures) {
    __m512d vec = _mm512_load_pd(exposures);
    return _mm512_reduce_add_pd(vec);
}

// Sum exposure across 16 portfolios
inline double sum_exposure_16(const double* exposures) {
    return sum_16_doubles(exposures);
}

// Check if any of 8 values exceeds threshold
inline bool any_exceeds_threshold_8(const double* values, double threshold) {
    __m512d vec = _mm512_load_pd(values);
    __m512d thresh = _mm512_set1_pd(threshold);
    __mmask8 mask = _mm512_cmp_pd_mask(vec, thresh, _CMP_GT_OQ);
    return mask != 0;
}

// Check if any of 16 values exceeds threshold
inline bool any_exceeds_threshold_16(const double* values, double threshold) {
    __m512d vec0 = _mm512_load_pd(values);
    __m512d vec1 = _mm512_load_pd(values + 8);
    __m512d thresh = _mm512_set1_pd(threshold);
    __mmask8 mask0 = _mm512_cmp_pd_mask(vec0, thresh, _CMP_GT_OQ);
    __mmask8 mask1 = _mm512_cmp_pd_mask(vec1, thresh, _CMP_GT_OQ);
    return (mask0 | mask1) != 0;
}

// Find maximum value across 8 portfolios
inline double max_8_doubles(const double* values) {
    __m512d vec = _mm512_load_pd(values);
    return _mm512_reduce_max_pd(vec);
}

// Find maximum value across 16 portfolios
inline double max_16_doubles(const double* values) {
    __m512d vec0 = _mm512_load_pd(values);
    __m512d vec1 = _mm512_load_pd(values + 8);
    __m512d max_vec = _mm512_max_pd(vec0, vec1);
    return _mm512_reduce_max_pd(max_vec);
}

// Find minimum value across 16 portfolios
inline double min_16_doubles(const double* values) {
    __m512d vec0 = _mm512_load_pd(values);
    __m512d vec1 = _mm512_load_pd(values + 8);
    __m512d min_vec = _mm512_min_pd(vec0, vec1);
    return _mm512_reduce_min_pd(min_vec);
}

// Batch update exposure: exposure += delta for 8 portfolios
inline void update_exposure_8(double* exposures, const double* deltas) {
    __m512d exp = _mm512_load_pd(exposures);
    __m512d del = _mm512_load_pd(deltas);
    exp = _mm512_add_pd(exp, del);
    _mm512_store_pd(exposures, exp);
}

// Batch update exposure for 16 portfolios
inline void update_exposure_16(double* exposures, const double* deltas) {
    __m512d exp0 = _mm512_load_pd(exposures);
    __m512d exp1 = _mm512_load_pd(exposures + 8);
    __m512d del0 = _mm512_load_pd(deltas);
    __m512d del1 = _mm512_load_pd(deltas + 8);

    exp0 = _mm512_add_pd(exp0, del0);
    exp1 = _mm512_add_pd(exp1, del1);

    _mm512_store_pd(exposures, exp0);
    _mm512_store_pd(exposures + 8, exp1);
}

// Multiply 8 values by a scalar
inline void scale_8_doubles(double* values, double scalar) {
    __m512d vec = _mm512_load_pd(values);
    __m512d scale = _mm512_set1_pd(scalar);
    vec = _mm512_mul_pd(vec, scale);
    _mm512_store_pd(values, vec);
}

// Multiply 16 values by a scalar
inline void scale_16_doubles(double* values, double scalar) {
    __m512d scale = _mm512_set1_pd(scalar);
    __m512d vec0 = _mm512_load_pd(values);
    __m512d vec1 = _mm512_load_pd(values + 8);
    vec0 = _mm512_mul_pd(vec0, scale);
    vec1 = _mm512_mul_pd(vec1, scale);
    _mm512_store_pd(values, vec0);
    _mm512_store_pd(values + 8, vec1);
}

// Fused multiply-add: result = a * b + c (for 8 values)
inline void fma_8(const double* a, const double* b, const double* c, double* result) {
    __m512d va = _mm512_load_pd(a);
    __m512d vb = _mm512_load_pd(b);
    __m512d vc = _mm512_load_pd(c);
    __m512d vr = _mm512_fmadd_pd(va, vb, vc);
    _mm512_store_pd(result, vr);
}

// Fused multiply-add for 16 values
inline void fma_16(const double* a, const double* b, const double* c, double* result) {
    __m512d va0 = _mm512_load_pd(a);
    __m512d va1 = _mm512_load_pd(a + 8);
    __m512d vb0 = _mm512_load_pd(b);
    __m512d vb1 = _mm512_load_pd(b + 8);
    __m512d vc0 = _mm512_load_pd(c);
    __m512d vc1 = _mm512_load_pd(c + 8);

    __m512d vr0 = _mm512_fmadd_pd(va0, vb0, vc0);
    __m512d vr1 = _mm512_fmadd_pd(va1, vb1, vc1);

    _mm512_store_pd(result, vr0);
    _mm512_store_pd(result + 8, vr1);
}

// Dot product of 16 values
inline double dot_product_16(const double* a, const double* b) {
    __m512d va0 = _mm512_load_pd(a);
    __m512d va1 = _mm512_load_pd(a + 8);
    __m512d vb0 = _mm512_load_pd(b);
    __m512d vb1 = _mm512_load_pd(b + 8);

    __m512d prod0 = _mm512_mul_pd(va0, vb0);
    __m512d prod1 = _mm512_mul_pd(va1, vb1);
    __m512d sum = _mm512_add_pd(prod0, prod1);

    return _mm512_reduce_add_pd(sum);
}

// Count values exceeding threshold
inline int count_exceeds_16(const double* values, double threshold) {
    __m512d vec0 = _mm512_load_pd(values);
    __m512d vec1 = _mm512_load_pd(values + 8);
    __m512d thresh = _mm512_set1_pd(threshold);

    __mmask8 mask0 = _mm512_cmp_pd_mask(vec0, thresh, _CMP_GT_OQ);
    __mmask8 mask1 = _mm512_cmp_pd_mask(vec1, thresh, _CMP_GT_OQ);

    return __builtin_popcount(mask0) + __builtin_popcount(mask1);
}

#elif defined(LIPULSE_AVX2)

// ============================================================
// AVX2 SIMD Operations - Process 4 doubles simultaneously
// ============================================================

// Prefetch hint for upcoming data access
inline void prefetch_l1(const void* addr) {
    _mm_prefetch(static_cast<const char*>(addr), _MM_HINT_T0);
}

inline void prefetch_l2(const void* addr) {
    _mm_prefetch(static_cast<const char*>(addr), _MM_HINT_T1);
}

inline double sum_4_doubles(const double* values) {
    __m256d vec = _mm256_load_pd(values);
    __m256d sum1 = _mm256_hadd_pd(vec, vec);
    __m128d low = _mm256_extractf128_pd(sum1, 0);
    __m128d high = _mm256_extractf128_pd(sum1, 1);
    __m128d result = _mm_add_pd(low, high);
    return _mm_cvtsd_f64(result);
}

// Calculate sum of 16 portfolio values (four AVX2 registers)
inline double sum_16_doubles(const double* values) {
    __m256d vec0 = _mm256_load_pd(values);
    __m256d vec1 = _mm256_load_pd(values + 4);
    __m256d vec2 = _mm256_load_pd(values + 8);
    __m256d vec3 = _mm256_load_pd(values + 12);

    __m256d sum01 = _mm256_add_pd(vec0, vec1);
    __m256d sum23 = _mm256_add_pd(vec2, vec3);
    __m256d sum = _mm256_add_pd(sum01, sum23);

    __m256d hadd = _mm256_hadd_pd(sum, sum);
    __m128d low = _mm256_extractf128_pd(hadd, 0);
    __m128d high = _mm256_extractf128_pd(hadd, 1);
    __m128d result = _mm_add_pd(low, high);
    return _mm_cvtsd_f64(result);
}

inline void calculate_var_4(
    const double* portfolio_values,
    const double* volatilities,
    double confidence_z,
    double time_horizon,
    double* var_out
) {
    __m256d values = _mm256_load_pd(portfolio_values);
    __m256d vols = _mm256_load_pd(volatilities);

    double sqrt_time = std::sqrt(time_horizon);
    __m256d z_sqrt_t = _mm256_set1_pd(confidence_z * sqrt_time);

    __m256d var = _mm256_mul_pd(values, vols);
    var = _mm256_mul_pd(var, z_sqrt_t);

    _mm256_store_pd(var_out, var);
}

// Calculate VaR for 16 portfolios simultaneously (four AVX2 registers)
inline void calculate_var_16(
    const double* portfolio_values,
    const double* volatilities,
    double confidence_z,
    double time_horizon,
    double* var_out
) {
    // Prefetch next batch
    prefetch_l1(portfolio_values + 16);
    prefetch_l1(volatilities + 16);

    double sqrt_time = std::sqrt(time_horizon);
    __m256d z_sqrt_t = _mm256_set1_pd(confidence_z * sqrt_time);

    // Process 4 portfolios at a time, 4 times
    for (int i = 0; i < 16; i += 4) {
        __m256d values = _mm256_load_pd(portfolio_values + i);
        __m256d vols = _mm256_load_pd(volatilities + i);

        __m256d var = _mm256_mul_pd(values, vols);
        var = _mm256_mul_pd(var, z_sqrt_t);

        _mm256_store_pd(var_out + i, var);
    }
}

// Process entire PortfolioBatch16 structure
inline void process_portfolio_batch_16(
    PortfolioBatch16& batch,
    double confidence_z,
    double time_horizon
) {
    calculate_var_16(batch.values, batch.volatilities,
                     confidence_z, time_horizon, batch.var_results);

    // Check limit breaches (scalar for AVX2)
    for (int i = 0; i < 16; ++i) {
        batch.flags[i] = (batch.var_results[i] > batch.limits[i]) ? 1 : 0;
    }
}

// Sum exposure across 16 portfolios
inline double sum_exposure_16(const double* exposures) {
    return sum_16_doubles(exposures);
}

// Check if any of 16 values exceeds threshold
inline bool any_exceeds_threshold_16(const double* values, double threshold) {
    __m256d thresh = _mm256_set1_pd(threshold);

    for (int i = 0; i < 16; i += 4) {
        __m256d vec = _mm256_load_pd(values + i);
        __m256d cmp = _mm256_cmp_pd(vec, thresh, _CMP_GT_OQ);
        if (_mm256_movemask_pd(cmp) != 0) {
            return true;
        }
    }
    return false;
}

// Find maximum value across 16 portfolios
inline double max_16_doubles(const double* values) {
    __m256d max_vec = _mm256_load_pd(values);
    for (int i = 4; i < 16; i += 4) {
        __m256d vec = _mm256_load_pd(values + i);
        max_vec = _mm256_max_pd(max_vec, vec);
    }

    // Reduce to single max
    __m256d perm = _mm256_permute2f128_pd(max_vec, max_vec, 1);
    max_vec = _mm256_max_pd(max_vec, perm);
    __m128d low = _mm256_castpd256_pd128(max_vec);
    __m128d high = _mm256_extractf128_pd(max_vec, 1);
    __m128d max128 = _mm_max_pd(low, high);
    max128 = _mm_max_pd(max128, _mm_shuffle_pd(max128, max128, 1));
    return _mm_cvtsd_f64(max128);
}

// Find minimum value across 16 portfolios
inline double min_16_doubles(const double* values) {
    __m256d min_vec = _mm256_load_pd(values);
    for (int i = 4; i < 16; i += 4) {
        __m256d vec = _mm256_load_pd(values + i);
        min_vec = _mm256_min_pd(min_vec, vec);
    }

    __m256d perm = _mm256_permute2f128_pd(min_vec, min_vec, 1);
    min_vec = _mm256_min_pd(min_vec, perm);
    __m128d low = _mm256_castpd256_pd128(min_vec);
    __m128d high = _mm256_extractf128_pd(min_vec, 1);
    __m128d min128 = _mm_min_pd(low, high);
    min128 = _mm_min_pd(min128, _mm_shuffle_pd(min128, min128, 1));
    return _mm_cvtsd_f64(min128);
}

// Batch update exposure for 16 portfolios
inline void update_exposure_16(double* exposures, const double* deltas) {
    for (int i = 0; i < 16; i += 4) {
        __m256d exp = _mm256_load_pd(exposures + i);
        __m256d del = _mm256_load_pd(deltas + i);
        exp = _mm256_add_pd(exp, del);
        _mm256_store_pd(exposures + i, exp);
    }
}

// Multiply 16 values by a scalar
inline void scale_16_doubles(double* values, double scalar) {
    __m256d scale = _mm256_set1_pd(scalar);
    for (int i = 0; i < 16; i += 4) {
        __m256d vec = _mm256_load_pd(values + i);
        vec = _mm256_mul_pd(vec, scale);
        _mm256_store_pd(values + i, vec);
    }
}

// Fused multiply-add for 16 values: result = a * b + c
inline void fma_16(const double* a, const double* b, const double* c, double* result) {
    for (int i = 0; i < 16; i += 4) {
        __m256d va = _mm256_load_pd(a + i);
        __m256d vb = _mm256_load_pd(b + i);
        __m256d vc = _mm256_load_pd(c + i);
        __m256d vr = _mm256_fmadd_pd(va, vb, vc);
        _mm256_store_pd(result + i, vr);
    }
}

// Dot product of 16 values
inline double dot_product_16(const double* a, const double* b) {
    __m256d sum = _mm256_setzero_pd();
    for (int i = 0; i < 16; i += 4) {
        __m256d va = _mm256_load_pd(a + i);
        __m256d vb = _mm256_load_pd(b + i);
        sum = _mm256_fmadd_pd(va, vb, sum);
    }

    __m256d hadd = _mm256_hadd_pd(sum, sum);
    __m128d low = _mm256_extractf128_pd(hadd, 0);
    __m128d high = _mm256_extractf128_pd(hadd, 1);
    __m128d result = _mm_add_pd(low, high);
    return _mm_cvtsd_f64(result);
}

// Count values exceeding threshold
inline int count_exceeds_16(const double* values, double threshold) {
    __m256d thresh = _mm256_set1_pd(threshold);
    int count = 0;

    for (int i = 0; i < 16; i += 4) {
        __m256d vec = _mm256_load_pd(values + i);
        __m256d cmp = _mm256_cmp_pd(vec, thresh, _CMP_GT_OQ);
        count += __builtin_popcount(_mm256_movemask_pd(cmp));
    }
    return count;
}

#endif

// ============================================================
// Scalar Fallback Operations (when SIMD not available)
// ============================================================

inline double sum_n_doubles_scalar(const double* values, size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum += values[i];
    }
    return sum;
}

inline void calculate_var_scalar(
    double portfolio_value,
    double volatility,
    double confidence_z,
    double time_horizon,
    double& var_out
) {
    var_out = portfolio_value * volatility * confidence_z * std::sqrt(time_horizon);
}

#if !defined(LIPULSE_AVX512) && !defined(LIPULSE_AVX2)
// Scalar fallbacks for 16-portfolio operations

inline void prefetch_l1(const void*) {}
inline void prefetch_l2(const void*) {}

inline double sum_16_doubles(const double* values) {
    return sum_n_doubles_scalar(values, 16);
}

inline void calculate_var_16(
    const double* portfolio_values,
    const double* volatilities,
    double confidence_z,
    double time_horizon,
    double* var_out
) {
    for (int i = 0; i < 16; ++i) {
        calculate_var_scalar(portfolio_values[i], volatilities[i],
                            confidence_z, time_horizon, var_out[i]);
    }
}

inline void process_portfolio_batch_16(
    PortfolioBatch16& batch,
    double confidence_z,
    double time_horizon
) {
    calculate_var_16(batch.values, batch.volatilities,
                     confidence_z, time_horizon, batch.var_results);
    for (int i = 0; i < 16; ++i) {
        batch.flags[i] = (batch.var_results[i] > batch.limits[i]) ? 1 : 0;
    }
}

inline double sum_exposure_16(const double* exposures) {
    return sum_n_doubles_scalar(exposures, 16);
}

inline bool any_exceeds_threshold_16(const double* values, double threshold) {
    for (int i = 0; i < 16; ++i) {
        if (values[i] > threshold) return true;
    }
    return false;
}

inline double max_16_doubles(const double* values) {
    double max_val = values[0];
    for (int i = 1; i < 16; ++i) {
        if (values[i] > max_val) max_val = values[i];
    }
    return max_val;
}

inline double min_16_doubles(const double* values) {
    double min_val = values[0];
    for (int i = 1; i < 16; ++i) {
        if (values[i] < min_val) min_val = values[i];
    }
    return min_val;
}

inline void update_exposure_16(double* exposures, const double* deltas) {
    for (int i = 0; i < 16; ++i) {
        exposures[i] += deltas[i];
    }
}

inline void scale_16_doubles(double* values, double scalar) {
    for (int i = 0; i < 16; ++i) {
        values[i] *= scalar;
    }
}

inline void fma_16(const double* a, const double* b, const double* c, double* result) {
    for (int i = 0; i < 16; ++i) {
        result[i] = a[i] * b[i] + c[i];
    }
}

inline double dot_product_16(const double* a, const double* b) {
    double sum = 0.0;
    for (int i = 0; i < 16; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline int count_exceeds_16(const double* values, double threshold) {
    int count = 0;
    for (int i = 0; i < 16; ++i) {
        if (values[i] > threshold) ++count;
    }
    return count;
}
#endif

// ============================================================
// High-level batch operations (auto-select SIMD width)
// ============================================================

// Process VaR for large arrays using 16-portfolio batches
inline void batch_calculate_var(
    const double* portfolio_values,
    const double* volatilities,
    size_t count,
    double confidence_z,
    double time_horizon,
    double* var_out
) {
    size_t i = 0;

#if defined(LIPULSE_AVX512) || defined(LIPULSE_AVX2)
    // Process 16 at a time for maximum throughput
    for (; i + 16 <= count; i += 16) {
        prefetch_l1(portfolio_values + i + 16);
        prefetch_l1(volatilities + i + 16);
        calculate_var_16(
            portfolio_values + i,
            volatilities + i,
            confidence_z,
            time_horizon,
            var_out + i
        );
    }
#endif

#if defined(LIPULSE_AVX512)
    // Process remaining 8 at a time with AVX-512
    for (; i + 8 <= count; i += 8) {
        calculate_var_8(
            portfolio_values + i,
            volatilities + i,
            confidence_z,
            time_horizon,
            var_out + i
        );
    }
#elif defined(LIPULSE_AVX2)
    // Process remaining 4 at a time with AVX2
    for (; i + 4 <= count; i += 4) {
        calculate_var_4(
            portfolio_values + i,
            volatilities + i,
            confidence_z,
            time_horizon,
            var_out + i
        );
    }
#endif

    // Scalar cleanup for remaining elements
    for (; i < count; ++i) {
        calculate_var_scalar(
            portfolio_values[i],
            volatilities[i],
            confidence_z,
            time_horizon,
            var_out[i]
        );
    }
}

inline double batch_sum(const double* values, size_t count) {
    double total = 0.0;
    size_t i = 0;

#if defined(LIPULSE_AVX512) || defined(LIPULSE_AVX2)
    // Process 16 at a time
    for (; i + 16 <= count; i += 16) {
        prefetch_l1(values + i + 16);
        total += sum_16_doubles(values + i);
    }
#endif

#if defined(LIPULSE_AVX512)
    for (; i + 8 <= count; i += 8) {
        total += sum_8_doubles(values + i);
    }
#elif defined(LIPULSE_AVX2)
    for (; i + 4 <= count; i += 4) {
        total += sum_4_doubles(values + i);
    }
#endif

    // Scalar cleanup
    for (; i < count; ++i) {
        total += values[i];
    }

    return total;
}

// Batch maximum across array
inline double batch_max(const double* values, size_t count) {
    if (count == 0) return 0.0;

    double max_val = values[0];
    size_t i = 0;

#if defined(LIPULSE_AVX512) || defined(LIPULSE_AVX2)
    for (; i + 16 <= count; i += 16) {
        double local_max = max_16_doubles(values + i);
        if (local_max > max_val) max_val = local_max;
    }
#endif

    for (; i < count; ++i) {
        if (values[i] > max_val) max_val = values[i];
    }

    return max_val;
}

// Batch minimum across array
inline double batch_min(const double* values, size_t count) {
    if (count == 0) return 0.0;

    double min_val = values[0];
    size_t i = 0;

#if defined(LIPULSE_AVX512) || defined(LIPULSE_AVX2)
    for (; i + 16 <= count; i += 16) {
        double local_min = min_16_doubles(values + i);
        if (local_min < min_val) min_val = local_min;
    }
#endif

    for (; i < count; ++i) {
        if (values[i] < min_val) min_val = values[i];
    }

    return min_val;
}

// Batch dot product
inline double batch_dot_product(const double* a, const double* b, size_t count) {
    double sum = 0.0;
    size_t i = 0;

#if defined(LIPULSE_AVX512) || defined(LIPULSE_AVX2)
    for (; i + 16 <= count; i += 16) {
        sum += dot_product_16(a + i, b + i);
    }
#endif

    for (; i < count; ++i) {
        sum += a[i] * b[i];
    }

    return sum;
}

// Count how many values exceed threshold
inline size_t batch_count_exceeds(const double* values, size_t count, double threshold) {
    size_t total = 0;
    size_t i = 0;

#if defined(LIPULSE_AVX512) || defined(LIPULSE_AVX2)
    for (; i + 16 <= count; i += 16) {
        total += count_exceeds_16(values + i, threshold);
    }
#endif

    for (; i < count; ++i) {
        if (values[i] > threshold) ++total;
    }

    return total;
}

// Batch scale all values
inline void batch_scale(double* values, size_t count, double scalar) {
    size_t i = 0;

#if defined(LIPULSE_AVX512) || defined(LIPULSE_AVX2)
    for (; i + 16 <= count; i += 16) {
        scale_16_doubles(values + i, scalar);
    }
#endif

    for (; i < count; ++i) {
        values[i] *= scalar;
    }
}

// Batch update: values += deltas
inline void batch_update(double* values, const double* deltas, size_t count) {
    size_t i = 0;

#if defined(LIPULSE_AVX512) || defined(LIPULSE_AVX2)
    for (; i + 16 <= count; i += 16) {
        update_exposure_16(values + i, deltas + i);
    }
#endif

    for (; i < count; ++i) {
        values[i] += deltas[i];
    }
}

// ============================================================
// Runtime SIMD capability detection (defined in simd_operations.cpp)
// ============================================================

bool has_avx2();
bool has_avx512();
const char* get_simd_info();

}  // namespace lipulse::simd
