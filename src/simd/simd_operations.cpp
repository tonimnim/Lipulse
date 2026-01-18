#include "lipulse/simd_operations.hpp"
#include <cstring>

namespace lipulse::simd {

// Runtime SIMD capability detection
struct SimdCapabilities {
    bool has_avx2 = false;
    bool has_avx512f = false;
    bool has_avx512dq = false;
    bool has_avx512bw = false;
    bool has_avx512vl = false;

    static SimdCapabilities detect() {
        SimdCapabilities caps;

#if defined(__GNUC__) || defined(__clang__)
        // GCC/Clang CPUID
        unsigned int eax, ebx, ecx, edx;

        // Check for AVX2 (Function 7, ECX=0)
        __asm__ __volatile__(
            "cpuid"
            : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
            : "a"(7), "c"(0)
        );

        caps.has_avx2 = (ebx >> 5) & 1;
        caps.has_avx512f = (ebx >> 16) & 1;
        caps.has_avx512dq = (ebx >> 17) & 1;
        caps.has_avx512bw = (ebx >> 30) & 1;
        caps.has_avx512vl = (ebx >> 31) & 1;

#elif defined(_MSC_VER)
        // MSVC CPUID
        int cpuInfo[4];
        __cpuidex(cpuInfo, 7, 0);

        caps.has_avx2 = (cpuInfo[1] >> 5) & 1;
        caps.has_avx512f = (cpuInfo[1] >> 16) & 1;
        caps.has_avx512dq = (cpuInfo[1] >> 17) & 1;
        caps.has_avx512bw = (cpuInfo[1] >> 30) & 1;
        caps.has_avx512vl = (cpuInfo[1] >> 31) & 1;
#endif

        return caps;
    }
};

// Global capabilities (detected once at startup)
static SimdCapabilities g_simd_caps = SimdCapabilities::detect();

bool has_avx2() { return g_simd_caps.has_avx2; }
bool has_avx512() {
    return g_simd_caps.has_avx512f &&
           g_simd_caps.has_avx512dq &&
           g_simd_caps.has_avx512bw &&
           g_simd_caps.has_avx512vl;
}

const char* get_simd_info() {
    if (has_avx512()) return "AVX-512 (Full)";
    if (g_simd_caps.has_avx512f) return "AVX-512F (Partial)";
    if (has_avx2()) return "AVX2";
    return "Scalar (No SIMD)";
}

}  // namespace lipulse::simd
