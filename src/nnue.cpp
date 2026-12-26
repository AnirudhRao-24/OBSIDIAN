#include "nnue.hpp"
#include "eval.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <istream>
#include <streambuf>
#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__) || defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace obsidian {

namespace Nnue {

int HL = 2048;
bool Loaded = false;
std::string LoadedName;
int NetVersion = 3;

static std::array<int, 64> KING_BUCKET = {
     0,  1,  2,  3,  3,  2,  1,  0,
     4,  5,  6,  7,  7,  6,  5,  4,
     8,  8,  9,  9,  9,  9,  8,  8,
    10, 10, 11, 11, 11, 11, 10, 10,
    12, 12, 13, 13, 13, 13, 12, 12,
    12, 12, 13, 13, 13, 13, 12, 12,
    14, 14, 15, 15, 15, 15, 14, 14,
    14, 14, 15, 15, 15, 15, 14, 14
};

template <typename T>
static AlignedVec<T> alloc_vec(size_t n) {
    return AlignedVec<T>(n);
}

static AlignedVec<I16> ftWeight;
static AlignedVec<I16> ftBias;
static AlignedVec<I16> outWeight;
static std::array<I32, OB> outBias{};
static bool outWeightFitsI8 = false;

// Optional CV4N storage
static AlignedVec<I16> cv4nW1Row;
static AlignedVec<float> cv4nB1;
static AlignedVec<float> cv4nW2Trans;
static AlignedVec<float> cv4nB2;
static AlignedVec<float> cv4nW3;
static std::array<float, OB> cv4nB3{};

// SIMD kernels
static inline void simd_add_row(I16* dst, const I16* ftw, int base, int len) {
    const I16* src = ftw + base;
    int i = 0;
#if defined(__AVX512BW__)
    for (; i + 32 <= len; i += 32) {
        __m512i a = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + i));
        __m512i b = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + i));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i), _mm512_add_epi16(a, b));
    }
#elif defined(__AVX2__)
    for (; i + 16 <= len; i += 16) {
        __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(a, b));
    }
#endif
    for (; i < len; i++) dst[i] = static_cast<I16>(dst[i] + src[i]);
}

static inline void simd_sub_row(I16* dst, const I16* ftw, int base, int len) {
    const I16* src = ftw + base;
    int i = 0;
#if defined(__AVX512BW__)
    for (; i + 32 <= len; i += 32) {
        __m512i a = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dst + i));
        __m512i b = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + i));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i), _mm512_sub_epi16(a, b));
    }
#elif defined(__AVX2__)
    for (; i + 16 <= len; i += 16) {
        __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_sub_epi16(a, b));
    }
#endif
    for (; i < len; i++) dst[i] = static_cast<I16>(dst[i] - src[i]);
}

static inline void simd_sub_add(const I16* src, I16* dst, const I16* ftw, int rOff, int aOff, int len) {
    const I16* r = ftw + rOff;
    const I16* a = ftw + aOff;
    int i = 0;
#if defined(__AVX512BW__)
    for (; i + 32 <= len; i += 32) {
        __m512i sv = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + i));
        __m512i rv = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(r + i));
        __m512i av = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a + i));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i), _mm512_add_epi16(_mm512_sub_epi16(sv, rv), av));
    }
#elif defined(__AVX2__)
    for (; i + 16 <= len; i += 16) {
        __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i rv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + i));
        __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(_mm256_sub_epi16(sv, rv), av));
    }
#endif
    for (; i < len; i++) dst[i] = static_cast<I16>(src[i] - r[i] + a[i]);
}

static inline void simd_sub_sub_add(const I16* src, I16* dst, const I16* ftw, int r0Off, int r1Off, int aOff, int len) {
    const I16* r0 = ftw + r0Off;
    const I16* r1 = ftw + r1Off;
    const I16* a  = ftw + aOff;
    int i = 0;
#if defined(__AVX512BW__)
    for (; i + 32 <= len; i += 32) {
        __m512i sv  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + i));
        __m512i r0v = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(r0 + i));
        __m512i r1v = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(r1 + i));
        __m512i av  = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a + i));
        __m512i res = _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(sv, r0v), r1v), av);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i), res);
    }
#elif defined(__AVX2__)
    for (; i + 16 <= len; i += 16) {
        __m256i sv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i r0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + i));
        __m256i r1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + i));
        __m256i av  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i res = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(sv, r0v), r1v), av);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), res);
    }
#endif
    for (; i < len; i++) dst[i] = static_cast<I16>(src[i] - r0[i] - r1[i] + a[i]);
}

static inline int clamp_qa(I16 x) {
    return x <= 0 ? 0 : (x >= QA ? QA : x);
}

static inline I32 simd_forward_pairwise(const I16* stm, const I16* nstm, const I16* ow, int wOff, int half) {
    const I16* w0Ptr = ow + wOff;
    const I16* w1Ptr = w0Ptr + half;
    int i = 0;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (outWeightFitsI8) {
        const __m512i zero512 = _mm512_setzero_si512();
        const __m512i qa512   = _mm512_set1_epi16(QA);
        __m512i sum0 = _mm512_setzero_si512();
        __m512i sum1 = _mm512_setzero_si512();
        for (; i + 64 <= half; i += 64) {
            __m512i sa0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(stm + i)), zero512), qa512);
            __m512i sb0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(stm + half + i)), zero512), qa512);
            __m512i w00 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w0Ptr + i));
            __m512i p00 = _mm512_madd_epi16(_mm512_mullo_epi16(sa0, w00), sb0);

            __m512i sa1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(stm + i + 32)), zero512), qa512);
            __m512i sb1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(stm + half + i + 32)), zero512), qa512);
            __m512i w01 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w0Ptr + i + 32));
            __m512i p01 = _mm512_madd_epi16(_mm512_mullo_epi16(sa1, w01), sb1);

            __m512i na0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(nstm + i)), zero512), qa512);
            __m512i nb0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(nstm + half + i)), zero512), qa512);
            __m512i w10 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w1Ptr + i));
            __m512i p10 = _mm512_madd_epi16(_mm512_mullo_epi16(na0, w10), nb0);

            __m512i na1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(nstm + i + 32)), zero512), qa512);
            __m512i nb1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(nstm + half + i + 32)), zero512), qa512);
            __m512i w11 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w1Ptr + i + 32));
            __m512i p11 = _mm512_madd_epi16(_mm512_mullo_epi16(na1, w11), nb1);

            sum0 = _mm512_add_epi32(sum0, _mm512_add_epi32(p00, p10));
            sum1 = _mm512_add_epi32(sum1, _mm512_add_epi32(p01, p11));
        }
        for (; i + 32 <= half; i += 32) {
            __m512i sa = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(stm + i)), zero512), qa512);
            __m512i sb = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(stm + half + i)), zero512), qa512);
            __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w0Ptr + i));
            __m512i p0 = _mm512_madd_epi16(_mm512_mullo_epi16(sa, w0), sb);

            __m512i na = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(nstm + i)), zero512), qa512);
            __m512i nb = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(nstm + half + i)), zero512), qa512);
            __m512i w1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w1Ptr + i));
            __m512i p1 = _mm512_madd_epi16(_mm512_mullo_epi16(na, w1), nb);

            sum0 = _mm512_add_epi32(sum0, p0);
            sum1 = _mm512_add_epi32(sum1, p1);
        }
        I32 total = _mm512_reduce_add_epi32(_mm512_add_epi32(sum0, sum1));
        for (; i < half; i++) {
            total += clamp_qa(stm[i]) * clamp_qa(stm[half + i]) * w0Ptr[i]
                   + clamp_qa(nstm[i]) * clamp_qa(nstm[half + i]) * w1Ptr[i];
        }
        return total;
    }
    const __m256i zero256 = _mm256_setzero_si256();
    const __m256i qa256   = _mm256_set1_epi16(QA);
    __m512i sum0 = _mm512_setzero_si512();
    __m512i sum1 = _mm512_setzero_si512();
    for (; i + 32 <= half; i += 32) {
        __m256i sa0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stm + i)), zero256), qa256);
        __m256i sb0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stm + half + i)), zero256), qa256);
        __m256i w00 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0Ptr + i));
        __m512i p00 = _mm512_mullo_epi32(_mm512_mullo_epi32(_mm512_cvtepi16_epi32(sa0), _mm512_cvtepi16_epi32(sb0)), _mm512_cvtepi16_epi32(w00));

        __m256i sa1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stm + i + 16)), zero256), qa256);
        __m256i sb1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stm + half + i + 16)), zero256), qa256);
        __m256i w01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0Ptr + i + 16));
        __m512i p01 = _mm512_mullo_epi32(_mm512_mullo_epi32(_mm512_cvtepi16_epi32(sa1), _mm512_cvtepi16_epi32(sb1)), _mm512_cvtepi16_epi32(w01));

        __m256i na0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(nstm + i)), zero256), qa256);
        __m256i nb0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(nstm + half + i)), zero256), qa256);
        __m256i w10 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1Ptr + i));
        __m512i p10 = _mm512_mullo_epi32(_mm512_mullo_epi32(_mm512_cvtepi16_epi32(na0), _mm512_cvtepi16_epi32(nb0)), _mm512_cvtepi16_epi32(w10));

        __m256i na1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(nstm + i + 16)), zero256), qa256);
        __m256i nb1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(nstm + half + i + 16)), zero256), qa256);
        __m256i w11 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1Ptr + i + 16));
        __m512i p11 = _mm512_mullo_epi32(_mm512_mullo_epi32(_mm512_cvtepi16_epi32(na1), _mm512_cvtepi16_epi32(nb1)), _mm512_cvtepi16_epi32(w11));

        sum0 = _mm512_add_epi32(sum0, _mm512_add_epi32(p00, p10));
        sum1 = _mm512_add_epi32(sum1, _mm512_add_epi32(p01, p11));
    }
    for (; i + 16 <= half; i += 16) {
        __m256i sa = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stm + i)), zero256), qa256);
        __m256i sb = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stm + half + i)), zero256), qa256);
        __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0Ptr + i));
        __m512i p0 = _mm512_mullo_epi32(_mm512_mullo_epi32(_mm512_cvtepi16_epi32(sa), _mm512_cvtepi16_epi32(sb)), _mm512_cvtepi16_epi32(w0));

        __m256i na = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(nstm + i)), zero256), qa256);
        __m256i nb = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(nstm + half + i)), zero256), qa256);
        __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1Ptr + i));
        __m512i p1 = _mm512_mullo_epi32(_mm512_mullo_epi32(_mm512_cvtepi16_epi32(na), _mm512_cvtepi16_epi32(nb)), _mm512_cvtepi16_epi32(w1));

        sum0 = _mm512_add_epi32(sum0, _mm512_add_epi32(p0, p1));
    }
    I32 total = _mm512_reduce_add_epi32(_mm512_add_epi32(sum0, sum1));
#elif defined(__AVX2__)
    if (outWeightFitsI8) {
        const __m256i zero256 = _mm256_setzero_si256();
        const __m256i qa256   = _mm256_set1_epi16(QA);
        __m256i sum256 = _mm256_setzero_si256();
        for (; i + 16 <= half; i += 16) {
            __m256i sa = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stm + i)), zero256), qa256);
            __m256i sb = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(stm + half + i)), zero256), qa256);
            __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0Ptr + i));
            __m256i p0 = _mm256_madd_epi16(_mm256_mullo_epi16(sa, w0), sb);

            __m256i na = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(nstm + i)), zero256), qa256);
            __m256i nb = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(nstm + half + i)), zero256), qa256);
            __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1Ptr + i));
            __m256i p1 = _mm256_madd_epi16(_mm256_mullo_epi16(na, w1), nb);

            sum256 = _mm256_add_epi32(sum256, _mm256_add_epi32(p0, p1));
        }
        __m128i lo = _mm256_castsi256_si128(sum256);
        __m128i hi = _mm256_extracti128_si256(sum256, 1);
        __m128i s128 = _mm_add_epi32(lo, hi);
        s128 = _mm_hadd_epi32(s128, s128);
        s128 = _mm_hadd_epi32(s128, s128);
        I32 total = _mm_cvtsi128_si32(s128);
        for (; i < half; i++) {
            total += clamp_qa(stm[i]) * clamp_qa(stm[half + i]) * w0Ptr[i]
                   + clamp_qa(nstm[i]) * clamp_qa(nstm[half + i]) * w1Ptr[i];
        }
        return total;
    }
    const __m128i zero128 = _mm_setzero_si128();
    const __m128i qa128   = _mm_set1_epi16(QA);
    __m256i sum256 = _mm256_setzero_si256();
    for (; i + 8 <= half; i += 8) {
        __m128i sa = _mm_min_epi16(_mm_max_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(stm + i)), zero128), qa128);
        __m128i sb = _mm_min_epi16(_mm_max_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(stm + half + i)), zero128), qa128);
        __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w0Ptr + i));
        __m256i p0 = _mm256_mullo_epi32(_mm256_mullo_epi32(_mm256_cvtepi16_epi32(sa), _mm256_cvtepi16_epi32(sb)), _mm256_cvtepi16_epi32(w0));

        __m128i na = _mm_min_epi16(_mm_max_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(nstm + i)), zero128), qa128);
        __m128i nb = _mm_min_epi16(_mm_max_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(nstm + half + i)), zero128), qa128);
        __m128i w1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w1Ptr + i));
        __m256i p1 = _mm256_mullo_epi32(_mm256_mullo_epi32(_mm256_cvtepi16_epi32(na), _mm256_cvtepi16_epi32(nb)), _mm256_cvtepi16_epi32(w1));

        sum256 = _mm256_add_epi32(sum256, _mm256_add_epi32(p0, p1));
    }
    __m128i lo = _mm256_castsi256_si128(sum256);
    __m128i hi = _mm256_extracti128_si256(sum256, 1);
    __m128i s128 = _mm_add_epi32(lo, hi);
    s128 = _mm_hadd_epi32(s128, s128);
    s128 = _mm_hadd_epi32(s128, s128);
    I32 total = _mm_cvtsi128_si32(s128);
#else
    I32 total = 0;
#endif
    for (; i < half; i++) {
        total += clamp_qa(stm[i]) * clamp_qa(stm[half + i]) * w0Ptr[i]
               + clamp_qa(nstm[i]) * clamp_qa(nstm[half + i]) * w1Ptr[i];
    }
    return total;
}

static bool read_i32_le(std::istream& in, I32& out) {
    U8 b[4];
    if (!in.read(reinterpret_cast<char*>(b), 4)) return false;
    U32 u = static_cast<U32>(b[0]) | (static_cast<U32>(b[1]) << 8)
          | (static_cast<U32>(b[2]) << 16) | (static_cast<U32>(b[3]) << 24);
    std::memcpy(&out, &u, 4);
    return true;
}

static bool read_i16_le(std::istream& in, I16& out) {
    U8 b[2];
    if (!in.read(reinterpret_cast<char*>(b), 2)) return false;
    U16 u = static_cast<U16>(b[0]) | (static_cast<U16>(b[1]) << 8);
    std::memcpy(&out, &u, 2);
    return true;
}

static bool read_f32_le(std::istream& in, float& out) {
    I32 bits;
    if (!read_i32_le(in, bits)) return false;
    std::memcpy(&out, &bits, 4);
    return true;
}

#ifdef EMBED_NNUE
extern "C" const unsigned char gEmbeddedNnueData[];
extern "C" const std::size_t gEmbeddedNnueSize;

struct MemBuf : std::streambuf {
    MemBuf(const char* begin, std::size_t size) {
        char* p = const_cast<char*>(begin);
        setg(p, p, p + size);
    }
};
#endif

static bool load_from_stream(std::istream& in, const std::string& label) {
    char magic[4]{};
    if (!in.read(magic, 4)) return false;

    if (magic[0] == 'C' && magic[1] == 'V' && magic[2] == '3' && magic[3] == 'N') {
        I32 version, kb, hl, ob, qa, qb, scale, pairwise, hmGe4, denomMode;
        if (!read_i32_le(in, version) || !read_i32_le(in, kb) || !read_i32_le(in, hl) ||
            !read_i32_le(in, ob) || !read_i32_le(in, qa) || !read_i32_le(in, qb) ||
            !read_i32_le(in, scale) || !read_i32_le(in, pairwise) || !read_i32_le(in, hmGe4) ||
            !read_i32_le(in, denomMode)) return false;

        if (version != 3 || kb != KB || (hl != 1024 && hl != 1536 && hl != 2048) || ob != OB ||
            qa != QA || qb != QB || scale != SCALE || pairwise != 1 || hmGe4 != 1 || denomMode != 1) {
            return false;
        }

        std::array<int, 64> buckets{};
        for (int i = 0; i < 64; i++) {
            I32 b;
            if (!read_i32_le(in, b) || b < 0 || b >= KB) return false;
            buckets[i] = b;
        }

        auto newFtW = alloc_vec<I16>(static_cast<size_t>(INPUT_SIZE) * hl);
        auto newFtB = alloc_vec<I16>(hl);
        auto newOutW = alloc_vec<I16>(static_cast<size_t>(OB) * hl);
        std::array<I32, OB> newOutB{};

        for (size_t i = 0; i < newFtW.size(); i++) if (!read_i16_le(in, newFtW[i])) return false;
        for (size_t i = 0; i < newFtB.size(); i++) if (!read_i16_le(in, newFtB[i])) return false;
        bool fitsI8 = true;
        for (size_t i = 0; i < newOutW.size(); i++) {
            if (!read_i16_le(in, newOutW[i])) return false;
            if (newOutW[i] < -127 || newOutW[i] > 127) fitsI8 = false;
        }
        for (int i = 0; i < OB; i++) if (!read_i32_le(in, newOutB[i])) return false;

        KING_BUCKET = buckets;
        HL = hl;
        ftWeight = std::move(newFtW);
        ftBias = std::move(newFtB);
        outWeight = std::move(newOutW);
        outBias = newOutB;
        outWeightFitsI8 = fitsI8;
        NetVersion = 3;
        LoadedName = label;
        Loaded = true;
        return true;
    }

    if (magic[0] == 'C' && magic[1] == 'V' && magic[2] == '4' && magic[3] == 'N') {
        I32 version, kb, hl, l2, l3, ob, qa, qbL1, scale, pairwise, hmGe4;
        if (!read_i32_le(in, version) || !read_i32_le(in, kb) || !read_i32_le(in, hl) ||
            !read_i32_le(in, l2) || !read_i32_le(in, l3) || !read_i32_le(in, ob) ||
            !read_i32_le(in, qa) || !read_i32_le(in, qbL1) || !read_i32_le(in, scale) ||
            !read_i32_le(in, pairwise) || !read_i32_le(in, hmGe4)) return false;

        if (version != 4 || kb != KB || (hl != 1024 && hl != 1536 && hl != 2048) || l2 != L2 ||
            l3 != L3 || ob != OB || qa != QA || qbL1 != QB || scale != SCALE ||
            pairwise != 1 || hmGe4 != 1) return false;

        std::array<int, 64> buckets{};
        for (int i = 0; i < 64; i++) {
            I32 b;
            if (!read_i32_le(in, b) || b < 0 || b >= KB) return false;
            buckets[i] = b;
        }

        auto newFtW = alloc_vec<I16>(static_cast<size_t>(INPUT_SIZE) * hl);
        auto newFtB = alloc_vec<I16>(hl);
        std::vector<int8_t> rawW1(static_cast<size_t>(OB) * L2 * hl);
        auto newW1Row = alloc_vec<I16>(static_cast<size_t>(OB) * L2 * hl);
        auto newB1 = alloc_vec<float>(OB * L2);
        auto newW2Trans = alloc_vec<float>(OB * L2 * L3);
        auto newB2 = alloc_vec<float>(OB * L3);
        auto newW3 = alloc_vec<float>(OB * L3);
        std::array<float, OB> newB3{};

        for (size_t i = 0; i < newFtW.size(); i++) if (!read_i16_le(in, newFtW[i])) return false;
        for (size_t i = 0; i < newFtB.size(); i++) if (!read_i16_le(in, newFtB[i])) return false;
        if (!in.read(reinterpret_cast<char*>(rawW1.data()), rawW1.size())) return false;
        for (size_t i = 0; i < rawW1.size(); i++) newW1Row[i] = rawW1[i];
        for (size_t i = 0; i < newB1.size(); i++) if (!read_f32_le(in, newB1[i])) return false;
        for (int b = 0; b < OB; b++) {
            for (int k = 0; k < L3; k++) {
                for (int j = 0; j < L2; j++) {
                    if (!read_f32_le(in, newW2Trans[(b * L2 + j) * L3 + k])) return false;
                }
            }
        }
        for (size_t i = 0; i < newB2.size(); i++) if (!read_f32_le(in, newB2[i])) return false;
        for (size_t i = 0; i < newW3.size(); i++) if (!read_f32_le(in, newW3[i])) return false;
        for (int i = 0; i < OB; i++) if (!read_f32_le(in, newB3[i])) return false;

        KING_BUCKET = buckets;
        HL = hl;
        ftWeight = std::move(newFtW);
        ftBias = std::move(newFtB);
        cv4nW1Row = std::move(newW1Row);
        cv4nB1 = std::move(newB1);
        cv4nW2Trans = std::move(newW2Trans);
        cv4nB2 = std::move(newB2);
        cv4nW3 = std::move(newW3);
        cv4nB3 = newB3;
        NetVersion = 4;
        LoadedName = label;
        Loaded = true;
        return true;
    }

    return false;
}

bool init_default(const std::string& exeDir) {
    if (Loaded) return true;
    std::vector<std::string> candidates = {
        "pyrox.nnue",
        "nnue/pyrox.nnue",
        "obsidian.nnue",
        "nnue/obsidian.nnue",
        "anvyrx.nnue",
        "chess_v3.nnue"
    };
    if (!exeDir.empty()) {
        candidates.insert(candidates.begin(), exeDir + "/pyrox.nnue");
        candidates.insert(candidates.begin() + 1, exeDir + "/obsidian.nnue");
        candidates.insert(candidates.begin() + 2, exeDir + "/anvyrx.nnue");
    }
    for (const auto& c : candidates) {
        if (load_from_file(c)) return true;
    }
#ifdef EMBED_NNUE
    {
        MemBuf mb(reinterpret_cast<const char*>(gEmbeddedNnueData), gEmbeddedNnueSize);
        std::istream in(&mb);
        if (load_from_stream(in, "<embedded>")) return true;
    }
#endif
    return false;
}

bool load_from_file(const std::string& path) {
    if (path.empty()) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    return load_from_stream(in, path);
}

int feature_index(int persp, int bucketHmCode, int piece, int sq) {
    int bucket = bucketHmCode >> 1;
    int hm = ((bucketHmCode & 1) != 0) ? 7 : 0;
    int vf = (persp == 1) ? 56 : 0;
    int relSq = (sq ^ vf) ^ hm;
    int pType = std::abs(piece) - 1;
    int isEnemy = ((piece > 0) != (persp == 1)) ? 1 : 0;
    return ((bucket * 12 + isEnemy * 6 + pType) << 6) | relSq;
}

int bucket_hm_code(const Board& board, int persp) {
    int kSq = board.kingSq[persp];
    if (kSq < 0) return 0;
    int hmBit = ((kSq & 7) >= 4) ? 1 : 0;
    int hm = (hmBit != 0) ? 7 : 0;
    int vf = (persp == 1) ? 56 : 0;
    int kMirSq = (kSq ^ vf) ^ hm;
    return (KING_BUCKET[kMirSq] << 1) | hmBit;
}

static void compute_fresh(const Board& board, int persp, int bHm, I16* dst) {
    std::memcpy(dst, ftBias.data(), static_cast<size_t>(HL) * sizeof(I16));
    const I16* ftw = ftWeight.data();
    for (int p = -6; p <= 6; p++) {
        if (p == 0) continue;
        U64 bb = board.pieceBB[p + 6];
        while (bb) {
            int sq = pop_lsb(bb);
            int base = feature_index(persp, bHm, p, sq) * HL;
            simd_add_row(dst, ftw, base, HL);
        }
    }
}

static int forward_cv4n(const I16* stm, const I16* nstm, int bucket, AlignedVec<I16>& xBuf, std::array<float, L3>& l1Out, std::array<float, L2>& l2h) {
    int half = HL >> 1;
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    {
        const __m512i zero512 = _mm512_setzero_si512();
        const __m512i qa512   = _mm512_set1_epi16(QA);
        for (; i + 32 <= half; i += 32) {
            __m512i s0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(stm + i)), zero512), qa512);
            __m512i s1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(stm + half + i)), zero512), qa512);
            __m512i xs = _mm512_srli_epi16(_mm512_mullo_epi16(s0, _mm512_srli_epi16(s1, 1)), 8);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(xBuf.data() + i), xs);

            __m512i n0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(nstm + i)), zero512), qa512);
            __m512i n1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(nstm + half + i)), zero512), qa512);
            __m512i xn = _mm512_srli_epi16(_mm512_mullo_epi16(n0, _mm512_srli_epi16(n1, 1)), 8);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(xBuf.data() + half + i), xn);
        }
    }
#endif
    for (; i < half; i++) {
        int s0 = clamp_qa(stm[i]);
        int s1 = clamp_qa(stm[half + i]);
        xBuf[i] = static_cast<I16>((s0 * (s1 >> 1)) >> 8);
        int n0 = clamp_qa(nstm[i]);
        int n1 = clamp_qa(nstm[half + i]);
        xBuf[half + i] = static_cast<I16>((n0 * (n1 >> 1)) >> 8);
    }

    float invQ = 512.0f / (static_cast<float>(QB) * QA * QA);
    int w1Base = bucket * L2 * HL;
    int b1Base = bucket * L2;
    const I16* w1 = cv4nW1Row.data();
    const I16* xb = xBuf.data();
    for (int j = 0; j < L2; j++) {
        const I16* row = w1 + w1Base + j * HL;
        int k = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
        __m512i acc512 = _mm512_setzero_si512();
        for (; k + 32 <= HL; k += 32) {
            __m512i vx = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xb + k));
            __m512i vw = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + k));
            acc512 = _mm512_add_epi32(acc512, _mm512_madd_epi16(vx, vw));
        }
        I32 sum = _mm512_reduce_add_epi32(acc512);
#elif defined(__AVX2__)
        __m256i acc256 = _mm256_setzero_si256();
        for (; k + 16 <= HL; k += 16) {
            __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + k));
            __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + k));
            acc256 = _mm256_add_epi32(acc256, _mm256_madd_epi16(vx, vw));
        }
        __m128i lo = _mm256_castsi256_si128(acc256);
        __m128i hi = _mm256_extracti128_si256(acc256, 1);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        I32 sum = _mm_cvtsi128_si32(s);
#else
        I32 sum = 0;
#endif
        for (; k < HL; k++) sum += xb[k] * row[k];
        float act = sum * invQ + cv4nB1[b1Base + j];
        float c = std::clamp(act, 0.0f, 1.0f);
        l2h[j] = c * c;
    }

    int b2Base = bucket * L3;
    for (int k = 0; k < L3; k++) l1Out[k] = cv4nB2[b2Base + k];
    int w2Base = bucket * L2 * L3;
    for (int j = 0; j < L2; j++) {
        float x = l2h[j];
        if (x != 0.0f) {
            const float* w2 = cv4nW2Trans.data() + w2Base + j * L3;
            for (int k = 0; k < L3; k++) l1Out[k] += x * w2[k];
        }
    }

    float outSum = cv4nB3[bucket];
    int w3Base = bucket * L3;
    for (int k = 0; k < L3; k++) {
        float c = std::clamp(l1Out[k], 0.0f, 1.0f);
        outSum += (c * c) * cv4nW3[w3Base + k];
    }
    return static_cast<int>(std::llround(outSum * SCALE));
}

static int forward_output(const Board& board, const I16* accW, const I16* accB, AlignedVec<I16>& xBuf, std::array<float, L3>& l1Out, std::array<float, L2>& l2h) {
    int pieceCount = popcount(board.occ[2]);
    int bucket = std::min(OB - 1, std::max(0, (pieceCount - 2) / 4));
    const I16* stm = board.whiteToMove ? accW : accB;
    const I16* nstm = board.whiteToMove ? accB : accW;

    if (NetVersion == 4) {
        return forward_cv4n(stm, nstm, bucket, xBuf, l1Out, l2h);
    }

    I32 sum = simd_forward_pairwise(stm, nstm, outWeight.data(), bucket * HL, HL >> 1);
    I64 scaled = static_cast<I64>(sum) + outBias[bucket];
    return static_cast<int>((scaled * SCALE) / PAIRWISE_DENOM);
}

int evaluate_direct(const Board& board) {
    if (!Loaded) return Evaluator::evaluate(board);
    AlignedVec<I16> w(HL), b(HL), xb(HL);
    std::array<float, L3> l1{};
    std::array<float, L2> l2{};
    compute_fresh(board, WHITE, bucket_hm_code(board, WHITE), w.data());
    compute_fresh(board, BLACK, bucket_hm_code(board, BLACK), b.data());
    return forward_output(board, w.data(), b.data(), xb, l1, l2);
}

void State::ensure_alloc() {
    if (allocHl_ == HL && !accStorage_.empty()) return;
    allocHl_ = HL;
    accStorage_.assign(static_cast<size_t>(STATE_MAX_PLY) * 2 * allocHl_, 0);
    finnyStorage_.assign(static_cast<size_t>(2) * KB * 2 * allocHl_, 0);
    cv4nXBuf_.assign(allocHl_, 0);
    for (int p = 0; p < STATE_MAX_PLY; p++) {
        for (int c = 0; c < 2; c++) {
            acc_[p][c] = pool_ptr(p, c);
            valid_[p][c] = false;
        }
    }
}

void State::reset(const Board& board) {
    if (!Loaded) return;
    ensure_alloc();

    for (int p = 0; p < 2; p++) {
        for (int b = 0; b < KB; b++) {
            for (int hm = 0; hm < 2; hm++) {
                std::memcpy(finny_ptr(p, b, hm), ftBias.data(), static_cast<size_t>(HL) * sizeof(I16));
                finnyBB_[p][b][hm].fill(0ULL);
            }
        }
    }

    for (int p = 0; p < STATE_MAX_PLY; p++) {
        valid_[p][0] = false;
        valid_[p][1] = false;
        dirty_[p].count = 0;
    }

    bHmCode_[0][BLACK] = bucket_hm_code(board, BLACK);
    bHmCode_[0][WHITE] = bucket_hm_code(board, WHITE);
    refresh_from_finny(board, 0, BLACK, bHmCode_[0][BLACK]);
    refresh_from_finny(board, 0, WHITE, bHmCode_[0][WHITE]);
}

void State::push_null(int nextPly) {
    if (!Loaded) return;
    dirty_[nextPly].count = 0;
    bHmCode_[nextPly][0] = bHmCode_[nextPly - 1][0];
    bHmCode_[nextPly][1] = bHmCode_[nextPly - 1][1];
    valid_[nextPly][0] = false;
    valid_[nextPly][1] = false;
}

void State::push_move(const Board& board, Move m, int nextPly) {
    if (!Loaded) return;
    DirtyOp& d = dirty_[nextPly];
    int from = move_from(m);
    int to = move_to(m);
    int promo = move_promo(m);
    bool isEp = move_is_ep(m);
    bool isCastle = move_is_castle(m);

    int moved = board.squares[from];
    int n = 0;

    if (promo != 0) {
        int promoPiece = board.whiteToMove ? promo : -promo;
        d.piece[n] = moved;      d.sq[n] = from; d.add[n] = false; n++;
        d.piece[n] = promoPiece; d.sq[n] = to;   d.add[n] = true;  n++;
    } else {
        d.piece[n] = moved; d.sq[n] = from; d.add[n] = false; n++;
        d.piece[n] = moved; d.sq[n] = to;   d.add[n] = true;  n++;
    }

    if (isEp) {
        int capSq = board.whiteToMove ? (to + 8) : (to - 8);
        int cap = board.squares[capSq];
        d.piece[n] = cap; d.sq[n] = capSq; d.add[n] = false; n++;
    } else {
        int cap = board.squares[to];
        if (cap != EMPTY) {
            d.piece[n] = cap; d.sq[n] = to; d.add[n] = false; n++;
        }
    }

    if (isCastle) {
        int rookFrom, rookTo;
        if (to == 62) { rookFrom = 63; rookTo = 61; }
        else if (to == 58) { rookFrom = 56; rookTo = 59; }
        else if (to == 6) { rookFrom = 7; rookTo = 5; }
        else { rookFrom = 0; rookTo = 3; }
        int rook = board.squares[rookFrom];
        d.piece[n] = rook; d.sq[n] = rookFrom; d.add[n] = false; n++;
        d.piece[n] = rook; d.sq[n] = rookTo;   d.add[n] = true;  n++;
    }

    d.count = n;

    int prevW = bHmCode_[nextPly - 1][WHITE];
    int prevB = bHmCode_[nextPly - 1][BLACK];
    if (moved == WK) {
        int hmBit = ((to & 7) >= 4) ? 1 : 0;
        int kMir = (to ^ 56) ^ (hmBit ? 7 : 0);
        bHmCode_[nextPly][WHITE] = (KING_BUCKET[kMir] << 1) | hmBit;
    } else {
        bHmCode_[nextPly][WHITE] = prevW;
    }
    if (moved == BK) {
        int hmBit = ((to & 7) >= 4) ? 1 : 0;
        int kMir = to ^ (hmBit ? 7 : 0);
        bHmCode_[nextPly][BLACK] = (KING_BUCKET[kMir] << 1) | hmBit;
    } else {
        bHmCode_[nextPly][BLACK] = prevB;
    }

    valid_[nextPly][0] = false;
    valid_[nextPly][1] = false;
}

int State::evaluate(const Board& board, int ply) {
    if (!Loaded) return Evaluator::evaluate(board);
    if (!valid_[ply][BLACK]) materialize(board, ply, BLACK);
    if (!valid_[ply][WHITE]) materialize(board, ply, WHITE);
    return forward_output(board, acc_[ply][WHITE], acc_[ply][BLACK], cv4nXBuf_, cv4nScratch_, cv4nL2h_);
}

void State::materialize(const Board& board, int ply, int persp) {
    int targetBhm = bHmCode_[ply][persp];
    int p = ply;
    while (p > 0 && !valid_[p][persp] && bHmCode_[p - 1][persp] == targetBhm) {
        p--;
    }
    if (!valid_[p][persp]) {
        refresh_from_finny(board, ply, persp, targetBhm);
        return;
    }

    const I16* ftw = ftWeight.data();
    for (; p < ply; p++) {
        int next = p + 1;
        const DirtyOp& d = dirty_[next];
        const I16* srcAcc = acc_[p][persp];
        if (d.count == 0) {
            acc_[next][persp] = const_cast<I16*>(srcAcc); // Zero-copy Null Move pointer
            valid_[next][persp] = true;
            continue;
        }
        I16* dstAcc = pool_ptr(next, persp);
        acc_[next][persp] = dstAcc;
        if (d.count == 2 && !d.add[0] && d.add[1]) {
            int r0 = feature_index(persp, targetBhm, d.piece[0], d.sq[0]) * HL;
            int a0 = feature_index(persp, targetBhm, d.piece[1], d.sq[1]) * HL;
            simd_sub_add(srcAcc, dstAcc, ftw, r0, a0, HL);
        } else if (d.count == 3 && !d.add[0] && d.add[1] && !d.add[2]) {
            int r0 = feature_index(persp, targetBhm, d.piece[0], d.sq[0]) * HL;
            int r1 = feature_index(persp, targetBhm, d.piece[2], d.sq[2]) * HL;
            int a0 = feature_index(persp, targetBhm, d.piece[1], d.sq[1]) * HL;
            simd_sub_sub_add(srcAcc, dstAcc, ftw, r0, r1, a0, HL);
        } else {
            std::memcpy(dstAcc, srcAcc, static_cast<size_t>(HL) * sizeof(I16));
            for (int i = 0; i < d.count; i++) {
                int base = feature_index(persp, targetBhm, d.piece[i], d.sq[i]) * HL;
                if (d.add[i]) simd_add_row(dstAcc, ftw, base, HL);
                else simd_sub_row(dstAcc, ftw, base, HL);
            }
        }
        valid_[next][persp] = true;
    }
}

void State::refresh_from_finny(const Board& board, int ply, int persp, int targetBhm) {
    int bucket = targetBhm >> 1;
    int hmBit = targetBhm & 1;
    I16* fAcc = finny_ptr(persp, bucket, hmBit);
    U64* fBB = finnyBB_[persp][bucket][hmBit].data();
    const I16* ftw = ftWeight.data();

    int subOffs[32], addOffs[32];
    int subCount = 0, addCount = 0, idx = 0;
    for (int piece = -6; piece <= 6; piece++) {
        if (piece == 0) continue;
        U64 curBB = board.pieceBB[piece + 6];
        U64 prevBB = fBB[idx];
        if (curBB != prevBB) {
            U64 rem = prevBB & ~curBB;
            while (rem) {
                int sq = pop_lsb(rem);
                subOffs[subCount++] = feature_index(persp, targetBhm, piece, sq) * HL;
            }
            U64 add = curBB & ~prevBB;
            while (add) {
                int sq = pop_lsb(add);
                addOffs[addCount++] = feature_index(persp, targetBhm, piece, sq) * HL;
            }
            fBB[idx] = curBB;
        }
        idx++;
    }

    int si = 0, ai = 0;
    while (si + 2 <= subCount && ai < addCount) {
        simd_sub_sub_add(fAcc, fAcc, ftw, subOffs[si], subOffs[si + 1], addOffs[ai], HL);
        si += 2; ai++;
    }
    while (si < subCount && ai < addCount) {
        simd_sub_add(fAcc, fAcc, ftw, subOffs[si], addOffs[ai], HL);
        si++; ai++;
    }
    while (si < subCount) simd_sub_row(fAcc, ftw, subOffs[si++], HL);
    while (ai < addCount) simd_add_row(fAcc, ftw, addOffs[ai++], HL);

    I16* dstAcc = pool_ptr(ply, persp);
    acc_[ply][persp] = dstAcc;
    std::memcpy(dstAcc, fAcc, static_cast<size_t>(HL) * sizeof(I16));
    valid_[ply][persp] = true;
}

} // namespace Nnue

} // namespace obsidian
