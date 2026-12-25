#include <stddef.h>
#include <stdint.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#ifdef __x86_64__
#include <emmintrin.h>
#include <immintrin.h>
#endif

typedef uint64_t u64_ua __attribute__((aligned(1), __may_alias__));
typedef int32_t i32_ua __attribute__((aligned(1), __may_alias__));

__attribute__((visibility("hidden")))
void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
#ifdef __ARM_NEON
    while (n >= 64) {
        uint8x16_t a = vld1q_u8(s);
        uint8x16_t b = vld1q_u8(s + 16);
        uint8x16_t c = vld1q_u8(s + 32);
        uint8x16_t e = vld1q_u8(s + 48);
        vst1q_u8(d, a);
        vst1q_u8(d + 16, b);
        vst1q_u8(d + 32, c);
        vst1q_u8(d + 48, e);
        d += 64;
        s += 64;
        n -= 64;
    }
    while (n >= 16) {
        vst1q_u8(d, vld1q_u8(s));
        d += 16;
        s += 16;
        n -= 16;
    }
#elif defined(__x86_64__)
    while (n >= 64) {
        __m128i a = _mm_loadu_si128((const __m128i_u *)s);
        __m128i b = _mm_loadu_si128((const __m128i_u *)(s + 16));
        __m128i c = _mm_loadu_si128((const __m128i_u *)(s + 32));
        __m128i e = _mm_loadu_si128((const __m128i_u *)(s + 48));
        _mm_storeu_si128((__m128i_u *)d, a);
        _mm_storeu_si128((__m128i_u *)(d + 16), b);
        _mm_storeu_si128((__m128i_u *)(d + 32), c);
        _mm_storeu_si128((__m128i_u *)(d + 48), e);
        d += 64;
        s += 64;
        n -= 64;
    }
    while (n >= 16) {
        _mm_storeu_si128((__m128i_u *)d, _mm_loadu_si128((const __m128i_u *)s));
        d += 16;
        s += 16;
        n -= 16;
    }
#endif
    while (n >= 8) {
        *(u64_ua *)d = *(const u64_ua *)s;
        d += 8;
        s += 8;
        n -= 8;
    }
    while (n--) *d++ = *s++;
    return dst;
}

__attribute__((visibility("hidden")))
void *memset(void *dst, int c, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    uint8_t v = (uint8_t)c;
#ifdef __ARM_NEON
    if (n >= 16) {
        uint8x16_t vq = vdupq_n_u8(v);
        while (n >= 64) {
            vst1q_u8(d, vq);
            vst1q_u8(d + 16, vq);
            vst1q_u8(d + 32, vq);
            vst1q_u8(d + 48, vq);
            d += 64;
            n -= 64;
        }
        while (n >= 16) {
            vst1q_u8(d, vq);
            d += 16;
            n -= 16;
        }
    }
#elif defined(__x86_64__)
    if (n >= 16) {
        __m128i vq = _mm_set1_epi8((char)v);
        while (n >= 64) {
            _mm_storeu_si128((__m128i_u *)d, vq);
            _mm_storeu_si128((__m128i_u *)(d + 16), vq);
            _mm_storeu_si128((__m128i_u *)(d + 32), vq);
            _mm_storeu_si128((__m128i_u *)(d + 48), vq);
            d += 64;
            n -= 64;
        }
        while (n >= 16) {
            _mm_storeu_si128((__m128i_u *)d, vq);
            d += 16;
            n -= 16;
        }
    }
#endif
    uint64_t v8 = (uint64_t)v * 0x0101010101010101ULL;
    while (n >= 8) {
        *(u64_ua *)d = v8;
        d += 8;
        n -= 8;
    }
    while (n--) *d++ = v;
    return dst;
}

static inline float abs_f32(float x) {
    return x < 0.0f ? -x : x;
}

static inline float fast_expf(float x) {
    x = x < -87.3f ? -87.3f : (x > 50.0f ? 50.0f : x);
    float z = x * 1.4426950408889634f;
    int32_t ki = (int32_t)(z >= 0.0f ? z + 0.5f : z - 0.5f);
    float r = x - (float)ki * 0.6931471805599453f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    union { uint32_t u; float f; } sc = {(uint32_t)(ki + 127) << 23};
    return p * sc.f;
}

enum {
    OP_CONV = 1,
    OP_FOCUS = 2,
    OP_MAXPOOL = 3,
    OP_UPSAMPLE2 = 4,
    OP_ADD = 5,
    OP_CONCAT = 6,
    OP_FLATTEN = 7,
    OP_FC = 8,
    OP_ACT = 9,
    OP_SLICE = 10,
    OP_AVGPOOL = 11,
    OP_CONV_WINO = 12,
    OP_CHA = 13,
    OP_SHUFFLE2 = 14,
    OP_SE2 = 15,
};

enum {
    ACT_NONE = 0,
    ACT_RELU = 1,
    ACT_SILU = 2,
    ACT_SIGMOID = 3,
    ACT_PRELU = 4,
    ACT_RELU6 = 5,
};

static inline float prelu_slope(const float *act_w, int32_t prelu_size, int32_t c) {
    if (!act_w || prelu_size <= 0) return 0.0f;
    return prelu_size > 1 ? (c < prelu_size ? act_w[c] : act_w[0]) : act_w[0];
}

static inline float apply_act_scalar(float v, int32_t act, float pw) {
    if (act == ACT_RELU) return v > 0.0f ? v : 0.0f;
    if (act == ACT_RELU6) return v <= 0.0f ? 0.0f : (v >= 6.0f ? 6.0f : v);
    if (act == ACT_PRELU) return v >= 0.0f ? v : v * pw;
    if (act == ACT_SILU || act == ACT_SIGMOID) {
        float num = (act == ACT_SILU) ? v : 1.0f;
        return num / (1.0f + fast_expf(-v));
    }
    return v;
}

int32_t megann_cpu_features(void) {
#if defined(__x86_64__)
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ volatile("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0), "c"(0));
    if (eax < 7U) return 0;
    __asm__ volatile("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1), "c"(0));
    uint32_t need1 = (1U << 12) | (1U << 27) | (1U << 28);
    if ((ecx & need1) != need1) return 0;
    uint32_t xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    (void)xcr0_hi;
    if ((xcr0_lo & 0x6U) != 0x6U) return 0;
    __asm__ volatile("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(7), "c"(0));
    (void)edx;
    int32_t flags = (ebx & (1U << 5)) ? 1 : 0;
    if (flags) {
        if ((xcr0_lo & 0xE6U) == 0xE6U && (ebx & (1U << 16)) && (ebx & (1U << 31)) && (ecx & (1U << 11))) {
            flags |= 8;
        }
        if (eax >= 1U) {
            uint32_t a1 = 0, b1 = 0, c1 = 0, d1 = 0;
            __asm__ volatile("cpuid" : "=a"(a1), "=b"(b1), "=c"(c1), "=d"(d1) : "a"(7), "c"(1));
            (void)b1;
            (void)c1;
            (void)d1;
            if (a1 & (1U << 4)) flags |= 4;
        }
    }
    return flags;
#elif defined(__aarch64__)
    return 2;
#else
    return 0;
#endif
}

#ifdef __ARM_NEON
static inline float32x4_t fast_expf4_neon(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.3f));
    x = vminq_f32(x, vdupq_n_f32(50.0f));
    float32x4_t z = vmulq_f32(x, vdupq_n_f32(1.4426950408889634f));
    int32x4_t ki = vcvtnq_s32_f32(z);
    float32x4_t kf = vcvtq_f32_s32(ki);
    float32x4_t r = vfmsq_f32(x, kf, vdupq_n_f32(0.6931471805599453f));
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p01 = vaddq_f32(vdupq_n_f32(1.0f), r);
    float32x4_t p23 = vfmaq_f32(vdupq_n_f32(0.5f), r, vdupq_n_f32(0.16666667f));
    float32x4_t p45 = vfmaq_f32(vdupq_n_f32(0.041666668f), r, vdupq_n_f32(0.008333334f));
    float32x4_t p = vfmaq_f32(p01, r2, vfmaq_f32(p23, r2, p45));
    int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(exp_bits));
}

static inline float32x4_t fast_rcp4_neon(float32x4_t d) {
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(vrecpsq_f32(d, r), r);
    return vmulq_f32(vrecpsq_f32(d, r), r);
}

static inline float32x4_t fast_rcp4_neon_1step(float32x4_t d) {
    float32x4_t r = vrecpeq_f32(d);
    return vmulq_f32(vrecpsq_f32(d, r), r);
}

static inline void fast_silu_x2_neon(float32x4_t v0, float32x4_t v1, float32x4_t *o0, float32x4_t *o1) {
    // Перемежение операций для 2 векторов скрывает 4-тактную задержку FMA на in-order Cortex-A53.
    float32x4_t vlo = vdupq_n_f32(-87.3f), vhi = vdupq_n_f32(50.0f);
    float32x4_t vlog2e = vdupq_n_f32(1.4426950408889634f), vln2 = vdupq_n_f32(0.6931471805599453f);
    float32x4_t c1 = vdupq_n_f32(1.0f), c2 = vdupq_n_f32(0.5f), c3 = vdupq_n_f32(0.16666667f);
    float32x4_t c4 = vdupq_n_f32(0.041666668f), c5 = vdupq_n_f32(0.008333334f);
    int32x4_t v127 = vdupq_n_s32(127);
    float32x4_t x0 = vminq_f32(vmaxq_f32(vnegq_f32(v0), vlo), vhi);
    float32x4_t x1 = vminq_f32(vmaxq_f32(vnegq_f32(v1), vlo), vhi);
    float32x4_t z0 = vmulq_f32(x0, vlog2e), z1 = vmulq_f32(x1, vlog2e);
    int32x4_t ki0 = vcvtnq_s32_f32(z0), ki1 = vcvtnq_s32_f32(z1);
    float32x4_t kf0 = vcvtq_f32_s32(ki0), kf1 = vcvtq_f32_s32(ki1);
    float32x4_t r0 = vfmsq_f32(x0, kf0, vln2), r1 = vfmsq_f32(x1, kf1, vln2);
    float32x4_t r20 = vmulq_f32(r0, r0), r21 = vmulq_f32(r1, r1);
    float32x4_t p01_0 = vaddq_f32(c1, r0), p01_1 = vaddq_f32(c1, r1);
    float32x4_t p23_0 = vfmaq_f32(c2, r0, c3), p23_1 = vfmaq_f32(c2, r1, c3);
    float32x4_t p45_0 = vfmaq_f32(c4, r0, c5), p45_1 = vfmaq_f32(c4, r1, c5);
    int32x4_t eb0 = vshlq_n_s32(vaddq_s32(ki0, v127), 23);
    int32x4_t eb1 = vshlq_n_s32(vaddq_s32(ki1, v127), 23);
    float32x4_t q0 = vfmaq_f32(p23_0, r20, p45_0), q1 = vfmaq_f32(p23_1, r21, p45_1);
    float32x4_t p0 = vfmaq_f32(p01_0, r20, q0), p1 = vfmaq_f32(p01_1, r21, q1);
    float32x4_t d0 = vfmaq_f32(c1, p0, vreinterpretq_f32_s32(eb0));
    float32x4_t d1 = vfmaq_f32(c1, p1, vreinterpretq_f32_s32(eb1));
    float32x4_t rc0 = vrecpeq_f32(d0), rc1 = vrecpeq_f32(d1);
    rc0 = vmulq_f32(vrecpsq_f32(d0, rc0), rc0);
    rc1 = vmulq_f32(vrecpsq_f32(d1, rc1), rc1);
    *o0 = vmulq_f32(v0, rc0);
    *o1 = vmulq_f32(v1, rc1);
}

static inline float32x4_t apply_act4_neon(float32x4_t v, int32_t act, float32x4_t vzero, float32x4_t vpw) {
    if (act == ACT_RELU) return vmaxq_f32(v, vzero);
    if (act == ACT_RELU6) return vminq_f32(vmaxq_f32(v, vzero), vdupq_n_f32(6.0f));
    if (act == ACT_PRELU) return vfmaq_f32(vmaxq_f32(v, vzero), vminq_f32(v, vzero), vpw);
    if (act == ACT_SILU || act == ACT_SIGMOID) {
        float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f), fast_expf4_neon(vnegq_f32(v)));
        float32x4_t r = fast_rcp4_neon(d);
        return (act == ACT_SILU) ? vmulq_f32(v, r) : r;
    }
    return v;
}
#endif

#ifdef __x86_64__
static inline __m128 fast_expf4_sse2(__m128 x) {
    x = _mm_max_ps(x, _mm_set1_ps(-87.3f));
    x = _mm_min_ps(x, _mm_set1_ps(50.0f));
    __m128 z = _mm_mul_ps(x, _mm_set1_ps(1.4426950408889634f));
    __m128i ki = _mm_cvtps_epi32(z);
    __m128 kf = _mm_cvtepi32_ps(ki);
    __m128 r = _mm_sub_ps(x, _mm_mul_ps(kf, _mm_set1_ps(0.6931471805599453f)));
    __m128 r2 = _mm_mul_ps(r, r);
    __m128 p01 = _mm_add_ps(_mm_set1_ps(1.0f), r);
    __m128 p23 = _mm_add_ps(_mm_set1_ps(0.5f), _mm_mul_ps(r, _mm_set1_ps(0.16666667f)));
    __m128 p45 = _mm_add_ps(_mm_set1_ps(0.041666668f), _mm_mul_ps(r, _mm_set1_ps(0.008333334f)));
    __m128 p = _mm_add_ps(p01, _mm_mul_ps(r2, _mm_add_ps(p23, _mm_mul_ps(r2, p45))));
    __m128i eb = _mm_slli_epi32(_mm_add_epi32(ki, _mm_set1_epi32(127)), 23);
    return _mm_mul_ps(p, _mm_castsi128_ps(eb));
}

static inline __m128 apply_act4_sse2(__m128 v, int32_t act, __m128 vzero, __m128 vone, __m128 vpw) {
    if (act == ACT_RELU) return _mm_max_ps(v, vzero);
    if (act == ACT_RELU6) return _mm_min_ps(_mm_max_ps(v, vzero), _mm_set1_ps(6.0f));
    if (act == ACT_PRELU) return _mm_add_ps(_mm_max_ps(v, vzero), _mm_mul_ps(_mm_min_ps(v, vzero), vpw));
    if (act == ACT_SILU || act == ACT_SIGMOID) {
        __m128 d = _mm_add_ps(vone, fast_expf4_sse2(_mm_sub_ps(vzero, v)));
        __m128 r = _mm_rcp_ps(d);
        r = _mm_mul_ps(r, _mm_sub_ps(_mm_set1_ps(2.0f), _mm_mul_ps(d, r)));
        return (act == ACT_SILU) ? _mm_mul_ps(v, r) : r;
    }
    return v;
}

__attribute__((target("avx2,fma")))
static inline __m256 fast_expf8_avx2(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.3f));
    x = _mm256_min_ps(x, _mm256_set1_ps(50.0f));
    __m256 z = _mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f));
    __m256 kf = _mm256_round_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256i ki = _mm256_cvtps_epi32(kf);
    __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.6931471805599453f), x);
    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 p01 = _mm256_add_ps(_mm256_set1_ps(1.0f), r);
    __m256 p23 = _mm256_fmadd_ps(r, _mm256_set1_ps(0.16666667f), _mm256_set1_ps(0.5f));
    __m256 p45 = _mm256_fmadd_ps(r, _mm256_set1_ps(0.008333334f), _mm256_set1_ps(0.041666668f));
    __m256 p = _mm256_fmadd_ps(r2, _mm256_fmadd_ps(r2, p45, p23), p01);
    __m256i eb = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(eb));
}

__attribute__((target("avx2,fma")))
static inline __m256 apply_act8_avx2(__m256 v, int32_t act, __m256 vzero, __m256 vone, __m256 vpw) {
    if (act == ACT_RELU) return _mm256_max_ps(v, vzero);
    if (act == ACT_RELU6) return _mm256_min_ps(_mm256_max_ps(v, vzero), _mm256_set1_ps(6.0f));
    if (act == ACT_PRELU) return _mm256_fmadd_ps(_mm256_min_ps(v, vzero), vpw, _mm256_max_ps(v, vzero));
    if (act == ACT_SILU || act == ACT_SIGMOID) {
        __m256 d = _mm256_add_ps(vone, fast_expf8_avx2(_mm256_sub_ps(vzero, v)));
        __m256 r = _mm256_rcp_ps(d);
        r = _mm256_mul_ps(r, _mm256_fnmadd_ps(d, r, _mm256_set1_ps(2.0f)));
        return (act == ACT_SILU) ? _mm256_mul_ps(v, r) : r;
    }
    return v;
}

#endif

#ifdef __x86_64__
__attribute__((target("avx2,fma")))
static inline __m256 deinterleave_even_avx2(const float *p) {
    __m256 a = _mm256_loadu_ps(p);
    __m256 b = _mm256_loadu_ps(p + 8);
    __m256 sh = _mm256_shuffle_ps(a, b, 0x88);
    return _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(sh), 0xD8));
}

__attribute__((target("avx2,fma")))
static inline __m256 deinterleave_odd_avx2(const float *p) {
    __m256 a = _mm256_loadu_ps(p);
    __m256 b = _mm256_loadu_ps(p + 8);
    __m256 sh = _mm256_shuffle_ps(a, b, 0xDD);
    return _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(sh), 0xD8));
}
#endif

typedef struct {
    int32_t op;
    int32_t act;
    int32_t in_tid[4];
    int32_t in_slot[4];
    int32_t n_in;
    int32_t out_tid;
    int32_t out_slot;
    int32_t kh, kw;
    int32_t stride;
    int32_t pt, pl, pb, pr;
    int32_t groups;
    int32_t cout, cin_g;
    int32_t has_bias;
    int32_t prelu_size;
    const float *w;
    const float *b;
    const float *act_w;
    const int8_t *wq;
    const float *wscale;
    const float *wsum_scaled;
} MegaOp;

typedef struct {
    int32_t c;
    int32_t h;
    int32_t w;
} TensorShape;

typedef void (*sgemm64_fn)(
    int order, int transA, int transB,
    int64_t M, int64_t N, int64_t K,
    float alpha, const float *A, int64_t lda,
    const float *B, int64_t ldb,
    float beta, float *C, int64_t ldc);

typedef void (*sgemm32_fn)(
    int order, int transA, int transB,
    int M, int N, int K,
    float alpha, const float *A, int lda,
    const float *B, int ldb,
    float beta, float *C, int ldc);

__attribute__((noinline))
static void sgemm_fallback(
    int64_t M, int64_t N, int64_t K,
    const float * restrict A, int64_t lda,
    const float * restrict B, int64_t ldb,
    float * restrict C, int64_t ldc
) {
    if (N == 1) {
        for (int64_t m = 0; m < M; m++) {
            const float *ar = A + m * lda;
            float sum = 0.0f;
            for (int64_t k = 0; k < K; k++) sum += ar[k] * B[k * ldb];
            C[m * ldc] = sum;
        }
        return;
    }
    for (int64_t m = 0; m < M; m++) {
        float *cr = C + m * ldc;
        const float *ar = A + m * lda;
        for (int64_t n = 0; n < N; n++) cr[n] = 0.0f;
        for (int64_t k = 0; k < K; k++) {
            float av = ar[k];
            const float *br = B + k * ldb;
            for (int64_t n = 0; n < N; n++) cr[n] += av * br[n];
        }
    }
}

static void do_sgemm(int32_t sgemm_mode, const void *sgemm_ptr, int64_t M, int64_t N, int64_t K, const float *A, int64_t lda, const float *B, int64_t ldb, float *C, int64_t ldc) {
    if (sgemm_mode == 2 && sgemm_ptr) {
        ((sgemm64_fn)sgemm_ptr)(101, 111, 111, M, N, K, 1.0f, A, lda, B, ldb, 0.0f, C, ldc);
    } else if (sgemm_mode == 1 && sgemm_ptr) {
        ((sgemm32_fn)sgemm_ptr)(101, 111, 111, (int)M, (int)N, (int)K, 1.0f, A, (int)lda, B, (int)ldb, 0.0f, C, (int)ldc);
    } else {
        sgemm_fallback(M, N, K, A, lda, B, ldb, C, ldc);
    }
}

#ifdef __x86_64__
__attribute__((noinline, target("avx2,fma")))
static void apply_bias_act_avx2_strided(const float *src, int32_t s_ld, float *dst, int32_t d_ld, const float *bias, const float *act_w, int32_t C, int32_t W, int32_t act, int32_t prelu_size) {
    __m256 vzero = _mm256_setzero_ps();
    __m256 vone = _mm256_set1_ps(1.0f);
    __m256 vtwo = _mm256_set1_ps(2.0f);
    __m256 vsix = _mm256_set1_ps(6.0f);
    for (int32_t c = 0; c < C; c++) {
        const float *s = src + (size_t)c * s_ld;
        float *d = dst + (size_t)c * d_ld;
        float b = bias ? bias[c] : 0.0f;
        float pw = prelu_slope(act_w, prelu_size, c);
        __m256 vb = _mm256_set1_ps(b);
        __m256 vpw = _mm256_set1_ps(pw);
        int32_t i = 0;
        if (act == ACT_NONE) {
            if (!bias) {
                if (s != d) memcpy(d, s, (size_t)W * sizeof(float));
                continue;
            }
            for (; i + 16 <= W; i += 16) {
                _mm256_storeu_ps(d + i, _mm256_add_ps(_mm256_loadu_ps(s + i), vb));
                _mm256_storeu_ps(d + i + 8, _mm256_add_ps(_mm256_loadu_ps(s + i + 8), vb));
            }
            for (; i + 8 <= W; i += 8) _mm256_storeu_ps(d + i, _mm256_add_ps(_mm256_loadu_ps(s + i), vb));
            for (; i < W; i++) d[i] = s[i] + b;
        } else if (act == ACT_RELU) {
            for (; i + 16 <= W; i += 16) {
                __m256 v0 = _mm256_loadu_ps(s + i), v1 = _mm256_loadu_ps(s + i + 8);
                if (bias) { v0 = _mm256_add_ps(v0, vb); v1 = _mm256_add_ps(v1, vb); }
                _mm256_storeu_ps(d + i, _mm256_max_ps(v0, vzero));
                _mm256_storeu_ps(d + i + 8, _mm256_max_ps(v1, vzero));
            }
            for (; i + 8 <= W; i += 8) {
                __m256 v0 = _mm256_loadu_ps(s + i);
                if (bias) v0 = _mm256_add_ps(v0, vb);
                _mm256_storeu_ps(d + i, _mm256_max_ps(v0, vzero));
            }
            for (; i < W; i++) { float v = bias ? (s[i] + b) : s[i]; d[i] = v > 0.0f ? v : 0.0f; }
        } else if (act == ACT_RELU6) {
            for (; i + 8 <= W; i += 8) {
                __m256 v0 = _mm256_loadu_ps(s + i);
                if (bias) v0 = _mm256_add_ps(v0, vb);
                _mm256_storeu_ps(d + i, _mm256_min_ps(_mm256_max_ps(v0, vzero), vsix));
            }
            for (; i < W; i++) { float v = bias ? (s[i] + b) : s[i]; d[i] = v <= 0.0f ? 0.0f : (v >= 6.0f ? 6.0f : v); }
        } else if (act == ACT_PRELU) {
            for (; i + 16 <= W; i += 16) {
                __m256 v0 = _mm256_loadu_ps(s + i), v1 = _mm256_loadu_ps(s + i + 8);
                if (bias) { v0 = _mm256_add_ps(v0, vb); v1 = _mm256_add_ps(v1, vb); }
                _mm256_storeu_ps(d + i, _mm256_fmadd_ps(_mm256_min_ps(v0, vzero), vpw, _mm256_max_ps(v0, vzero)));
                _mm256_storeu_ps(d + i + 8, _mm256_fmadd_ps(_mm256_min_ps(v1, vzero), vpw, _mm256_max_ps(v1, vzero)));
            }
            for (; i + 8 <= W; i += 8) {
                __m256 v0 = _mm256_loadu_ps(s + i);
                if (bias) v0 = _mm256_add_ps(v0, vb);
                _mm256_storeu_ps(d + i, _mm256_fmadd_ps(_mm256_min_ps(v0, vzero), vpw, _mm256_max_ps(v0, vzero)));
            }
            for (; i < W; i++) { float v = bias ? (s[i] + b) : s[i]; d[i] = v >= 0.0f ? v : v * pw; }
        } else if (act == ACT_SILU) {
            for (; i + 16 <= W; i += 16) {
                __m256 v0 = _mm256_loadu_ps(s + i), v1 = _mm256_loadu_ps(s + i + 8);
                if (bias) { v0 = _mm256_add_ps(v0, vb); v1 = _mm256_add_ps(v1, vb); }
                __m256 d0 = _mm256_add_ps(vone, fast_expf8_avx2(_mm256_sub_ps(vzero, v0)));
                __m256 d1 = _mm256_add_ps(vone, fast_expf8_avx2(_mm256_sub_ps(vzero, v1)));
                __m256 r0 = _mm256_rcp_ps(d0), r1 = _mm256_rcp_ps(d1);
                r0 = _mm256_mul_ps(r0, _mm256_fnmadd_ps(d0, r0, vtwo));
                r1 = _mm256_mul_ps(r1, _mm256_fnmadd_ps(d1, r1, vtwo));
                _mm256_storeu_ps(d + i, _mm256_mul_ps(v0, r0));
                _mm256_storeu_ps(d + i + 8, _mm256_mul_ps(v1, r1));
            }
            for (; i + 8 <= W; i += 8) {
                __m256 v0 = _mm256_loadu_ps(s + i);
                if (bias) v0 = _mm256_add_ps(v0, vb);
                __m256 d0 = _mm256_add_ps(vone, fast_expf8_avx2(_mm256_sub_ps(vzero, v0)));
                __m256 r0 = _mm256_rcp_ps(d0);
                r0 = _mm256_mul_ps(r0, _mm256_fnmadd_ps(d0, r0, vtwo));
                _mm256_storeu_ps(d + i, _mm256_mul_ps(v0, r0));
            }
            for (; i < W; i++) { float v = bias ? (s[i] + b) : s[i]; d[i] = v / (1.0f + fast_expf(-v)); }
        } else {
            for (; i + 8 <= W; i += 8) {
                __m256 v0 = _mm256_loadu_ps(s + i);
                if (bias) v0 = _mm256_add_ps(v0, vb);
                _mm256_storeu_ps(d + i, apply_act8_avx2(v0, act, vzero, vone, vpw));
            }
            for (; i < W; i++) { float v = bias ? (s[i] + b) : s[i]; d[i] = apply_act_scalar(v, act, pw); }
        }
    }
}
#endif

__attribute__((noinline))
static void apply_bias_act_strided(const float *src, int32_t s_ld, float *dst, int32_t d_ld, const float *bias, const float *act_w, int32_t C, int32_t W, int32_t act, int32_t prelu_size, int32_t cpu_flags) {
    if (!bias && act == ACT_NONE) {
        if (src != dst) {
            for (int32_t c = 0; c < C; c++) memcpy(dst + (size_t)c * d_ld, src + (size_t)c * s_ld, (size_t)W * sizeof(float));
        }
        return;
    }
#ifdef __x86_64__
    if (cpu_flags & 1) {
        apply_bias_act_avx2_strided(src, s_ld, dst, d_ld, bias, act_w, C, W, act, prelu_size);
        return;
    }
    __m128 vzero = _mm_setzero_ps();
    __m128 vone = _mm_set1_ps(1.0f);
#elif defined(__ARM_NEON)
    (void)cpu_flags;
    float32x4_t vzero = vdupq_n_f32(0.0f);
    float32x4_t vone = vdupq_n_f32(1.0f);
    float32x4_t vsix = vdupq_n_f32(6.0f);
#else
    (void)cpu_flags;
#endif
    for (int32_t c = 0; c < C; c++) {
        const float *s = src + (size_t)c * s_ld;
        float *d = dst + (size_t)c * d_ld;
        float b = bias ? bias[c] : 0.0f;
        float pw = prelu_slope(act_w, prelu_size, c);
        int32_t i = 0;
#ifdef __ARM_NEON
        float32x4_t vb = vdupq_n_f32(b), vpw = vdupq_n_f32(pw);
        if (act == ACT_NONE) {
            for (; i + 8 <= W; i += 8) {
                vst1q_f32(d + i, vaddq_f32(vld1q_f32(s + i), vb));
                vst1q_f32(d + i + 4, vaddq_f32(vld1q_f32(s + i + 4), vb));
            }
            for (; i + 4 <= W; i += 4) vst1q_f32(d + i, vaddq_f32(vld1q_f32(s + i), vb));
        } else if (act == ACT_RELU) {
            for (; i + 8 <= W; i += 8) {
                float32x4_t v0 = vld1q_f32(s + i), v1 = vld1q_f32(s + i + 4);
                if (bias) { v0 = vaddq_f32(v0, vb); v1 = vaddq_f32(v1, vb); }
                vst1q_f32(d + i, vmaxq_f32(v0, vzero));
                vst1q_f32(d + i + 4, vmaxq_f32(v1, vzero));
            }
            for (; i + 4 <= W; i += 4) {
                float32x4_t v0 = vld1q_f32(s + i);
                if (bias) v0 = vaddq_f32(v0, vb);
                vst1q_f32(d + i, vmaxq_f32(v0, vzero));
            }
        } else if (act == ACT_RELU6) {
            for (; i + 8 <= W; i += 8) {
                float32x4_t v0 = vld1q_f32(s + i), v1 = vld1q_f32(s + i + 4);
                if (bias) { v0 = vaddq_f32(v0, vb); v1 = vaddq_f32(v1, vb); }
                vst1q_f32(d + i, vminq_f32(vmaxq_f32(v0, vzero), vsix));
                vst1q_f32(d + i + 4, vminq_f32(vmaxq_f32(v1, vzero), vsix));
            }
            for (; i + 4 <= W; i += 4) {
                float32x4_t v0 = vld1q_f32(s + i);
                if (bias) v0 = vaddq_f32(v0, vb);
                vst1q_f32(d + i, vminq_f32(vmaxq_f32(v0, vzero), vsix));
            }
        } else if (act == ACT_PRELU) {
            for (; i + 8 <= W; i += 8) {
                float32x4_t v0 = vld1q_f32(s + i), v1 = vld1q_f32(s + i + 4);
                if (bias) { v0 = vaddq_f32(v0, vb); v1 = vaddq_f32(v1, vb); }
                vst1q_f32(d + i, vfmaq_f32(vmaxq_f32(v0, vzero), vminq_f32(v0, vzero), vpw));
                vst1q_f32(d + i + 4, vfmaq_f32(vmaxq_f32(v1, vzero), vminq_f32(v1, vzero), vpw));
            }
            for (; i + 4 <= W; i += 4) {
                float32x4_t v0 = vld1q_f32(s + i);
                if (bias) v0 = vaddq_f32(v0, vb);
                vst1q_f32(d + i, vfmaq_f32(vmaxq_f32(v0, vzero), vminq_f32(v0, vzero), vpw));
            }
        } else if (act == ACT_SILU) {
            if (bias) {
                for (; i + 8 <= W; i += 8) {
                    float32x4_t v0 = vaddq_f32(vld1q_f32(s + i), vb);
                    float32x4_t v1 = vaddq_f32(vld1q_f32(s + i + 4), vb);
                    float32x4_t o0, o1;
                    fast_silu_x2_neon(v0, v1, &o0, &o1);
                    vst1q_f32(d + i, o0);
                    vst1q_f32(d + i + 4, o1);
                }
            } else {
                for (; i + 8 <= W; i += 8) {
                    float32x4_t o0, o1;
                    fast_silu_x2_neon(vld1q_f32(s + i), vld1q_f32(s + i + 4), &o0, &o1);
                    vst1q_f32(d + i, o0);
                    vst1q_f32(d + i + 4, o1);
                }
            }
            for (; i + 4 <= W; i += 4) {
                float32x4_t v0 = vld1q_f32(s + i);
                if (bias) v0 = vaddq_f32(v0, vb);
                float32x4_t d0 = vaddq_f32(vone, fast_expf4_neon(vnegq_f32(v0)));
                vst1q_f32(d + i, vmulq_f32(v0, fast_rcp4_neon(d0)));
            }
        } else {
            for (; i + 4 <= W; i += 4) {
                float32x4_t v0 = vld1q_f32(s + i);
                if (bias) v0 = vaddq_f32(v0, vb);
                vst1q_f32(d + i, apply_act4_neon(v0, act, vzero, vpw));
            }
        }
#elif defined(__x86_64__)
        __m128 vb = _mm_set1_ps(b), vpw = _mm_set1_ps(pw);
        for (; i + 4 <= W; i += 4) {
            __m128 v = _mm_loadu_ps(s + i);
            if (bias) v = _mm_add_ps(v, vb);
            _mm_storeu_ps(d + i, apply_act4_sse2(v, act, vzero, vone, vpw));
        }
#endif
        for (; i < W; i++) {
            float v = bias ? (s[i] + b) : s[i];
            d[i] = apply_act_scalar(v, act, pw);
        }
    }
}

static inline void apply_bias_act_range(const float *src, float *dst, const float *bias, const float *act_w, int32_t C, int32_t HW, int32_t act, int32_t prelu_size, int32_t cpu_flags) {
    apply_bias_act_strided(src, HW, dst, HW, bias, act_w, C, HW, act, prelu_size, cpu_flags);
}

__attribute__((noinline))
static void im2col_3x3_p1_strip(const float * restrict inp, int32_t C, int32_t H, int32_t W, int32_t s, int32_t oy0, int32_t strip_oh, float * restrict col) {
    int32_t ow = (W + 2 - 3) / s + 1;
    int32_t strip_n = strip_oh * ow;
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * H * W;
        float *cbase = col + (size_t)c * 9 * strip_n;
        for (int32_t ky = 0; ky < 3; ky++) {
            for (int32_t kx = 0; kx < 3; kx++) {
                float *kdst = cbase + (size_t)(ky * 3 + kx) * strip_n;
                for (int32_t dy = 0; dy < strip_oh; dy++) {
                    int32_t oy = oy0 + dy;
                    int32_t iy = oy * s - 1 + ky;
                    float *dst = kdst + (size_t)dy * ow;
                    if (iy < 0 || iy >= H) {
                        memset(dst, 0, (size_t)ow * sizeof(float));
                    } else {
                        const float *row = ic + (size_t)iy * W;
                        if (s == 1) {
                            if (kx == 0) {
                                dst[0] = 0.0f;
                                if (ow > 1) memcpy(dst + 1, row, (size_t)(ow - 1) * sizeof(float));
                            } else if (kx == 1) {
                                memcpy(dst, row, (size_t)ow * sizeof(float));
                            } else {
                                if (ow > 1) memcpy(dst, row + 1, (size_t)(ow - 1) * sizeof(float));
                                dst[ow - 1] = 0.0f;
                            }
                        } else {
                            int32_t ox = 0;
                            if (kx == 0) {
                                dst[0] = 0.0f;
                                ox = 1;
                            }
                            int32_t ox_end = ow;
                            if (kx == 2 && (ox_end - 1) * s - 1 + 2 >= W) {
                                ox_end--;
                                dst[ox_end] = 0.0f;
                            }
#ifdef __ARM_NEON
                            if (s == 2) {
                                for (; ox + 4 <= ox_end && ox * 2 - 1 + kx + 7 < W; ox += 4) {
                                    float32x4x2_t p = vld2q_f32(row + ox * 2 - 1 + kx);
                                    vst1q_f32(dst + ox, p.val[0]);
                                }
                            }
#elif defined(__x86_64__)
                            if (s == 2) {
                                for (; ox + 4 <= ox_end && ox * 2 - 1 + kx + 7 < W; ox += 4) {
                                    int32_t ix0 = ox * 2 - 1 + kx;
                                    __m128 a = _mm_loadu_ps(row + ix0), b = _mm_loadu_ps(row + ix0 + 4);
                                    _mm_storeu_ps(dst + ox, _mm_shuffle_ps(a, b, 0x88));
                                }
                            }
#endif
                            for (; ox < ox_end; ox++) {
                                int32_t ix = ox * s - 1 + kx;
                                dst[ox] = (ix >= 0 && ix < W) ? row[ix] : 0.0f;
                            }
                        }
                    }
                }
            }
        }
    }
}

static inline void im2col_3x3_p1(const float * restrict inp, int32_t C, int32_t H, int32_t W, int32_t s, float * restrict col) {
    int32_t oh = (H + 2 - 3) / s + 1;
    im2col_3x3_p1_strip(inp, C, H, W, s, 0, oh, col);
}

__attribute__((noinline))
static void im2col_gen(const float * restrict inp, int32_t C, int32_t H, int32_t W, int32_t kh, int32_t kw, int32_t s, int32_t pt, int32_t pl, int32_t oh, int32_t ow, float * restrict col) {
    int32_t ohow = oh * ow;
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * H * W;
        for (int32_t ky = 0; ky < kh; ky++) {
            for (int32_t kx = 0; kx < kw; kx++) {
                float *kdst = col + (size_t)((c * kh + ky) * kw + kx) * ohow;
                for (int32_t oy = 0; oy < oh; oy++) {
                    int32_t iy = oy * s - pt + ky;
                    float *dst = kdst + (size_t)oy * ow;
                    if (iy < 0 || iy >= H) {
                        memset(dst, 0, (size_t)ow * sizeof(float));
                    } else {
                        const float *row = ic + (size_t)iy * W;
                        for (int32_t ox = 0; ox < ow; ox++) {
                            int32_t ix = ox * s - pl + kx;
                            dst[ox] = (ix >= 0 && ix < W) ? row[ix] : 0.0f;
                        }
                    }
                }
            }
        }
    }
}

#ifdef __x86_64__
__attribute__((always_inline, target("avx2,fma")))
static inline void dw3x3_s1p1_avx2_act(const float * restrict inp, const float * restrict w, const float * restrict bias, const float * restrict act_w, float * restrict out, int32_t C, int32_t H, int32_t W, const int32_t act, int32_t prelu_size) {
    int32_t HW = H * W;
    __m256 vzero = _mm256_setzero_ps(), vone = _mm256_set1_ps(1.0f);
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * HW;
        float *oc = out + (size_t)c * HW;
        const float *wc = w + (size_t)c * 9;
        float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3], w4 = wc[4], w5 = wc[5], w6 = wc[6], w7 = wc[7], w8 = wc[8];
        float b = bias ? bias[c] : 0.0f;
        float pw = prelu_slope(act_w, prelu_size, c);
        __m256 vw0 = _mm256_set1_ps(w0), vw1 = _mm256_set1_ps(w1), vw2 = _mm256_set1_ps(w2);
        __m256 vw3 = _mm256_set1_ps(w3), vw4 = _mm256_set1_ps(w4), vw5 = _mm256_set1_ps(w5);
        __m256 vw6 = _mm256_set1_ps(w6), vw7 = _mm256_set1_ps(w7), vw8 = _mm256_set1_ps(w8);
        __m256 vb = _mm256_set1_ps(b), vpw = _mm256_set1_ps(pw);
        for (int32_t y = 0; y < H; y++) {
            float *dst = oc + (size_t)y * W;
            if (y > 0 && y + 1 < H && W >= 2) {
                const float *r0 = ic + (size_t)(y - 1) * W;
                const float *r1 = ic + (size_t)y * W;
                const float *r2 = ic + (size_t)(y + 1) * W;
                dst[0] = apply_act_scalar(b + r0[0]*w1 + r0[1]*w2 + r1[0]*w4 + r1[1]*w5 + r2[0]*w7 + r2[1]*w8, act, pw);
                int32_t x = 1;
                for (; x + 8 <= W - 1; x += 8) {
                    __m256 acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + x - 1), vw0, vb);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + x), vw1, acc);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + x + 1), vw2, acc);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + x - 1), vw3, acc);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + x), vw4, acc);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + x + 1), vw5, acc);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + x - 1), vw6, acc);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + x), vw7, acc);
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + x + 1), vw8, acc);
                    _mm256_storeu_ps(dst + x, apply_act8_avx2(acc, act, vzero, vone, vpw));
                }
                for (; x < W - 1; x++) {
                    float s = b + r0[x-1]*w0 + r0[x]*w1 + r0[x+1]*w2 + r1[x-1]*w3 + r1[x]*w4 + r1[x+1]*w5 + r2[x-1]*w6 + r2[x]*w7 + r2[x+1]*w8;
                    dst[x] = apply_act_scalar(s, act, pw);
                }
                dst[W - 1] = apply_act_scalar(b + r0[W-2]*w0 + r0[W-1]*w1 + r1[W-2]*w3 + r1[W-1]*w4 + r2[W-2]*w6 + r2[W-1]*w7, act, pw);
            } else {
                const float *r0 = y > 0 ? ic + (size_t)(y - 1) * W : NULL;
                const float *r1 = ic + (size_t)y * W;
                const float *r2 = y + 1 < H ? ic + (size_t)(y + 1) * W : NULL;
                for (int32_t x = 0; x < W; x++) {
                    float s = b;
                    if (r0) { if (x > 0) s += r0[x-1]*w0; s += r0[x]*w1; if (x + 1 < W) s += r0[x+1]*w2; }
                    if (x > 0) s += r1[x-1]*w3;
                    s += r1[x]*w4;
                    if (x + 1 < W) s += r1[x+1]*w5;
                    if (r2) { if (x > 0) s += r2[x-1]*w6; s += r2[x]*w7; if (x + 1 < W) s += r2[x+1]*w8; }
                    dst[x] = apply_act_scalar(s, act, pw);
                }
            }
        }
    }
}

__attribute__((noinline, target("avx2,fma")))
static void dw3x3_s1p1_avx2(const float * restrict inp, const float * restrict w, const float * restrict bias, const float * restrict act_w, float * restrict out, int32_t C, int32_t H, int32_t W, int32_t act, int32_t prelu_size) {
    if (act == ACT_RELU) dw3x3_s1p1_avx2_act(inp, w, bias, act_w, out, C, H, W, ACT_RELU, prelu_size);
    else if (act == ACT_SILU) dw3x3_s1p1_avx2_act(inp, w, bias, act_w, out, C, H, W, ACT_SILU, prelu_size);
    else if (act == ACT_PRELU) dw3x3_s1p1_avx2_act(inp, w, bias, act_w, out, C, H, W, ACT_PRELU, prelu_size);
    else dw3x3_s1p1_avx2_act(inp, w, bias, act_w, out, C, H, W, act, prelu_size);
}
#endif

#ifdef __ARM_NEON
__attribute__((always_inline))
static inline void dw3x3_s1p1_neon_act(const float * restrict inp, const float * restrict w, const float * restrict bias, const float * restrict act_w, float * restrict out, int32_t C, int32_t H, int32_t W, const int32_t act, int32_t prelu_size) {
    float32x4_t vzero = vdupq_n_f32(0.0f);
    int32_t HW = H * W;
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * HW;
        float *oc = out + (size_t)c * HW;
        const float *wc = w + (size_t)c * 9;
        float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3], w4 = wc[4], w5 = wc[5], w6 = wc[6], w7 = wc[7], w8 = wc[8];
        float b = bias ? bias[c] : 0.0f;
        float pw = prelu_slope(act_w, prelu_size, c);
        float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1), vw2 = vdupq_n_f32(w2);
        float32x4_t vw3 = vdupq_n_f32(w3), vw4 = vdupq_n_f32(w4), vw5 = vdupq_n_f32(w5);
        float32x4_t vw6 = vdupq_n_f32(w6), vw7 = vdupq_n_f32(w7), vw8 = vdupq_n_f32(w8);
        float32x4_t vb = vdupq_n_f32(b), vpw = vdupq_n_f32(pw);
        for (int32_t y = 0; y < H; y++) {
            float *dst = oc + (size_t)y * W;
            if (y > 0 && y + 1 < H && W >= 2) {
                const float *r0 = ic + (size_t)(y - 1) * W;
                const float *r1 = ic + (size_t)y * W;
                const float *r2 = ic + (size_t)(y + 1) * W;
                dst[0] = apply_act_scalar(b + r0[0]*w1 + r0[1]*w2 + r1[0]*w4 + r1[1]*w5 + r2[0]*w7 + r2[1]*w8, act, pw);
                int32_t x = 1;
                if (x + 7 <= W) {
                    // Скользящее окно NEON + 3 независимых аккумулятора (разрыв цепочки FMA на Cortex-A53).
                    float32x4_t a0 = vld1q_f32(r0);
                    float32x4_t a1 = vld1q_f32(r1);
                    float32x4_t a2 = vld1q_f32(r2);
                    #define DW3S1_STEP(ACC, OFF) do { \
                        float32x4_t b0 = vld1q_f32(r0 + (OFF)); \
                        float32x4_t b1 = vld1q_f32(r1 + (OFF)); \
                        float32x4_t b2 = vld1q_f32(r2 + (OFF)); \
                        float32x4_t s0 = vfmaq_f32(vb, a0, vw0); \
                        float32x4_t s1 = vmulq_f32(a1, vw3); \
                        float32x4_t s2 = vmulq_f32(a2, vw6); \
                        s0 = vfmaq_f32(s0, vextq_f32(a0, b0, 1), vw1); \
                        s1 = vfmaq_f32(s1, vextq_f32(a1, b1, 1), vw4); \
                        s2 = vfmaq_f32(s2, vextq_f32(a2, b2, 1), vw7); \
                        s0 = vfmaq_f32(s0, vextq_f32(a0, b0, 2), vw2); \
                        s1 = vfmaq_f32(s1, vextq_f32(a1, b1, 2), vw5); \
                        s2 = vfmaq_f32(s2, vextq_f32(a2, b2, 2), vw8); \
                        (ACC) = vaddq_f32(s0, vaddq_f32(s1, s2)); \
                        a0 = b0; a1 = b1; a2 = b2; \
                    } while (0)
                    if (act == ACT_SILU) {
                        for (; x + 11 <= W; x += 8) {
                            float32x4_t acc0, acc1, o0, o1;
                            DW3S1_STEP(acc0, x + 3);
                            DW3S1_STEP(acc1, x + 7);
                            fast_silu_x2_neon(acc0, acc1, &o0, &o1);
                            vst1q_f32(dst + x, o0);
                            vst1q_f32(dst + x + 4, o1);
                        }
                    }
                    for (; x + 7 <= W; x += 4) {
                        float32x4_t acc;
                        DW3S1_STEP(acc, x + 3);
                        vst1q_f32(dst + x, apply_act4_neon(acc, act, vzero, vpw));
                    }
                    #undef DW3S1_STEP
                }
                for (; x < W - 1; x++) {
                    float s = b + r0[x-1]*w0 + r0[x]*w1 + r0[x+1]*w2 + r1[x-1]*w3 + r1[x]*w4 + r1[x+1]*w5 + r2[x-1]*w6 + r2[x]*w7 + r2[x+1]*w8;
                    dst[x] = apply_act_scalar(s, act, pw);
                }
                dst[W - 1] = apply_act_scalar(b + r0[W-2]*w0 + r0[W-1]*w1 + r1[W-2]*w3 + r1[W-1]*w4 + r2[W-2]*w6 + r2[W-1]*w7, act, pw);
            } else {
                const float *r0 = y > 0 ? ic + (size_t)(y - 1) * W : NULL;
                const float *r1 = ic + (size_t)y * W;
                const float *r2 = y + 1 < H ? ic + (size_t)(y + 1) * W : NULL;
                for (int32_t x = 0; x < W; x++) {
                    float s = b;
                    if (r0) { if (x > 0) s += r0[x-1]*w0; s += r0[x]*w1; if (x + 1 < W) s += r0[x+1]*w2; }
                    if (x > 0) s += r1[x-1]*w3;
                    s += r1[x]*w4;
                    if (x + 1 < W) s += r1[x+1]*w5;
                    if (r2) { if (x > 0) s += r2[x-1]*w6; s += r2[x]*w7; if (x + 1 < W) s += r2[x+1]*w8; }
                    dst[x] = apply_act_scalar(s, act, pw);
                }
            }
        }
    }
}
#endif

__attribute__((noinline))
static void dw3x3_s1p1_fused(const float * restrict inp, const float * restrict w, const float * restrict bias, const float * restrict act_w, float * restrict out, int32_t C, int32_t H, int32_t W, int32_t act, int32_t prelu_size, int32_t cpu_flags) {
#ifdef __x86_64__
    if (cpu_flags & 1) {
        dw3x3_s1p1_avx2(inp, w, bias, act_w, out, C, H, W, act, prelu_size);
        return;
    }
    __m128 vzero = _mm_setzero_ps(), vone = _mm_set1_ps(1.0f);
#elif defined(__ARM_NEON)
    (void)cpu_flags;
    if (act == ACT_RELU) dw3x3_s1p1_neon_act(inp, w, bias, act_w, out, C, H, W, ACT_RELU, prelu_size);
    else if (act == ACT_SILU) dw3x3_s1p1_neon_act(inp, w, bias, act_w, out, C, H, W, ACT_SILU, prelu_size);
    else if (act == ACT_PRELU) dw3x3_s1p1_neon_act(inp, w, bias, act_w, out, C, H, W, ACT_PRELU, prelu_size);
    else dw3x3_s1p1_neon_act(inp, w, bias, act_w, out, C, H, W, act, prelu_size);
    return;
#else
    (void)cpu_flags;
#endif
    int32_t HW = H * W;
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * HW;
        float *oc = out + (size_t)c * HW;
        const float *wc = w + (size_t)c * 9;
        float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3], w4 = wc[4], w5 = wc[5], w6 = wc[6], w7 = wc[7], w8 = wc[8];
        float b = bias ? bias[c] : 0.0f;
        float pw = prelu_slope(act_w, prelu_size, c);
#ifdef __x86_64__
        __m128 vw0 = _mm_set1_ps(w0), vw1 = _mm_set1_ps(w1), vw2 = _mm_set1_ps(w2);
        __m128 vw3 = _mm_set1_ps(w3), vw4 = _mm_set1_ps(w4), vw5 = _mm_set1_ps(w5);
        __m128 vw6 = _mm_set1_ps(w6), vw7 = _mm_set1_ps(w7), vw8 = _mm_set1_ps(w8);
        __m128 vb = _mm_set1_ps(b), vpw = _mm_set1_ps(pw);
#endif
        for (int32_t y = 0; y < H; y++) {
            float *dst = oc + (size_t)y * W;
            if (y > 0 && y + 1 < H && W >= 2) {
                const float *r0 = ic + (size_t)(y - 1) * W;
                const float *r1 = ic + (size_t)y * W;
                const float *r2 = ic + (size_t)(y + 1) * W;
                dst[0] = apply_act_scalar(b + r0[0]*w1 + r0[1]*w2 + r1[0]*w4 + r1[1]*w5 + r2[0]*w7 + r2[1]*w8, act, pw);
                int32_t x = 1;
#ifdef __x86_64__
                for (; x + 4 <= W - 1; x += 4) {
                    __m128 acc = _mm_add_ps(vb, _mm_mul_ps(_mm_loadu_ps(r0 + x - 1), vw0));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r0 + x), vw1));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r0 + x + 1), vw2));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r1 + x - 1), vw3));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r1 + x), vw4));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r1 + x + 1), vw5));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r2 + x - 1), vw6));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r2 + x), vw7));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r2 + x + 1), vw8));
                    _mm_storeu_ps(dst + x, apply_act4_sse2(acc, act, vzero, vone, vpw));
                }
#endif
                for (; x < W - 1; x++) {
                    float s = b + r0[x-1]*w0 + r0[x]*w1 + r0[x+1]*w2 + r1[x-1]*w3 + r1[x]*w4 + r1[x+1]*w5 + r2[x-1]*w6 + r2[x]*w7 + r2[x+1]*w8;
                    dst[x] = apply_act_scalar(s, act, pw);
                }
                dst[W - 1] = apply_act_scalar(b + r0[W-2]*w0 + r0[W-1]*w1 + r1[W-2]*w3 + r1[W-1]*w4 + r2[W-2]*w6 + r2[W-1]*w7, act, pw);
            } else {
                const float *r0 = y > 0 ? ic + (size_t)(y - 1) * W : NULL;
                const float *r1 = ic + (size_t)y * W;
                const float *r2 = y + 1 < H ? ic + (size_t)(y + 1) * W : NULL;
                for (int32_t x = 0; x < W; x++) {
                    float s = b;
                    if (r0) { if (x > 0) s += r0[x-1]*w0; s += r0[x]*w1; if (x + 1 < W) s += r0[x+1]*w2; }
                    if (x > 0) s += r1[x-1]*w3;
                    s += r1[x]*w4;
                    if (x + 1 < W) s += r1[x+1]*w5;
                    if (r2) { if (x > 0) s += r2[x-1]*w6; s += r2[x]*w7; if (x + 1 < W) s += r2[x+1]*w8; }
                    dst[x] = apply_act_scalar(s, act, pw);
                }
            }
        }
    }
}

#ifdef __x86_64__
__attribute__((noinline, target("avx2,fma")))
static void dw3x3_s2p1_avx2(const float * restrict inp, const float * restrict w, const float * restrict bias, const float * restrict act_w, float * restrict out, int32_t C, int32_t H, int32_t W, int32_t act, int32_t prelu_size) {
    int32_t oh = (H + 2 - 3) / 2 + 1, ow = (W + 2 - 3) / 2 + 1;
    int32_t HW = H * W, OHW = oh * ow;
    __m256 vzero = _mm256_setzero_ps(), vone = _mm256_set1_ps(1.0f);
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * HW;
        float *oc = out + (size_t)c * OHW;
        const float *wc = w + (size_t)c * 9;
        float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3], w4 = wc[4], w5 = wc[5], w6 = wc[6], w7 = wc[7], w8 = wc[8];
        float b = bias ? bias[c] : 0.0f;
        float pw = prelu_slope(act_w, prelu_size, c);
        __m256 vw0 = _mm256_set1_ps(w0), vw1 = _mm256_set1_ps(w1), vw2 = _mm256_set1_ps(w2);
        __m256 vw3 = _mm256_set1_ps(w3), vw4 = _mm256_set1_ps(w4), vw5 = _mm256_set1_ps(w5);
        __m256 vw6 = _mm256_set1_ps(w6), vw7 = _mm256_set1_ps(w7), vw8 = _mm256_set1_ps(w8);
        __m256 vb = _mm256_set1_ps(b), vpw = _mm256_set1_ps(pw);
        for (int32_t oy = 0; oy < oh; oy++) {
            int32_t iy = oy * 2;
            const float *r0 = iy > 0 ? ic + (size_t)(iy - 1) * W : NULL;
            const float *r1 = ic + (size_t)iy * W;
            const float *r2 = iy + 1 < H ? ic + (size_t)(iy + 1) * W : NULL;
            float *dst = oc + (size_t)oy * ow;
            if (r0 && r2 && ow >= 2) {
                dst[0] = apply_act_scalar(b + r0[0]*w1 + r0[1]*w2 + r1[0]*w4 + r1[1]*w5 + r2[0]*w7 + r2[1]*w8, act, pw);
                int32_t ox = 1;
                for (; ox + 8 <= ow && 2 * ox + 16 < W; ox += 8) {
                    int32_t ix = ox * 2;
                    __m256 acc = _mm256_fmadd_ps(deinterleave_even_avx2(r0 + ix - 1), vw0, vb);
                    acc = _mm256_fmadd_ps(deinterleave_odd_avx2(r0 + ix - 1), vw1, acc);
                    acc = _mm256_fmadd_ps(deinterleave_even_avx2(r0 + ix + 1), vw2, acc);
                    acc = _mm256_fmadd_ps(deinterleave_even_avx2(r1 + ix - 1), vw3, acc);
                    acc = _mm256_fmadd_ps(deinterleave_odd_avx2(r1 + ix - 1), vw4, acc);
                    acc = _mm256_fmadd_ps(deinterleave_even_avx2(r1 + ix + 1), vw5, acc);
                    acc = _mm256_fmadd_ps(deinterleave_even_avx2(r2 + ix - 1), vw6, acc);
                    acc = _mm256_fmadd_ps(deinterleave_odd_avx2(r2 + ix - 1), vw7, acc);
                    acc = _mm256_fmadd_ps(deinterleave_even_avx2(r2 + ix + 1), vw8, acc);
                    _mm256_storeu_ps(dst + ox, apply_act8_avx2(acc, act, vzero, vone, vpw));
                }
                for (; ox < ow; ox++) {
                    int32_t ix = ox * 2;
                    float s = b + r0[ix-1]*w0 + r0[ix]*w1 + (ix + 1 < W ? r0[ix+1]*w2 : 0.0f)
                                + r1[ix-1]*w3 + r1[ix]*w4 + (ix + 1 < W ? r1[ix+1]*w5 : 0.0f)
                                + r2[ix-1]*w6 + r2[ix]*w7 + (ix + 1 < W ? r2[ix+1]*w8 : 0.0f);
                    dst[ox] = apply_act_scalar(s, act, pw);
                }
            } else {
                for (int32_t ox = 0; ox < ow; ox++) {
                    int32_t ix = ox * 2;
                    float s = b;
                    if (r0) { if (ix > 0) s += r0[ix-1]*w0; s += r0[ix]*w1; if (ix + 1 < W) s += r0[ix+1]*w2; }
                    if (ix > 0) s += r1[ix-1]*w3;
                    s += r1[ix]*w4;
                    if (ix + 1 < W) s += r1[ix+1]*w5;
                    if (r2) { if (ix > 0) s += r2[ix-1]*w6; s += r2[ix]*w7; if (ix + 1 < W) s += r2[ix+1]*w8; }
                    dst[ox] = apply_act_scalar(s, act, pw);
                }
            }
        }
    }
}
#endif

#ifdef __ARM_NEON
__attribute__((always_inline))
static inline void dw3x3_s2p1_neon_act(const float * restrict inp, const float * restrict w, const float * restrict bias, const float * restrict act_w, float * restrict out, int32_t C, int32_t H, int32_t W, const int32_t act, int32_t prelu_size) {
    float32x4_t vzero = vdupq_n_f32(0.0f);
    int32_t oh = (H + 2 - 3) / 2 + 1, ow = (W + 2 - 3) / 2 + 1;
    int32_t HW = H * W, OHW = oh * ow;
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * HW;
        float *oc = out + (size_t)c * OHW;
        const float *wc = w + (size_t)c * 9;
        float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3], w4 = wc[4], w5 = wc[5], w6 = wc[6], w7 = wc[7], w8 = wc[8];
        float b = bias ? bias[c] : 0.0f;
        float pw = prelu_slope(act_w, prelu_size, c);
        float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1), vw2 = vdupq_n_f32(w2);
        float32x4_t vw3 = vdupq_n_f32(w3), vw4 = vdupq_n_f32(w4), vw5 = vdupq_n_f32(w5);
        float32x4_t vw6 = vdupq_n_f32(w6), vw7 = vdupq_n_f32(w7), vw8 = vdupq_n_f32(w8);
        float32x4_t vb = vdupq_n_f32(b), vpw = vdupq_n_f32(pw);
        for (int32_t oy = 0; oy < oh; oy++) {
            int32_t iy = oy * 2;
            const float *r0 = iy > 0 ? ic + (size_t)(iy - 1) * W : NULL;
            const float *r1 = ic + (size_t)iy * W;
            const float *r2 = iy + 1 < H ? ic + (size_t)(iy + 1) * W : NULL;
            float *dst = oc + (size_t)oy * ow;
            if (r0 && r2 && ow >= 2) {
                dst[0] = apply_act_scalar(b + r0[0]*w1 + r0[1]*w2 + r1[0]*w4 + r1[1]*w5 + r2[0]*w7 + r2[1]*w8, act, pw);
                int32_t ox = 1;
                if (ox + 4 <= ow && 2 * ox + 15 <= W) {
                    // Скользящий vld2q + 3 аккумулятора: 3 загрузки на 4 выхода вместо 6.
                    float32x4x2_t p0 = vld2q_f32(r0 + 1);
                    float32x4x2_t p1 = vld2q_f32(r1 + 1);
                    float32x4x2_t p2 = vld2q_f32(r2 + 1);
                    #define DW3S2_STEP(ACC, NX) do { \
                        float32x4x2_t n0 = vld2q_f32(r0 + (NX)); \
                        float32x4x2_t n1 = vld2q_f32(r1 + (NX)); \
                        float32x4x2_t n2 = vld2q_f32(r2 + (NX)); \
                        float32x4_t s0 = vfmaq_f32(vb, p0.val[0], vw0); \
                        float32x4_t s1 = vmulq_f32(p1.val[0], vw3); \
                        float32x4_t s2 = vmulq_f32(p2.val[0], vw6); \
                        s0 = vfmaq_f32(s0, p0.val[1], vw1); \
                        s1 = vfmaq_f32(s1, p1.val[1], vw4); \
                        s2 = vfmaq_f32(s2, p2.val[1], vw7); \
                        s0 = vfmaq_f32(s0, vextq_f32(p0.val[0], n0.val[0], 1), vw2); \
                        s1 = vfmaq_f32(s1, vextq_f32(p1.val[0], n1.val[0], 1), vw5); \
                        s2 = vfmaq_f32(s2, vextq_f32(p2.val[0], n2.val[0], 1), vw8); \
                        (ACC) = vaddq_f32(s0, vaddq_f32(s1, s2)); \
                        p0 = n0; p1 = n1; p2 = n2; \
                    } while (0)
                    if (act == ACT_SILU) {
                        for (; ox + 8 <= ow && 2 * ox + 23 <= W; ox += 8) {
                            float32x4_t acc0, acc1, o0, o1;
                            DW3S2_STEP(acc0, ox * 2 + 7);
                            DW3S2_STEP(acc1, ox * 2 + 15);
                            fast_silu_x2_neon(acc0, acc1, &o0, &o1);
                            vst1q_f32(dst + ox, o0);
                            vst1q_f32(dst + ox + 4, o1);
                        }
                    }
                    for (; ox + 4 <= ow && 2 * ox + 15 <= W; ox += 4) {
                        float32x4_t acc;
                        DW3S2_STEP(acc, ox * 2 + 7);
                        vst1q_f32(dst + ox, apply_act4_neon(acc, act, vzero, vpw));
                    }
                    #undef DW3S2_STEP
                }
                for (; ox < ow; ox++) {
                    int32_t ix = ox * 2;
                    float s = b + r0[ix-1]*w0 + r0[ix]*w1 + (ix + 1 < W ? r0[ix+1]*w2 : 0.0f)
                                + r1[ix-1]*w3 + r1[ix]*w4 + (ix + 1 < W ? r1[ix+1]*w5 : 0.0f)
                                + r2[ix-1]*w6 + r2[ix]*w7 + (ix + 1 < W ? r2[ix+1]*w8 : 0.0f);
                    dst[ox] = apply_act_scalar(s, act, pw);
                }
            } else {
                for (int32_t ox = 0; ox < ow; ox++) {
                    int32_t ix = ox * 2;
                    float s = b;
                    if (r0) { if (ix > 0) s += r0[ix-1]*w0; s += r0[ix]*w1; if (ix + 1 < W) s += r0[ix+1]*w2; }
                    if (ix > 0) s += r1[ix-1]*w3;
                    s += r1[ix]*w4;
                    if (ix + 1 < W) s += r1[ix+1]*w5;
                    if (r2) { if (ix > 0) s += r2[ix-1]*w6; s += r2[ix]*w7; if (ix + 1 < W) s += r2[ix+1]*w8; }
                    dst[ox] = apply_act_scalar(s, act, pw);
                }
            }
        }
    }
}
#endif

__attribute__((noinline))
static void dw3x3_s2p1_fused(const float * restrict inp, const float * restrict w, const float * restrict bias, const float * restrict act_w, float * restrict out, int32_t C, int32_t H, int32_t W, int32_t act, int32_t prelu_size, int32_t cpu_flags) {
#ifdef __x86_64__
    if (cpu_flags & 1) {
        dw3x3_s2p1_avx2(inp, w, bias, act_w, out, C, H, W, act, prelu_size);
        return;
    }
    __m128 vzero = _mm_setzero_ps(), vone = _mm_set1_ps(1.0f);
#elif defined(__ARM_NEON)
    (void)cpu_flags;
    if (act == ACT_RELU) dw3x3_s2p1_neon_act(inp, w, bias, act_w, out, C, H, W, ACT_RELU, prelu_size);
    else if (act == ACT_SILU) dw3x3_s2p1_neon_act(inp, w, bias, act_w, out, C, H, W, ACT_SILU, prelu_size);
    else if (act == ACT_PRELU) dw3x3_s2p1_neon_act(inp, w, bias, act_w, out, C, H, W, ACT_PRELU, prelu_size);
    else dw3x3_s2p1_neon_act(inp, w, bias, act_w, out, C, H, W, act, prelu_size);
    return;
#else
    (void)cpu_flags;
#endif
    int32_t oh = (H + 2 - 3) / 2 + 1, ow = (W + 2 - 3) / 2 + 1;
    int32_t HW = H * W, OHW = oh * ow;
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * HW;
        float *oc = out + (size_t)c * OHW;
        const float *wc = w + (size_t)c * 9;
        float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3], w4 = wc[4], w5 = wc[5], w6 = wc[6], w7 = wc[7], w8 = wc[8];
        float b = bias ? bias[c] : 0.0f;
        float pw = prelu_slope(act_w, prelu_size, c);
#ifdef __x86_64__
        __m128 vw0 = _mm_set1_ps(w0), vw1 = _mm_set1_ps(w1), vw2 = _mm_set1_ps(w2);
        __m128 vw3 = _mm_set1_ps(w3), vw4 = _mm_set1_ps(w4), vw5 = _mm_set1_ps(w5);
        __m128 vw6 = _mm_set1_ps(w6), vw7 = _mm_set1_ps(w7), vw8 = _mm_set1_ps(w8);
        __m128 vb = _mm_set1_ps(b), vpw = _mm_set1_ps(pw);
#endif
        for (int32_t oy = 0; oy < oh; oy++) {
            int32_t iy = oy * 2;
            const float *r0 = iy > 0 ? ic + (size_t)(iy - 1) * W : NULL;
            const float *r1 = ic + (size_t)iy * W;
            const float *r2 = iy + 1 < H ? ic + (size_t)(iy + 1) * W : NULL;
            float *dst = oc + (size_t)oy * ow;
            if (r0 && r2 && ow >= 2) {
                dst[0] = apply_act_scalar(b + r0[0]*w1 + r0[1]*w2 + r1[0]*w4 + r1[1]*w5 + r2[0]*w7 + r2[1]*w8, act, pw);
                int32_t ox = 1;
#ifdef __x86_64__
                for (; ox + 4 <= ow && 2 * ox + 8 < W; ox += 4) {
                    int32_t ix = ox * 2;
                    __m128 a0 = _mm_loadu_ps(r0 + ix - 1), b0 = _mm_loadu_ps(r0 + ix + 3);
                    __m128 acc = _mm_add_ps(vb, _mm_mul_ps(_mm_shuffle_ps(a0, b0, 0x88), vw0));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_shuffle_ps(a0, b0, 0xDD), vw1));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_shuffle_ps(_mm_loadu_ps(r0 + ix + 1), _mm_loadu_ps(r0 + ix + 5), 0x88), vw2));
                    __m128 a1 = _mm_loadu_ps(r1 + ix - 1), b1 = _mm_loadu_ps(r1 + ix + 3);
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_shuffle_ps(a1, b1, 0x88), vw3));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_shuffle_ps(a1, b1, 0xDD), vw4));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_shuffle_ps(_mm_loadu_ps(r1 + ix + 1), _mm_loadu_ps(r1 + ix + 5), 0x88), vw5));
                    __m128 a2 = _mm_loadu_ps(r2 + ix - 1), b2 = _mm_loadu_ps(r2 + ix + 3);
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_shuffle_ps(a2, b2, 0x88), vw6));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_shuffle_ps(a2, b2, 0xDD), vw7));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_shuffle_ps(_mm_loadu_ps(r2 + ix + 1), _mm_loadu_ps(r2 + ix + 5), 0x88), vw8));
                    _mm_storeu_ps(dst + ox, apply_act4_sse2(acc, act, vzero, vone, vpw));
                }
#endif
                for (; ox < ow; ox++) {
                    int32_t ix = ox * 2;
                    float s = b + r0[ix-1]*w0 + r0[ix]*w1 + (ix + 1 < W ? r0[ix+1]*w2 : 0.0f)
                                + r1[ix-1]*w3 + r1[ix]*w4 + (ix + 1 < W ? r1[ix+1]*w5 : 0.0f)
                                + r2[ix-1]*w6 + r2[ix]*w7 + (ix + 1 < W ? r2[ix+1]*w8 : 0.0f);
                    dst[ox] = apply_act_scalar(s, act, pw);
                }
            } else {
                for (int32_t ox = 0; ox < ow; ox++) {
                    int32_t ix = ox * 2;
                    float s = b;
                    if (r0) { if (ix > 0) s += r0[ix-1]*w0; s += r0[ix]*w1; if (ix + 1 < W) s += r0[ix+1]*w2; }
                    if (ix > 0) s += r1[ix-1]*w3;
                    s += r1[ix]*w4;
                    if (ix + 1 < W) s += r1[ix+1]*w5;
                    if (r2) { if (ix > 0) s += r2[ix-1]*w6; s += r2[ix]*w7; if (ix + 1 < W) s += r2[ix+1]*w8; }
                    dst[ox] = apply_act_scalar(s, act, pw);
                }
            }
        }
    }
}

#ifdef __ARM_NEON
__attribute__((noinline))
static void dw3x3_s2p0_neon_act(const float * restrict inp, const float * restrict w, const float * restrict bias, const float * restrict act_w, float * restrict out, int32_t C, int32_t H, int32_t W, int32_t pb, int32_t pr, const int32_t act, int32_t prelu_size) {
    float32x4_t vzero = vdupq_n_f32(0.0f);
    int32_t oh = (H + pb - 3) / 2 + 1, ow = (W + pr - 3) / 2 + 1;
    int32_t HW = H * W, OHW = oh * ow;
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * HW;
        float *oc = out + (size_t)c * OHW;
        const float *wc = w + (size_t)c * 9;
        float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3], w4 = wc[4], w5 = wc[5], w6 = wc[6], w7 = wc[7], w8 = wc[8];
        float b = bias ? bias[c] : 0.0f;
        float pw = prelu_slope(act_w, prelu_size, c);
        float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1), vw2 = vdupq_n_f32(w2);
        float32x4_t vw3 = vdupq_n_f32(w3), vw4 = vdupq_n_f32(w4), vw5 = vdupq_n_f32(w5);
        float32x4_t vw6 = vdupq_n_f32(w6), vw7 = vdupq_n_f32(w7), vw8 = vdupq_n_f32(w8);
        float32x4_t vb = vdupq_n_f32(b), vpw = vdupq_n_f32(pw);
        for (int32_t oy = 0; oy < oh; oy++) {
            int32_t iy = oy * 2;
            const float *r0 = ic + (size_t)iy * W;
            float *dst = oc + (size_t)oy * ow;
            if (iy + 2 < H) {
                const float *r1 = r0 + W, *r2 = r1 + W;
                int32_t ox = 0;
                if (ox + 4 <= ow && 2 * ox + 16 <= W) {
                    float32x4x2_t p0 = vld2q_f32(r0), p1 = vld2q_f32(r1), p2 = vld2q_f32(r2);
                    for (; ox + 4 <= ow && 2 * ox + 16 <= W; ox += 4) {
                        int32_t nx = ox * 2 + 8;
                        float32x4x2_t n0 = vld2q_f32(r0 + nx), n1 = vld2q_f32(r1 + nx), n2 = vld2q_f32(r2 + nx);
                        float32x4_t s0 = vfmaq_f32(vb, p0.val[0], vw0);
                        float32x4_t s1 = vmulq_f32(p1.val[0], vw3);
                        float32x4_t s2 = vmulq_f32(p2.val[0], vw6);
                        s0 = vfmaq_f32(s0, p0.val[1], vw1);
                        s1 = vfmaq_f32(s1, p1.val[1], vw4);
                        s2 = vfmaq_f32(s2, p2.val[1], vw7);
                        s0 = vfmaq_f32(s0, vextq_f32(p0.val[0], n0.val[0], 1), vw2);
                        s1 = vfmaq_f32(s1, vextq_f32(p1.val[0], n1.val[0], 1), vw5);
                        s2 = vfmaq_f32(s2, vextq_f32(p2.val[0], n2.val[0], 1), vw8);
                        float32x4_t acc = vaddq_f32(s0, vaddq_f32(s1, s2));
                        vst1q_f32(dst + ox, apply_act4_neon(acc, act, vzero, vpw));
                        p0 = n0; p1 = n1; p2 = n2;
                    }
                }
                for (; ox < ow; ox++) {
                    int32_t ix = ox * 2;
                    float s = b + r0[ix]*w0 + r1[ix]*w3 + r2[ix]*w6;
                    if (ix + 1 < W) s += r0[ix+1]*w1 + r1[ix+1]*w4 + r2[ix+1]*w7;
                    if (ix + 2 < W) s += r0[ix+2]*w2 + r1[ix+2]*w5 + r2[ix+2]*w8;
                    dst[ox] = apply_act_scalar(s, act, pw);
                }
            } else {
                const float *r1 = (iy + 1 < H) ? r0 + W : NULL;
                for (int32_t ox = 0; ox < ow; ox++) {
                    int32_t ix = ox * 2;
                    float s = b + r0[ix]*w0;
                    if (ix + 1 < W) s += r0[ix+1]*w1;
                    if (ix + 2 < W) s += r0[ix+2]*w2;
                    if (r1) {
                        s += r1[ix]*w3;
                        if (ix + 1 < W) s += r1[ix+1]*w4;
                        if (ix + 2 < W) s += r1[ix+2]*w5;
                    }
                    dst[ox] = apply_act_scalar(s, act, pw);
                }
            }
        }
    }
}

__attribute__((noinline))
static void dw5x5_s1p2_neon_fused(const float * restrict inp, const float * restrict w, const float * restrict bias, const float * restrict act_w, float * restrict out, int32_t C, int32_t H, int32_t W, int32_t act, int32_t prelu_size) {
    float32x4_t vzero = vdupq_n_f32(0.0f);
    int32_t HW = H * W;
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * HW;
        float *oc = out + (size_t)c * HW;
        const float *wc = w + (size_t)c * 25;
        float b = bias ? bias[c] : 0.0f;
        float pw = prelu_slope(act_w, prelu_size, c);
        float32x4_t vb = vdupq_n_f32(b), vpw = vdupq_n_f32(pw);
        // Все 25 весов ядра 5x5 в 6 векторных регистрах (vfmaq_laneq без dup/ldr в цикле по x).
        float32x4_t wq0 = vld1q_f32(wc),      wq1 = vld1q_f32(wc + 4),  wq2 = vld1q_f32(wc + 8);
        float32x4_t wq3 = vld1q_f32(wc + 12), wq4 = vld1q_f32(wc + 16), wq5 = vld1q_f32(wc + 20);
        float32x4_t w24 = vdupq_n_f32(wc[24]);
        for (int32_t y = 0; y < H; y++) {
            float *dst = oc + (size_t)y * W;
            if (y >= 2 && y + 2 < H && W >= 8) {
                const float *r0 = ic + (size_t)(y - 2) * W;
                const float *r1 = r0 + W, *r2 = r1 + W, *r3 = r2 + W, *r4 = r3 + W;
                for (int32_t x = 0; x < 2; x++) {
                    float s = b;
                    for (int32_t ky = 0; ky < 5; ky++) {
                        const float *rk = ic + (size_t)(y - 2 + ky) * W;
                        for (int32_t kx = 0; kx < 5; kx++) {
                            int32_t ix = x - 2 + kx;
                            if (ix >= 0 && ix < W) s += rk[ix] * wc[ky * 5 + kx];
                        }
                    }
                    dst[x] = apply_act_scalar(s, act, pw);
                }
                int32_t x = 2;
                if (x + 6 <= W) {
                    // Скользящее окно NEON 5x5 + 5 независимых аккумуляторов (разрыв цепочки FMA на Cortex-A53).
                    float32x4_t a0 = vld1q_f32(r0), a1 = vld1q_f32(r1), a2 = vld1q_f32(r2), a3 = vld1q_f32(r3), a4 = vld1q_f32(r4);
                    #define DW5_STEP(ACC) do { \
                        float32x4_t b0 = vld1q_f32(r0 + x + 2), b1 = vld1q_f32(r1 + x + 2); \
                        float32x4_t b2 = vld1q_f32(r2 + x + 2), b3 = vld1q_f32(r3 + x + 2), b4 = vld1q_f32(r4 + x + 2); \
                        float32x4_t s0 = vfmaq_laneq_f32(vb, a0, wq0, 0); \
                        float32x4_t s1 = vmulq_laneq_f32(a1, wq1, 1); \
                        float32x4_t s2 = vmulq_laneq_f32(a2, wq2, 2); \
                        float32x4_t s3 = vmulq_laneq_f32(a3, wq3, 3); \
                        float32x4_t s4 = vmulq_laneq_f32(a4, wq5, 0); \
                        s0 = vfmaq_laneq_f32(s0, vextq_f32(a0, b0, 1), wq0, 1); \
                        s1 = vfmaq_laneq_f32(s1, vextq_f32(a1, b1, 1), wq1, 2); \
                        s2 = vfmaq_laneq_f32(s2, vextq_f32(a2, b2, 1), wq2, 3); \
                        s3 = vfmaq_laneq_f32(s3, vextq_f32(a3, b3, 1), wq4, 0); \
                        s4 = vfmaq_laneq_f32(s4, vextq_f32(a4, b4, 1), wq5, 1); \
                        s0 = vfmaq_laneq_f32(s0, vextq_f32(a0, b0, 2), wq0, 2); \
                        s1 = vfmaq_laneq_f32(s1, vextq_f32(a1, b1, 2), wq1, 3); \
                        s2 = vfmaq_laneq_f32(s2, vextq_f32(a2, b2, 2), wq3, 0); \
                        s3 = vfmaq_laneq_f32(s3, vextq_f32(a3, b3, 2), wq4, 1); \
                        s4 = vfmaq_laneq_f32(s4, vextq_f32(a4, b4, 2), wq5, 2); \
                        s0 = vfmaq_laneq_f32(s0, vextq_f32(a0, b0, 3), wq0, 3); \
                        s1 = vfmaq_laneq_f32(s1, vextq_f32(a1, b1, 3), wq2, 0); \
                        s2 = vfmaq_laneq_f32(s2, vextq_f32(a2, b2, 3), wq3, 1); \
                        s3 = vfmaq_laneq_f32(s3, vextq_f32(a3, b3, 3), wq4, 2); \
                        s4 = vfmaq_laneq_f32(s4, vextq_f32(a4, b4, 3), wq5, 3); \
                        s0 = vfmaq_laneq_f32(s0, b0, wq1, 0); \
                        s1 = vfmaq_laneq_f32(s1, b1, wq2, 1); \
                        s2 = vfmaq_laneq_f32(s2, b2, wq3, 2); \
                        s3 = vfmaq_laneq_f32(s3, b3, wq4, 3); \
                        s4 = vfmaq_f32(s4, b4, w24); \
                        (ACC) = vaddq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)), s4); \
                        a0 = b0; a1 = b1; a2 = b2; a3 = b3; a4 = b4; \
                    } while (0)
                    if (act == ACT_SILU) {
                        for (; x + 10 <= W; x += 8) {
                            float32x4_t acc0, acc1, o0, o1;
                            DW5_STEP(acc0);
                            x += 4;
                            DW5_STEP(acc1);
                            x -= 4;
                            fast_silu_x2_neon(acc0, acc1, &o0, &o1);
                            vst1q_f32(dst + x, o0);
                            vst1q_f32(dst + x + 4, o1);
                        }
                    }
                    for (; x + 6 <= W; x += 4) {
                        float32x4_t acc0;
                        DW5_STEP(acc0);
                        vst1q_f32(dst + x, apply_act4_neon(acc0, act, vzero, vpw));
                    }
                    #undef DW5_STEP
                }
                for (; x < W; x++) {
                    float s = b;
                    for (int32_t ky = 0; ky < 5; ky++) {
                        const float *rk = ic + (size_t)(y - 2 + ky) * W;
                        for (int32_t kx = 0; kx < 5; kx++) {
                            int32_t ix = x - 2 + kx;
                            if (ix >= 0 && ix < W) s += rk[ix] * wc[ky * 5 + kx];
                        }
                    }
                    dst[x] = apply_act_scalar(s, act, pw);
                }
            } else {
                for (int32_t x = 0; x < W; x++) {
                    float s = b;
                    for (int32_t ky = 0; ky < 5; ky++) {
                        int32_t iy = y - 2 + ky;
                        if (iy < 0 || iy >= H) continue;
                        const float *rk = ic + (size_t)iy * W;
                        for (int32_t kx = 0; kx < 5; kx++) {
                            int32_t ix = x - 2 + kx;
                            if (ix >= 0 && ix < W) s += rk[ix] * wc[ky * 5 + kx];
                        }
                    }
                    dst[x] = apply_act_scalar(s, act, pw);
                }
            }
        }
    }
}
#endif

__attribute__((noinline))
static void dw_gen_fused(const float * restrict inp, const float * restrict w, const float * restrict bias, const float * restrict act_w, float * restrict out, int32_t C, int32_t H, int32_t W, int32_t kh, int32_t kw, int32_t s, int32_t pt, int32_t pl, int32_t oh, int32_t ow, int32_t act, int32_t prelu_size) {
    int32_t HW = H * W, OHW = oh * ow;
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * HW;
        float *oc = out + (size_t)c * OHW;
        const float *wc = w + (size_t)c * kh * kw;
        float b = bias ? bias[c] : 0.0f;
        float pw = prelu_slope(act_w, prelu_size, c);
        for (int32_t oy = 0; oy < oh; oy++) {
            for (int32_t ox = 0; ox < ow; ox++) {
                float sum = b;
                for (int32_t ky = 0; ky < kh; ky++) {
                    int32_t iy = oy * s - pt + ky;
                    if (iy < 0 || iy >= H) continue;
                    const float *row = ic + (size_t)iy * W;
                    for (int32_t kx = 0; kx < kw; kx++) {
                        int32_t ix = ox * s - pl + kx;
                        if (ix >= 0 && ix < W) sum += row[ix] * wc[ky * kw + kx];
                    }
                }
                oc[oy * ow + ox] = apply_act_scalar(sum, act, pw);
            }
        }
    }
}

#define WINO_PTILE 256

static inline void wino_in_tile_scalar(const float *in_c, int32_t H, int32_t W, int32_t ty, int32_t tx, int32_t pad, float *V, size_t v_step, size_t idx) {
    int32_t y0 = ty * 2 - pad, x0 = tx * 2 - pad;
    float d[4][4];
    if (y0 >= 0 && y0 + 3 < H && x0 >= 0 && x0 + 3 < W) {
        const float *r0 = in_c + (size_t)y0 * W + x0;
        const float *r1 = r0 + W, *r2 = r1 + W, *r3 = r2 + W;
        d[0][0] = r0[0]; d[0][1] = r0[1]; d[0][2] = r0[2]; d[0][3] = r0[3];
        d[1][0] = r1[0]; d[1][1] = r1[1]; d[1][2] = r1[2]; d[1][3] = r1[3];
        d[2][0] = r2[0]; d[2][1] = r2[1]; d[2][2] = r2[2]; d[2][3] = r2[3];
        d[3][0] = r3[0]; d[3][1] = r3[1]; d[3][2] = r3[2]; d[3][3] = r3[3];
    } else {
        for (int32_t r = 0; r < 4; r++) {
            int32_t iy = y0 + r;
            if (iy < 0 || iy >= H) {
                d[r][0] = d[r][1] = d[r][2] = d[r][3] = 0.0f;
            } else {
                const float *row = in_c + (size_t)iy * W;
                for (int32_t cc = 0; cc < 4; cc++) {
                    int32_t ix = x0 + cc;
                    d[r][cc] = (ix >= 0 && ix < W) ? row[ix] : 0.0f;
                }
            }
        }
    }
    float t00 = d[0][0] - d[2][0], t01 = d[0][1] - d[2][1], t02 = d[0][2] - d[2][2], t03 = d[0][3] - d[2][3];
    float t10 = d[1][0] + d[2][0], t11 = d[1][1] + d[2][1], t12 = d[1][2] + d[2][2], t13 = d[1][3] + d[2][3];
    float t20 = d[2][0] - d[1][0], t21 = d[2][1] - d[1][1], t22 = d[2][2] - d[1][2], t23 = d[2][3] - d[1][3];
    float t30 = d[1][0] - d[3][0], t31 = d[1][1] - d[3][1], t32 = d[1][2] - d[3][2], t33 = d[1][3] - d[3][3];
    V[0 * v_step + idx]  = t00 - t02; V[1 * v_step + idx]  = t01 + t02; V[2 * v_step + idx]  = t02 - t01; V[3 * v_step + idx]  = t01 - t03;
    V[4 * v_step + idx]  = t10 - t12; V[5 * v_step + idx]  = t11 + t12; V[6 * v_step + idx]  = t12 - t11; V[7 * v_step + idx]  = t11 - t13;
    V[8 * v_step + idx]  = t20 - t22; V[9 * v_step + idx]  = t21 + t22; V[10 * v_step + idx] = t22 - t21; V[11 * v_step + idx] = t21 - t23;
    V[12 * v_step + idx] = t30 - t32; V[13 * v_step + idx] = t31 + t32; V[14 * v_step + idx] = t32 - t31; V[15 * v_step + idx] = t31 - t33;
}

#ifdef __x86_64__
__attribute__((noinline, target("avx2,fma")))
static void wino_out_avx2(
    const float * restrict M,
    float * restrict out,
    const float * restrict bias,
    const float * restrict act_w,
    int32_t cout,
    int32_t H,
    int32_t W,
    int32_t tw,
    int32_t ty0,
    int32_t cur_th,
    int32_t act,
    int32_t prelu_size
) {
    int32_t pt = cur_th * tw, HW = H * W;
    size_t m_step = (size_t)cout * pt + 16;
    __m256 vzero = _mm256_setzero_ps(), vone = _mm256_set1_ps(1.0f);
    for (int32_t oc = 0; oc < cout; oc++) {
        float *out_c = out + (size_t)oc * HW;
        float b = bias ? bias[oc] : 0.0f;
        float pw = prelu_slope(act_w, prelu_size, oc);
        __m256 vb = _mm256_set1_ps(b), vpw = _mm256_set1_ps(pw);
        size_t o_off = (size_t)oc * pt;
        for (int32_t dy = 0; dy < cur_th; dy++) {
            int32_t oy = (ty0 + dy) * 2;
            float *row0 = out_c + (size_t)oy * W;
            float *row1 = (oy + 1 < H) ? row0 + W : NULL;
            size_t row_off = o_off + (size_t)dy * tw;
            int32_t tx = 0;
            if (row1) {
                for (; tx + 8 <= tw && tx * 2 + 15 < W; tx += 8) {
                    size_t idx = row_off + (size_t)tx;
                    __m256 m00 = _mm256_loadu_ps(M + 0 * m_step + idx),  m01 = _mm256_loadu_ps(M + 1 * m_step + idx);
                    __m256 m02 = _mm256_loadu_ps(M + 2 * m_step + idx),  m03 = _mm256_loadu_ps(M + 3 * m_step + idx);
                    __m256 m10 = _mm256_loadu_ps(M + 4 * m_step + idx),  m11 = _mm256_loadu_ps(M + 5 * m_step + idx);
                    __m256 m12 = _mm256_loadu_ps(M + 6 * m_step + idx),  m13 = _mm256_loadu_ps(M + 7 * m_step + idx);
                    __m256 m20 = _mm256_loadu_ps(M + 8 * m_step + idx),  m21 = _mm256_loadu_ps(M + 9 * m_step + idx);
                    __m256 m22 = _mm256_loadu_ps(M + 10 * m_step + idx), m23 = _mm256_loadu_ps(M + 11 * m_step + idx);
                    __m256 m30 = _mm256_loadu_ps(M + 12 * m_step + idx), m31 = _mm256_loadu_ps(M + 13 * m_step + idx);
                    __m256 m32 = _mm256_loadu_ps(M + 14 * m_step + idx), m33 = _mm256_loadu_ps(M + 15 * m_step + idx);
                    __m256 s00 = _mm256_add_ps(_mm256_add_ps(m00, m10), m20);
                    __m256 s01 = _mm256_add_ps(_mm256_add_ps(m01, m11), m21);
                    __m256 s02 = _mm256_add_ps(_mm256_add_ps(m02, m12), m22);
                    __m256 s03 = _mm256_add_ps(_mm256_add_ps(m03, m13), m23);
                    __m256 s10 = _mm256_sub_ps(_mm256_sub_ps(m10, m20), m30);
                    __m256 s11 = _mm256_sub_ps(_mm256_sub_ps(m11, m21), m31);
                    __m256 s12 = _mm256_sub_ps(_mm256_sub_ps(m12, m22), m32);
                    __m256 s13 = _mm256_sub_ps(_mm256_sub_ps(m13, m23), m33);
                    __m256 y00 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(s00, s01), s02), vb);
                    __m256 y01 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(s01, s02), s03), vb);
                    __m256 y10 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(s10, s11), s12), vb);
                    __m256 y11 = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(s11, s12), s13), vb);
                    if (act != ACT_NONE) {
                        y00 = apply_act8_avx2(y00, act, vzero, vone, vpw);
                        y01 = apply_act8_avx2(y01, act, vzero, vone, vpw);
                        y10 = apply_act8_avx2(y10, act, vzero, vone, vpw);
                        y11 = apply_act8_avx2(y11, act, vzero, vone, vpw);
                    }
                    __m256 u0 = _mm256_unpacklo_ps(y00, y01), u1 = _mm256_unpackhi_ps(y00, y01);
                    _mm256_storeu_ps(row0 + tx * 2,     _mm256_permute2f128_ps(u0, u1, 0x20));
                    _mm256_storeu_ps(row0 + tx * 2 + 8, _mm256_permute2f128_ps(u0, u1, 0x31));
                    __m256 v0 = _mm256_unpacklo_ps(y10, y11), v1 = _mm256_unpackhi_ps(y10, y11);
                    _mm256_storeu_ps(row1 + tx * 2,     _mm256_permute2f128_ps(v0, v1, 0x20));
                    _mm256_storeu_ps(row1 + tx * 2 + 8, _mm256_permute2f128_ps(v0, v1, 0x31));
                }
            }
            for (; tx < tw; tx++) {
                size_t idx = row_off + (size_t)tx;
                float m00 = M[0 * m_step + idx],  m01 = M[1 * m_step + idx],  m02 = M[2 * m_step + idx],  m03 = M[3 * m_step + idx];
                float m10 = M[4 * m_step + idx],  m11 = M[5 * m_step + idx],  m12 = M[6 * m_step + idx],  m13 = M[7 * m_step + idx];
                float m20 = M[8 * m_step + idx],  m21 = M[9 * m_step + idx],  m22 = M[10 * m_step + idx], m23 = M[11 * m_step + idx];
                float m30 = M[12 * m_step + idx], m31 = M[13 * m_step + idx], m32 = M[14 * m_step + idx], m33 = M[15 * m_step + idx];
                float s00 = m00 + m10 + m20, s01 = m01 + m11 + m21, s02 = m02 + m12 + m22, s03 = m03 + m13 + m23;
                float s10 = m10 - m20 - m30, s11 = m11 - m21 - m31, s12 = m12 - m22 - m32, s13 = m13 - m23 - m33;
                int32_t ox = tx * 2;
                row0[ox] = apply_act_scalar(s00 + s01 + s02 + b, act, pw);
                if (ox + 1 < W) row0[ox + 1] = apply_act_scalar(s01 - s02 - s03 + b, act, pw);
                if (row1) {
                    row1[ox] = apply_act_scalar(s10 + s11 + s12 + b, act, pw);
                    if (ox + 1 < W) row1[ox + 1] = apply_act_scalar(s11 - s12 - s13 + b, act, pw);
                }
            }
        }
    }
}
#endif

#ifdef __ARM_NEON
__attribute__((noinline))
static void wino_out_neon_act(
    const float * restrict M,
    float * restrict out,
    const float * restrict bias,
    const float * restrict act_w,
    int32_t cout,
    int32_t H,
    int32_t W,
    int32_t tw,
    int32_t ty0,
    int32_t cur_th,
    int32_t act,
    int32_t prelu_size
) {
    int32_t pt = cur_th * tw, HW = H * W;
    size_t m_step = (size_t)cout * pt + 16;
    float32x4_t vzero = vdupq_n_f32(0.0f);
    for (int32_t oc = 0; oc < cout; oc++) {
        float *out_c = out + (size_t)oc * HW;
        float b = bias ? bias[oc] : 0.0f;
        float pw = prelu_slope(act_w, prelu_size, oc);
        float32x4_t vb = vdupq_n_f32(b), vpw = vdupq_n_f32(pw);
        size_t o_off = (size_t)oc * pt;
        for (int32_t dy = 0; dy < cur_th; dy++) {
            int32_t oy = (ty0 + dy) * 2;
            float *row0 = out_c + (size_t)oy * W;
            float *row1 = (oy + 1 < H) ? row0 + W : NULL;
            size_t row_off = o_off + (size_t)dy * tw;
            int32_t tx = 0;
            if (row1) {
                for (; tx + 4 <= tw && tx * 2 + 7 < W; tx += 4) {
                    size_t idx = row_off + (size_t)tx;
                    float32x4_t m00 = vld1q_f32(M + 0 * m_step + idx),  m01 = vld1q_f32(M + 1 * m_step + idx);
                    float32x4_t m02 = vld1q_f32(M + 2 * m_step + idx),  m03 = vld1q_f32(M + 3 * m_step + idx);
                    float32x4_t m10 = vld1q_f32(M + 4 * m_step + idx),  m11 = vld1q_f32(M + 5 * m_step + idx);
                    float32x4_t m12 = vld1q_f32(M + 6 * m_step + idx),  m13 = vld1q_f32(M + 7 * m_step + idx);
                    float32x4_t m20 = vld1q_f32(M + 8 * m_step + idx),  m21 = vld1q_f32(M + 9 * m_step + idx);
                    float32x4_t m22 = vld1q_f32(M + 10 * m_step + idx), m23 = vld1q_f32(M + 11 * m_step + idx);
                    float32x4_t m30 = vld1q_f32(M + 12 * m_step + idx), m31 = vld1q_f32(M + 13 * m_step + idx);
                    float32x4_t m32 = vld1q_f32(M + 14 * m_step + idx), m33 = vld1q_f32(M + 15 * m_step + idx);
                    float32x4_t s00 = vaddq_f32(vaddq_f32(m00, m10), m20);
                    float32x4_t s01 = vaddq_f32(vaddq_f32(m01, m11), m21);
                    float32x4_t s02 = vaddq_f32(vaddq_f32(m02, m12), m22);
                    float32x4_t s03 = vaddq_f32(vaddq_f32(m03, m13), m23);
                    float32x4_t s10 = vsubq_f32(vsubq_f32(m10, m20), m30);
                    float32x4_t s11 = vsubq_f32(vsubq_f32(m11, m21), m31);
                    float32x4_t s12 = vsubq_f32(vsubq_f32(m12, m22), m32);
                    float32x4_t s13 = vsubq_f32(vsubq_f32(m13, m23), m33);
                    float32x4_t y00 = vaddq_f32(vaddq_f32(vaddq_f32(s00, s01), s02), vb);
                    float32x4_t y01 = vaddq_f32(vsubq_f32(vsubq_f32(s01, s02), s03), vb);
                    float32x4_t y10 = vaddq_f32(vaddq_f32(vaddq_f32(s10, s11), s12), vb);
                    float32x4_t y11 = vaddq_f32(vsubq_f32(vsubq_f32(s11, s12), s13), vb);
                    if (act == ACT_SILU) {
                        fast_silu_x2_neon(y00, y01, &y00, &y01);
                        fast_silu_x2_neon(y10, y11, &y10, &y11);
                    } else if (act == ACT_RELU) {
                        y00 = vmaxq_f32(y00, vzero); y01 = vmaxq_f32(y01, vzero);
                        y10 = vmaxq_f32(y10, vzero); y11 = vmaxq_f32(y11, vzero);
                    } else if (act != ACT_NONE) {
                        y00 = apply_act4_neon(y00, act, vzero, vpw);
                        y01 = apply_act4_neon(y01, act, vzero, vpw);
                        y10 = apply_act4_neon(y10, act, vzero, vpw);
                        y11 = apply_act4_neon(y11, act, vzero, vpw);
                    }
                    float32x4x2_t o0 = {{y00, y01}};
                    float32x4x2_t o1 = {{y10, y11}};
                    vst2q_f32(row0 + tx * 2, o0);
                    vst2q_f32(row1 + tx * 2, o1);
                }
            }
            for (; tx < tw; tx++) {
                size_t idx = row_off + (size_t)tx;
                float m00 = M[0 * m_step + idx],  m01 = M[1 * m_step + idx],  m02 = M[2 * m_step + idx],  m03 = M[3 * m_step + idx];
                float m10 = M[4 * m_step + idx],  m11 = M[5 * m_step + idx],  m12 = M[6 * m_step + idx],  m13 = M[7 * m_step + idx];
                float m20 = M[8 * m_step + idx],  m21 = M[9 * m_step + idx],  m22 = M[10 * m_step + idx], m23 = M[11 * m_step + idx];
                float m30 = M[12 * m_step + idx], m31 = M[13 * m_step + idx], m32 = M[14 * m_step + idx], m33 = M[15 * m_step + idx];
                float s00 = m00 + m10 + m20, s01 = m01 + m11 + m21, s02 = m02 + m12 + m22, s03 = m03 + m13 + m23;
                float s10 = m10 - m20 - m30, s11 = m11 - m21 - m31, s12 = m12 - m22 - m32, s13 = m13 - m23 - m33;
                int32_t ox = tx * 2;
                row0[ox] = apply_act_scalar(s00 + s01 + s02 + b, act, pw);
                if (ox + 1 < W) row0[ox + 1] = apply_act_scalar(s01 - s02 - s03 + b, act, pw);
                if (row1) {
                    row1[ox] = apply_act_scalar(s10 + s11 + s12 + b, act, pw);
                    if (ox + 1 < W) row1[ox + 1] = apply_act_scalar(s11 - s12 - s13 + b, act, pw);
                }
            }
        }
    }
}
#endif

__attribute__((noinline))
static void conv3x3_wino2x2_s1(
    const float * restrict inp,
    const float * restrict U,
    const float * restrict bias,
    const float * restrict act_w,
    float * restrict out,
    float * restrict scratch,
    int32_t cin,
    int32_t cout,
    int32_t H,
    int32_t W,
    int32_t pad,
    int32_t act,
    int32_t prelu_size,
    int32_t sgemm_mode,
    const void *sgemm_ptr,
    int32_t cpu_flags
) {
    int32_t OH = H + 2 * pad - 2, OW = W + 2 * pad - 2;
    int32_t th = (OH + 1) / 2, tw = (OW + 1) / 2;
    int32_t HW = H * W, OHW = OH * OW;
    int32_t strip_th = WINO_PTILE / tw;
    if (strip_th < 1) strip_th = 1;
    if (strip_th > th) strip_th = th;
    int32_t max_pt = strip_th * tw;
    size_t max_v_step = (size_t)cin * max_pt + 16;
    float *V = scratch;
    float *M = scratch + (size_t)16 * max_v_step;
    size_t u_step = (size_t)cout * cin;

    for (int32_t ty0 = 0; ty0 < th; ty0 += strip_th) {
        int32_t cur_th = th - ty0;
        if (cur_th > strip_th) cur_th = strip_th;
        int32_t pt = cur_th * tw;
        // Сдвиг +16 float (1 кэш-линия) разводит 16 потоков V[k]/M[k] по разным наборам L1-кэша.
        size_t v_step = (size_t)cin * pt + 16;
        size_t m_step = (size_t)cout * pt + 16;

        // 1. Преобразование входа B^T * d * B построчно по полосе тайлов [ty0 .. ty0 + cur_th)
        for (int32_t ic = 0; ic < cin; ic++) {
            const float *in_c = inp + (size_t)ic * HW;
            size_t c_off = (size_t)ic * pt;
            for (int32_t dy = 0; dy < cur_th; dy++) {
                int32_t ty = ty0 + dy;
                int32_t y0 = ty * 2 - pad;
                size_t row_off = c_off + (size_t)dy * tw;
                if (y0 >= 0 && y0 + 3 < H && tw >= (pad ? 2 : 1)) {
                    const float *r0 = in_c + (size_t)y0 * W;
                    const float *r1 = r0 + W, *r2 = r1 + W, *r3 = r2 + W;
                    int32_t tx = 0;
                    if (pad > 0) {
                        wino_in_tile_scalar(in_c, H, W, ty, 0, pad, V, v_step, row_off);
                        tx = 1;
                    }
#ifdef __ARM_NEON
                    if (tx + 4 <= tw && tx * 2 - pad + 16 <= W) {
                        int32_t sx = tx * 2 - pad;
                        // Скользящий vld2q по 4 строкам: 4 тайла за итерацию (1 загрузка на тайл).
                        float32x4x2_t p0 = vld2q_f32(r0 + sx), p1 = vld2q_f32(r1 + sx);
                        float32x4x2_t p2 = vld2q_f32(r2 + sx), p3 = vld2q_f32(r3 + sx);
                        for (; tx + 4 <= tw && tx * 2 - pad + 16 <= W; tx += 4) {
                            int32_t nx = tx * 2 - pad + 8;
                            float32x4x2_t n0 = vld2q_f32(r0 + nx), n1 = vld2q_f32(r1 + nx);
                            float32x4x2_t n2 = vld2q_f32(r2 + nx), n3 = vld2q_f32(r3 + nx);
                            float32x4_t d00 = p0.val[0], d01 = p0.val[1], d02 = vextq_f32(p0.val[0], n0.val[0], 1), d03 = vextq_f32(p0.val[1], n0.val[1], 1);
                            float32x4_t d10 = p1.val[0], d11 = p1.val[1], d12 = vextq_f32(p1.val[0], n1.val[0], 1), d13 = vextq_f32(p1.val[1], n1.val[1], 1);
                            float32x4_t d20 = p2.val[0], d21 = p2.val[1], d22 = vextq_f32(p2.val[0], n2.val[0], 1), d23 = vextq_f32(p2.val[1], n2.val[1], 1);
                            float32x4_t d30 = p3.val[0], d31 = p3.val[1], d32 = vextq_f32(p3.val[0], n3.val[0], 1), d33 = vextq_f32(p3.val[1], n3.val[1], 1);
                            float32x4_t t00 = vsubq_f32(d00, d20), t01 = vsubq_f32(d01, d21), t02 = vsubq_f32(d02, d22), t03 = vsubq_f32(d03, d23);
                            float32x4_t t10 = vaddq_f32(d10, d20), t11 = vaddq_f32(d11, d21), t12 = vaddq_f32(d12, d22), t13 = vaddq_f32(d13, d23);
                            float32x4_t t20 = vsubq_f32(d20, d10), t21 = vsubq_f32(d21, d11), t22 = vsubq_f32(d22, d12), t23 = vsubq_f32(d23, d13);
                            float32x4_t t30 = vsubq_f32(d10, d30), t31 = vsubq_f32(d11, d31), t32 = vsubq_f32(d12, d32), t33 = vsubq_f32(d13, d33);
                            size_t idx = row_off + (size_t)tx;
                            vst1q_f32(V + 0 * v_step + idx,  vsubq_f32(t00, t02));
                            vst1q_f32(V + 1 * v_step + idx,  vaddq_f32(t01, t02));
                            vst1q_f32(V + 2 * v_step + idx,  vsubq_f32(t02, t01));
                            vst1q_f32(V + 3 * v_step + idx,  vsubq_f32(t01, t03));
                            vst1q_f32(V + 4 * v_step + idx,  vsubq_f32(t10, t12));
                            vst1q_f32(V + 5 * v_step + idx,  vaddq_f32(t11, t12));
                            vst1q_f32(V + 6 * v_step + idx,  vsubq_f32(t12, t11));
                            vst1q_f32(V + 7 * v_step + idx,  vsubq_f32(t11, t13));
                            vst1q_f32(V + 8 * v_step + idx,  vsubq_f32(t20, t22));
                            vst1q_f32(V + 9 * v_step + idx,  vaddq_f32(t21, t22));
                            vst1q_f32(V + 10 * v_step + idx, vsubq_f32(t22, t21));
                            vst1q_f32(V + 11 * v_step + idx, vsubq_f32(t21, t23));
                            vst1q_f32(V + 12 * v_step + idx, vsubq_f32(t30, t32));
                            vst1q_f32(V + 13 * v_step + idx, vaddq_f32(t31, t32));
                            vst1q_f32(V + 14 * v_step + idx, vsubq_f32(t32, t31));
                            vst1q_f32(V + 15 * v_step + idx, vsubq_f32(t31, t33));
                            p0 = n0; p1 = n1; p2 = n2; p3 = n3;
                        }
                    }
#elif defined(__x86_64__)
                    for (; tx + 4 <= tw && tx * 2 - pad + 10 <= W; tx += 4) {
                        int32_t x0 = tx * 2 - pad;
                        __m128 a0 = _mm_loadu_ps(r0 + x0), b0 = _mm_loadu_ps(r0 + x0 + 4), c0 = _mm_loadu_ps(r0 + x0 + 2), e0 = _mm_loadu_ps(r0 + x0 + 6);
                        __m128 a1 = _mm_loadu_ps(r1 + x0), b1 = _mm_loadu_ps(r1 + x0 + 4), c1 = _mm_loadu_ps(r1 + x0 + 2), e1 = _mm_loadu_ps(r1 + x0 + 6);
                        __m128 a2 = _mm_loadu_ps(r2 + x0), b2 = _mm_loadu_ps(r2 + x0 + 4), c2 = _mm_loadu_ps(r2 + x0 + 2), e2 = _mm_loadu_ps(r2 + x0 + 6);
                        __m128 a3 = _mm_loadu_ps(r3 + x0), b3 = _mm_loadu_ps(r3 + x0 + 4), c3 = _mm_loadu_ps(r3 + x0 + 2), e3 = _mm_loadu_ps(r3 + x0 + 6);
                        __m128 d00 = _mm_shuffle_ps(a0, b0, 0x88), d01 = _mm_shuffle_ps(a0, b0, 0xDD), d02 = _mm_shuffle_ps(c0, e0, 0x88), d03 = _mm_shuffle_ps(c0, e0, 0xDD);
                        __m128 d10 = _mm_shuffle_ps(a1, b1, 0x88), d11 = _mm_shuffle_ps(a1, b1, 0xDD), d12 = _mm_shuffle_ps(c1, e1, 0x88), d13 = _mm_shuffle_ps(c1, e1, 0xDD);
                        __m128 d20 = _mm_shuffle_ps(a2, b2, 0x88), d21 = _mm_shuffle_ps(a2, b2, 0xDD), d22 = _mm_shuffle_ps(c2, e2, 0x88), d23 = _mm_shuffle_ps(c2, e2, 0xDD);
                        __m128 d30 = _mm_shuffle_ps(a3, b3, 0x88), d31 = _mm_shuffle_ps(a3, b3, 0xDD), d32 = _mm_shuffle_ps(c3, e3, 0x88), d33 = _mm_shuffle_ps(c3, e3, 0xDD);
                        __m128 t00 = _mm_sub_ps(d00, d20), t01 = _mm_sub_ps(d01, d21), t02 = _mm_sub_ps(d02, d22), t03 = _mm_sub_ps(d03, d23);
                        __m128 t10 = _mm_add_ps(d10, d20), t11 = _mm_add_ps(d11, d21), t12 = _mm_add_ps(d12, d22), t13 = _mm_add_ps(d13, d23);
                        __m128 t20 = _mm_sub_ps(d20, d10), t21 = _mm_sub_ps(d21, d11), t22 = _mm_sub_ps(d22, d12), t23 = _mm_sub_ps(d23, d13);
                        __m128 t30 = _mm_sub_ps(d10, d30), t31 = _mm_sub_ps(d11, d31), t32 = _mm_sub_ps(d12, d32), t33 = _mm_sub_ps(d13, d33);
                        size_t idx = row_off + (size_t)tx;
                        _mm_storeu_ps(V + 0 * v_step + idx,  _mm_sub_ps(t00, t02));
                        _mm_storeu_ps(V + 1 * v_step + idx,  _mm_add_ps(t01, t02));
                        _mm_storeu_ps(V + 2 * v_step + idx,  _mm_sub_ps(t02, t01));
                        _mm_storeu_ps(V + 3 * v_step + idx,  _mm_sub_ps(t01, t03));
                        _mm_storeu_ps(V + 4 * v_step + idx,  _mm_sub_ps(t10, t12));
                        _mm_storeu_ps(V + 5 * v_step + idx,  _mm_add_ps(t11, t12));
                        _mm_storeu_ps(V + 6 * v_step + idx,  _mm_sub_ps(t12, t11));
                        _mm_storeu_ps(V + 7 * v_step + idx,  _mm_sub_ps(t11, t13));
                        _mm_storeu_ps(V + 8 * v_step + idx,  _mm_sub_ps(t20, t22));
                        _mm_storeu_ps(V + 9 * v_step + idx,  _mm_add_ps(t21, t22));
                        _mm_storeu_ps(V + 10 * v_step + idx, _mm_sub_ps(t22, t21));
                        _mm_storeu_ps(V + 11 * v_step + idx, _mm_sub_ps(t21, t23));
                        _mm_storeu_ps(V + 12 * v_step + idx, _mm_sub_ps(t30, t32));
                        _mm_storeu_ps(V + 13 * v_step + idx, _mm_add_ps(t31, t32));
                        _mm_storeu_ps(V + 14 * v_step + idx, _mm_sub_ps(t32, t31));
                        _mm_storeu_ps(V + 15 * v_step + idx, _mm_sub_ps(t31, t33));
                    }
#else
                    (void)r0; (void)r1; (void)r2; (void)r3;
#endif
                    for (; tx < tw; tx++) {
                        wino_in_tile_scalar(in_c, H, W, ty, tx, pad, V, v_step, row_off + (size_t)tx);
                    }
                } else {
                    for (int32_t tx = 0; tx < tw; tx++) {
                        wino_in_tile_scalar(in_c, H, W, ty, tx, pad, V, v_step, row_off + (size_t)tx);
                    }
                }
            }
        }

        // 2. 16 матричных умножений в области Winograd
        for (int32_t k = 0; k < 16; k++) {
            do_sgemm(sgemm_mode, sgemm_ptr, cout, pt, cin, U + (size_t)k * u_step, cin, V + (size_t)k * v_step, pt, M + (size_t)k * m_step, pt);
        }

        // 3. Обратное преобразование A^T * M * A + запись 2x2 с bias и активацией
#ifdef __ARM_NEON
        (void)cpu_flags;
        (void)OHW;
        wino_out_neon_act(M, out, bias, act_w, cout, OH, OW, tw, ty0, cur_th, act, prelu_size);
#elif defined(__x86_64__)
        if (cpu_flags & 1) {
            (void)OHW;
            wino_out_avx2(M, out, bias, act_w, cout, OH, OW, tw, ty0, cur_th, act, prelu_size);
            continue;
        }
        for (int32_t oc = 0; oc < cout; oc++) {
            float *out_c = out + (size_t)oc * OHW;
            float b = bias ? bias[oc] : 0.0f;
            float pw = prelu_slope(act_w, prelu_size, oc);
            size_t o_off = (size_t)oc * pt;
            for (int32_t dy = 0; dy < cur_th; dy++) {
                int32_t oy = (ty0 + dy) * 2;
                float *row0 = out_c + (size_t)oy * OW;
                float *row1 = (oy + 1 < OH) ? row0 + OW : NULL;
                size_t row_off = o_off + (size_t)dy * tw;
                for (int32_t tx = 0; tx < tw; tx++) {
                    size_t idx = row_off + (size_t)tx;
                    float m00 = M[0 * m_step + idx],  m01 = M[1 * m_step + idx],  m02 = M[2 * m_step + idx],  m03 = M[3 * m_step + idx];
                    float m10 = M[4 * m_step + idx],  m11 = M[5 * m_step + idx],  m12 = M[6 * m_step + idx],  m13 = M[7 * m_step + idx];
                    float m20 = M[8 * m_step + idx],  m21 = M[9 * m_step + idx],  m22 = M[10 * m_step + idx], m23 = M[11 * m_step + idx];
                    float m30 = M[12 * m_step + idx], m31 = M[13 * m_step + idx], m32 = M[14 * m_step + idx], m33 = M[15 * m_step + idx];
                    float s00 = m00 + m10 + m20, s01 = m01 + m11 + m21, s02 = m02 + m12 + m22, s03 = m03 + m13 + m23;
                    float s10 = m10 - m20 - m30, s11 = m11 - m21 - m31, s12 = m12 - m22 - m32, s13 = m13 - m23 - m33;
                    int32_t ox = tx * 2;
                    row0[ox] = apply_act_scalar(s00 + s01 + s02 + b, act, pw);
                    if (ox + 1 < OW) row0[ox + 1] = apply_act_scalar(s01 - s02 - s03 + b, act, pw);
                    if (row1) {
                        row1[ox] = apply_act_scalar(s10 + s11 + s12 + b, act, pw);
                        if (ox + 1 < OW) row1[ox + 1] = apply_act_scalar(s11 - s12 - s13 + b, act, pw);
                    }
                }
            }
        }
#else
        (void)cpu_flags;
        for (int32_t oc = 0; oc < cout; oc++) {
            float *out_c = out + (size_t)oc * HW;
            float b = bias ? bias[oc] : 0.0f;
            float pw = prelu_slope(act_w, prelu_size, oc);
            size_t o_off = (size_t)oc * pt;
            for (int32_t dy = 0; dy < cur_th; dy++) {
                int32_t oy = (ty0 + dy) * 2;
                float *row0 = out_c + (size_t)oy * W;
                float *row1 = (oy + 1 < H) ? row0 + W : NULL;
                size_t row_off = o_off + (size_t)dy * tw;
                for (int32_t tx = 0; tx < tw; tx++) {
                    size_t idx = row_off + (size_t)tx;
                    float m00 = M[0 * m_step + idx],  m01 = M[1 * m_step + idx],  m02 = M[2 * m_step + idx],  m03 = M[3 * m_step + idx];
                    float m10 = M[4 * m_step + idx],  m11 = M[5 * m_step + idx],  m12 = M[6 * m_step + idx],  m13 = M[7 * m_step + idx];
                    float m20 = M[8 * m_step + idx],  m21 = M[9 * m_step + idx],  m22 = M[10 * m_step + idx], m23 = M[11 * m_step + idx];
                    float m30 = M[12 * m_step + idx], m31 = M[13 * m_step + idx], m32 = M[14 * m_step + idx], m33 = M[15 * m_step + idx];
                    float s00 = m00 + m10 + m20, s01 = m01 + m11 + m21, s02 = m02 + m12 + m22, s03 = m03 + m13 + m23;
                    float s10 = m10 - m20 - m30, s11 = m11 - m21 - m31, s12 = m12 - m22 - m32, s13 = m13 - m23 - m33;
                    int32_t ox = tx * 2;
                    row0[ox] = apply_act_scalar(s00 + s01 + s02 + b, act, pw);
                    if (ox + 1 < W) row0[ox + 1] = apply_act_scalar(s01 - s02 - s03 + b, act, pw);
                    if (row1) {
                        row1[ox] = apply_act_scalar(s10 + s11 + s12 + b, act, pw);
                        if (ox + 1 < W) row1[ox + 1] = apply_act_scalar(s11 - s12 - s13 + b, act, pw);
                    }
                }
            }
        }
#endif
    }
}

#ifdef __x86_64__
__attribute__((noinline, target("avx2,fma")))
static void gemv_avx2(const float * restrict w, const float * restrict inp, const float * restrict bias, float * restrict out, int32_t cout, int32_t K) {
    int32_t oc = 0;
    for (; oc + 4 <= cout; oc += 4) {
        const float *w0 = w + (size_t)oc * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int32_t k = 0;
        for (; k + 8 <= K; k += 8) {
            __m256 xv = _mm256_loadu_ps(inp + k);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), xv, a3);
        }
        __m128 l0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
        __m128 l1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
        __m128 l2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
        __m128 l3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
        l0 = _mm_add_ps(l0, _mm_movehl_ps(l0, l0));
        l1 = _mm_add_ps(l1, _mm_movehl_ps(l1, l1));
        l2 = _mm_add_ps(l2, _mm_movehl_ps(l2, l2));
        l3 = _mm_add_ps(l3, _mm_movehl_ps(l3, l3));
        float s0 = _mm_cvtss_f32(_mm_add_ss(l0, _mm_shuffle_ps(l0, l0, 1)));
        float s1 = _mm_cvtss_f32(_mm_add_ss(l1, _mm_shuffle_ps(l1, l1, 1)));
        float s2 = _mm_cvtss_f32(_mm_add_ss(l2, _mm_shuffle_ps(l2, l2, 1)));
        float s3 = _mm_cvtss_f32(_mm_add_ss(l3, _mm_shuffle_ps(l3, l3, 1)));
        for (; k < K; k++) {
            float xv = inp[k];
            s0 += w0[k] * xv; s1 += w1[k] * xv; s2 += w2[k] * xv; s3 += w3[k] * xv;
        }
        out[oc]     = s0 + (bias ? bias[oc] : 0.0f);
        out[oc + 1] = s1 + (bias ? bias[oc + 1] : 0.0f);
        out[oc + 2] = s2 + (bias ? bias[oc + 2] : 0.0f);
        out[oc + 3] = s3 + (bias ? bias[oc + 3] : 0.0f);
    }
    for (; oc < cout; oc++) {
        const float *w0 = w + (size_t)oc * K;
        float s0 = bias ? bias[oc] : 0.0f;
        for (int32_t k = 0; k < K; k++) s0 += w0[k] * inp[k];
        out[oc] = s0;
    }
}
#endif

__attribute__((noinline))
static void gemv_f32(const float * restrict w, const float * restrict inp, const float * restrict bias, float * restrict out, int32_t cout, int32_t K, int32_t cpu_flags) {
#ifdef __x86_64__
    if (cpu_flags & 1) {
        gemv_avx2(w, inp, bias, out, cout, K);
        return;
    }
#else
    (void)cpu_flags;
#endif
    int32_t oc = 0;
#ifdef __ARM_NEON
    for (; oc + 4 <= cout; oc += 4) {
        const float *w0 = w + (size_t)oc * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        int32_t k = 0;
        for (; k + 4 <= K; k += 4) {
            float32x4_t xv = vld1q_f32(inp + k);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + k), xv);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + k), xv);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + k), xv);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + k), xv);
        }
        float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
        for (; k < K; k++) {
            float xv = inp[k];
            s0 += w0[k] * xv; s1 += w1[k] * xv; s2 += w2[k] * xv; s3 += w3[k] * xv;
        }
        out[oc]     = s0 + (bias ? bias[oc] : 0.0f);
        out[oc + 1] = s1 + (bias ? bias[oc + 1] : 0.0f);
        out[oc + 2] = s2 + (bias ? bias[oc + 2] : 0.0f);
        out[oc + 3] = s3 + (bias ? bias[oc + 3] : 0.0f);
    }
#endif
    for (; oc < cout; oc++) {
        const float *w0 = w + (size_t)oc * K;
        float s0 = bias ? bias[oc] : 0.0f;
        for (int32_t k = 0; k < K; k++) s0 += w0[k] * inp[k];
        out[oc] = s0;
    }
}

#ifdef __x86_64__
__attribute__((noinline, target("avx2,fma")))
static void conv3x3_grp_s1p1_avx2(const float * restrict inp, const float * restrict w, const float * restrict bias, const float * restrict act_w, float * restrict out, int32_t g, int32_t cout_g, int32_t cin_g, int32_t H, int32_t W, int32_t act, int32_t prelu_size) {
    int32_t HW = H * W;
    __m256 vzero = _mm256_setzero_ps(), vone = _mm256_set1_ps(1.0f);
    for (int32_t gi = 0; gi < g; gi++) {
        for (int32_t oc = 0; oc < cout_g; oc++) {
            int32_t out_c = gi * cout_g + oc;
            float *dst_c = out + (size_t)out_c * HW;
            float b = bias ? bias[out_c] : 0.0f;
            float pw = prelu_slope(act_w, prelu_size, out_c);
            const float *wg = w + ((size_t)out_c * cin_g) * 9;
            for (int32_t i = 0; i < HW; i++) dst_c[i] = b;
            for (int32_t ic = 0; ic < cin_g; ic++) {
                const float *in_c = inp + (size_t)(gi * cin_g + ic) * HW;
                const float *wc = wg + (size_t)ic * 9;
                float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3], w4 = wc[4], w5 = wc[5], w6 = wc[6], w7 = wc[7], w8 = wc[8];
                __m256 vw0 = _mm256_set1_ps(w0), vw1 = _mm256_set1_ps(w1), vw2 = _mm256_set1_ps(w2);
                __m256 vw3 = _mm256_set1_ps(w3), vw4 = _mm256_set1_ps(w4), vw5 = _mm256_set1_ps(w5);
                __m256 vw6 = _mm256_set1_ps(w6), vw7 = _mm256_set1_ps(w7), vw8 = _mm256_set1_ps(w8);
                __m256 vpw = _mm256_set1_ps(pw);
                int32_t last = (ic + 1 == cin_g);
                for (int32_t y = 0; y < H; y++) {
                    float *dst = dst_c + (size_t)y * W;
                    if (y > 0 && y + 1 < H && W >= 2) {
                        const float *r0 = in_c + (size_t)(y - 1) * W;
                        const float *r1 = in_c + (size_t)y * W;
                        const float *r2 = in_c + (size_t)(y + 1) * W;
                        float s0 = dst[0] + r0[0]*w1 + r0[1]*w2 + r1[0]*w4 + r1[1]*w5 + r2[0]*w7 + r2[1]*w8;
                        dst[0] = last ? apply_act_scalar(s0, act, pw) : s0;
                        int32_t x = 1;
                        for (; x + 8 <= W - 1; x += 8) {
                            __m256 acc = _mm256_loadu_ps(dst + x);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + x - 1), vw0, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + x), vw1, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + x + 1), vw2, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + x - 1), vw3, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + x), vw4, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + x + 1), vw5, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + x - 1), vw6, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + x), vw7, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + x + 1), vw8, acc);
                            if (last) acc = apply_act8_avx2(acc, act, vzero, vone, vpw);
                            _mm256_storeu_ps(dst + x, acc);
                        }
                        for (; x < W - 1; x++) {
                            float s = dst[x] + r0[x-1]*w0 + r0[x]*w1 + r0[x+1]*w2 + r1[x-1]*w3 + r1[x]*w4 + r1[x+1]*w5 + r2[x-1]*w6 + r2[x]*w7 + r2[x+1]*w8;
                            dst[x] = last ? apply_act_scalar(s, act, pw) : s;
                        }
                        float sl = dst[W-1] + r0[W-2]*w0 + r0[W-1]*w1 + r1[W-2]*w3 + r1[W-1]*w4 + r2[W-2]*w6 + r2[W-1]*w7;
                        dst[W-1] = last ? apply_act_scalar(sl, act, pw) : sl;
                    } else {
                        const float *r0 = y > 0 ? in_c + (size_t)(y - 1) * W : NULL;
                        const float *r1 = in_c + (size_t)y * W;
                        const float *r2 = y + 1 < H ? in_c + (size_t)(y + 1) * W : NULL;
                        for (int32_t x = 0; x < W; x++) {
                            float s = dst[x];
                            if (r0) { if (x > 0) s += r0[x-1]*w0; s += r0[x]*w1; if (x + 1 < W) s += r0[x+1]*w2; }
                            if (x > 0) s += r1[x-1]*w3;
                            s += r1[x]*w4;
                            if (x + 1 < W) s += r1[x+1]*w5;
                            if (r2) { if (x > 0) s += r2[x-1]*w6; s += r2[x]*w7; if (x + 1 < W) s += r2[x+1]*w8; }
                            dst[x] = last ? apply_act_scalar(s, act, pw) : s;
                        }
                    }
                }
            }
        }
    }
}
#endif

__attribute__((noinline))
static void conv3x3_grp_s1p1_fused(const float * restrict inp, const float * restrict w, const float * restrict bias, const float * restrict act_w, float * restrict out, int32_t g, int32_t cout_g, int32_t cin_g, int32_t H, int32_t W, int32_t act, int32_t prelu_size, int32_t cpu_flags) {
#ifdef __x86_64__
    if (cpu_flags & 1) {
        conv3x3_grp_s1p1_avx2(inp, w, bias, act_w, out, g, cout_g, cin_g, H, W, act, prelu_size);
        return;
    }
    __m128 vzero = _mm_setzero_ps(), vone = _mm_set1_ps(1.0f);
#elif defined(__ARM_NEON)
    (void)cpu_flags;
    float32x4_t vzero = vdupq_n_f32(0.0f);
#else
    (void)cpu_flags;
#endif
    int32_t HW = H * W;
    for (int32_t gi = 0; gi < g; gi++) {
#ifdef __ARM_NEON
        if (cin_g == 2) {
            // Однопроходное ядро для cin_g=2 (MobileFaceNet op[1]): 1 запись dst вместо 3 проходов по памяти.
            for (int32_t oc = 0; oc < cout_g; oc++) {
                int32_t out_c = gi * cout_g + oc;
                float *dst_c = out + (size_t)out_c * HW;
                float b = bias ? bias[out_c] : 0.0f;
                float pw = prelu_slope(act_w, prelu_size, out_c);
                const float *in0 = inp + (size_t)(gi * 2) * HW;
                const float *in1 = in0 + HW;
                const float *wa = w + ((size_t)out_c * 2) * 9;
                const float *wb = wa + 9;
                float32x4_t vb = vdupq_n_f32(b), vpw = vdupq_n_f32(pw);
                float32x4_t va0 = vdupq_n_f32(wa[0]), va1 = vdupq_n_f32(wa[1]), va2 = vdupq_n_f32(wa[2]);
                float32x4_t va3 = vdupq_n_f32(wa[3]), va4 = vdupq_n_f32(wa[4]), va5 = vdupq_n_f32(wa[5]);
                float32x4_t va6 = vdupq_n_f32(wa[6]), va7 = vdupq_n_f32(wa[7]), va8 = vdupq_n_f32(wa[8]);
                float32x4_t vb0 = vdupq_n_f32(wb[0]), vb1 = vdupq_n_f32(wb[1]), vb2 = vdupq_n_f32(wb[2]);
                float32x4_t vb3 = vdupq_n_f32(wb[3]), vb4 = vdupq_n_f32(wb[4]), vb5 = vdupq_n_f32(wb[5]);
                float32x4_t vb6 = vdupq_n_f32(wb[6]), vb7 = vdupq_n_f32(wb[7]), vb8 = vdupq_n_f32(wb[8]);
                for (int32_t y = 0; y < H; y++) {
                    float *dst = dst_c + (size_t)y * W;
                    if (y > 0 && y + 1 < H && W >= 2) {
                        const float *a0 = in0 + (size_t)(y - 1) * W, *a1 = in0 + (size_t)y * W, *a2 = in0 + (size_t)(y + 1) * W;
                        const float *b0 = in1 + (size_t)(y - 1) * W, *b1 = in1 + (size_t)y * W, *b2 = in1 + (size_t)(y + 1) * W;
                        float s0 = b + a0[0]*wa[1] + a0[1]*wa[2] + a1[0]*wa[4] + a1[1]*wa[5] + a2[0]*wa[7] + a2[1]*wa[8]
                                     + b0[0]*wb[1] + b0[1]*wb[2] + b1[0]*wb[4] + b1[1]*wb[5] + b2[0]*wb[7] + b2[1]*wb[8];
                        dst[0] = apply_act_scalar(s0, act, pw);
                        int32_t x = 1;
                        if (x + 7 <= W) {
                            float32x4_t pa0 = vld1q_f32(a0), pa1 = vld1q_f32(a1), pa2 = vld1q_f32(a2);
                            float32x4_t pb0 = vld1q_f32(b0), pb1 = vld1q_f32(b1), pb2 = vld1q_f32(b2);
                            for (; x + 7 <= W; x += 4) {
                                float32x4_t na0 = vld1q_f32(a0 + x + 3), na1 = vld1q_f32(a1 + x + 3), na2 = vld1q_f32(a2 + x + 3);
                                float32x4_t nb0 = vld1q_f32(b0 + x + 3), nb1 = vld1q_f32(b1 + x + 3), nb2 = vld1q_f32(b2 + x + 3);
                                float32x4_t ac0 = vfmaq_f32(vb, pa0, va0);
                                float32x4_t ac1 = vmulq_f32(pa1, va3);
                                float32x4_t ac2 = vmulq_f32(pa2, va6);
                                ac0 = vfmaq_f32(ac0, vextq_f32(pa0, na0, 1), va1);
                                ac1 = vfmaq_f32(ac1, vextq_f32(pa1, na1, 1), va4);
                                ac2 = vfmaq_f32(ac2, vextq_f32(pa2, na2, 1), va7);
                                ac0 = vfmaq_f32(ac0, vextq_f32(pa0, na0, 2), va2);
                                ac1 = vfmaq_f32(ac1, vextq_f32(pa1, na1, 2), va5);
                                ac2 = vfmaq_f32(ac2, vextq_f32(pa2, na2, 2), va8);
                                ac0 = vfmaq_f32(ac0, pb0, vb0);
                                ac1 = vfmaq_f32(ac1, pb1, vb3);
                                ac2 = vfmaq_f32(ac2, pb2, vb6);
                                ac0 = vfmaq_f32(ac0, vextq_f32(pb0, nb0, 1), vb1);
                                ac1 = vfmaq_f32(ac1, vextq_f32(pb1, nb1, 1), vb4);
                                ac2 = vfmaq_f32(ac2, vextq_f32(pb2, nb2, 1), vb7);
                                ac0 = vfmaq_f32(ac0, vextq_f32(pb0, nb0, 2), vb2);
                                ac1 = vfmaq_f32(ac1, vextq_f32(pb1, nb1, 2), vb5);
                                ac2 = vfmaq_f32(ac2, vextq_f32(pb2, nb2, 2), vb8);
                                float32x4_t acc = vaddq_f32(ac0, vaddq_f32(ac1, ac2));
                                vst1q_f32(dst + x, apply_act4_neon(acc, act, vzero, vpw));
                                pa0 = na0; pa1 = na1; pa2 = na2;
                                pb0 = nb0; pb1 = nb1; pb2 = nb2;
                            }
                        }
                        for (; x < W - 1; x++) {
                            float s = b + a0[x-1]*wa[0] + a0[x]*wa[1] + a0[x+1]*wa[2] + a1[x-1]*wa[3] + a1[x]*wa[4] + a1[x+1]*wa[5] + a2[x-1]*wa[6] + a2[x]*wa[7] + a2[x+1]*wa[8]
                                        + b0[x-1]*wb[0] + b0[x]*wb[1] + b0[x+1]*wb[2] + b1[x-1]*wb[3] + b1[x]*wb[4] + b1[x+1]*wb[5] + b2[x-1]*wb[6] + b2[x]*wb[7] + b2[x+1]*wb[8];
                            dst[x] = apply_act_scalar(s, act, pw);
                        }
                        float sl = b + a0[W-2]*wa[0] + a0[W-1]*wa[1] + a1[W-2]*wa[3] + a1[W-1]*wa[4] + a2[W-2]*wa[6] + a2[W-1]*wa[7]
                                     + b0[W-2]*wb[0] + b0[W-1]*wb[1] + b1[W-2]*wb[3] + b1[W-1]*wb[4] + b2[W-2]*wb[6] + b2[W-1]*wb[7];
                        dst[W - 1] = apply_act_scalar(sl, act, pw);
                    } else {
                        const float *a0 = y > 0 ? in0 + (size_t)(y - 1) * W : NULL, *a1 = in0 + (size_t)y * W, *a2 = y + 1 < H ? in0 + (size_t)(y + 1) * W : NULL;
                        const float *b0 = y > 0 ? in1 + (size_t)(y - 1) * W : NULL, *b1 = in1 + (size_t)y * W, *b2 = y + 1 < H ? in1 + (size_t)(y + 1) * W : NULL;
                        for (int32_t x = 0; x < W; x++) {
                            float s = b;
                            if (a0) { if (x > 0) s += a0[x-1]*wa[0] + b0[x-1]*wb[0]; s += a0[x]*wa[1] + b0[x]*wb[1]; if (x + 1 < W) s += a0[x+1]*wa[2] + b0[x+1]*wb[2]; }
                            if (x > 0) s += a1[x-1]*wa[3] + b1[x-1]*wb[3];
                            s += a1[x]*wa[4] + b1[x]*wb[4];
                            if (x + 1 < W) s += a1[x+1]*wa[5] + b1[x+1]*wb[5];
                            if (a2) { if (x > 0) s += a2[x-1]*wa[6] + b2[x-1]*wb[6]; s += a2[x]*wa[7] + b2[x]*wb[7]; if (x + 1 < W) s += a2[x+1]*wa[8] + b2[x+1]*wb[8]; }
                            dst[x] = apply_act_scalar(s, act, pw);
                        }
                    }
                }
            }
            continue;
        }
#endif
        for (int32_t oc = 0; oc < cout_g; oc++) {
            int32_t out_c = gi * cout_g + oc;
            float *dst_c = out + (size_t)out_c * HW;
            float b = bias ? bias[out_c] : 0.0f;
            float pw = prelu_slope(act_w, prelu_size, out_c);
            const float *wg = w + ((size_t)out_c * cin_g) * 9;
            for (int32_t i = 0; i < HW; i++) dst_c[i] = b;
            for (int32_t ic = 0; ic < cin_g; ic++) {
                const float *in_c = inp + (size_t)(gi * cin_g + ic) * HW;
                const float *wc = wg + (size_t)ic * 9;
                float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3], w4 = wc[4], w5 = wc[5], w6 = wc[6], w7 = wc[7], w8 = wc[8];
#ifdef __ARM_NEON
                float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1), vw2 = vdupq_n_f32(w2);
                float32x4_t vw3 = vdupq_n_f32(w3), vw4 = vdupq_n_f32(w4), vw5 = vdupq_n_f32(w5);
                float32x4_t vw6 = vdupq_n_f32(w6), vw7 = vdupq_n_f32(w7), vw8 = vdupq_n_f32(w8);
                float32x4_t vpw = vdupq_n_f32(pw);
#elif defined(__x86_64__)
                __m128 vw0 = _mm_set1_ps(w0), vw1 = _mm_set1_ps(w1), vw2 = _mm_set1_ps(w2);
                __m128 vw3 = _mm_set1_ps(w3), vw4 = _mm_set1_ps(w4), vw5 = _mm_set1_ps(w5);
                __m128 vw6 = _mm_set1_ps(w6), vw7 = _mm_set1_ps(w7), vw8 = _mm_set1_ps(w8);
                __m128 vpw = _mm_set1_ps(pw);
#endif
                int32_t last = (ic + 1 == cin_g);
                for (int32_t y = 0; y < H; y++) {
                    float *dst = dst_c + (size_t)y * W;
                    if (y > 0 && y + 1 < H && W >= 2) {
                        const float *r0 = in_c + (size_t)(y - 1) * W;
                        const float *r1 = in_c + (size_t)y * W;
                        const float *r2 = in_c + (size_t)(y + 1) * W;
                        float s0 = dst[0] + r0[0]*w1 + r0[1]*w2 + r1[0]*w4 + r1[1]*w5 + r2[0]*w7 + r2[1]*w8;
                        dst[0] = last ? apply_act_scalar(s0, act, pw) : s0;
                        int32_t x = 1;
#ifdef __ARM_NEON
                        for (; x + 4 <= W - 1; x += 4) {
                            float32x4_t acc = vld1q_f32(dst + x);
                            acc = vfmaq_f32(acc, vld1q_f32(r0 + x - 1), vw0);
                            acc = vfmaq_f32(acc, vld1q_f32(r0 + x), vw1);
                            acc = vfmaq_f32(acc, vld1q_f32(r0 + x + 1), vw2);
                            acc = vfmaq_f32(acc, vld1q_f32(r1 + x - 1), vw3);
                            acc = vfmaq_f32(acc, vld1q_f32(r1 + x), vw4);
                            acc = vfmaq_f32(acc, vld1q_f32(r1 + x + 1), vw5);
                            acc = vfmaq_f32(acc, vld1q_f32(r2 + x - 1), vw6);
                            acc = vfmaq_f32(acc, vld1q_f32(r2 + x), vw7);
                            acc = vfmaq_f32(acc, vld1q_f32(r2 + x + 1), vw8);
                            if (last) acc = apply_act4_neon(acc, act, vzero, vpw);
                            vst1q_f32(dst + x, acc);
                        }
#elif defined(__x86_64__)
                        for (; x + 4 <= W - 1; x += 4) {
                            __m128 acc = _mm_loadu_ps(dst + x);
                            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r0 + x - 1), vw0));
                            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r0 + x), vw1));
                            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r0 + x + 1), vw2));
                            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r1 + x - 1), vw3));
                            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r1 + x), vw4));
                            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r1 + x + 1), vw5));
                            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r2 + x - 1), vw6));
                            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r2 + x), vw7));
                            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(r2 + x + 1), vw8));
                            if (last) acc = apply_act4_sse2(acc, act, vzero, vone, vpw);
                            _mm_storeu_ps(dst + x, acc);
                        }
#endif
                        for (; x < W - 1; x++) {
                            float s = dst[x] + r0[x-1]*w0 + r0[x]*w1 + r0[x+1]*w2 + r1[x-1]*w3 + r1[x]*w4 + r1[x+1]*w5 + r2[x-1]*w6 + r2[x]*w7 + r2[x+1]*w8;
                            dst[x] = last ? apply_act_scalar(s, act, pw) : s;
                        }
                        float sl = dst[W-1] + r0[W-2]*w0 + r0[W-1]*w1 + r1[W-2]*w3 + r1[W-1]*w4 + r2[W-2]*w6 + r2[W-1]*w7;
                        dst[W-1] = last ? apply_act_scalar(sl, act, pw) : sl;
                    } else {
                        const float *r0 = y > 0 ? in_c + (size_t)(y - 1) * W : NULL;
                        const float *r1 = in_c + (size_t)y * W;
                        const float *r2 = y + 1 < H ? in_c + (size_t)(y + 1) * W : NULL;
                        for (int32_t x = 0; x < W; x++) {
                            float s = dst[x];
                            if (r0) { if (x > 0) s += r0[x-1]*w0; s += r0[x]*w1; if (x + 1 < W) s += r0[x+1]*w2; }
                            if (x > 0) s += r1[x-1]*w3;
                            s += r1[x]*w4;
                            if (x + 1 < W) s += r1[x+1]*w5;
                            if (r2) { if (x > 0) s += r2[x-1]*w6; s += r2[x]*w7; if (x + 1 < W) s += r2[x+1]*w8; }
                            dst[x] = last ? apply_act_scalar(s, act, pw) : s;
                        }
                    }
                }
            }
        }
    }
}

__attribute__((noinline))
static void op_focus(const float * restrict inp, float * restrict out, int32_t C, int32_t H, int32_t W) {
    int32_t oh = H / 2, ow = W / 2, HW = H * W, OHW = oh * ow;
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * HW;
        float *o0 = out + (size_t)c * OHW, *o1 = out + (size_t)(c + C) * OHW;
        float *o2 = out + (size_t)(c + 2 * C) * OHW, *o3 = out + (size_t)(c + 3 * C) * OHW;
        for (int32_t oy = 0; oy < oh; oy++) {
            const float *r0 = ic + (size_t)(2 * oy) * W, *r1 = r0 + W;
            float *d0 = o0 + (size_t)oy * ow, *d1 = o1 + (size_t)oy * ow;
            float *d2 = o2 + (size_t)oy * ow, *d3 = o3 + (size_t)oy * ow;
            int32_t ox = 0;
#ifdef __ARM_NEON
            for (; ox + 4 <= ow; ox += 4) {
                float32x4x2_t a = vld2q_f32(r0 + 2 * ox), b = vld2q_f32(r1 + 2 * ox);
                vst1q_f32(d0 + ox, a.val[0]);
                vst1q_f32(d1 + ox, b.val[0]);
                vst1q_f32(d2 + ox, a.val[1]);
                vst1q_f32(d3 + ox, b.val[1]);
            }
#endif
            for (; ox < ow; ox++) {
                d0[ox] = r0[2 * ox];
                d1[ox] = r1[2 * ox];
                d2[ox] = r0[2 * ox + 1];
                d3[ox] = r1[2 * ox + 1];
            }
        }
    }
}

__attribute__((noinline))
static void op_maxpool(const float * restrict inp, float * restrict out, float * restrict scratch, int32_t C, int32_t H, int32_t W, int32_t k, int32_t s, int32_t pt, int32_t pl, int32_t pb, int32_t pr) {
    if (pt == 0 && pl == 0 && pb <= 1 && pr <= 1 && k == 2 && s == 1) {
        int32_t oh = H + pb - 1, ow = W + pr - 1, HW = H * W, OHW = oh * ow;
        for (int32_t c = 0; c < C; c++) {
            const float *ic = inp + (size_t)c * HW;
            float *oc = out + (size_t)c * OHW;
            for (int32_t oy = 0; oy < oh; oy++) {
                const float *r0 = ic + (size_t)oy * W;
                const float *r1 = (oy + 1 < H) ? (r0 + W) : r0;
                float *dst = oc + (size_t)oy * ow;
                int32_t ox = 0;
#ifdef __ARM_NEON
                for (; ox + 8 <= ow && ox + 8 < W; ox += 8) {
                    float32x4_t m0 = vmaxq_f32(vmaxq_f32(vld1q_f32(r0 + ox),     vld1q_f32(r0 + ox + 1)),
                                               vmaxq_f32(vld1q_f32(r1 + ox),     vld1q_f32(r1 + ox + 1)));
                    float32x4_t m1 = vmaxq_f32(vmaxq_f32(vld1q_f32(r0 + ox + 4), vld1q_f32(r0 + ox + 5)),
                                               vmaxq_f32(vld1q_f32(r1 + ox + 4), vld1q_f32(r1 + ox + 5)));
                    vst1q_f32(dst + ox, m0);
                    vst1q_f32(dst + ox + 4, m1);
                }
                for (; ox + 4 <= ow && ox + 4 < W; ox += 4) {
                    float32x4_t m0 = vmaxq_f32(vmaxq_f32(vld1q_f32(r0 + ox), vld1q_f32(r0 + ox + 1)),
                                               vmaxq_f32(vld1q_f32(r1 + ox), vld1q_f32(r1 + ox + 1)));
                    vst1q_f32(dst + ox, m0);
                }
#elif defined(__x86_64__)
                for (; ox + 4 <= ow && ox + 4 < W; ox += 4) {
                    __m128 m0 = _mm_max_ps(_mm_max_ps(_mm_loadu_ps(r0 + ox), _mm_loadu_ps(r0 + ox + 1)),
                                           _mm_max_ps(_mm_loadu_ps(r1 + ox), _mm_loadu_ps(r1 + ox + 1)));
                    _mm_storeu_ps(dst + ox, m0);
                }
#endif
                for (; ox < ow; ox++) {
                    float m = r0[ox];
                    if (ox + 1 < W && r0[ox + 1] > m) m = r0[ox + 1];
                    if (r1[ox] > m) m = r1[ox];
                    if (ox + 1 < W && r1[ox + 1] > m) m = r1[ox + 1];
                    dst[ox] = m;
                }
            }
        }
        return;
    }
    if (pt == 0 && pl == 0 && pb == 0 && pr == 0 && k == 2 && s == 2) {
        int32_t oh = H / 2, ow = W / 2, HW = H * W, OHW = oh * ow;
        for (int32_t c = 0; c < C; c++) {
            const float *ic = inp + (size_t)c * HW;
            float *oc = out + (size_t)c * OHW;
            for (int32_t oy = 0; oy < oh; oy++) {
                const float *r0 = ic + (size_t)(2 * oy) * W, *r1 = r0 + W;
                float *dst = oc + (size_t)oy * ow;
                int32_t ox = 0;
#ifdef __ARM_NEON
                for (; ox + 8 <= ow; ox += 8) {
                    float32x4x2_t a0 = vld2q_f32(r0 + 2 * ox), b0 = vld2q_f32(r1 + 2 * ox);
                    float32x4x2_t a1 = vld2q_f32(r0 + 2 * ox + 8), b1 = vld2q_f32(r1 + 2 * ox + 8);
                    float32x4_t m0 = vmaxq_f32(vmaxq_f32(a0.val[0], a0.val[1]), vmaxq_f32(b0.val[0], b0.val[1]));
                    float32x4_t m1 = vmaxq_f32(vmaxq_f32(a1.val[0], a1.val[1]), vmaxq_f32(b1.val[0], b1.val[1]));
                    vst1q_f32(dst + ox, m0);
                    vst1q_f32(dst + ox + 4, m1);
                }
                for (; ox + 4 <= ow; ox += 4) {
                    float32x4x2_t a = vld2q_f32(r0 + 2 * ox), b = vld2q_f32(r1 + 2 * ox);
                    vst1q_f32(dst + ox, vmaxq_f32(vmaxq_f32(a.val[0], a.val[1]), vmaxq_f32(b.val[0], b.val[1])));
                }
#elif defined(__x86_64__)
                for (; ox + 4 <= ow; ox += 4) {
                    __m128 a0 = _mm_loadu_ps(r0 + 2 * ox), a1 = _mm_loadu_ps(r0 + 2 * ox + 4);
                    __m128 b0 = _mm_loadu_ps(r1 + 2 * ox), b1 = _mm_loadu_ps(r1 + 2 * ox + 4);
                    __m128 m0 = _mm_max_ps(a0, b0), m1 = _mm_max_ps(a1, b1);
                    __m128 ev = _mm_shuffle_ps(m0, m1, 0x88), od = _mm_shuffle_ps(m0, m1, 0xDD);
                    _mm_storeu_ps(dst + ox, _mm_max_ps(ev, od));
                }
#endif
                for (; ox < ow; ox++) {
                    float m0 = r0[2 * ox] > r0[2 * ox + 1] ? r0[2 * ox] : r0[2 * ox + 1];
                    float m1 = r1[2 * ox] > r1[2 * ox + 1] ? r1[2 * ox] : r1[2 * ox + 1];
                    dst[ox] = m0 > m1 ? m0 : m1;
                }
            }
        }
        return;
    }
    int32_t sh = H + pt + pb, sw = W + pl + pr;
    int32_t oh = (sh - k) / s + 1, ow = (sw - k) / s + 1, HW = H * W, OHW = oh * ow;
    float *pad = scratch, *rowm = scratch + (size_t)sh * sw;
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * HW;
        float *oc = out + (size_t)c * OHW;
        for (int32_t i = 0; i < sh * sw; i++) pad[i] = -1e30f;
        for (int32_t y = 0; y < H; y++) memcpy(pad + (size_t)(y + pt) * sw + pl, ic + (size_t)y * W, (size_t)W * sizeof(float));
        for (int32_t sy = 0; sy < sh; sy++) {
            const float *prow = pad + (size_t)sy * sw;
            float *rrow = rowm + (size_t)sy * ow;
            for (int32_t ox = 0; ox < ow; ox++) {
                float m = prow[ox * s];
                for (int32_t dx = 1; dx < k; dx++) { float v = prow[ox * s + dx]; if (v > m) m = v; }
                rrow[ox] = m;
            }
        }
        for (int32_t oy = 0; oy < oh; oy++) {
            float *dst = oc + (size_t)oy * ow;
            memcpy(dst, rowm + (size_t)(oy * s) * ow, (size_t)ow * sizeof(float));
            for (int32_t dy = 1; dy < k; dy++) {
                const float *r = rowm + (size_t)(oy * s + dy) * ow;
                for (int32_t ox = 0; ox < ow; ox++) if (r[ox] > dst[ox]) dst[ox] = r[ox];
            }
        }
    }
}

__attribute__((noinline))
static void op_avgpool(const float * restrict inp, float * restrict out, int32_t C, int32_t H, int32_t W, int32_t k, int32_t s, int32_t pt, int32_t pl, int32_t pb, int32_t pr) {
    if (pt == 0 && pl == 0 && pb == 0 && pr == 0 && k == 2 && s == 1) {
        int32_t oh = H - 1, ow = W - 1, HW = H * W, OHW = oh * ow;
#ifdef __ARM_NEON
        float32x4_t vq = vdupq_n_f32(0.25f);
#elif defined(__x86_64__)
        __m128 vq = _mm_set1_ps(0.25f);
#endif
        for (int32_t c = 0; c < C; c++) {
            const float *ic = inp + (size_t)c * HW;
            float *oc = out + (size_t)c * OHW;
            for (int32_t oy = 0; oy < oh; oy++) {
                const float *r0 = ic + (size_t)oy * W, *r1 = r0 + W;
                float *dst = oc + (size_t)oy * ow;
                int32_t ox = 0;
#ifdef __ARM_NEON
                for (; ox + 4 <= ow; ox += 4) {
                    float32x4_t s0 = vaddq_f32(vld1q_f32(r0 + ox), vld1q_f32(r0 + ox + 1));
                    float32x4_t s1 = vaddq_f32(vld1q_f32(r1 + ox), vld1q_f32(r1 + ox + 1));
                    vst1q_f32(dst + ox, vmulq_f32(vaddq_f32(s0, s1), vq));
                }
#elif defined(__x86_64__)
                for (; ox + 4 <= ow; ox += 4) {
                    __m128 s0 = _mm_add_ps(_mm_loadu_ps(r0 + ox), _mm_loadu_ps(r0 + ox + 1));
                    __m128 s1 = _mm_add_ps(_mm_loadu_ps(r1 + ox), _mm_loadu_ps(r1 + ox + 1));
                    _mm_storeu_ps(dst + ox, _mm_mul_ps(_mm_add_ps(s0, s1), vq));
                }
#endif
                for (; ox < ow; ox++) {
                    dst[ox] = 0.25f * (r0[ox] + r0[ox + 1] + r1[ox] + r1[ox + 1]);
                }
            }
        }
        return;
    }
    int32_t sh = H + pt + pb, sw = W + pl + pr;
    int32_t oh = (sh - k) / s + 1, ow = (sw - k) / s + 1, HW = H * W, OHW = oh * ow;
    float inv = 1.0f / (float)(k * k);
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * HW;
        float *oc = out + (size_t)c * OHW;
        for (int32_t oy = 0; oy < oh; oy++) {
            float *dst = oc + (size_t)oy * ow;
            for (int32_t ox = 0; ox < ow; ox++) {
                float sum = 0.0f;
                for (int32_t dy = 0; dy < k; dy++) {
                    int32_t iy = oy * s - pt + dy;
                    if (iy < 0 || iy >= H) continue;
                    const float *row = ic + (size_t)iy * W;
                    for (int32_t dx = 0; dx < k; dx++) {
                        int32_t ix = ox * s - pl + dx;
                        if (ix >= 0 && ix < W) sum += row[ix];
                    }
                }
                dst[ox] = sum * inv;
            }
        }
    }
}

__attribute__((noinline))
static void op_upsample2(const float * restrict inp, float * restrict out, int32_t C, int32_t H, int32_t W) {
    int32_t ow = W * 2;
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * H * W;
        float *oc = out + (size_t)c * (H * 2) * ow;
        for (int32_t y = 0; y < H; y++) {
            const float *src = ic + (size_t)y * W;
            float *d0 = oc + (size_t)(2 * y) * ow, *d1 = d0 + ow;
            int32_t x = 0;
#ifdef __ARM_NEON
            for (; x + 4 <= W; x += 4) {
                float32x4_t v = vld1q_f32(src + x);
                float32x4x2_t z = vzipq_f32(v, v);
                vst1q_f32(d0 + 2 * x, z.val[0]);
                vst1q_f32(d0 + 2 * x + 4, z.val[1]);
            }
#endif
            for (; x < W; x++) {
                float v = src[x];
                d0[2 * x] = v;
                d0[2 * x + 1] = v;
            }
            memcpy(d1, d0, (size_t)ow * sizeof(float));
        }
    }
}

#ifdef __x86_64__
__attribute__((noinline, target("avx2,fma")))
static void op_add_avx2(const float *a, const float *b, float *dst, const float *act_w, int32_t C, int32_t HW, int32_t act, int32_t prelu_size) {
    __m256 vzero = _mm256_setzero_ps(), vone = _mm256_set1_ps(1.0f);
    for (int32_t c = 0; c < C; c++) {
        const float *pa = a + (size_t)c * HW, *pb = b + (size_t)c * HW;
        float *pd = dst + (size_t)c * HW;
        float pw = prelu_slope(act_w, prelu_size, c);
        __m256 vpw = _mm256_set1_ps(pw);
        int32_t i = 0;
        for (; i + 8 <= HW; i += 8) {
            __m256 v = _mm256_add_ps(_mm256_loadu_ps(pa + i), _mm256_loadu_ps(pb + i));
            _mm256_storeu_ps(pd + i, apply_act8_avx2(v, act, vzero, vone, vpw));
        }
        for (; i < HW; i++) pd[i] = apply_act_scalar(pa[i] + pb[i], act, pw);
    }
}
#endif

__attribute__((noinline))
static void op_add(const float *a, const float *b, float *dst, const float *act_w, int32_t C, int32_t HW, int32_t act, int32_t prelu_size, int32_t cpu_flags) {
#ifdef __x86_64__
    if (cpu_flags & 1) {
        op_add_avx2(a, b, dst, act_w, C, HW, act, prelu_size);
        return;
    }
    __m128 vzero = _mm_setzero_ps(), vone = _mm_set1_ps(1.0f);
#elif defined(__ARM_NEON)
    (void)cpu_flags;
    float32x4_t vzero = vdupq_n_f32(0.0f);
    if (act == ACT_NONE || act == ACT_RELU) {
        size_t total = (size_t)C * HW, i = 0;
        if (act == ACT_NONE) {
            for (; i + 8 <= total; i += 8) {
                vst1q_f32(dst + i,     vaddq_f32(vld1q_f32(a + i),     vld1q_f32(b + i)));
                vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)));
            }
            for (; i + 4 <= total; i += 4) vst1q_f32(dst + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
            for (; i < total; i++) dst[i] = a[i] + b[i];
        } else {
            for (; i + 8 <= total; i += 8) {
                vst1q_f32(dst + i,     vmaxq_f32(vaddq_f32(vld1q_f32(a + i),     vld1q_f32(b + i)),     vzero));
                vst1q_f32(dst + i + 4, vmaxq_f32(vaddq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)), vzero));
            }
            for (; i + 4 <= total; i += 4) vst1q_f32(dst + i, vmaxq_f32(vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)), vzero));
            for (; i < total; i++) { float v = a[i] + b[i]; dst[i] = v > 0.0f ? v : 0.0f; }
        }
        return;
    }
#else
    (void)cpu_flags;
#endif
    for (int32_t c = 0; c < C; c++) {
        const float *pa = a + (size_t)c * HW, *pb = b + (size_t)c * HW;
        float *pd = dst + (size_t)c * HW;
        float pw = prelu_slope(act_w, prelu_size, c);
        int32_t i = 0;
#ifdef __ARM_NEON
        float32x4_t vpw = vdupq_n_f32(pw);
        for (; i + 4 <= HW; i += 4) {
            float32x4_t v = vaddq_f32(vld1q_f32(pa + i), vld1q_f32(pb + i));
            vst1q_f32(pd + i, apply_act4_neon(v, act, vzero, vpw));
        }
#elif defined(__x86_64__)
        __m128 vpw = _mm_set1_ps(pw);
        for (; i + 4 <= HW; i += 4) {
            __m128 v = _mm_add_ps(_mm_loadu_ps(pa + i), _mm_loadu_ps(pb + i));
            _mm_storeu_ps(pd + i, apply_act4_sse2(v, act, vzero, vone, vpw));
        }
#endif
        for (; i < HW; i++) pd[i] = apply_act_scalar(pa[i] + pb[i], act, pw);
    }
}

#ifdef __x86_64__
#define I8_NTILE 64

__attribute__((noinline, noclone, target("avx2,fma")))
static void quant_pack_tile_avx2(
    const float * restrict inp, int32_t inp_ld, int32_t K, int32_t nt, int32_t n_cur,
    float qmax_f, uint8_t * restrict qx_tile, float * restrict xmin_tile, float * restrict xscale_tile
) {
    int32_t K8 = (K + 7) & ~7;
    __m256 vqmax = _mm256_set1_ps(qmax_f), vinvq = _mm256_set1_ps(1.0f / qmax_f);
    __m256 veps = _mm256_set1_ps(1e-7f), vzero = _mm256_setzero_ps();
    const __m256i shuf = _mm256_setr_epi8(
        0, 4, 8, 12,  1, 5, 9, 13,  2, 6, 10, 14,  3, 7, 11, 15,
        0, 4, 8, 12,  1, 5, 9, 13,  2, 6, 10, 14,  3, 7, 11, 15
    );
    int32_t sub = 0;
    for (; sub + 32 <= n_cur; sub += 32) {
        __m256 mn0 = _mm256_set1_ps(1e30f), mn1 = mn0, mn2 = mn0, mn3 = mn0;
        __m256 mx0 = _mm256_set1_ps(-1e30f), mx1 = mx0, mx2 = mx0, mx3 = mx0;
        for (int32_t k = 0; k < K; k++) {
            const float *r = inp + (size_t)k * inp_ld + nt + sub;
            __m256 v0 = _mm256_loadu_ps(r), v1 = _mm256_loadu_ps(r + 8);
            __m256 v2 = _mm256_loadu_ps(r + 16), v3 = _mm256_loadu_ps(r + 24);
            mn0 = _mm256_min_ps(mn0, v0); mx0 = _mm256_max_ps(mx0, v0);
            mn1 = _mm256_min_ps(mn1, v1); mx1 = _mm256_max_ps(mx1, v1);
            mn2 = _mm256_min_ps(mn2, v2); mx2 = _mm256_max_ps(mx2, v2);
            mn3 = _mm256_min_ps(mn3, v3); mx3 = _mm256_max_ps(mx3, v3);
        }
        __m256 sp0 = _mm256_max_ps(_mm256_sub_ps(mx0, mn0), veps);
        __m256 sp1 = _mm256_max_ps(_mm256_sub_ps(mx1, mn1), veps);
        __m256 sp2 = _mm256_max_ps(_mm256_sub_ps(mx2, mn2), veps);
        __m256 sp3 = _mm256_max_ps(_mm256_sub_ps(mx3, mn3), veps);
        _mm256_storeu_ps(xmin_tile + sub, mn0); _mm256_storeu_ps(xmin_tile + sub + 8, mn1);
        _mm256_storeu_ps(xmin_tile + sub + 16, mn2); _mm256_storeu_ps(xmin_tile + sub + 24, mn3);
        _mm256_storeu_ps(xscale_tile + sub, _mm256_mul_ps(sp0, vinvq));
        _mm256_storeu_ps(xscale_tile + sub + 8, _mm256_mul_ps(sp1, vinvq));
        _mm256_storeu_ps(xscale_tile + sub + 16, _mm256_mul_ps(sp2, vinvq));
        _mm256_storeu_ps(xscale_tile + sub + 24, _mm256_mul_ps(sp3, vinvq));
        __m256 iv[4] = {_mm256_div_ps(vqmax, sp0), _mm256_div_ps(vqmax, sp1), _mm256_div_ps(vqmax, sp2), _mm256_div_ps(vqmax, sp3)};
        __m256 mn[4] = {mn0, mn1, mn2, mn3};
        uint8_t *dbase = qx_tile + (size_t)(sub >> 3) * K8 * 8;
        for (int32_t k = 0; k < K8; k += 4) {
            const float *r0 = (k < K) ? (inp + (size_t)k * inp_ld + nt + sub) : NULL;
            const float *r1 = (k + 1 < K) ? (inp + (size_t)(k + 1) * inp_ld + nt + sub) : NULL;
            const float *r2 = (k + 2 < K) ? (inp + (size_t)(k + 2) * inp_ld + nt + sub) : NULL;
            const float *r3 = (k + 3 < K) ? (inp + (size_t)(k + 3) * inp_ld + nt + sub) : NULL;
            size_t koff = (size_t)(k >> 2) * 32;
            #pragma GCC unroll 1
            for (int32_t g = 0; g < 4; g++) {
                int32_t goff = g * 8;
                __m256i q0 = r0 ? _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(r0 + goff), mn[g]), iv[g]), vzero), vqmax)) : _mm256_setzero_si256();
                __m256i q1 = r1 ? _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(r1 + goff), mn[g]), iv[g]), vzero), vqmax)) : _mm256_setzero_si256();
                __m256i q2 = r2 ? _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(r2 + goff), mn[g]), iv[g]), vzero), vqmax)) : _mm256_setzero_si256();
                __m256i q3 = r3 ? _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(r3 + goff), mn[g]), iv[g]), vzero), vqmax)) : _mm256_setzero_si256();
                _mm256_storeu_si256((__m256i_u *)(dbase + (size_t)g * K8 * 8 + koff), _mm256_shuffle_epi8(_mm256_packus_epi16(_mm256_packus_epi32(q0, q1), _mm256_packus_epi32(q2, q3)), shuf));
            }
        }
    }
    for (; sub < n_cur; sub += 8) {
        int32_t brem = n_cur - sub;
        __m256 mn0 = _mm256_set1_ps(1e30f), mx0 = _mm256_set1_ps(-1e30f);
        if (brem >= 8) {
            for (int32_t k = 0; k < K; k++) {
                __m256 v = _mm256_loadu_ps(inp + (size_t)k * inp_ld + nt + sub);
                mn0 = _mm256_min_ps(mn0, v); mx0 = _mm256_max_ps(mx0, v);
            }
        } else {
            float tmin[8] = {1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f};
            float tmax[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
            for (int32_t k = 0; k < K; k++) {
                const float *r = inp + (size_t)k * inp_ld + nt + sub;
                for (int32_t idx = 0; idx < brem; idx++) {
                    if (r[idx] < tmin[idx]) tmin[idx] = r[idx];
                    if (r[idx] > tmax[idx]) tmax[idx] = r[idx];
                }
            }
            mn0 = _mm256_loadu_ps(tmin); mx0 = _mm256_loadu_ps(tmax);
        }
        __m256 sp0 = _mm256_max_ps(_mm256_sub_ps(mx0, mn0), veps);
        _mm256_storeu_ps(xmin_tile + sub, mn0);
        _mm256_storeu_ps(xscale_tile + sub, _mm256_mul_ps(sp0, vinvq));
        __m256 iv0 = _mm256_div_ps(vqmax, sp0);
        uint8_t *dst0 = qx_tile + (size_t)(sub >> 3) * K8 * 8;
        for (int32_t k = 0; k < K8; k += 4) {
            const float *r0 = (k < K) ? (inp + (size_t)k * inp_ld + nt + sub) : NULL;
            const float *r1 = (k + 1 < K) ? (inp + (size_t)(k + 1) * inp_ld + nt + sub) : NULL;
            const float *r2 = (k + 2 < K) ? (inp + (size_t)(k + 2) * inp_ld + nt + sub) : NULL;
            const float *r3 = (k + 3 < K) ? (inp + (size_t)(k + 3) * inp_ld + nt + sub) : NULL;
            __m256 f0 = vzero, f1 = vzero, f2 = vzero, f3 = vzero;
            if (brem >= 8) {
                if (r0) f0 = _mm256_loadu_ps(r0);
                if (r1) f1 = _mm256_loadu_ps(r1);
                if (r2) f2 = _mm256_loadu_ps(r2);
                if (r3) f3 = _mm256_loadu_ps(r3);
            } else {
                float b0[8] = {0}, b1[8] = {0}, b2[8] = {0}, b3[8] = {0};
                for (int32_t idx = 0; idx < brem; idx++) {
                    if (r0) b0[idx] = r0[idx];
                    if (r1) b1[idx] = r1[idx];
                    if (r2) b2[idx] = r2[idx];
                    if (r3) b3[idx] = r3[idx];
                }
                f0 = _mm256_loadu_ps(b0); f1 = _mm256_loadu_ps(b1);
                f2 = _mm256_loadu_ps(b2); f3 = _mm256_loadu_ps(b3);
            }
            __m256i q0 = r0 ? _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(f0, mn0), iv0), vzero), vqmax)) : _mm256_setzero_si256();
            __m256i q1 = r1 ? _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(f1, mn0), iv0), vzero), vqmax)) : _mm256_setzero_si256();
            __m256i q2 = r2 ? _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(f2, mn0), iv0), vzero), vqmax)) : _mm256_setzero_si256();
            __m256i q3 = r3 ? _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(f3, mn0), iv0), vzero), vqmax)) : _mm256_setzero_si256();
            _mm256_storeu_si256((__m256i_u *)(dst0 + (size_t)(k >> 2) * 32), _mm256_shuffle_epi8(_mm256_packus_epi16(_mm256_packus_epi32(q0, q1), _mm256_packus_epi32(q2, q3)), shuf));
        }
    }
}

__attribute__((noinline, target("avx2,fma")))
static void apply_act16_avx2_outline(__m256 *p0, __m256 *p1, int32_t act, __m256 vpw) {
    __m256 vzero = _mm256_setzero_ps(), vone = _mm256_set1_ps(1.0f);
    if (act == ACT_SILU) {
        __m256 v0 = *p0, v1 = *p1, vtwo = _mm256_set1_ps(2.0f);
        __m256 d0 = _mm256_add_ps(vone, fast_expf8_avx2(_mm256_sub_ps(vzero, v0)));
        __m256 d1 = _mm256_add_ps(vone, fast_expf8_avx2(_mm256_sub_ps(vzero, v1)));
        __m256 r0 = _mm256_rcp_ps(d0), r1 = _mm256_rcp_ps(d1);
        r0 = _mm256_mul_ps(r0, _mm256_fnmadd_ps(d0, r0, vtwo));
        r1 = _mm256_mul_ps(r1, _mm256_fnmadd_ps(d1, r1, vtwo));
        *p0 = _mm256_mul_ps(v0, r0);
        *p1 = _mm256_mul_ps(v1, r1);
    } else if (act == ACT_PRELU) {
        *p0 = _mm256_fmadd_ps(_mm256_min_ps(*p0, vzero), vpw, _mm256_max_ps(*p0, vzero));
        *p1 = _mm256_fmadd_ps(_mm256_min_ps(*p1, vzero), vpw, _mm256_max_ps(*p1, vzero));
    } else {
        *p0 = apply_act8_avx2(*p0, act, vzero, vone, vpw);
        *p1 = apply_act8_avx2(*p1, act, vzero, vone, vpw);
    }
}

__attribute__((noinline, target("avx2,fma")))
static void store_tail8_avx2(float *dst, __m256 f, int32_t rem) {
    float tmp[8];
    _mm256_storeu_ps(tmp, f);
    for (int32_t idx = 0; idx < rem; idx++) dst[idx] = tmp[idx];
}

__attribute__((target("avx2,fma")))
static inline void finish_row16_avx2(
    __m256i acc0, __m256i acc1, __m256 vws, __m256 vxs0, __m256 vxs1,
    __m256 vwm, __m256 vxm0, __m256 vxm1, __m256 vb,
    int32_t act, __m256 vzero, __m256 vpw, float *dst, int32_t rem
) {
    __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_mul_ps(vws, vxs0), _mm256_fmadd_ps(vwm, vxm0, vb));
    __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_mul_ps(vws, vxs1), _mm256_fmadd_ps(vwm, vxm1, vb));
    if (act == ACT_RELU) {
        f0 = _mm256_max_ps(f0, vzero);
        f1 = _mm256_max_ps(f1, vzero);
    } else if (act != ACT_NONE) {
        apply_act16_avx2_outline(&f0, &f1, act, vpw);
    }
    if (rem >= 16) {
        _mm256_storeu_ps(dst, f0);
        _mm256_storeu_ps(dst + 8, f1);
    } else {
        if (rem >= 8) {
            _mm256_storeu_ps(dst, f0);
            if (rem > 8) store_tail8_avx2(dst + 8, f1, rem - 8);
        } else {
            store_tail8_avx2(dst, f0, rem);
        }
    }
}

__attribute__((target("avx2,fma")))
static inline void finish_row8_avx2(
    __m256i acc, __m256 vws, __m256 vxs, __m256 vwm, __m256 vxm, __m256 vb,
    int32_t act, __m256 vzero, __m256 vpw, float *dst, int32_t rem
) {
    __m256 f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_mul_ps(vws, vxs), _mm256_fmadd_ps(vwm, vxm, vb));
    if (act == ACT_RELU) {
        f = _mm256_max_ps(f, vzero);
    } else if (act != ACT_NONE) {
        __m256 dummy = vzero;
        apply_act16_avx2_outline(&f, &dummy, act, vpw);
    }
    if (rem >= 8) _mm256_storeu_ps(dst, f);
    else store_tail8_avx2(dst, f, rem);
}

__attribute__((noinline, target("avx2,fma")))
static void finish_4x_avx2(
    __m256i a00, __m256i a01, __m256i a10, __m256i a11,
    __m256i a20, __m256i a21, __m256i a30, __m256i a31,
    const float *wscale, const float *wsum_scaled, const float *bias, const float *act_w,
    const float *xscale, const float *xmin,
    float *out, int32_t out_ld, int32_t m, int32_t col0, int32_t rem0, int32_t pair, int32_t act, int32_t prelu_size
) {
    __m256 vzero = _mm256_setzero_ps();
    __m256 xs0 = _mm256_loadu_ps(xscale), xm0 = _mm256_loadu_ps(xmin);
    __m256 xs1 = pair ? _mm256_loadu_ps(xscale + 8) : xs0;
    __m256 xm1 = pair ? _mm256_loadu_ps(xmin + 8) : xm0;
    __m256i accs[4][2] = {{a00, a01}, {a10, a11}, {a20, a21}, {a30, a31}};
    #pragma GCC unroll 1
    for (int32_t r = 0; r < 4; r++) {
        int32_t mr = m + r;
        __m256 ws = _mm256_set1_ps(wscale[mr]);
        __m256 wm = _mm256_set1_ps(wsum_scaled[mr]);
        __m256 vb = _mm256_set1_ps(bias ? bias[mr] : 0.0f);
        __m256 pw = _mm256_set1_ps(prelu_slope(act_w, prelu_size, mr));
        if (pair) {
            finish_row16_avx2(accs[r][0], accs[r][1], ws, xs0, xs1, wm, xm0, xm1, vb, act, vzero, pw, out + (size_t)mr * out_ld + col0, rem0);
        } else {
            finish_row8_avx2(accs[r][0], ws, xs0, wm, xm0, vb, act, vzero, pw, out + (size_t)mr * out_ld + col0, rem0);
        }
    }
}

__attribute__((noinline, target("avx2,fma")))
static void gemm_i8_avx2_u6(
    const float * restrict inp, int32_t inp_ld,
    const int8_t * restrict wq, const float * restrict wscale, const float * restrict wsum_scaled,
    const float * restrict bias, const float * restrict act_w,
    float * restrict out, int32_t out_ld, float * restrict scratch,
    int32_t M, int32_t K, int32_t N, int32_t act, int32_t prelu_size
) {
    int32_t K8 = (K + 7) & ~7;
    int32_t K8_blocks = K8 >> 3;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float *xmin_tile = scratch;
    float *xscale_tile = scratch + I8_NTILE;
    uint8_t *qx_tile = (uint8_t *)(scratch + 2 * I8_NTILE);

    for (int32_t nt = 0; nt < N; nt += I8_NTILE) {
        int32_t n_cur = N - nt;
        if (n_cur > I8_NTILE) n_cur = I8_NTILE;
        int32_t n_blocks = (n_cur + 7) >> 3;
        quant_pack_tile_avx2(inp, inp_ld, K, nt, n_cur, 63.0f, qx_tile, xmin_tile, xscale_tile);

        for (int32_t m = 0; m + 4 <= M; m += 4) {
            const i32_ua *wp = (const i32_ua *)(wq + (size_t)m * K8);
            int32_t nb = 0;
            for (; nb + 2 <= n_blocks; nb += 2) {
                const uint8_t *xa = qx_tile + (size_t)nb * K8 * 8;
                const uint8_t *xb = xa + (size_t)K8 * 8;
                __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256();
                __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
                __m256i a20 = _mm256_setzero_si256(), a21 = _mm256_setzero_si256();
                __m256i a30 = _mm256_setzero_si256(), a31 = _mm256_setzero_si256();
                const i32_ua *wc = wp;
                for (int32_t kb = 0; kb < K8_blocks; kb++) {
                    __m256i x0a = _mm256_loadu_si256((const __m256i_u *)(xa + (size_t)kb * 64));
                    __m256i x0b = _mm256_loadu_si256((const __m256i_u *)(xa + (size_t)kb * 64 + 32));
                    __m256i x1a = _mm256_loadu_si256((const __m256i_u *)(xb + (size_t)kb * 64));
                    __m256i x1b = _mm256_loadu_si256((const __m256i_u *)(xb + (size_t)kb * 64 + 32));
                    __m256i wa = _mm256_set1_epi32(wc[0]), wb = _mm256_set1_epi32(wc[4]);
                    a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(x0a, wa), _mm256_maddubs_epi16(x0b, wb)), ones16));
                    a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(x1a, wa), _mm256_maddubs_epi16(x1b, wb)), ones16));
                    wa = _mm256_set1_epi32(wc[1]); wb = _mm256_set1_epi32(wc[5]);
                    a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(x0a, wa), _mm256_maddubs_epi16(x0b, wb)), ones16));
                    a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(x1a, wa), _mm256_maddubs_epi16(x1b, wb)), ones16));
                    wa = _mm256_set1_epi32(wc[2]); wb = _mm256_set1_epi32(wc[6]);
                    a20 = _mm256_add_epi32(a20, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(x0a, wa), _mm256_maddubs_epi16(x0b, wb)), ones16));
                    a21 = _mm256_add_epi32(a21, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(x1a, wa), _mm256_maddubs_epi16(x1b, wb)), ones16));
                    wa = _mm256_set1_epi32(wc[3]); wb = _mm256_set1_epi32(wc[7]);
                    a30 = _mm256_add_epi32(a30, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(x0a, wa), _mm256_maddubs_epi16(x0b, wb)), ones16));
                    a31 = _mm256_add_epi32(a31, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(x1a, wa), _mm256_maddubs_epi16(x1b, wb)), ones16));
                    wc += 8;
                }
                int32_t col0 = nt + nb * 8;
                finish_4x_avx2(a00, a01, a10, a11, a20, a21, a30, a31, wscale, wsum_scaled, bias, act_w, xscale_tile + nb * 8, xmin_tile + nb * 8, out, out_ld, m, col0, N - col0, 1, act, prelu_size);
            }
            for (; nb < n_blocks; nb++) {
                const uint8_t *xa = qx_tile + (size_t)nb * K8 * 8;
                __m256i a00 = _mm256_setzero_si256(), a10 = _mm256_setzero_si256();
                __m256i a20 = _mm256_setzero_si256(), a30 = _mm256_setzero_si256();
                const i32_ua *wc = wp;
                for (int32_t kb = 0; kb < K8_blocks; kb++) {
                    __m256i x0a = _mm256_loadu_si256((const __m256i_u *)(xa + (size_t)kb * 64));
                    __m256i x0b = _mm256_loadu_si256((const __m256i_u *)(xa + (size_t)kb * 64 + 32));
                    a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(x0a, _mm256_set1_epi32(wc[0])), _mm256_maddubs_epi16(x0b, _mm256_set1_epi32(wc[4]))), ones16));
                    a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(x0a, _mm256_set1_epi32(wc[1])), _mm256_maddubs_epi16(x0b, _mm256_set1_epi32(wc[5]))), ones16));
                    a20 = _mm256_add_epi32(a20, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(x0a, _mm256_set1_epi32(wc[2])), _mm256_maddubs_epi16(x0b, _mm256_set1_epi32(wc[6]))), ones16));
                    a30 = _mm256_add_epi32(a30, _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(x0a, _mm256_set1_epi32(wc[3])), _mm256_maddubs_epi16(x0b, _mm256_set1_epi32(wc[7]))), ones16));
                    wc += 8;
                }
                int32_t col0 = nt + nb * 8;
                finish_4x_avx2(a00, a00, a10, a10, a20, a20, a30, a30, wscale, wsum_scaled, bias, act_w, xscale_tile + nb * 8, xmin_tile + nb * 8, out, out_ld, m, col0, N - col0, 0, act, prelu_size);
            }
        }
    }
}

#define DEFINE_GEMM_I8_VNNI(FN_NAME, TARGET_ATTR) \
__attribute__((noinline, target(TARGET_ATTR))) \
static void FN_NAME( \
    const float * restrict inp, int32_t inp_ld, \
    const int8_t * restrict wq, const float * restrict wscale, const float * restrict wsum_scaled, \
    const float * restrict bias, const float * restrict act_w, \
    float * restrict out, int32_t out_ld, float * restrict scratch, \
    int32_t M, int32_t K, int32_t N, int32_t act, int32_t prelu_size \
) { \
    int32_t K8 = (K + 7) & ~7; \
    int32_t K4_blocks = K8 >> 2; \
    float *xmin_tile = scratch; \
    float *xscale_tile = scratch + I8_NTILE; \
    uint8_t *qx_tile = (uint8_t *)(scratch + 2 * I8_NTILE); \
    for (int32_t nt = 0; nt < N; nt += I8_NTILE) { \
        int32_t n_cur = N - nt; \
        if (n_cur > I8_NTILE) n_cur = I8_NTILE; \
        int32_t n_blocks = (n_cur + 7) >> 3; \
        quant_pack_tile_avx2(inp, inp_ld, K, nt, n_cur, 255.0f, qx_tile, xmin_tile, xscale_tile); \
        for (int32_t m = 0; m + 4 <= M; m += 4) { \
            const i32_ua *wp = (const i32_ua *)(wq + (size_t)m * K8); \
            int32_t nb = 0; \
            for (; nb + 2 <= n_blocks; nb += 2) { \
                const uint8_t *xa = qx_tile + (size_t)nb * K8 * 8; \
                const uint8_t *xb = xa + (size_t)K8 * 8; \
                __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256(); \
                __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256(); \
                __m256i a20 = _mm256_setzero_si256(), a21 = _mm256_setzero_si256(); \
                __m256i a30 = _mm256_setzero_si256(), a31 = _mm256_setzero_si256(); \
                const i32_ua *wc = wp; \
                for (int32_t kb = 0; kb < K4_blocks; kb++) { \
                    __m256i vx0 = _mm256_loadu_si256((const __m256i_u *)(xa + (size_t)kb * 32)); \
                    __m256i vx1 = _mm256_loadu_si256((const __m256i_u *)(xb + (size_t)kb * 32)); \
                    __m256i w0 = _mm256_set1_epi32(wc[0]), w1 = _mm256_set1_epi32(wc[1]); \
                    __m256i w2 = _mm256_set1_epi32(wc[2]), w3 = _mm256_set1_epi32(wc[3]); \
                    wc += 4; \
                    a00 = _mm256_dpbusd_epi32(a00, vx0, w0); a01 = _mm256_dpbusd_epi32(a01, vx1, w0); \
                    a10 = _mm256_dpbusd_epi32(a10, vx0, w1); a11 = _mm256_dpbusd_epi32(a11, vx1, w1); \
                    a20 = _mm256_dpbusd_epi32(a20, vx0, w2); a21 = _mm256_dpbusd_epi32(a21, vx1, w2); \
                    a30 = _mm256_dpbusd_epi32(a30, vx0, w3); a31 = _mm256_dpbusd_epi32(a31, vx1, w3); \
                } \
                int32_t col0 = nt + nb * 8; \
                finish_4x_avx2(a00, a01, a10, a11, a20, a21, a30, a31, wscale, wsum_scaled, bias, act_w, xscale_tile + nb * 8, xmin_tile + nb * 8, out, out_ld, m, col0, N - col0, 1, act, prelu_size); \
            } \
            for (; nb < n_blocks; nb++) { \
                const uint8_t *xa = qx_tile + (size_t)nb * K8 * 8; \
                __m256i a00 = _mm256_setzero_si256(), a10 = _mm256_setzero_si256(); \
                __m256i a20 = _mm256_setzero_si256(), a30 = _mm256_setzero_si256(); \
                const i32_ua *wc = wp; \
                for (int32_t kb = 0; kb < K4_blocks; kb++) { \
                    __m256i vx0 = _mm256_loadu_si256((const __m256i_u *)(xa + (size_t)kb * 32)); \
                    a00 = _mm256_dpbusd_epi32(a00, vx0, _mm256_set1_epi32(wc[0])); \
                    a10 = _mm256_dpbusd_epi32(a10, vx0, _mm256_set1_epi32(wc[1])); \
                    a20 = _mm256_dpbusd_epi32(a20, vx0, _mm256_set1_epi32(wc[2])); \
                    a30 = _mm256_dpbusd_epi32(a30, vx0, _mm256_set1_epi32(wc[3])); \
                    wc += 4; \
                } \
                int32_t col0 = nt + nb * 8; \
                finish_4x_avx2(a00, a00, a10, a10, a20, a20, a30, a30, wscale, wsum_scaled, bias, act_w, xscale_tile + nb * 8, xmin_tile + nb * 8, out, out_ld, m, col0, N - col0, 0, act, prelu_size); \
            } \
        } \
    } \
}

DEFINE_GEMM_I8_VNNI(gemm_i8_avxvnni, "avx2,fma,avxvnni")
DEFINE_GEMM_I8_VNNI(gemm_i8_avx512vnni, "avx2,fma,avx512vl,avx512vnni")
#elif defined(__ARM_NEON)
#define I8_NTILE 32

__attribute__((noinline))
static void quant_pack_tile_neon_s7(
    const float * restrict inp, int32_t inp_ld, int32_t K, int32_t nt, int32_t n_cur,
    int8_t * restrict qx_tile, float * restrict xscale_tile
) {
    // Последовательная упаковка [n_blk16, K4, 16] без транспонирования: qx_tile (<=16 КБ) держится в 32 КБ L1D A53.
    int32_t K4 = (K + 3) & ~3;
    float32x4_t v63 = vdupq_n_f32(63.0f), vm63 = vdupq_n_f32(-63.0f), vinv63 = vdupq_n_f32(1.0f / 63.0f);
    size_t blk_stride = (size_t)K4 * 16;
    if (n_cur == 32) {
        float32x4_t m0 = vdupq_n_f32(1e-7f), m1 = m0, m2 = m0, m3 = m0;
        float32x4_t m4 = m0, m5 = m0, m6 = m0, m7 = m0;
        for (int32_t k = 0; k < K; k++) {
            const float *r = inp + (size_t)k * inp_ld + nt;
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(r)));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(r + 4)));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(r + 8)));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(r + 12)));
            m4 = vmaxq_f32(m4, vabsq_f32(vld1q_f32(r + 16)));
            m5 = vmaxq_f32(m5, vabsq_f32(vld1q_f32(r + 20)));
            m6 = vmaxq_f32(m6, vabsq_f32(vld1q_f32(r + 24)));
            m7 = vmaxq_f32(m7, vabsq_f32(vld1q_f32(r + 28)));
        }
        vst1q_f32(xscale_tile, vmulq_f32(m0, vinv63));
        vst1q_f32(xscale_tile + 4, vmulq_f32(m1, vinv63));
        vst1q_f32(xscale_tile + 8, vmulq_f32(m2, vinv63));
        vst1q_f32(xscale_tile + 12, vmulq_f32(m3, vinv63));
        vst1q_f32(xscale_tile + 16, vmulq_f32(m4, vinv63));
        vst1q_f32(xscale_tile + 20, vmulq_f32(m5, vinv63));
        vst1q_f32(xscale_tile + 24, vmulq_f32(m6, vinv63));
        vst1q_f32(xscale_tile + 28, vmulq_f32(m7, vinv63));
        float32x4_t iv0 = vmulq_f32(v63, fast_rcp4_neon_1step(m0)), iv1 = vmulq_f32(v63, fast_rcp4_neon_1step(m1));
        float32x4_t iv2 = vmulq_f32(v63, fast_rcp4_neon_1step(m2)), iv3 = vmulq_f32(v63, fast_rcp4_neon_1step(m3));
        float32x4_t iv4 = vmulq_f32(v63, fast_rcp4_neon_1step(m4)), iv5 = vmulq_f32(v63, fast_rcp4_neon_1step(m5));
        float32x4_t iv6 = vmulq_f32(v63, fast_rcp4_neon_1step(m6)), iv7 = vmulq_f32(v63, fast_rcp4_neon_1step(m7));
        int8_t *d0 = qx_tile, *d1 = qx_tile + blk_stride;
        for (int32_t k = 0; k < K; k++) {
            const float *r = inp + (size_t)k * inp_ld + nt;
            int32x4_t q0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r),      iv0), vm63), v63));
            int32x4_t q1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r + 4),  iv1), vm63), v63));
            int32x4_t q2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r + 8),  iv2), vm63), v63));
            int32x4_t q3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r + 12), iv3), vm63), v63));
            int16x8_t p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int16x8_t p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            vst1q_s8(d0 + (size_t)k * 16, vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
            int32x4_t q4 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r + 16), iv4), vm63), v63));
            int32x4_t q5 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r + 20), iv5), vm63), v63));
            int32x4_t q6 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r + 24), iv6), vm63), v63));
            int32x4_t q7 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r + 28), iv7), vm63), v63));
            int16x8_t p45 = vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5));
            int16x8_t p67 = vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7));
            vst1q_s8(d1 + (size_t)k * 16, vcombine_s8(vqmovn_s16(p45), vqmovn_s16(p67)));
        }
        int8x16_t z16 = vdupq_n_s8(0);
        for (int32_t k = K; k < K4; k++) {
            vst1q_s8(d0 + (size_t)k * 16, z16);
            vst1q_s8(d1 + (size_t)k * 16, z16);
        }
        return;
    }
    int32_t sub = 0;
    for (; sub + 16 <= n_cur; sub += 16) {
        float32x4_t m0 = vdupq_n_f32(1e-7f), m1 = m0, m2 = m0, m3 = m0;
        for (int32_t k = 0; k < K; k++) {
            const float *r = inp + (size_t)k * inp_ld + nt + sub;
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(r)));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(r + 4)));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(r + 8)));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(r + 12)));
        }
        vst1q_f32(xscale_tile + sub, vmulq_f32(m0, vinv63));
        vst1q_f32(xscale_tile + sub + 4, vmulq_f32(m1, vinv63));
        vst1q_f32(xscale_tile + sub + 8, vmulq_f32(m2, vinv63));
        vst1q_f32(xscale_tile + sub + 12, vmulq_f32(m3, vinv63));
        float32x4_t iv0 = vmulq_f32(v63, fast_rcp4_neon_1step(m0)), iv1 = vmulq_f32(v63, fast_rcp4_neon_1step(m1));
        float32x4_t iv2 = vmulq_f32(v63, fast_rcp4_neon_1step(m2)), iv3 = vmulq_f32(v63, fast_rcp4_neon_1step(m3));
        int8_t *d0 = qx_tile + (size_t)(sub >> 4) * blk_stride;
        for (int32_t k = 0; k < K; k++) {
            const float *r = inp + (size_t)k * inp_ld + nt + sub;
            int32x4_t q0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r),      iv0), vm63), v63));
            int32x4_t q1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r + 4),  iv1), vm63), v63));
            int32x4_t q2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r + 8),  iv2), vm63), v63));
            int32x4_t q3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r + 12), iv3), vm63), v63));
            int16x8_t p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int16x8_t p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            vst1q_s8(d0 + (size_t)k * 16, vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
        }
        int8x16_t z16 = vdupq_n_s8(0);
        for (int32_t k = K; k < K4; k++) vst1q_s8(d0 + (size_t)k * 16, z16);
    }
    if (sub < n_cur) {
        int32_t brem = n_cur - sub;
        float tmax[16];
        for (int32_t i = 0; i < 16; i++) tmax[i] = 1e-7f;
        for (int32_t k = 0; k < K; k++) {
            const float *r = inp + (size_t)k * inp_ld + nt + sub;
            for (int32_t i = 0; i < brem; i++) {
                float av = abs_f32(r[i]);
                if (av > tmax[i]) tmax[i] = av;
            }
        }
        float32x4_t m0 = vld1q_f32(tmax), m1 = vld1q_f32(tmax + 4), m2 = vld1q_f32(tmax + 8), m3 = vld1q_f32(tmax + 12);
        vst1q_f32(xscale_tile + sub, vmulq_f32(m0, vinv63));
        vst1q_f32(xscale_tile + sub + 4, vmulq_f32(m1, vinv63));
        vst1q_f32(xscale_tile + sub + 8, vmulq_f32(m2, vinv63));
        vst1q_f32(xscale_tile + sub + 12, vmulq_f32(m3, vinv63));
        float32x4_t iv0 = vmulq_f32(v63, fast_rcp4_neon_1step(m0)), iv1 = vmulq_f32(v63, fast_rcp4_neon_1step(m1));
        float32x4_t iv2 = vmulq_f32(v63, fast_rcp4_neon_1step(m2)), iv3 = vmulq_f32(v63, fast_rcp4_neon_1step(m3));
        int8_t *d0 = qx_tile + (size_t)(sub >> 4) * blk_stride;
        for (int32_t k = 0; k < K; k++) {
            float buf[16] = {0};
            const float *r = inp + (size_t)k * inp_ld + nt + sub;
            for (int32_t i = 0; i < brem; i++) buf[i] = r[i];
            int32x4_t q0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(buf),      iv0), vm63), v63));
            int32x4_t q1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(buf + 4),  iv1), vm63), v63));
            int32x4_t q2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(buf + 8),  iv2), vm63), v63));
            int32x4_t q3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(buf + 12), iv3), vm63), v63));
            int16x8_t p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int16x8_t p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            vst1q_s8(d0 + (size_t)k * 16, vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
        }
        int8x16_t z16 = vdupq_n_s8(0);
        for (int32_t k = K; k < K4; k++) vst1q_s8(d0 + (size_t)k * 16, z16);
    }
}

__attribute__((noinline))
static void quant_pack_tile_neon_s8_k4(
    const float * restrict inp, int32_t inp_ld, int32_t K, int32_t nt, int32_t n_cur,
    int8_t * restrict qx_tile, float * restrict xscale_tile
) {
    int32_t K8 = (K + 7) & ~7;
    float32x4_t v127 = vdupq_n_f32(127.0f), vm127 = vdupq_n_f32(-127.0f), vinv127 = vdupq_n_f32(1.0f / 127.0f);
    for (int32_t sub = 0; sub < n_cur; sub += 4) {
        int32_t brem = n_cur - sub;
        float32x4_t m0 = vdupq_n_f32(1e-7f);
        if (brem >= 4) {
            for (int32_t k = 0; k < K; k++) m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(inp + (size_t)k * inp_ld + nt + sub)));
        } else {
            float tmax[4] = {1e-7f, 1e-7f, 1e-7f, 1e-7f};
            for (int32_t k = 0; k < K; k++) {
                const float *r = inp + (size_t)k * inp_ld + nt + sub;
                for (int32_t idx = 0; idx < brem; idx++) { float av = abs_f32(r[idx]); if (av > tmax[idx]) tmax[idx] = av; }
            }
            m0 = vld1q_f32(tmax);
        }
        vst1q_f32(xscale_tile + sub, vmulq_f32(m0, vinv127));
        float32x4_t iv0 = vmulq_f32(v127, fast_rcp4_neon(m0));
        int8_t *d0 = qx_tile + (size_t)(sub >> 2) * K8 * 4;
        for (int32_t k = 0; k < K8; k += 4) {
            const float *r0 = (k < K) ? (inp + (size_t)k * inp_ld + nt + sub) : NULL;
            const float *r1 = (k + 1 < K) ? (inp + (size_t)(k + 1) * inp_ld + nt + sub) : NULL;
            const float *r2 = (k + 2 < K) ? (inp + (size_t)(k + 2) * inp_ld + nt + sub) : NULL;
            const float *r3 = (k + 3 < K) ? (inp + (size_t)(k + 3) * inp_ld + nt + sub) : NULL;
            int32x4_t q0 = vdupq_n_s32(0), q1 = vdupq_n_s32(0), q2 = vdupq_n_s32(0), q3 = vdupq_n_s32(0);
            if (brem >= 4) {
                if (r0) q0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r0), iv0), vm127), v127));
                if (r1) q1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r1), iv0), vm127), v127));
                if (r2) q2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r2), iv0), vm127), v127));
                if (r3) q3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(r3), iv0), vm127), v127));
            } else {
                float b0[4] = {0}, b1[4] = {0}, b2[4] = {0}, b3[4] = {0};
                for (int32_t idx = 0; idx < brem; idx++) {
                    if (r0) b0[idx] = r0[idx];
                    if (r1) b1[idx] = r1[idx];
                    if (r2) b2[idx] = r2[idx];
                    if (r3) b3[idx] = r3[idx];
                }
                if (r0) q0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(b0), iv0), vm127), v127));
                if (r1) q1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(b1), iv0), vm127), v127));
                if (r2) q2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(b2), iv0), vm127), v127));
                if (r3) q3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(b3), iv0), vm127), v127));
            }
            int8x8_t p01 = vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)));
            int8x8_t p23 = vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)));
            int8x8_t t01 = vzip1_s8(p01, vext_s8(p01, p01, 4));
            int8x8_t t23 = vzip1_s8(p23, vext_s8(p23, p23, 4));
            int16x4_t u01 = vreinterpret_s16_s8(t01), u23 = vreinterpret_s16_s8(t23);
            int8x16_t packed = vcombine_s8(
                vreinterpret_s8_s16(vzip1_s16(u01, u23)),
                vreinterpret_s8_s16(vzip2_s16(u01, u23))
            );
            vst1q_s8(d0 + (size_t)(k >> 2) * 16, packed);
        }
    }
}

static inline void finish_row4_neon(
    int32x4_t acc, float32x4_t vws, float32x4_t vxs, float32x4_t vb,
    int32_t act, float32x4_t vzero, float32x4_t vpw,
    float *dst, int32_t rem
) {
    float32x4_t f = vfmaq_f32(vb, vcvtq_f32_s32(acc), vmulq_f32(vws, vxs));
    if (act != ACT_NONE) f = apply_act4_neon(f, act, vzero, vpw);
    if (rem >= 4) {
        vst1q_f32(dst, f);
    } else {
        float tmp[4];
        vst1q_f32(tmp, f);
        for (int32_t idx = 0; idx < rem; idx++) dst[idx] = tmp[idx];
    }
}

__attribute__((noinline))
static void apply_act8_neon_outline(float32x4_t *p0, float32x4_t *p1, int32_t act, const float *act_w, int32_t prelu_size, int32_t mr) {
    if (act == ACT_SILU) {
        fast_silu_x2_neon(*p0, *p1, p0, p1);
    } else {
        float32x4_t vzero = vdupq_n_f32(0.0f), vpw = vdupq_n_f32(prelu_slope(act_w, prelu_size, mr));
        *p0 = apply_act4_neon(*p0, act, vzero, vpw);
        *p1 = apply_act4_neon(*p1, act, vzero, vpw);
    }
}

static inline void finish_row8_neon_fast(
    int32x4_t acc0, int32x4_t acc1, float ws_s, float32x4_t vxs0, float32x4_t vxs1,
    float vb_s, int32_t act, const float *act_w, int32_t prelu_size, int32_t mr,
    float *dst, int32_t rem
) {
    float32x4_t vws = vdupq_n_f32(ws_s), vb = vdupq_n_f32(vb_s);
    float32x4_t f0 = vfmaq_f32(vb, vcvtq_f32_s32(acc0), vmulq_f32(vws, vxs0));
    float32x4_t f1 = vfmaq_f32(vb, vcvtq_f32_s32(acc1), vmulq_f32(vws, vxs1));
    if (act == ACT_RELU) {
        float32x4_t vzero = vdupq_n_f32(0.0f);
        f0 = vmaxq_f32(f0, vzero);
        f1 = vmaxq_f32(f1, vzero);
    } else if (act == ACT_PRELU) {
        float32x4_t vzero = vdupq_n_f32(0.0f), vpw = vdupq_n_f32(prelu_slope(act_w, prelu_size, mr));
        f0 = vfmaq_f32(vmaxq_f32(f0, vzero), vminq_f32(f0, vzero), vpw);
        f1 = vfmaq_f32(vmaxq_f32(f1, vzero), vminq_f32(f1, vzero), vpw);
    } else if (act != ACT_NONE) {
        apply_act8_neon_outline(&f0, &f1, act, act_w, prelu_size, mr);
    }
    if (rem >= 8) {
        vst1q_f32(dst, f0);
        vst1q_f32(dst + 4, f1);
    } else {
        float tmp[8];
        vst1q_f32(tmp, f0);
        vst1q_f32(tmp + 4, f1);
        for (int32_t idx = 0; idx < rem; idx++) dst[idx] = tmp[idx];
    }
}

__attribute__((noinline))
static void finish_4x4_neon_tail(
    int32x4_t a00, int32x4_t a10, int32x4_t a20, int32x4_t a30,
    const float *wscale, const float *bias, const float *act_w,
    const float *xscale,
    float *out, int32_t out_ld, int32_t m, int32_t col0, int32_t rem0, int32_t act, int32_t prelu_size
) {
    float32x4_t vzero = vdupq_n_f32(0.0f), xs0 = vld1q_f32(xscale);
    int32x4_t accs[4] = {a00, a10, a20, a30};
    for (int32_t r = 0; r < 4; r++) {
        int32_t mr = m + r;
        float32x4_t ws = vdupq_n_f32(wscale[mr]);
        float32x4_t vb = vdupq_n_f32(bias ? bias[mr] : 0.0f);
        float32x4_t pw = vdupq_n_f32(prelu_slope(act_w, prelu_size, mr));
        finish_row4_neon(accs[r], ws, xs0, vb, act, vzero, pw, out + (size_t)mr * out_ld + col0, rem0);
    }
}

static inline void finish_row16_neon_fast(
    const int32_t *acc, float ws_s,
    float32x4_t vxs0, float32x4_t vxs1, float32x4_t vxs2, float32x4_t vxs3,
    float vb_s, int32_t act, const float *act_w, int32_t prelu_size, int32_t mr,
    float *dst, int32_t rem
) {
    float32x4_t vws = vdupq_n_f32(ws_s), vb = vdupq_n_f32(vb_s);
    float32x4_t f0 = vfmaq_f32(vb, vcvtq_f32_s32(vld1q_s32(acc)),      vmulq_f32(vws, vxs0));
    float32x4_t f1 = vfmaq_f32(vb, vcvtq_f32_s32(vld1q_s32(acc + 4)),  vmulq_f32(vws, vxs1));
    float32x4_t f2 = vfmaq_f32(vb, vcvtq_f32_s32(vld1q_s32(acc + 8)),  vmulq_f32(vws, vxs2));
    float32x4_t f3 = vfmaq_f32(vb, vcvtq_f32_s32(vld1q_s32(acc + 12)), vmulq_f32(vws, vxs3));
    if (act == ACT_RELU) {
        float32x4_t vzero = vdupq_n_f32(0.0f);
        f0 = vmaxq_f32(f0, vzero); f1 = vmaxq_f32(f1, vzero);
        f2 = vmaxq_f32(f2, vzero); f3 = vmaxq_f32(f3, vzero);
    } else if (act == ACT_PRELU) {
        float32x4_t vzero = vdupq_n_f32(0.0f), vpw = vdupq_n_f32(prelu_slope(act_w, prelu_size, mr));
        f0 = vfmaq_f32(vmaxq_f32(f0, vzero), vminq_f32(f0, vzero), vpw);
        f1 = vfmaq_f32(vmaxq_f32(f1, vzero), vminq_f32(f1, vzero), vpw);
        f2 = vfmaq_f32(vmaxq_f32(f2, vzero), vminq_f32(f2, vzero), vpw);
        f3 = vfmaq_f32(vmaxq_f32(f3, vzero), vminq_f32(f3, vzero), vpw);
    } else if (act != ACT_NONE) {
        apply_act8_neon_outline(&f0, &f1, act, act_w, prelu_size, mr);
        apply_act8_neon_outline(&f2, &f3, act, act_w, prelu_size, mr);
    }
    if (rem >= 16) {
        vst1q_f32(dst, f0);
        vst1q_f32(dst + 4, f1);
        vst1q_f32(dst + 8, f2);
        vst1q_f32(dst + 12, f3);
    } else {
        float tmp[16];
        vst1q_f32(tmp, f0);
        vst1q_f32(tmp + 4, f1);
        vst1q_f32(tmp + 8, f2);
        vst1q_f32(tmp + 12, f3);
        for (int32_t idx = 0; idx < rem; idx++) dst[idx] = tmp[idx];
    }
}

__attribute__((noinline))
static void gemm_i8_neon_s7(
    const float * restrict inp, int32_t inp_ld,
    const int8_t * restrict wq, const float * restrict wscale,
    const float * restrict bias, const float * restrict act_w,
    float * restrict out, int32_t out_ld, float * restrict scratch,
    int32_t M, int32_t K, int32_t N, int32_t act, int32_t prelu_size
) {
    // Микроядро 4x16 1K на чистом AArch64 NEON asm (без ldrsh/dup-GPR деградации GCC на Cortex-A53).
    int32_t K4 = (K + 3) & ~3;
    int32_t K4_blocks = K4 >> 2;
    size_t blk_stride = (size_t)K4 * 16;
    float *xscale_tile = scratch;
    int8_t *qx_tile = (int8_t *)(scratch + I8_NTILE);
    int32_t acc_buf[64] __attribute__((aligned(16)));

    for (int32_t nt = 0; nt < N; nt += I8_NTILE) {
        int32_t n_cur = N - nt;
        if (n_cur > I8_NTILE) n_cur = I8_NTILE;
        int32_t n_blks = (n_cur + 15) >> 4;
        quant_pack_tile_neon_s7(inp, inp_ld, K, nt, n_cur, qx_tile, xscale_tile);

        for (int32_t m = 0; m + 4 <= M; m += 4) {
            const int8_t *wp = wq + (size_t)m * K4;
            for (int32_t nb = 0; nb < n_blks; nb++) {
                const int8_t *px = qx_tile + (size_t)nb * blk_stride;
                const int8_t *pw = wp;
                int32_t cnt = K4_blocks;
                int32_t *po = acc_buf;
                __asm__ volatile(
                    "movi v0.4s, #0\n\t"  "movi v1.4s, #0\n\t"  "movi v2.4s, #0\n\t"  "movi v3.4s, #0\n\t"
                    "movi v4.4s, #0\n\t"  "movi v5.4s, #0\n\t"  "movi v6.4s, #0\n\t"  "movi v7.4s, #0\n\t"
                    "movi v8.4s, #0\n\t"  "movi v9.4s, #0\n\t"  "movi v10.4s, #0\n\t" "movi v11.4s, #0\n\t"
                    "movi v12.4s, #0\n\t" "movi v13.4s, #0\n\t" "movi v14.4s, #0\n\t" "movi v15.4s, #0\n\t"
                    "1:\n\t"
                    "ldr q24, [%[pw]], #16\n\t"
                    "ldr q25, [%[px]], #16\n\t"
                    "dup v26.16b, v24.b[0]\n\t" "dup v27.16b, v24.b[1]\n\t" "dup v28.16b, v24.b[2]\n\t" "dup v29.16b, v24.b[3]\n\t"
                    "smull  v16.8h, v25.8b,  v26.8b\n\t" "smull2 v17.8h, v25.16b, v26.16b\n\t"
                    "smull  v18.8h, v25.8b,  v27.8b\n\t" "smull2 v19.8h, v25.16b, v27.16b\n\t"
                    "smull  v20.8h, v25.8b,  v28.8b\n\t" "smull2 v21.8h, v25.16b, v28.16b\n\t"
                    "smull  v22.8h, v25.8b,  v29.8b\n\t" "smull2 v23.8h, v25.16b, v29.16b\n\t"
                    "ldr q25, [%[px]], #16\n\t"
                    "dup v26.16b, v24.b[4]\n\t" "dup v27.16b, v24.b[5]\n\t" "dup v28.16b, v24.b[6]\n\t" "dup v29.16b, v24.b[7]\n\t"
                    "smlal  v16.8h, v25.8b,  v26.8b\n\t" "smlal2 v17.8h, v25.16b, v26.16b\n\t"
                    "smlal  v18.8h, v25.8b,  v27.8b\n\t" "smlal2 v19.8h, v25.16b, v27.16b\n\t"
                    "smlal  v20.8h, v25.8b,  v28.8b\n\t" "smlal2 v21.8h, v25.16b, v28.16b\n\t"
                    "smlal  v22.8h, v25.8b,  v29.8b\n\t" "smlal2 v23.8h, v25.16b, v29.16b\n\t"
                    "ldr q25, [%[px]], #16\n\t"
                    "dup v26.16b, v24.b[8]\n\t" "dup v27.16b, v24.b[9]\n\t" "dup v28.16b, v24.b[10]\n\t" "dup v29.16b, v24.b[11]\n\t"
                    "smlal  v16.8h, v25.8b,  v26.8b\n\t" "smlal2 v17.8h, v25.16b, v26.16b\n\t"
                    "smlal  v18.8h, v25.8b,  v27.8b\n\t" "smlal2 v19.8h, v25.16b, v27.16b\n\t"
                    "smlal  v20.8h, v25.8b,  v28.8b\n\t" "smlal2 v21.8h, v25.16b, v28.16b\n\t"
                    "smlal  v22.8h, v25.8b,  v29.8b\n\t" "smlal2 v23.8h, v25.16b, v29.16b\n\t"
                    "ldr q25, [%[px]], #16\n\t"
                    "dup v26.16b, v24.b[12]\n\t" "dup v27.16b, v24.b[13]\n\t" "dup v28.16b, v24.b[14]\n\t" "dup v29.16b, v24.b[15]\n\t"
                    "smlal  v16.8h, v25.8b,  v26.8b\n\t" "smlal2 v17.8h, v25.16b, v26.16b\n\t"
                    "smlal  v18.8h, v25.8b,  v27.8b\n\t" "smlal2 v19.8h, v25.16b, v27.16b\n\t"
                    "smlal  v20.8h, v25.8b,  v28.8b\n\t" "smlal2 v21.8h, v25.16b, v28.16b\n\t"
                    "smlal  v22.8h, v25.8b,  v29.8b\n\t" "smlal2 v23.8h, v25.16b, v29.16b\n\t"
                    "saddw  v0.4s,  v0.4s,  v16.4h\n\t" "saddw2 v1.4s,  v1.4s,  v16.8h\n\t"
                    "saddw  v2.4s,  v2.4s,  v17.4h\n\t" "saddw2 v3.4s,  v3.4s,  v17.8h\n\t"
                    "saddw  v4.4s,  v4.4s,  v18.4h\n\t" "saddw2 v5.4s,  v5.4s,  v18.8h\n\t"
                    "saddw  v6.4s,  v6.4s,  v19.4h\n\t" "saddw2 v7.4s,  v7.4s,  v19.8h\n\t"
                    "saddw  v8.4s,  v8.4s,  v20.4h\n\t" "saddw2 v9.4s,  v9.4s,  v20.8h\n\t"
                    "saddw  v10.4s, v10.4s, v21.4h\n\t" "saddw2 v11.4s, v11.4s, v21.8h\n\t"
                    "saddw  v12.4s, v12.4s, v22.4h\n\t" "saddw2 v13.4s, v13.4s, v22.8h\n\t"
                    "saddw  v14.4s, v14.4s, v23.4h\n\t" "saddw2 v15.4s, v15.4s, v23.8h\n\t"
                    "subs %w[cnt], %w[cnt], #1\n\t"
                    "b.ne 1b\n\t"
                    "st1 {v0.4s, v1.4s, v2.4s, v3.4s}, [%[po]], #64\n\t"
                    "st1 {v4.4s, v5.4s, v6.4s, v7.4s}, [%[po]], #64\n\t"
                    "st1 {v8.4s, v9.4s, v10.4s, v11.4s}, [%[po]], #64\n\t"
                    "st1 {v12.4s, v13.4s, v14.4s, v15.4s}, [%[po]]\n\t"
                    : [px] "+r"(px), [pw] "+r"(pw), [cnt] "+r"(cnt), [po] "+r"(po)
                    :
                    : "cc", "memory",
                      "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
                      "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29"
                );
                int32_t col0 = nt + nb * 16, rem0 = N - col0;
                const float *xs = xscale_tile + nb * 16;
                float32x4_t xs0 = vld1q_f32(xs), xs1 = vld1q_f32(xs + 4);
                float32x4_t xs2 = vld1q_f32(xs + 8), xs3 = vld1q_f32(xs + 12);
                finish_row16_neon_fast(acc_buf,      wscale[m],     xs0, xs1, xs2, xs3, bias ? bias[m]     : 0.0f, act, act_w, prelu_size, m,     out + (size_t)m * out_ld + col0,       rem0);
                finish_row16_neon_fast(acc_buf + 16, wscale[m + 1], xs0, xs1, xs2, xs3, bias ? bias[m + 1] : 0.0f, act, act_w, prelu_size, m + 1, out + (size_t)(m + 1) * out_ld + col0, rem0);
                finish_row16_neon_fast(acc_buf + 32, wscale[m + 2], xs0, xs1, xs2, xs3, bias ? bias[m + 2] : 0.0f, act, act_w, prelu_size, m + 2, out + (size_t)(m + 2) * out_ld + col0, rem0);
                finish_row16_neon_fast(acc_buf + 48, wscale[m + 3], xs0, xs1, xs2, xs3, bias ? bias[m + 3] : 0.0f, act, act_w, prelu_size, m + 3, out + (size_t)(m + 3) * out_ld + col0, rem0);
            }
        }
    }
}

static inline void load_3x3_s1_single(
    const float *row, int32_t W, int32_t ox0, int32_t mode,
    int32_t src_start, int32_t dst_skip, int32_t copy_cnt, float *rbuf,
    float32x4_t *k0, float32x4_t *k1, float32x4_t *k2
) {
    float32x4_t vzero = vdupq_n_f32(0.0f);
    if (mode == 2) {
        float32x4_t v0 = vld1q_f32(row), v1 = vld1q_f32(row + 4), v2 = vld1q_f32(row + 8), v3 = vld1q_f32(row + 12);
        float32x4_t v4 = vdupq_n_f32(row[16]);
        k0[0] = vextq_f32(vzero, v0, 3); k0[1] = vextq_f32(v0, v1, 3); k0[2] = vextq_f32(v1, v2, 3); k0[3] = vextq_f32(v2, v3, 3);
        k1[0] = v0; k1[1] = v1; k1[2] = v2; k1[3] = v3;
        k2[0] = vextq_f32(v0, v1, 1); k2[1] = vextq_f32(v1, v2, 1); k2[2] = vextq_f32(v2, v3, 1); k2[3] = vextq_f32(v3, v4, 1);
        return;
    }
    const float *rp;
    float32x4_t v4;
    if (mode == 1) {
        rp = row + ox0 - 1;
        v4 = vcombine_f32(vld1_f32(rp + 16), vdup_n_f32(0.0f));
    } else if (mode == 3) {
        rp = row + ox0 - 1;
        v4 = vsetq_lane_f32(row[W - 1], vzero, 0);
    } else {
        memset(rbuf, 0, 20 * sizeof(float));
        if (copy_cnt > 0) memcpy(rbuf + dst_skip, row + src_start, (size_t)copy_cnt * sizeof(float));
        rp = rbuf;
        v4 = vcombine_f32(vld1_f32(rp + 16), vdup_n_f32(0.0f));
    }
    float32x4_t v0 = vld1q_f32(rp), v1 = vld1q_f32(rp + 4), v2 = vld1q_f32(rp + 8), v3 = vld1q_f32(rp + 12);
    k0[0] = v0; k0[1] = v1; k0[2] = v2; k0[3] = v3;
    k1[0] = vextq_f32(v0, v1, 1); k1[1] = vextq_f32(v1, v2, 1); k1[2] = vextq_f32(v2, v3, 1); k1[3] = vextq_f32(v3, v4, 1);
    k2[0] = vextq_f32(v0, v1, 2); k2[1] = vextq_f32(v1, v2, 2); k2[2] = vextq_f32(v2, v3, 2); k2[3] = vextq_f32(v3, v4, 2);
}

static inline void load_3x3_s2_single(
    const float *row, int32_t W, int32_t ox0, int32_t mode,
    int32_t src_start, int32_t dst_skip, int32_t copy_cnt, float *rbuf,
    float32x4_t *k0, float32x4_t *k1, float32x4_t *k2
) {
    float32x4_t vzero = vdupq_n_f32(0.0f);
    if (mode == 2) {
        float32x4x2_t p0 = vld2q_f32(row), p1 = vld2q_f32(row + 8), p2 = vld2q_f32(row + 16), p3 = vld2q_f32(row + 24);
        k0[0] = vextq_f32(vzero, p0.val[1], 3); k0[1] = vextq_f32(p0.val[1], p1.val[1], 3);
        k0[2] = vextq_f32(p1.val[1], p2.val[1], 3); k0[3] = vextq_f32(p2.val[1], p3.val[1], 3);
        k1[0] = p0.val[0]; k1[1] = p1.val[0]; k1[2] = p2.val[0]; k1[3] = p3.val[0];
        k2[0] = p0.val[1]; k2[1] = p1.val[1]; k2[2] = p2.val[1]; k2[3] = p3.val[1];
        return;
    }
    const float *rp;
    float32x4_t v4;
    if (mode == 1) {
        rp = row + ox0 * 2 - 1;
        v4 = vdupq_n_f32(ox0 * 2 + 31 < W ? row[ox0 * 2 + 31] : 0.0f);
    } else {
        memset(rbuf, 0, 36 * sizeof(float));
        if (copy_cnt > 0) memcpy(rbuf + dst_skip, row + src_start, (size_t)copy_cnt * sizeof(float));
        rp = rbuf;
        v4 = vdupq_n_f32(rp[32]);
    }
    float32x4x2_t p0 = vld2q_f32(rp), p1 = vld2q_f32(rp + 8), p2 = vld2q_f32(rp + 16), p3 = vld2q_f32(rp + 24);
    k0[0] = p0.val[0]; k0[1] = p1.val[0]; k0[2] = p2.val[0]; k0[3] = p3.val[0];
    k1[0] = p0.val[1]; k1[1] = p1.val[1]; k1[2] = p2.val[1]; k1[3] = p3.val[1];
    k2[0] = vextq_f32(p0.val[0], p1.val[0], 1); k2[1] = vextq_f32(p1.val[0], p2.val[0], 1);
    k2[2] = vextq_f32(p2.val[0], p3.val[0], 1); k2[3] = vextq_f32(p3.val[0], v4, 1);
}

static inline void load_3x3_multi(
    const float *ic, int32_t H, int32_t W, int32_t s, int32_t ky,
    int32_t seg_cnt, const int32_t *seg_iy, const int32_t *seg_ox, const int32_t *seg_len, const int32_t *seg_dst,
    float *f0, float *f1, float *f2,
    float32x4_t *k0, float32x4_t *k1, float32x4_t *k2
) {
    for (int32_t g = 0; g < seg_cnt; g++) {
        int32_t sy = seg_iy[g] - 1 + ky;
        int32_t dst0 = seg_dst[g], slen = seg_len[g], sox = seg_ox[g];
        if (sy < 0 || sy >= H) {
            memset(f0 + dst0, 0, (size_t)slen * sizeof(float));
            memset(f1 + dst0, 0, (size_t)slen * sizeof(float));
            memset(f2 + dst0, 0, (size_t)slen * sizeof(float));
            continue;
        }
        const float *row = ic + (size_t)sy * W;
        if (s == 1) {
            memcpy(f1 + dst0, row + sox, (size_t)slen * sizeof(float));
            if (sox > 0) memcpy(f0 + dst0, row + sox - 1, (size_t)slen * sizeof(float));
            else { f0[dst0] = 0.0f; if (slen > 1) memcpy(f0 + dst0 + 1, row, (size_t)(slen - 1) * sizeof(float)); }
            if (sox + slen < W) memcpy(f2 + dst0, row + sox + 1, (size_t)slen * sizeof(float));
            else {
                int32_t n = W - 1 - sox;
                if (n > 0) memcpy(f2 + dst0, row + sox + 1, (size_t)n * sizeof(float));
                f2[dst0 + slen - 1] = 0.0f;
            }
        } else {
            for (int32_t u = 0; u < slen; u++) {
                int32_t ix = (sox + u) * 2;
                f0[dst0 + u] = ix > 0 ? row[ix - 1] : 0.0f;
                f1[dst0 + u] = row[ix];
                f2[dst0 + u] = ix + 1 < W ? row[ix + 1] : 0.0f;
            }
        }
    }
    for (int32_t i = 0; i < 4; i++) {
        k0[i] = vld1q_f32(f0 + i * 4);
        k1[i] = vld1q_f32(f1 + i * 4);
        k2[i] = vld1q_f32(f2 + i * 4);
    }
}

__attribute__((noinline))
static void quant_pack_3x3_tile_neon_s7(
    const float * restrict inp, const float * restrict px_max, int32_t C, int32_t H, int32_t W, int32_t ow, int32_t s,
    int32_t nt, int32_t n_cur, int8_t * restrict qx_tile, float * restrict xscale_tile
) {
    // Однопроходное прямое квантование окон 3x3 p=1 по предвычисленному px_max[H*W] (без im2col и без 1-го прохода по C).
    int32_t K = C * 9, K4 = (K + 3) & ~3, HW = H * W;
    size_t blk_stride = (size_t)K4 * 16;
    float32x4_t v63 = vdupq_n_f32(63.0f), vinv63 = vdupq_n_f32(1.0f / 63.0f);
    int8x16_t z16 = vdupq_n_s8(0);
    float rbuf[36] __attribute__((aligned(16)));
    float f0[16] __attribute__((aligned(16))), f1[16] __attribute__((aligned(16))), f2[16] __attribute__((aligned(16)));

    for (int32_t sub = 0; sub < n_cur; sub += 16) {
        int32_t pos = nt + sub;
        int32_t brem = n_cur - sub;
        if (brem > 16) brem = 16;
        int8_t *dst = qx_tile + (size_t)(sub >> 4) * blk_stride;
        int32_t oy0 = pos / ow, ox0 = pos - oy0 * ow;
        int32_t single_row = (ox0 + brem <= ow);
        int32_t iy = oy0 * s;
        int32_t mode = 0, src_start = 0, dst_skip = 0, copy_cnt = 0;
        int32_t seg_iy[16], seg_ox[16], seg_len[16], seg_dst[16], seg_cnt = 0;

        if (single_row) {
            if (s == 1) {
                if (brem == 16 && ox0 > 0 && ox0 + 17 <= W) mode = 1;
                else if (brem == 16 && ox0 == 0 && W >= 17) mode = 2;
                else if (brem == 16 && ox0 > 0 && ox0 + 16 == W) mode = 3;
                else {
                    src_start = ox0 > 0 ? ox0 - 1 : 0;
                    dst_skip = ox0 > 0 ? 0 : 1;
                    int32_t src_end = ox0 + brem + 1 < W ? ox0 + brem + 1 : W;
                    copy_cnt = src_end - src_start;
                }
            } else {
                if (brem == 16 && ox0 > 0 && ox0 * 2 + 30 < W) mode = 1;
                else if (brem == 16 && ox0 == 0 && W >= 32) mode = 2;
                else {
                    src_start = ox0 > 0 ? ox0 * 2 - 1 : 0;
                    dst_skip = ox0 > 0 ? 0 : 1;
                    int32_t src_end = ox0 * 2 + brem * 2 < W ? ox0 * 2 + brem * 2 : W;
                    copy_cnt = src_end - src_start;
                }
            }
        } else {
            int32_t rem = brem, p_cur = pos;
            while (rem > 0) {
                int32_t r_oy = p_cur / ow, r_ox = p_cur - r_oy * ow;
                int32_t take = ow - r_ox;
                if (take > rem) take = rem;
                seg_iy[seg_cnt] = r_oy * s;
                seg_ox[seg_cnt] = r_ox;
                seg_len[seg_cnt] = take;
                seg_dst[seg_cnt] = brem - rem;
                seg_cnt++;
                p_cur += take;
                rem -= take;
            }
            for (int32_t u = brem; u < 16; u++) { f0[u] = 0.0f; f1[u] = 0.0f; f2[u] = 0.0f; }
        }

        // Максимум по 3x3 берётся из 1-канальной карты px_max (компактный цикл без дублирования load_3x3_*).
        float pm[16] __attribute__((aligned(16)));
        for (int32_t u = 0; u < 16; u++) pm[u] = 1e-7f;
        for (int32_t u = 0; u < brem; u++) {
            int32_t pu = pos + u, r_oy = pu / ow, r_ox = pu - r_oy * ow;
            int32_t y_c = r_oy * s, x_c = r_ox * s;
            float mv = 1e-7f;
            int32_t y0 = y_c > 0 ? y_c - 1 : 0, y1 = y_c + 1 < H ? y_c + 1 : H - 1;
            int32_t x0 = x_c > 0 ? x_c - 1 : 0, x1 = x_c + 1 < W ? x_c + 1 : W - 1;
            for (int32_t sy = y0; sy <= y1; sy++) {
                const float *pr = px_max + (size_t)sy * W;
                for (int32_t sx = x0; sx <= x1; sx++) {
                    if (pr[sx] > mv) mv = pr[sx];
                }
            }
            pm[u] = mv;
        }
        float32x4_t m0 = vld1q_f32(pm), m1 = vld1q_f32(pm + 4), m2 = vld1q_f32(pm + 8), m3 = vld1q_f32(pm + 12);
        vst1q_f32(xscale_tile + sub,      vmulq_f32(m0, vinv63));
        vst1q_f32(xscale_tile + sub + 4,  vmulq_f32(m1, vinv63));
        vst1q_f32(xscale_tile + sub + 8,  vmulq_f32(m2, vinv63));
        vst1q_f32(xscale_tile + sub + 12, vmulq_f32(m3, vinv63));
        float32x4_t iv0 = vmulq_f32(v63, fast_rcp4_neon_1step(m0)), iv1 = vmulq_f32(v63, fast_rcp4_neon_1step(m1));
        float32x4_t iv2 = vmulq_f32(v63, fast_rcp4_neon_1step(m2)), iv3 = vmulq_f32(v63, fast_rcp4_neon_1step(m3));

        #define Q16_STORE(OUT_P, V) do { \
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32((V)[0], iv0)); \
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32((V)[1], iv1)); \
            int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32((V)[2], iv2)); \
            int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32((V)[3], iv3)); \
            vst1q_s8((OUT_P), vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))), \
                                          vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3))))); \
        } while (0)

        for (int32_t c = 0; c < C; c++) {
            const float *ic = inp + (size_t)c * HW;
            for (int32_t ky = 0; ky < 3; ky++) {
                int8_t *kd = dst + (size_t)(c * 9 + ky * 3) * 16;
                float32x4_t k0[4], k1[4], k2[4];
                if (single_row) {
                    int32_t sy = iy - 1 + ky;
                    if (sy < 0 || sy >= H) {
                        vst1q_s8(kd, z16); vst1q_s8(kd + 16, z16); vst1q_s8(kd + 32, z16);
                        continue;
                    }
                    const float *row = ic + (size_t)sy * W;
                    if (s == 1) load_3x3_s1_single(row, W, ox0, mode, src_start, dst_skip, copy_cnt, rbuf, k0, k1, k2);
                    else load_3x3_s2_single(row, W, ox0, mode, src_start, dst_skip, copy_cnt, rbuf, k0, k1, k2);
                } else {
                    load_3x3_multi(ic, H, W, s, ky, seg_cnt, seg_iy, seg_ox, seg_len, seg_dst, f0, f1, f2, k0, k1, k2);
                }
                Q16_STORE(kd, k0);
                Q16_STORE(kd + 16, k1);
                Q16_STORE(kd + 32, k2);
            }
        }
        #undef Q16_STORE
        for (int32_t k = K; k < K4; k++) vst1q_s8(dst + (size_t)k * 16, z16);
    }
}

__attribute__((noinline))
static void gemm_i8_3x3_p1_neon_s7(
    const float * restrict inp, int32_t C, int32_t H, int32_t W, int32_t s,
    const MegaOp *op, const float * restrict bias,
    float * restrict out, float * restrict scratch
) {
    // Отдельная функция для прямого 3x3 p=1: не меняет распределение регистров в 1x1 gemm_i8_neon_s7.
    int32_t oh = (H + 2 - 3) / s + 1, ow = (W + 2 - 3) / s + 1, N = oh * ow, HW = H * W;
    int32_t M = op->cout, K = C * 9, K4 = (K + 3) & ~3, K4_blocks = K4 >> 2;
    size_t blk_stride = (size_t)K4 * 16;
    const int8_t *wq = op->wq;
    const float *wscale = op->wscale, *act_w = op->act_w;
    int32_t act = op->act, prelu_size = op->prelu_size;
    float *xscale_tile = scratch;
    int8_t *qx_tile = (int8_t *)(scratch + I8_NTILE);
    float *px_max = scratch + (2 * I8_NTILE) + ((size_t)I8_NTILE * ((K + 7) & ~7) + 3) / 4 + 16;
    int32_t acc_buf[64] __attribute__((aligned(16)));

    // 1 проход по входу: попиксельный max_c |inp[c, y, x]| для снятия первого прохода в квантовании окон.
    float32x4_t veps = vdupq_n_f32(1e-7f);
    int32_t i = 0;
    for (; i + 8 <= HW; i += 8) {
        vst1q_f32(px_max + i,     vmaxq_f32(veps, vabsq_f32(vld1q_f32(inp + i))));
        vst1q_f32(px_max + i + 4, vmaxq_f32(veps, vabsq_f32(vld1q_f32(inp + i + 4))));
    }
    for (; i < HW; i++) { float av = abs_f32(inp[i]); px_max[i] = av > 1e-7f ? av : 1e-7f; }
    for (int32_t c = 1; c < C; c++) {
        const float *ic = inp + (size_t)c * HW;
        i = 0;
        for (; i + 8 <= HW; i += 8) {
            vst1q_f32(px_max + i,     vmaxq_f32(vld1q_f32(px_max + i),     vabsq_f32(vld1q_f32(ic + i))));
            vst1q_f32(px_max + i + 4, vmaxq_f32(vld1q_f32(px_max + i + 4), vabsq_f32(vld1q_f32(ic + i + 4))));
        }
        for (; i < HW; i++) { float av = abs_f32(ic[i]); if (av > px_max[i]) px_max[i] = av; }
    }

    for (int32_t nt = 0; nt < N; nt += I8_NTILE) {
        int32_t n_cur = N - nt;
        if (n_cur > I8_NTILE) n_cur = I8_NTILE;
        int32_t n_blks = (n_cur + 15) >> 4;
        quant_pack_3x3_tile_neon_s7(inp, px_max, C, H, W, ow, s, nt, n_cur, qx_tile, xscale_tile);

        for (int32_t m = 0; m + 4 <= M; m += 4) {
            const int8_t *wp = wq + (size_t)m * K4;
            for (int32_t nb = 0; nb < n_blks; nb++) {
                const int8_t *px = qx_tile + (size_t)nb * blk_stride;
                const int8_t *pw = wp;
                int32_t cnt = K4_blocks;
                int32_t *po = acc_buf;
                __asm__ volatile(
                    "movi v0.4s, #0\n\t"  "movi v1.4s, #0\n\t"  "movi v2.4s, #0\n\t"  "movi v3.4s, #0\n\t"
                    "movi v4.4s, #0\n\t"  "movi v5.4s, #0\n\t"  "movi v6.4s, #0\n\t"  "movi v7.4s, #0\n\t"
                    "movi v8.4s, #0\n\t"  "movi v9.4s, #0\n\t"  "movi v10.4s, #0\n\t" "movi v11.4s, #0\n\t"
                    "movi v12.4s, #0\n\t" "movi v13.4s, #0\n\t" "movi v14.4s, #0\n\t" "movi v15.4s, #0\n\t"
                    "1:\n\t"
                    "ldr q24, [%[pw]], #16\n\t"
                    "ldr q25, [%[px]], #16\n\t"
                    "dup v26.16b, v24.b[0]\n\t" "dup v27.16b, v24.b[1]\n\t" "dup v28.16b, v24.b[2]\n\t" "dup v29.16b, v24.b[3]\n\t"
                    "smull  v16.8h, v25.8b,  v26.8b\n\t" "smull2 v17.8h, v25.16b, v26.16b\n\t"
                    "smull  v18.8h, v25.8b,  v27.8b\n\t" "smull2 v19.8h, v25.16b, v27.16b\n\t"
                    "smull  v20.8h, v25.8b,  v28.8b\n\t" "smull2 v21.8h, v25.16b, v28.16b\n\t"
                    "smull  v22.8h, v25.8b,  v29.8b\n\t" "smull2 v23.8h, v25.16b, v29.16b\n\t"
                    "ldr q25, [%[px]], #16\n\t"
                    "dup v26.16b, v24.b[4]\n\t" "dup v27.16b, v24.b[5]\n\t" "dup v28.16b, v24.b[6]\n\t" "dup v29.16b, v24.b[7]\n\t"
                    "smlal  v16.8h, v25.8b,  v26.8b\n\t" "smlal2 v17.8h, v25.16b, v26.16b\n\t"
                    "smlal  v18.8h, v25.8b,  v27.8b\n\t" "smlal2 v19.8h, v25.16b, v27.16b\n\t"
                    "smlal  v20.8h, v25.8b,  v28.8b\n\t" "smlal2 v21.8h, v25.16b, v28.16b\n\t"
                    "smlal  v22.8h, v25.8b,  v29.8b\n\t" "smlal2 v23.8h, v25.16b, v29.16b\n\t"
                    "ldr q25, [%[px]], #16\n\t"
                    "dup v26.16b, v24.b[8]\n\t" "dup v27.16b, v24.b[9]\n\t" "dup v28.16b, v24.b[10]\n\t" "dup v29.16b, v24.b[11]\n\t"
                    "smlal  v16.8h, v25.8b,  v26.8b\n\t" "smlal2 v17.8h, v25.16b, v26.16b\n\t"
                    "smlal  v18.8h, v25.8b,  v27.8b\n\t" "smlal2 v19.8h, v25.16b, v27.16b\n\t"
                    "smlal  v20.8h, v25.8b,  v28.8b\n\t" "smlal2 v21.8h, v25.16b, v28.16b\n\t"
                    "smlal  v22.8h, v25.8b,  v29.8b\n\t" "smlal2 v23.8h, v25.16b, v29.16b\n\t"
                    "ldr q25, [%[px]], #16\n\t"
                    "dup v26.16b, v24.b[12]\n\t" "dup v27.16b, v24.b[13]\n\t" "dup v28.16b, v24.b[14]\n\t" "dup v29.16b, v24.b[15]\n\t"
                    "smlal  v16.8h, v25.8b,  v26.8b\n\t" "smlal2 v17.8h, v25.16b, v26.16b\n\t"
                    "smlal  v18.8h, v25.8b,  v27.8b\n\t" "smlal2 v19.8h, v25.16b, v27.16b\n\t"
                    "smlal  v20.8h, v25.8b,  v28.8b\n\t" "smlal2 v21.8h, v25.16b, v28.16b\n\t"
                    "smlal  v22.8h, v25.8b,  v29.8b\n\t" "smlal2 v23.8h, v25.16b, v29.16b\n\t"
                    "saddw  v0.4s,  v0.4s,  v16.4h\n\t" "saddw2 v1.4s,  v1.4s,  v16.8h\n\t"
                    "saddw  v2.4s,  v2.4s,  v17.4h\n\t" "saddw2 v3.4s,  v3.4s,  v17.8h\n\t"
                    "saddw  v4.4s,  v4.4s,  v18.4h\n\t" "saddw2 v5.4s,  v5.4s,  v18.8h\n\t"
                    "saddw  v6.4s,  v6.4s,  v19.4h\n\t" "saddw2 v7.4s,  v7.4s,  v19.8h\n\t"
                    "saddw  v8.4s,  v8.4s,  v20.4h\n\t" "saddw2 v9.4s,  v9.4s,  v20.8h\n\t"
                    "saddw  v10.4s, v10.4s, v21.4h\n\t" "saddw2 v11.4s, v11.4s, v21.8h\n\t"
                    "saddw  v12.4s, v12.4s, v22.4h\n\t" "saddw2 v13.4s, v13.4s, v22.8h\n\t"
                    "saddw  v14.4s, v14.4s, v23.4h\n\t" "saddw2 v15.4s, v15.4s, v23.8h\n\t"
                    "subs %w[cnt], %w[cnt], #1\n\t"
                    "b.ne 1b\n\t"
                    "st1 {v0.4s, v1.4s, v2.4s, v3.4s}, [%[po]], #64\n\t"
                    "st1 {v4.4s, v5.4s, v6.4s, v7.4s}, [%[po]], #64\n\t"
                    "st1 {v8.4s, v9.4s, v10.4s, v11.4s}, [%[po]], #64\n\t"
                    "st1 {v12.4s, v13.4s, v14.4s, v15.4s}, [%[po]]\n\t"
                    : [px] "+r"(px), [pw] "+r"(pw), [cnt] "+r"(cnt), [po] "+r"(po)
                    :
                    : "cc", "memory",
                      "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
                      "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29"
                );
                int32_t col0 = nt + nb * 16, rem0 = N - col0;
                const float *xs = xscale_tile + nb * 16;
                float32x4_t xs0 = vld1q_f32(xs), xs1 = vld1q_f32(xs + 4);
                float32x4_t xs2 = vld1q_f32(xs + 8), xs3 = vld1q_f32(xs + 12);
                finish_row16_neon_fast(acc_buf,      wscale[m],     xs0, xs1, xs2, xs3, bias ? bias[m]     : 0.0f, act, act_w, prelu_size, m,     out + (size_t)m * N + col0,       rem0);
                finish_row16_neon_fast(acc_buf + 16, wscale[m + 1], xs0, xs1, xs2, xs3, bias ? bias[m + 1] : 0.0f, act, act_w, prelu_size, m + 1, out + (size_t)(m + 1) * N + col0, rem0);
                finish_row16_neon_fast(acc_buf + 32, wscale[m + 2], xs0, xs1, xs2, xs3, bias ? bias[m + 2] : 0.0f, act, act_w, prelu_size, m + 2, out + (size_t)(m + 2) * N + col0, rem0);
                finish_row16_neon_fast(acc_buf + 48, wscale[m + 3], xs0, xs1, xs2, xs3, bias ? bias[m + 3] : 0.0f, act, act_w, prelu_size, m + 3, out + (size_t)(m + 3) * N + col0, rem0);
            }
        }
    }
}

__attribute__((noinline, target("arch=armv8.2-a+dotprod")))
static void gemm_i8_neon_sdot(
    const float * restrict inp, int32_t inp_ld,
    const int8_t * restrict wq, const float * restrict wscale,
    const float * restrict bias, const float * restrict act_w,
    float * restrict out, int32_t out_ld, float * restrict scratch,
    int32_t M, int32_t K, int32_t N, int32_t act, int32_t prelu_size
) {
    int32_t K8 = (K + 7) & ~7;
    int32_t K8_blocks = K8 >> 3;
    float *xscale_tile = scratch;
    int8_t *qx_tile = (int8_t *)(scratch + I8_NTILE);

    for (int32_t nt = 0; nt < N; nt += I8_NTILE) {
        int32_t n_cur = N - nt;
        if (n_cur > I8_NTILE) n_cur = I8_NTILE;
        int32_t n_blocks = (n_cur + 3) >> 2;
        quant_pack_tile_neon_s8_k4(inp, inp_ld, K, nt, n_cur, qx_tile, xscale_tile);

        for (int32_t m = 0; m + 4 <= M; m += 4) {
            const int8_t *wp = wq + (size_t)m * K8;
            int32_t nb = 0;
            for (; nb + 2 <= n_blocks; nb += 2) {
                const int8_t *xa = qx_tile + (size_t)nb * K8 * 4;
                const int8_t *xb = xa + (size_t)K8 * 4;
                int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0);
                int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0);
                int32x4_t a20 = vdupq_n_s32(0), a21 = vdupq_n_s32(0);
                int32x4_t a30 = vdupq_n_s32(0), a31 = vdupq_n_s32(0);
                const int8_t *wc = wp;
                for (int32_t kb = 0; kb < K8_blocks; kb++) {
                    size_t xoff = (size_t)kb * 32;
                    int8x16_t x0a = vld1q_s8(xa + xoff), x0b = vld1q_s8(xa + xoff + 16);
                    int8x16_t x1a = vld1q_s8(xb + xoff), x1b = vld1q_s8(xb + xoff + 16);
                    int8x16_t w01 = vld1q_s8(wc), w23 = vld1q_s8(wc + 16);
                    wc += 32;
                    a00 = vdotq_laneq_s32(a00, x0a, w01, 0); a01 = vdotq_laneq_s32(a01, x1a, w01, 0);
                    a00 = vdotq_laneq_s32(a00, x0b, w01, 1); a01 = vdotq_laneq_s32(a01, x1b, w01, 1);
                    a10 = vdotq_laneq_s32(a10, x0a, w01, 2); a11 = vdotq_laneq_s32(a11, x1a, w01, 2);
                    a10 = vdotq_laneq_s32(a10, x0b, w01, 3); a11 = vdotq_laneq_s32(a11, x1b, w01, 3);
                    a20 = vdotq_laneq_s32(a20, x0a, w23, 0); a21 = vdotq_laneq_s32(a21, x1a, w23, 0);
                    a20 = vdotq_laneq_s32(a20, x0b, w23, 1); a21 = vdotq_laneq_s32(a21, x1b, w23, 1);
                    a30 = vdotq_laneq_s32(a30, x0a, w23, 2); a31 = vdotq_laneq_s32(a31, x1a, w23, 2);
                    a30 = vdotq_laneq_s32(a30, x0b, w23, 3); a31 = vdotq_laneq_s32(a31, x1b, w23, 3);
                }
                int32_t col0 = nt + nb * 4, rem0 = N - col0;
                float32x4_t xs0 = vld1q_f32(xscale_tile + nb * 4), xs1 = vld1q_f32(xscale_tile + (nb + 1) * 4);
                finish_row8_neon_fast(a00, a01, wscale[m], xs0, xs1, bias ? bias[m] : 0.0f, act, act_w, prelu_size, m, out + (size_t)m * out_ld + col0, rem0);
                finish_row8_neon_fast(a10, a11, wscale[m + 1], xs0, xs1, bias ? bias[m + 1] : 0.0f, act, act_w, prelu_size, m + 1, out + (size_t)(m + 1) * out_ld + col0, rem0);
                finish_row8_neon_fast(a20, a21, wscale[m + 2], xs0, xs1, bias ? bias[m + 2] : 0.0f, act, act_w, prelu_size, m + 2, out + (size_t)(m + 2) * out_ld + col0, rem0);
                finish_row8_neon_fast(a30, a31, wscale[m + 3], xs0, xs1, bias ? bias[m + 3] : 0.0f, act, act_w, prelu_size, m + 3, out + (size_t)(m + 3) * out_ld + col0, rem0);
            }
            for (; nb < n_blocks; nb++) {
                const int8_t *xa = qx_tile + (size_t)nb * K8 * 4;
                int32x4_t a00 = vdupq_n_s32(0), a10 = vdupq_n_s32(0);
                int32x4_t a20 = vdupq_n_s32(0), a30 = vdupq_n_s32(0);
                const int8_t *wc = wp;
                for (int32_t kb = 0; kb < K8_blocks; kb++) {
                    size_t xoff = (size_t)kb * 32;
                    int8x16_t x0a = vld1q_s8(xa + xoff), x0b = vld1q_s8(xa + xoff + 16);
                    int8x16_t w01 = vld1q_s8(wc), w23 = vld1q_s8(wc + 16);
                    wc += 32;
                    a00 = vdotq_laneq_s32(vdotq_laneq_s32(a00, x0a, w01, 0), x0b, w01, 1);
                    a10 = vdotq_laneq_s32(vdotq_laneq_s32(a10, x0a, w01, 2), x0b, w01, 3);
                    a20 = vdotq_laneq_s32(vdotq_laneq_s32(a20, x0a, w23, 0), x0b, w23, 1);
                    a30 = vdotq_laneq_s32(vdotq_laneq_s32(a30, x0a, w23, 2), x0b, w23, 3);
                }
                int32_t col0 = nt + nb * 4;
                finish_4x4_neon_tail(a00, a10, a20, a30, wscale, bias, act_w, xscale_tile + nb * 4, out, out_ld, m, col0, N - col0, act, prelu_size);
            }
        }
    }
}
#else
#define I8_NTILE 32
#endif

static inline int32_t can_use_i8(const MegaOp *op, int64_t N, int32_t cpu_flags) {
    if (!op->wq || !op->wscale || (op->cout & 3)) return 0;
    int64_t K = (int64_t)op->cin_g * op->kh * op->kw;
#ifdef __x86_64__
    if (op->wsum_scaled == NULL) return 0;
    if (cpu_flags & (4 | 8)) return N >= 16;
    return (cpu_flags & 1) && op->cout >= 32 && K >= 64 && N >= 96;
#elif defined(__ARM_NEON)
    if (cpu_flags & 4) return N >= 16;
    return (cpu_flags & 2) && op->cout >= 16 && K >= 64 && N >= 32;
#else
    (void)N;
    (void)K;
    (void)cpu_flags;
    return 0;
#endif
}

static void op_cha(
    const float *inp,
    const float * restrict w,
    const float * restrict bias,
    float *out,
    float * restrict scratch,
    int32_t C,
    int32_t HW,
    int32_t cpu_flags
) {
    float *gap = scratch;
    float *gate = scratch + C;
    float inv_hw = 1.0f / (float)HW;
    for (int32_t c = 0; c < C; c++) {
        const float *src = inp + (size_t)c * HW;
        float sum = 0.0f;
        int32_t i = 0;
#ifdef __ARM_NEON
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (; i + 4 <= HW; i += 4) acc = vaddq_f32(acc, vld1q_f32(src + i));
        sum = vaddvq_f32(acc);
#endif
        for (; i < HW; i++) sum += src[i];
        gap[c] = sum * inv_hw;
    }
    gemv_f32(w, gap, bias, gate, C, C, cpu_flags);
    for (int32_t c = 0; c < C; c++) {
        float g = gate[c] * (1.0f / 6.0f) + 0.5f;
        if (g < 0.0f) g = 0.0f;
        else if (g > 1.0f) g = 1.0f;
        const float *src = inp + (size_t)c * HW;
        float *dst = out + (size_t)c * HW;
        int32_t i = 0;
#ifdef __ARM_NEON
        float32x4_t vg = vdupq_n_f32(g);
        for (; i + 4 <= HW; i += 4) vst1q_f32(dst + i, vmulq_f32(vld1q_f32(src + i), vg));
#endif
        for (; i < HW; i++) dst[i] = src[i] * g;
    }
}

static void op_se2(
    const float *inp,
    const float * restrict w1,
    const float * restrict b1,
    const float * restrict a1,
    int32_t prelu_size,
    const float * restrict w2,
    const float * restrict b2,
    float hs_mul,
    float hs_add,
    float *out,
    float * restrict scratch,
    int32_t C,
    int32_t Cmid,
    int32_t HW,
    int32_t cpu_flags
) {
    float *gap = scratch;
    float *mid = scratch + C;
    float *gate = mid + Cmid;
    float inv_hw = 1.0f / (float)HW;
    for (int32_t c = 0; c < C; c++) {
        const float *src = inp + (size_t)c * HW;
        float sum = 0.0f;
        int32_t i = 0;
#ifdef __ARM_NEON
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (; i + 4 <= HW; i += 4) acc = vaddq_f32(acc, vld1q_f32(src + i));
        sum = vaddvq_f32(acc);
#endif
        for (; i < HW; i++) sum += src[i];
        gap[c] = sum * inv_hw;
    }
    gemv_f32(w1, gap, b1, mid, Cmid, C, cpu_flags);
    for (int32_t c = 0; c < Cmid; c++) {
        float v = mid[c];
        if (v < 0.0f) mid[c] = v * prelu_slope(a1, prelu_size, c);
    }
    gemv_f32(w2, mid, b2, gate, C, Cmid, cpu_flags);
    for (int32_t c = 0; c < C; c++) {
        float g = gate[c] * hs_mul + hs_add;
        if (g < 0.0f) g = 0.0f;
        else if (g > 1.0f) g = 1.0f;
        const float *src = inp + (size_t)c * HW;
        float *dst = out + (size_t)c * HW;
        int32_t i = 0;
#ifdef __ARM_NEON
        float32x4_t vg = vdupq_n_f32(g);
        for (; i + 4 <= HW; i += 4) vst1q_f32(dst + i, vmulq_f32(vld1q_f32(src + i), vg));
#endif
        for (; i < HW; i++) dst[i] = src[i] * g;
    }
}

static inline int64_t i8_scratch_floats(int64_t K) {
    int64_t K8 = (K + 7) & ~7LL;
    return (int64_t)(2 * I8_NTILE) + ((int64_t)I8_NTILE * K8 + 3) / 4 + 16;
}

static inline int32_t conv3x3_strip_oh(int64_t K, int32_t cout, int32_t oh, int32_t ow, int32_t use_i8) {
    int64_t need = K * oh * ow;
    if (need <= 65536) return 0;
    if (use_i8) {
        // Держим полосу im2col <= 256 КБ (половина L2 Cortex-A53) для 3x3 int8 свёрток.
        int32_t strip_oh = (int32_t)(65536 / (K * ow));
        if (strip_oh < 1) strip_oh = 1;
        if (strip_oh >= oh) return 0;
        int64_t min_n = (I8_NTILE >= 64) ? 64 : 48;
        return ((int64_t)strip_oh * ow >= min_n) ? strip_oh : 0;
    }
    if (K * cout <= 16384) {
        int32_t strip_oh = (int32_t)(65536 / (K * ow));
        if (strip_oh < 1) strip_oh = 1;
        if (strip_oh >= oh) return 0;
        return ((int64_t)strip_oh * ow >= 384) ? strip_oh : 0;
    }
    return 0;
}

static void gemm_i8_fused(
    const float * restrict inp, int32_t inp_ld,
    const MegaOp *op, const float * restrict bias,
    float * restrict out, int32_t out_ld, float * restrict scratch,
    int32_t K, int32_t N, int32_t cpu_flags
) {
#ifdef __x86_64__
    if (cpu_flags & 4) {
        gemm_i8_avxvnni(inp, inp_ld, op->wq, op->wscale, op->wsum_scaled, bias, op->act_w, out, out_ld, scratch, op->cout, K, N, op->act, op->prelu_size);
    } else if (cpu_flags & 8) {
        gemm_i8_avx512vnni(inp, inp_ld, op->wq, op->wscale, op->wsum_scaled, bias, op->act_w, out, out_ld, scratch, op->cout, K, N, op->act, op->prelu_size);
    } else {
        gemm_i8_avx2_u6(inp, inp_ld, op->wq, op->wscale, op->wsum_scaled, bias, op->act_w, out, out_ld, scratch, op->cout, K, N, op->act, op->prelu_size);
    }
#elif defined(__ARM_NEON)
    if (cpu_flags & 4) {
        gemm_i8_neon_sdot(inp, inp_ld, op->wq, op->wscale, bias, op->act_w, out, out_ld, scratch, op->cout, K, N, op->act, op->prelu_size);
    } else {
        gemm_i8_neon_s7(inp, inp_ld, op->wq, op->wscale, bias, op->act_w, out, out_ld, scratch, op->cout, K, N, op->act, op->prelu_size);
    }
#else
    (void)inp; (void)inp_ld; (void)op; (void)bias; (void)out; (void)out_ld; (void)scratch; (void)K; (void)N; (void)cpu_flags;
#endif
}

#define MAX_TENSORS 1024
#define MAX_SLOTS 64

int64_t megann_run_graph(
    const MegaOp *ops,
    int32_t n_ops,
    const int32_t *out_tids,
    const int32_t *out_slots,
    int32_t n_outs,
    const float *x,
    int32_t c0,
    int32_t h0,
    int32_t w0,
    int32_t n_slots,
    float *arena,
    int64_t arena_cap,
    int32_t sgemm_mode,
    const void *sgemm_ptr,
    int32_t cpu_flags,
    int64_t *out_offsets,
    int32_t *out_shapes
) {
    if (!ops || !out_tids || !out_slots || !x || !out_offsets || !out_shapes) return -1;
    if (c0 <= 0 || h0 <= 0 || w0 <= 0 || n_ops <= 0 || n_ops >= MAX_TENSORS || n_outs <= 0 || n_slots <= 0 || n_slots > MAX_SLOTS) return -1;
    if (cpu_flags < 0) cpu_flags = megann_cpu_features();
    TensorShape tshape[MAX_TENSORS];
    uint8_t defined[MAX_TENSORS];
    memset(defined, 0, sizeof(defined));
    defined[0] = 1;
    int64_t slot_floats[MAX_SLOTS];
    for (int32_t s = 0; s < n_slots; s++) slot_floats[s] = 0;
    tshape[0].c = c0;
    tshape[0].h = h0;
    tshape[0].w = w0;
    int64_t scratch_floats = 0;

    for (int32_t i = 0; i < n_ops; i++) {
        const MegaOp *op = &ops[i];
        int32_t ot = op->out_tid;
        if (ot <= 0 || ot >= MAX_TENSORS || op->out_slot < 0 || op->out_slot >= n_slots) return -2;
        if (op->n_in < 1 || op->n_in > 4) return -2;
        for (int32_t k = 0; k < op->n_in; k++) {
            int32_t it = op->in_tid[k];
            if (it < 0 || it >= MAX_TENSORS || !defined[it]) return -2;
        }
        if (op->act == ACT_PRELU && (!op->act_w || op->prelu_size <= 0)) return -3;
        TensorShape in0 = tshape[op->in_tid[0]], out = in0;
        if (op->op == OP_CONV || op->op == OP_CONV_WINO) {
            int32_t sh = in0.h + op->pt + op->pb, sw = in0.w + op->pl + op->pr;
            if (!op->w || (op->has_bias && !op->b) || op->kh <= 0 || op->kw <= 0 || op->stride <= 0) return -3;
            if (op->pt < 0 || op->pl < 0 || op->pb < 0 || op->pr < 0 || op->groups <= 0 || op->cout <= 0) return -3;
            if ((op->cout % op->groups) != 0 || op->cin_g <= 0 || in0.c != op->groups * op->cin_g) return -3;
            if (sh < op->kh || sw < op->kw) return -3;
            int32_t oh = (sh - op->kh) / op->stride + 1, ow = (sw - op->kw) / op->stride + 1;
            out.c = op->cout;
            out.h = oh;
            out.w = ow;
            if (op->op == OP_CONV_WINO) {
                int32_t th = (oh + 1) / 2, tw = (ow + 1) / 2;
                int32_t strip_th = WINO_PTILE / tw;
                if (strip_th < 1) strip_th = 1;
                if (strip_th > th) strip_th = th;
                int64_t pt = (int64_t)strip_th * tw;
                int64_t need = (int64_t)16 * ((int64_t)(in0.c + op->cout) * pt + 32);
                if (need > scratch_floats) scratch_floats = need;
            } else if (op->groups == op->cout && op->cin_g == 1) {
                /* depthwise — без scratch */
            } else if (op->groups == 1 && (op->kh > 1 || op->kw > 1 || op->stride > 1 || op->pt || op->pl || op->pb || op->pr)) {
                int64_t K = (int64_t)in0.c * op->kh * op->kw;
                int32_t use_i8 = can_use_i8(op, (int64_t)oh * ow, cpu_flags);
#ifdef __ARM_NEON
                if (use_i8 && !(cpu_flags & 4) && op->kh == 3 && op->kw == 3 && op->pt == 1 && op->pl == 1 && op->pb == 1 && op->pr == 1 && (op->stride == 1 || op->stride == 2)) {
                    int64_t need = i8_scratch_floats(K) + (int64_t)in0.h * in0.w;
                    if (need > scratch_floats) scratch_floats = need;
                } else
#endif
                {
                    int64_t need = K * oh * ow;
                    if (op->kh == 3 && op->kw == 3 && op->pt == 1 && op->pl == 1 && op->pb == 1 && op->pr == 1) {
                        int32_t strip_oh = conv3x3_strip_oh(K, op->cout, oh, ow, use_i8);
                        if (strip_oh > 0) need = K * strip_oh * ow;
                    }
                    if (use_i8) need += i8_scratch_floats(K);
                    if (need > scratch_floats) scratch_floats = need;
                }
            } else if (op->groups == 1 && can_use_i8(op, (int64_t)oh * ow, cpu_flags)) {
                int64_t need = i8_scratch_floats(in0.c);
                if (need > scratch_floats) scratch_floats = need;
            } else if (op->groups > 1 && !(op->cin_g <= 4 && op->kh == 3 && op->kw == 3 && op->stride == 1 && op->pt == 1 && op->pl == 1 && op->pb == 1 && op->pr == 1)) {
                int64_t need = (int64_t)op->cin_g * op->kh * op->kw * oh * ow;
                if (need > scratch_floats) scratch_floats = need;
            }
        } else if (op->op == OP_FOCUS) {
            if (in0.h < 2 || in0.w < 2 || (in0.h & 1) || (in0.w & 1)) return -3;
            out.c = in0.c * 4;
            out.h = in0.h / 2;
            out.w = in0.w / 2;
        } else if (op->op == OP_MAXPOOL) {
            int32_t sh = in0.h + op->pt + op->pb, sw = in0.w + op->pl + op->pr;
            if (op->kh <= 0 || op->stride <= 0 || op->pt < 0 || op->pl < 0 || op->pb < 0 || op->pr < 0) return -3;
            if (sh < op->kh || sw < op->kh) return -3;
            out.c = in0.c;
            out.h = (sh - op->kh) / op->stride + 1;
            out.w = (sw - op->kw) / op->stride + 1;
            if (!(op->pt == 0 && op->pl == 0 && op->pb == 0 && op->pr == 0 && op->kh == 2 && op->stride == 2)) {
                int64_t need = (int64_t)sh * sw + (int64_t)sh * out.w;
                if (need > scratch_floats) scratch_floats = need;
            }
        } else if (op->op == OP_UPSAMPLE2) {
            out.c = in0.c;
            out.h = in0.h * 2;
            out.w = in0.w * 2;
        } else if (op->op == OP_ADD) {
            if (op->n_in != 2) return -3;
            TensorShape in1 = tshape[op->in_tid[1]];
            if (in1.c != in0.c || in1.h != in0.h || in1.w != in0.w) return -3;
        } else if (op->op == OP_CONCAT) {
            int32_t sum_c = 0;
            for (int32_t k = 0; k < op->n_in; k++) {
                TensorShape sk = tshape[op->in_tid[k]];
                if (sk.h != in0.h || sk.w != in0.w) return -3;
                sum_c += sk.c;
            }
            out.c = sum_c;
            out.h = in0.h;
            out.w = in0.w;
        } else if (op->op == OP_FLATTEN) {
            out.c = in0.c * in0.h * in0.w;
            out.h = 1;
            out.w = 1;
        } else if (op->op == OP_FC) {
            if (!op->w || (op->has_bias && !op->b) || op->cout <= 0 || (int64_t)in0.c * in0.h * in0.w != op->cin_g) return -3;
            out.c = op->cout;
            out.h = 1;
            out.w = 1;
        } else if (op->op == OP_SLICE) {
            if (op->kh < 0 || op->kw <= op->kh || op->kw > in0.c) return -3;
            out.c = op->kw - op->kh;
            out.h = in0.h;
            out.w = in0.w;
        } else if (op->op == OP_AVGPOOL) {
            int32_t sh = in0.h + op->pt + op->pb, sw = in0.w + op->pl + op->pr;
            if (op->kh <= 0 || op->stride <= 0 || op->pt < 0 || op->pl < 0 || op->pb < 0 || op->pr < 0) return -3;
            if (sh < op->kh || sw < op->kh) return -3;
            out.c = in0.c;
            out.h = (sh - op->kh) / op->stride + 1;
            out.w = (sw - op->kw) / op->stride + 1;
        } else if (op->op == OP_CHA) {
            if (!op->w || (op->has_bias && !op->b) || op->cout != in0.c || op->cin_g != in0.c) return -3;
            int64_t need = (int64_t)in0.c * 2;
            if (need > scratch_floats) scratch_floats = need;
        } else if (op->op == OP_SE2) {
            if (!op->w || !op->wscale || op->cin_g != in0.c || op->cout <= 0) return -3;
            int64_t need = (int64_t)in0.c * 2 + op->cout;
            if (need > scratch_floats) scratch_floats = need;
        } else if (op->op == OP_SHUFFLE2) {
            if (op->n_in == 2) {
                TensorShape in1 = tshape[op->in_tid[1]];
                if (in1.h != in0.h || in1.w != in0.w || in0.c + in1.c <= 0 || ((in0.c + in1.c) & 1)) return -3;
                out.c = in0.c + in1.c;
                out.h = in0.h;
                out.w = in0.w;
            } else if (op->n_in != 1 || in0.c <= 0 || (in0.c & 1)) {
                return -3;
            }
        } else if (op->op != OP_ACT) {
            return -3;
        }
        if (out.c <= 0 || out.h <= 0 || out.w <= 0) return -3;
        defined[ot] = 1;
        tshape[ot] = out;
        int64_t sz = (int64_t)out.c * out.h * out.w;
        if (sz > slot_floats[op->out_slot]) slot_floats[op->out_slot] = sz;
    }

    for (int32_t k = 0; k < n_outs; k++) {
        int32_t tid = out_tids[k];
        if (tid <= 0 || tid >= MAX_TENSORS || !defined[tid] || out_slots[k] < 0 || out_slots[k] >= n_slots) return -4;
    }

    int64_t slot_off[MAX_SLOTS];
    int64_t cursor = 0;
    for (int32_t s = 0; s < n_slots; s++) {
        slot_off[s] = cursor;
        cursor += (slot_floats[s] + 15) & ~15LL;
    }
    int64_t scratch_off = cursor;
    int64_t total_needed = cursor + ((scratch_floats + 15) & ~15LL);
    if (!arena || arena_cap < total_needed) return total_needed;

    float *slot_ptr[MAX_SLOTS];
    for (int32_t s = 0; s < n_slots; s++) slot_ptr[s] = arena + slot_off[s];
    float *scratch = arena + scratch_off;
    const float *tptr[MAX_TENSORS];
    tptr[0] = x;

    for (int32_t i = 0; i < n_ops; i++) {
        const MegaOp *op = &ops[i];
        int32_t ot = op->out_tid;
        float *out = slot_ptr[op->out_slot];
        tptr[ot] = out;
        TensorShape in0 = tshape[op->in_tid[0]], ts = tshape[ot];
        const float *inp = tptr[op->in_tid[0]];

        if (op->op == OP_CONV_WINO) {
            const float *bias = op->has_bias ? op->b : NULL;
            conv3x3_wino2x2_s1(inp, op->w, bias, op->act_w, out, scratch, in0.c, op->cout, in0.h, in0.w, op->pt, op->act, op->prelu_size, sgemm_mode, sgemm_ptr, cpu_flags);
        } else if (op->op == OP_CONV) {
            const float *bias = op->has_bias ? op->b : NULL;
            if (op->groups == op->cout && op->cin_g == 1 && (op->kh > 1 || op->kw > 1 || op->stride > 1 || op->pt || op->pl || op->pb || op->pr)) {
                if (op->kh == 3 && op->kw == 3 && op->pt == 1 && op->pl == 1 && op->pb == 1 && op->pr == 1) {
                    if (op->stride == 1) {
                        dw3x3_s1p1_fused(inp, op->w, bias, op->act_w, out, in0.c, in0.h, in0.w, op->act, op->prelu_size, cpu_flags);
                    } else if (op->stride == 2) {
                        dw3x3_s2p1_fused(inp, op->w, bias, op->act_w, out, in0.c, in0.h, in0.w, op->act, op->prelu_size, cpu_flags);
                    } else {
                        dw_gen_fused(inp, op->w, bias, op->act_w, out, in0.c, in0.h, in0.w, op->kh, op->kw, op->stride, op->pt, op->pl, ts.h, ts.w, op->act, op->prelu_size);
                    }
#ifdef __ARM_NEON
                } else if (op->kh == 5 && op->kw == 5 && op->stride == 1 && op->pt == 2 && op->pl == 2 && op->pb == 2 && op->pr == 2) {
                    dw5x5_s1p2_neon_fused(inp, op->w, bias, op->act_w, out, in0.c, in0.h, in0.w, op->act, op->prelu_size);
                } else if (op->kh == 3 && op->kw == 3 && op->stride == 2 && !op->pt && !op->pl && op->pb <= 1 && op->pr <= 1) {
                    dw3x3_s2p0_neon_act(inp, op->w, bias, op->act_w, out, in0.c, in0.h, in0.w, op->pb, op->pr, op->act, op->prelu_size);
#endif
                } else {
                    dw_gen_fused(inp, op->w, bias, op->act_w, out, in0.c, in0.h, in0.w, op->kh, op->kw, op->stride, op->pt, op->pl, ts.h, ts.w, op->act, op->prelu_size);
                }
            } else if (op->groups == 1) {
                int32_t use_i8 = can_use_i8(op, (int64_t)ts.h * ts.w, cpu_flags);
                if (op->kh == 1 && op->kw == 1 && op->stride == 1 && !op->pt && !op->pl && !op->pb && !op->pr) {
                    int64_t HW = (int64_t)ts.h * ts.w;
                    if (use_i8) {
                        gemm_i8_fused(inp, (int32_t)HW, op, bias, out, (int32_t)HW, scratch, in0.c, (int32_t)HW, cpu_flags);
                    } else if ((int64_t)op->cout * in0.c <= 4096 && (int64_t)op->cout * HW > 131072 && (bias || op->act != ACT_NONE)) {
                        int32_t n_tile = (int32_t)(65536 / (op->cout > in0.c ? op->cout : in0.c));
                        n_tile = (n_tile & ~63);
                        if (n_tile < 512) n_tile = 512;
                        for (int64_t pos = 0; pos < HW; pos += n_tile) {
                            int64_t cnt = HW - pos;
                            if (cnt > n_tile) cnt = n_tile;
                            do_sgemm(sgemm_mode, sgemm_ptr, op->cout, cnt, in0.c, op->w, in0.c, inp + pos, HW, out + pos, HW);
                            apply_bias_act_strided(out + pos, (int32_t)HW, out + pos, (int32_t)HW, bias, op->act_w, op->cout, (int32_t)cnt, op->act, op->prelu_size, cpu_flags);
                        }
                    } else {
                        do_sgemm(sgemm_mode, sgemm_ptr, op->cout, HW, in0.c, op->w, in0.c, inp, HW, out, HW);
                        apply_bias_act_range(out, out, bias, op->act_w, op->cout, (int32_t)HW, op->act, op->prelu_size, cpu_flags);
                    }
                } else if (op->kh == 3 && op->kw == 3 && op->pt == 1 && op->pl == 1 && op->pb == 1 && op->pr == 1) {
#ifdef __ARM_NEON
                    if (use_i8 && !(cpu_flags & 4) && (op->stride == 1 || op->stride == 2)) {
                        gemm_i8_3x3_p1_neon_s7(inp, in0.c, in0.h, in0.w, op->stride, op, bias, out, scratch);
                        continue;
                    }
#endif
                    int64_t K = (int64_t)in0.c * 9, OHW = (int64_t)ts.h * ts.w;
                    int32_t strip_oh = conv3x3_strip_oh(K, op->cout, ts.h, ts.w, use_i8);
                    if (strip_oh > 0) {
                        for (int32_t oy0 = 0; oy0 < ts.h; oy0 += strip_oh) {
                            int32_t cur_oh = ts.h - oy0;
                            if (cur_oh > strip_oh) cur_oh = strip_oh;
                            int64_t cur_n = (int64_t)cur_oh * ts.w;
                            int64_t off = (int64_t)oy0 * ts.w;
                            im2col_3x3_p1_strip(inp, in0.c, in0.h, in0.w, op->stride, oy0, cur_oh, scratch);
                            if (use_i8) {
                                gemm_i8_fused(scratch, (int32_t)cur_n, op, bias, out + off, (int32_t)OHW, scratch + K * cur_n, (int32_t)K, (int32_t)cur_n, cpu_flags);
                            } else {
                                do_sgemm(sgemm_mode, sgemm_ptr, op->cout, cur_n, K, op->w, K, scratch, cur_n, out + off, OHW);
                                apply_bias_act_strided(out + off, (int32_t)OHW, out + off, (int32_t)OHW, bias, op->act_w, op->cout, (int32_t)cur_n, op->act, op->prelu_size, cpu_flags);
                            }
                        }
                    } else {
                        im2col_3x3_p1(inp, in0.c, in0.h, in0.w, op->stride, scratch);
                        if (use_i8) {
                            gemm_i8_fused(scratch, (int32_t)OHW, op, bias, out, (int32_t)OHW, scratch + K * OHW, (int32_t)K, (int32_t)OHW, cpu_flags);
                        } else {
                            do_sgemm(sgemm_mode, sgemm_ptr, op->cout, OHW, K, op->w, K, scratch, OHW, out, OHW);
                            apply_bias_act_range(out, out, bias, op->act_w, op->cout, (int32_t)OHW, op->act, op->prelu_size, cpu_flags);
                        }
                    }
                } else {
                    im2col_gen(inp, in0.c, in0.h, in0.w, op->kh, op->kw, op->stride, op->pt, op->pl, ts.h, ts.w, scratch);
                    int64_t K = (int64_t)in0.c * op->kh * op->kw, OHW = (int64_t)ts.h * ts.w;
                    if (use_i8) {
                        gemm_i8_fused(scratch, (int32_t)OHW, op, bias, out, (int32_t)OHW, scratch + K * OHW, (int32_t)K, (int32_t)OHW, cpu_flags);
                    } else {
                        do_sgemm(sgemm_mode, sgemm_ptr, op->cout, OHW, K, op->w, K, scratch, OHW, out, OHW);
                        apply_bias_act_range(out, out, bias, op->act_w, op->cout, (int32_t)OHW, op->act, op->prelu_size, cpu_flags);
                    }
                }
            } else {
                int32_t g = op->groups, cout_g = op->cout / g, cin_g = op->cin_g;
                if (cin_g <= 4 && op->kh == 3 && op->kw == 3 && op->stride == 1 && op->pt == 1 && op->pl == 1 && op->pb == 1 && op->pr == 1) {
                    conv3x3_grp_s1p1_fused(inp, op->w, bias, op->act_w, out, g, cout_g, cin_g, in0.h, in0.w, op->act, op->prelu_size, cpu_flags);
                } else {
                    int64_t K = (int64_t)cin_g * op->kh * op->kw, OHW = (int64_t)ts.h * ts.w, IHW = (int64_t)in0.h * in0.w;
                    for (int32_t gi = 0; gi < g; gi++) {
                        if (op->kh == 3 && op->kw == 3 && op->pt == 1 && op->pl == 1 && op->pb == 1 && op->pr == 1) {
                            im2col_3x3_p1(inp + (size_t)gi * cin_g * IHW, cin_g, in0.h, in0.w, op->stride, scratch);
                        } else {
                            im2col_gen(inp + (size_t)gi * cin_g * IHW, cin_g, in0.h, in0.w, op->kh, op->kw, op->stride, op->pt, op->pl, ts.h, ts.w, scratch);
                        }
                        do_sgemm(sgemm_mode, sgemm_ptr, cout_g, OHW, K, op->w + (size_t)gi * cout_g * K, K, scratch, OHW, out + (size_t)gi * cout_g * OHW, OHW);
                    }
                    apply_bias_act_range(out, out, bias, op->act_w, op->cout, (int32_t)OHW, op->act, op->prelu_size, cpu_flags);
                }
            }
        } else if (op->op == OP_FOCUS) {
            op_focus(inp, out, in0.c, in0.h, in0.w);
        } else if (op->op == OP_MAXPOOL) {
            op_maxpool(inp, out, scratch, in0.c, in0.h, in0.w, op->kh, op->stride, op->pt, op->pl, op->pb, op->pr);
        } else if (op->op == OP_UPSAMPLE2) {
            op_upsample2(inp, out, in0.c, in0.h, in0.w);
        } else if (op->op == OP_ADD) {
            op_add(inp, tptr[op->in_tid[1]], out, op->act_w, in0.c, in0.h * in0.w, op->act, op->prelu_size, cpu_flags);
        } else if (op->op == OP_CONCAT) {
            size_t off = 0;
            for (int32_t k = 0; k < op->n_in; k++) {
                TensorShape sk = tshape[op->in_tid[k]];
                size_t cnt = (size_t)sk.c * sk.h * sk.w;
                memcpy(out + off, tptr[op->in_tid[k]], cnt * sizeof(float));
                off += cnt;
            }
        } else if (op->op == OP_FLATTEN) {
            if (op->out_slot == op->in_slot[0]) {
                tptr[ot] = inp;
            } else if (inp != out) {
                memcpy(out, inp, (size_t)in0.c * in0.h * in0.w * sizeof(float));
            }
        } else if (op->op == OP_FC) {
            int64_t K = (int64_t)in0.c * in0.h * in0.w;
            if (sgemm_mode && sgemm_ptr) {
                do_sgemm(sgemm_mode, sgemm_ptr, op->cout, 1, K, op->w, K, inp, 1, out, 1);
                if (op->has_bias) {
                    for (int32_t c = 0; c < op->cout; c++) out[c] += op->b[c];
                }
            } else {
                gemv_f32(op->w, inp, op->has_bias ? op->b : NULL, out, op->cout, (int32_t)K, cpu_flags);
            }
        } else if (op->op == OP_SLICE) {
            size_t plane = (size_t)in0.h * in0.w;
            if (op->out_slot == op->in_slot[0]) {
                tptr[ot] = inp + (size_t)op->kh * plane;
            } else {
                memcpy(out, inp + (size_t)op->kh * plane, (size_t)(op->kw - op->kh) * plane * sizeof(float));
            }
        } else if (op->op == OP_AVGPOOL) {
            op_avgpool(inp, out, in0.c, in0.h, in0.w, op->kh, op->stride, op->pt, op->pl, op->pb, op->pr);
        } else if (op->op == OP_CHA) {
            op_cha(inp, op->w, op->has_bias ? op->b : NULL, out, scratch, in0.c, in0.h * in0.w, cpu_flags);
        } else if (op->op == OP_SE2) {
            float hs_mul = op->groups > 0 ? (float)op->groups * 1e-4f : 0.2f;
            float hs_add = op->stride > 0 ? (float)op->stride * 1e-4f : 0.5f;
            op_se2(
                inp, op->w, op->has_bias ? op->b : NULL, op->act_w, op->prelu_size,
                op->wscale, op->wsum_scaled, hs_mul, hs_add, out, scratch,
                in0.c, op->cout, in0.h * in0.w, cpu_flags
            );
        } else if (op->op == OP_SHUFFLE2) {
            size_t plane = (size_t)in0.h * in0.w;
            size_t pbytes = plane * sizeof(float);
            if (op->n_in == 2) {
                const float *inp1 = tptr[op->in_tid[1]];
                int32_t ca = in0.c, half = ts.c >> 1;
                if (ca == half) {
                    for (int32_t c = 0; c < half; c++) {
                        memcpy(out + (size_t)(c * 2) * plane, inp + (size_t)c * plane, pbytes);
                        memcpy(out + (size_t)(c * 2 + 1) * plane, inp1 + (size_t)c * plane, pbytes);
                    }
                } else {
                    for (int32_t c = 0; c < half; c++) {
                        const float *s0 = (c < ca) ? (inp + (size_t)c * plane) : (inp1 + (size_t)(c - ca) * plane);
                        int32_t hi = half + c;
                        const float *s1 = (hi < ca) ? (inp + (size_t)hi * plane) : (inp1 + (size_t)(hi - ca) * plane);
                        memcpy(out + (size_t)(c * 2) * plane, s0, pbytes);
                        memcpy(out + (size_t)(c * 2 + 1) * plane, s1, pbytes);
                    }
                }
            } else {
                int32_t half = in0.c >> 1;
                for (int32_t c = 0; c < half; c++) {
                    memcpy(out + (size_t)(c * 2) * plane, inp + (size_t)c * plane, pbytes);
                    memcpy(out + (size_t)(c * 2 + 1) * plane, inp + (size_t)(half + c) * plane, pbytes);
                }
            }
        } else if (op->op == OP_ACT) {
            apply_bias_act_range(inp, out, NULL, op->act_w, in0.c, in0.h * in0.w, op->act, op->prelu_size, cpu_flags);
        }
    }

    for (int32_t k = 0; k < n_outs; k++) {
        int32_t tid = out_tids[k];
        out_offsets[k] = slot_off[out_slots[k]];
        out_shapes[k * 3 + 0] = tshape[tid].c;
        out_shapes[k * 3 + 1] = tshape[tid].h;
        out_shapes[k * 3 + 2] = tshape[tid].w;
    }
    return 0;
}

static void prepare_bgr_impl(
    const uint8_t * restrict rgb,
    int32_t w_px,
    int32_t h_px,
    int32_t mw,
    int32_t mh,
    int32_t nw,
    int32_t nh,
    int32_t pad_x,
    int32_t pad_y,
    float pad_val,
    int32_t swap_rb,
    float val_scale,
    int32_t * restrict scratch_i,
    float * restrict scratch_f,
    float * restrict out_chw
) {
    if (mw <= 0 || mh <= 0 || !out_chw) return;
    int32_t plane = mw * mh;
    if (!rgb || w_px <= 0 || h_px <= 0) {
        for (int32_t i = 0; i < 3 * plane; i++) out_chw[i] = pad_val;
        return;
    }
    if (nw < 1) nw = 1;
    if (nw > mw) nw = mw;
    if (nh < 1) nh = 1;
    if (nh > mh) nh = mh;
    float *out_r = swap_rb ? (out_chw + 2 * plane) : out_chw;
    float *out_g = out_chw + plane;
    float *out_b = swap_rb ? out_chw : (out_chw + 2 * plane);
    if (nw != mw || nh != mh) {
        if (pad_val == 0.0f) {
            memset(out_chw, 0, (size_t)3 * (size_t)plane * sizeof(float));
        } else {
            for (int32_t i = 0; i < 3 * plane; i++) out_chw[i] = pad_val;
        }
    }

    int32_t stride = w_px * 3;
    if (w_px == nw && h_px == nh) {
        // Быстрый путь 1:1 без интерполяции (после draft или при scale=1).
#ifdef __ARM_NEON
        float32x4_t vsc = vdupq_n_f32(val_scale);
#endif
        for (int32_t oy = 0; oy < nh; oy++) {
            const uint8_t *src = rgb + (size_t)oy * stride;
            int32_t dst_row = (oy + pad_y) * mw + pad_x;
            float *db = out_b + dst_row, *dg = out_g + dst_row, *dr = out_r + dst_row;
            int32_t ox = 0;
#ifdef __ARM_NEON
            if (val_scale == 1.0f) {
                for (; ox + 16 <= nw; ox += 16) {
                    uint8x16x3_t p = vld3q_u8(src + ox * 3);
                    uint16x8_t r_lo = vmovl_u8(vget_low_u8(p.val[0])), r_hi = vmovl_u8(vget_high_u8(p.val[0]));
                    uint16x8_t g_lo = vmovl_u8(vget_low_u8(p.val[1])), g_hi = vmovl_u8(vget_high_u8(p.val[1]));
                    uint16x8_t b_lo = vmovl_u8(vget_low_u8(p.val[2])), b_hi = vmovl_u8(vget_high_u8(p.val[2]));
                    vst1q_f32(dr + ox,      vcvtq_f32_u32(vmovl_u16(vget_low_u16(r_lo))));
                    vst1q_f32(dr + ox + 4,  vcvtq_f32_u32(vmovl_u16(vget_high_u16(r_lo))));
                    vst1q_f32(dr + ox + 8,  vcvtq_f32_u32(vmovl_u16(vget_low_u16(r_hi))));
                    vst1q_f32(dr + ox + 12, vcvtq_f32_u32(vmovl_u16(vget_high_u16(r_hi))));
                    vst1q_f32(dg + ox,      vcvtq_f32_u32(vmovl_u16(vget_low_u16(g_lo))));
                    vst1q_f32(dg + ox + 4,  vcvtq_f32_u32(vmovl_u16(vget_high_u16(g_lo))));
                    vst1q_f32(dg + ox + 8,  vcvtq_f32_u32(vmovl_u16(vget_low_u16(g_hi))));
                    vst1q_f32(dg + ox + 12, vcvtq_f32_u32(vmovl_u16(vget_high_u16(g_hi))));
                    vst1q_f32(db + ox,      vcvtq_f32_u32(vmovl_u16(vget_low_u16(b_lo))));
                    vst1q_f32(db + ox + 4,  vcvtq_f32_u32(vmovl_u16(vget_high_u16(b_lo))));
                    vst1q_f32(db + ox + 8,  vcvtq_f32_u32(vmovl_u16(vget_low_u16(b_hi))));
                    vst1q_f32(db + ox + 12, vcvtq_f32_u32(vmovl_u16(vget_high_u16(b_hi))));
                }
            } else {
                for (; ox + 16 <= nw; ox += 16) {
                    uint8x16x3_t p = vld3q_u8(src + ox * 3);
                    uint16x8_t r_lo = vmovl_u8(vget_low_u8(p.val[0])), r_hi = vmovl_u8(vget_high_u8(p.val[0]));
                    uint16x8_t g_lo = vmovl_u8(vget_low_u8(p.val[1])), g_hi = vmovl_u8(vget_high_u8(p.val[1]));
                    uint16x8_t b_lo = vmovl_u8(vget_low_u8(p.val[2])), b_hi = vmovl_u8(vget_high_u8(p.val[2]));
                    vst1q_f32(dr + ox,      vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(r_lo))), vsc));
                    vst1q_f32(dr + ox + 4,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(r_lo))), vsc));
                    vst1q_f32(dr + ox + 8,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(r_hi))), vsc));
                    vst1q_f32(dr + ox + 12, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(r_hi))), vsc));
                    vst1q_f32(dg + ox,      vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(g_lo))), vsc));
                    vst1q_f32(dg + ox + 4,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(g_lo))), vsc));
                    vst1q_f32(dg + ox + 8,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(g_hi))), vsc));
                    vst1q_f32(dg + ox + 12, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(g_hi))), vsc));
                    vst1q_f32(db + ox,      vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b_lo))), vsc));
                    vst1q_f32(db + ox + 4,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(b_lo))), vsc));
                    vst1q_f32(db + ox + 8,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b_hi))), vsc));
                    vst1q_f32(db + ox + 12, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(b_hi))), vsc));
                }
            }
#endif
            for (; ox < nw; ox++) {
                dr[ox] = (float)src[ox * 3] * val_scale;
                dg[ox] = (float)src[ox * 3 + 1] * val_scale;
                db[ox] = (float)src[ox * 3 + 2] * val_scale;
            }
        }
        return;
    }

#ifdef __ARM_NEON
    if (w_px == nw * 2 && h_px == nh * 2) {
        // Точное уменьшение 2x (640x360->320x180, 1280x720->640x360): совпадает с билинейной формулой (fx=0.5, fy=0.5).
        float32x4_t vsc = vdupq_n_f32(0.25f * val_scale);
        float sc = 0.25f * val_scale;
        for (int32_t oy = 0; oy < nh; oy++) {
            const uint8_t *r0 = rgb + (size_t)(oy * 2) * stride;
            const uint8_t *r1 = r0 + stride;
            int32_t dst_row = (oy + pad_y) * mw + pad_x;
            float *db = out_b + dst_row, *dg = out_g + dst_row, *dr = out_r + dst_row;
            int32_t ox = 0;
            for (; ox + 8 <= nw; ox += 8) {
                uint8x16x3_t p0 = vld3q_u8(r0 + ox * 6);
                uint8x16x3_t p1 = vld3q_u8(r1 + ox * 6);
                uint16x8_t sr = vaddq_u16(vpaddlq_u8(p0.val[0]), vpaddlq_u8(p1.val[0]));
                uint16x8_t sg = vaddq_u16(vpaddlq_u8(p0.val[1]), vpaddlq_u8(p1.val[1]));
                uint16x8_t sb = vaddq_u16(vpaddlq_u8(p0.val[2]), vpaddlq_u8(p1.val[2]));
                vst1q_f32(dr + ox,     vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(sr))),  vsc));
                vst1q_f32(dr + ox + 4, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(sr))), vsc));
                vst1q_f32(dg + ox,     vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(sg))),  vsc));
                vst1q_f32(dg + ox + 4, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(sg))), vsc));
                vst1q_f32(db + ox,     vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(sb))),  vsc));
                vst1q_f32(db + ox + 4, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(sb))), vsc));
            }
            for (; ox < nw; ox++) {
                int32_t i0 = ox * 6, i1 = i0 + 3;
                dr[ox] = (float)(r0[i0]   + r0[i1]   + r1[i0]   + r1[i1])   * sc;
                dg[ox] = (float)(r0[i0+1] + r0[i1+1] + r1[i0+1] + r1[i1+1]) * sc;
                db[ox] = (float)(r0[i0+2] + r0[i1+2] + r1[i0+2] + r1[i1+2]) * sc;
            }
        }
        return;
    }
#endif

    int32_t *x0_arr = scratch_i, *x1_arr = scratch_i + nw;
    float *fx_arr = scratch_f, *omx_arr = scratch_f + nw;
    for (int32_t ox = 0; ox < nw; ox++) {
        double sx = ((double)ox + 0.5) * (double)w_px / (double)nw - 0.5;
        if (sx < 0.0) sx = 0.0;
        if (sx > (double)(w_px - 1)) sx = (double)(w_px - 1);
        int32_t x0 = (int32_t)sx, x1 = x0 + 1 < w_px ? x0 + 1 : x0;
        float fx = (float)(sx - (double)x0);
        x0_arr[ox] = x0 * 3;
        x1_arr[ox] = x1 * 3;
        fx_arr[ox] = fx * val_scale;
        omx_arr[ox] = (1.0f - fx) * val_scale;
    }

    for (int32_t oy = 0; oy < nh; oy++) {
        double sy = ((double)oy + 0.5) * (double)h_px / (double)nh - 0.5;
        if (sy < 0.0) sy = 0.0;
        if (sy > (double)(h_px - 1)) sy = (double)(h_px - 1);
        int32_t y0 = (int32_t)sy, y1 = y0 + 1 < h_px ? y0 + 1 : y0;
        float fy = (float)(sy - (double)y0), omy = 1.0f - fy;
        const uint8_t *row0 = rgb + (size_t)y0 * stride, *row1 = rgb + (size_t)y1 * stride;
        int32_t dst_row = (oy + pad_y) * mw + pad_x;
        float *db = out_b + dst_row, *dg = out_g + dst_row, *dr = out_r + dst_row;
        int32_t ox = 0;
#ifdef __ARM_NEON
        float32x4_t vomy = vdupq_n_f32(omy), vfy = vdupq_n_f32(fy);
        for (; ox + 4 <= nw; ox += 4) {
            int32_t a0 = x0_arr[ox],     b0 = x1_arr[ox];
            int32_t a1 = x0_arr[ox + 1], b1 = x1_arr[ox + 1];
            int32_t a2 = x0_arr[ox + 2], b2 = x1_arr[ox + 2];
            int32_t a3 = x0_arr[ox + 3], b3 = x1_arr[ox + 3];
            float32x4_t vfx = vld1q_f32(fx_arr + ox), vomx = vld1q_f32(omx_arr + ox);
            float32x4_t w00 = vmulq_f32(vomy, vomx), w01 = vmulq_f32(vomy, vfx);
            float32x4_t w10 = vmulq_f32(vfy,  vomx), w11 = vmulq_f32(vfy,  vfx);
            uint32x4_t r00 = {row0[a0],     row0[a1],     row0[a2],     row0[a3]};
            uint32x4_t r01 = {row0[b0],     row0[b1],     row0[b2],     row0[b3]};
            uint32x4_t r10 = {row1[a0],     row1[a1],     row1[a2],     row1[a3]};
            uint32x4_t r11 = {row1[b0],     row1[b1],     row1[b2],     row1[b3]};
            vst1q_f32(dr + ox, vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vcvtq_f32_u32(r00), w00), vcvtq_f32_u32(r01), w01), vcvtq_f32_u32(r10), w10), vcvtq_f32_u32(r11), w11));
            uint32x4_t g00 = {row0[a0 + 1], row0[a1 + 1], row0[a2 + 1], row0[a3 + 1]};
            uint32x4_t g01 = {row0[b0 + 1], row0[b1 + 1], row0[b2 + 1], row0[b3 + 1]};
            uint32x4_t g10 = {row1[a0 + 1], row1[a1 + 1], row1[a2 + 1], row1[a3 + 1]};
            uint32x4_t g11 = {row1[b0 + 1], row1[b1 + 1], row1[b2 + 1], row1[b3 + 1]};
            vst1q_f32(dg + ox, vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vcvtq_f32_u32(g00), w00), vcvtq_f32_u32(g01), w01), vcvtq_f32_u32(g10), w10), vcvtq_f32_u32(g11), w11));
            uint32x4_t c00 = {row0[a0 + 2], row0[a1 + 2], row0[a2 + 2], row0[a3 + 2]};
            uint32x4_t c01 = {row0[b0 + 2], row0[b1 + 2], row0[b2 + 2], row0[b3 + 2]};
            uint32x4_t c10 = {row1[a0 + 2], row1[a1 + 2], row1[a2 + 2], row1[a3 + 2]};
            uint32x4_t c11 = {row1[b0 + 2], row1[b1 + 2], row1[b2 + 2], row1[b3 + 2]};
            vst1q_f32(db + ox, vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vcvtq_f32_u32(c00), w00), vcvtq_f32_u32(c01), w01), vcvtq_f32_u32(c10), w10), vcvtq_f32_u32(c11), w11));
        }
#endif
        for (; ox < nw; ox++) {
            int32_t i0 = x0_arr[ox], i1 = x1_arr[ox];
            float fx = fx_arr[ox], omx = omx_arr[ox];
            float w00 = omy * omx, w01 = omy * fx, w10 = fy * omx, w11 = fy * fx;
            dr[ox] = row0[i0] * w00 + row0[i1] * w01 + row1[i0] * w10 + row1[i1] * w11;
            dg[ox] = row0[i0+1] * w00 + row0[i1+1] * w01 + row1[i0+1] * w10 + row1[i1+1] * w11;
            db[ox] = row0[i0+2] * w00 + row0[i1+2] * w01 + row1[i0+2] * w10 + row1[i1+2] * w11;
        }
    }
}

void megann_prepare_letterbox_bgr(
    const uint8_t * restrict rgb,
    int32_t w_px,
    int32_t h_px,
    int32_t mw,
    int32_t mh,
    int32_t nw,
    int32_t nh,
    float pad_val,
    int32_t * restrict scratch_i,
    float * restrict scratch_f,
    float * restrict out_bgr
) {
    int32_t c_nw = nw < 1 ? 1 : (nw > mw ? mw : nw);
    int32_t c_nh = nh < 1 ? 1 : (nh > mh ? mh : nh);
    prepare_bgr_impl(rgb, w_px, h_px, mw, mh, c_nw, c_nh, (mw - c_nw) / 2, (mh - c_nh) / 2, pad_val, 1, 1.0f, scratch_i, scratch_f, out_bgr);
}

void megann_prepare_letterbox_rgb_norm(
    const uint8_t * restrict rgb,
    int32_t w_px,
    int32_t h_px,
    int32_t mw,
    int32_t mh,
    int32_t nw,
    int32_t nh,
    float pad_val,
    int32_t * restrict scratch_i,
    float * restrict scratch_f,
    float * restrict out_rgb
) {
    int32_t c_nw = nw < 1 ? 1 : (nw > mw ? mw : nw);
    int32_t c_nh = nh < 1 ? 1 : (nh > mh ? mh : nh);
    prepare_bgr_impl(rgb, w_px, h_px, mw, mh, c_nw, c_nh, (mw - c_nw) / 2, (mh - c_nh) / 2, pad_val, 0, 1.0f / 255.0f, scratch_i, scratch_f, out_rgb);
}

void megann_prepare_pad_bgr(
    const uint8_t * restrict rgb,
    int32_t w_px,
    int32_t h_px,
    int32_t mw,
    int32_t mh,
    int32_t nw,
    int32_t nh,
    float pad_val,
    int32_t * restrict scratch_i,
    float * restrict scratch_f,
    float * restrict out_bgr
) {
    prepare_bgr_impl(rgb, w_px, h_px, mw, mh, nw, nh, 0, 0, pad_val, 1, 1.0f, scratch_i, scratch_f, out_bgr);
}

#define M_W 176
#define M_H 96
#define M_N (M_W * M_H)

void megann_y_to_motion(const uint8_t * restrict y_plane, int32_t w, int32_t h, int32_t stride, uint8_t * restrict out) {
    if (!y_plane || !out || w <= 0 || h <= 0 || stride < w) return;
    uint8_t tmp[M_N];
    int32_t x0_a[M_W], x1_a[M_W], fx_a[M_W];
    for (int32_t ox = 0; ox < M_W; ox++) {
        int32_t num = (2 * ox + 1) * w - M_W;
        if (num < 0) num = 0;
        int32_t max_num = (w - 1) * (2 * M_W);
        if (num > max_num) num = max_num;
        int32_t x0 = num / (2 * M_W);
        int32_t rem = num - x0 * (2 * M_W);
        x0_a[ox] = x0;
        x1_a[ox] = x0 + 1 < w ? x0 + 1 : x0;
        fx_a[ox] = (rem * 256 + M_W) / (2 * M_W);
    }
    for (int32_t oy = 0; oy < M_H; oy++) {
        int32_t num = (2 * oy + 1) * h - M_H;
        if (num < 0) num = 0;
        int32_t max_num = (h - 1) * (2 * M_H);
        if (num > max_num) num = max_num;
        int32_t y0 = num / (2 * M_H);
        int32_t rem = num - y0 * (2 * M_H);
        int32_t y1 = y0 + 1 < h ? y0 + 1 : y0;
        int32_t fy = (rem * 256 + M_H) / (2 * M_H);
        int32_t omy = 256 - fy;
        const uint8_t *r0 = y_plane + (size_t)y0 * stride;
        const uint8_t *r1 = y_plane + (size_t)y1 * stride;
        uint8_t *dst = tmp + (size_t)oy * M_W;
        for (int32_t ox = 0; ox < M_W; ox++) {
            int32_t ix0 = x0_a[ox], ix1 = x1_a[ox], fx = fx_a[ox], omx = 256 - fx;
            int32_t v0 = r0[ix0] * omx + r0[ix1] * fx;
            int32_t v1 = r1[ix0] * omx + r1[ix1] * fx;
            dst[ox] = (uint8_t)((v0 * omy + v1 * fy + 32768) >> 16);
        }
    }
    // 3x3 boxblur (аналог ffmpeg boxblur=1:1) подавляет шум матрицы до сравнения с фоном.
    for (int32_t y = 0; y < M_H; y++) {
        int32_t y0 = y > 0 ? y - 1 : 0, y2 = y + 1 < M_H ? y + 1 : M_H - 1;
        const uint8_t *a = tmp + y0 * M_W, *b = tmp + y * M_W, *c = tmp + y2 * M_W;
        uint8_t *d = out + y * M_W;
        d[0] = (uint8_t)((a[0]*2 + a[1] + b[0]*2 + b[1] + c[0]*2 + c[1] + 4) / 9);
        for (int32_t x = 1; x + 1 < M_W; x++) {
            int32_t s = a[x-1] + a[x] + a[x+1] + b[x-1] + b[x] + b[x+1] + c[x-1] + c[x] + c[x+1];
            d[x] = (uint8_t)(((s + 4) * 7282) >> 16);
        }
        int32_t e = M_W - 1;
        d[e] = (uint8_t)((a[e-1] + a[e]*2 + b[e-1] + b[e]*2 + c[e-1] + c[e]*2 + 4) / 9);
    }
}
#define M_CELL 8
#define M_CR (M_H / M_CELL)
#define M_CC (M_W / M_CELL)
#define M_WR (M_CR - 1)
#define M_WC (M_CC - 1)
#define M_WN (M_WR * M_WC)

typedef struct {
    float threshold, lightning, alpha;
    int32_t area, need_boxes, has_mask, has_prev, has_prev_raw, contrast_at, calibrating, moving_frames;
    int32_t lively_len, lively_head, hist_len, hist_head, cur_is_b;
    float contrast[50][2], background[M_N], buf_a[M_N], buf_b[M_N];
    uint8_t prev_raw[M_N], mask[M_N], changed[M_N], across[M_N], dilated[M_N], eroded[M_N];
    uint8_t lively[3][M_WN], live_hist[3][M_WN];
} MotionState;

int32_t megann_motion_state_size(void) {
    return (int32_t)sizeof(MotionState);
}

void megann_motion_init(MotionState *st, float threshold, int32_t area, float lightning, float alpha, int32_t need_boxes, const uint8_t *mask_u8) {
    memset(st, 0, sizeof(*st));
    st->threshold = threshold;
    st->area = area;
    st->lightning = lightning;
    st->alpha = alpha;
    st->need_boxes = need_boxes;
    st->contrast_at = -1;
    st->calibrating = 1;
    if (mask_u8) {
        st->has_mask = 1;
        memcpy(st->mask, mask_u8, M_N);
    }
}

static void motion_grow_or(const uint8_t * restrict m, uint8_t * restrict across, uint8_t * restrict out) {
    for (int32_t y = 0; y < M_H; y++) {
        const uint8_t *r = m + y * M_W;
        uint8_t *a = across + y * M_W;
        a[0] = r[0] | r[1];
        for (int32_t x = 1; x + 1 < M_W; x++) a[x] = r[x - 1] | r[x] | r[x + 1];
        a[M_W - 1] = r[M_W - 2] | r[M_W - 1];
    }
    memcpy(out, across, M_W);
    for (int32_t x = 0; x < M_W; x++) out[x] |= across[M_W + x];
    for (int32_t y = 1; y + 1 < M_H; y++) {
        const uint8_t *a0 = across + (y - 1) * M_W, *a1 = across + y * M_W, *a2 = across + (y + 1) * M_W;
        uint8_t *o = out + y * M_W;
        for (int32_t x = 0; x < M_W; x++) o[x] = a0[x] | a1[x] | a2[x];
    }
    const uint8_t *am2 = across + (M_H - 2) * M_W, *am1 = across + (M_H - 1) * M_W;
    uint8_t *om1 = out + (M_H - 1) * M_W;
    for (int32_t x = 0; x < M_W; x++) om1[x] = am2[x] | am1[x];
}

static void motion_grow_and(const uint8_t * restrict m, uint8_t * restrict across, uint8_t * restrict out) {
    for (int32_t y = 0; y < M_H; y++) {
        const uint8_t *r = m + y * M_W;
        uint8_t *a = across + y * M_W;
        a[0] = r[0] & r[1];
        for (int32_t x = 1; x + 1 < M_W; x++) a[x] = r[x - 1] & r[x] & r[x + 1];
        a[M_W - 1] = r[M_W - 2] & r[M_W - 1];
    }
    for (int32_t x = 0; x < M_W; x++) out[x] = across[x] & across[M_W + x];
    for (int32_t y = 1; y + 1 < M_H; y++) {
        const uint8_t *a0 = across + (y - 1) * M_W, *a1 = across + y * M_W, *a2 = across + (y + 1) * M_W;
        uint8_t *o = out + y * M_W;
        for (int32_t x = 0; x < M_W; x++) o[x] = a0[x] & a1[x] & a2[x];
    }
    const uint8_t *am2 = across + (M_H - 2) * M_W, *am1 = across + (M_H - 1) * M_W;
    uint8_t *om1 = out + (M_H - 1) * M_W;
    for (int32_t x = 0; x < M_W; x++) om1[x] = am2[x] & am1[x];
}

static int32_t motion_windows(const uint8_t * restrict mask, int32_t area, uint8_t * restrict found) {
    uint16_t cells[M_CR][M_CC];
    for (int32_t cr = 0; cr < M_CR; cr++) {
        for (int32_t cc = 0; cc < M_CC; cc++) cells[cr][cc] = 0;
        for (int32_t dy = 0; dy < M_CELL; dy++) {
            const uint8_t *row = mask + (cr * M_CELL + dy) * M_W;
            for (int32_t cc = 0; cc < M_CC; cc++) {
                const uint8_t *c = row + cc * M_CELL;
                cells[cr][cc] += c[0] + c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7];
            }
        }
    }
    int32_t spots = 0;
    for (int32_t r = 0; r < M_WR; r++) {
        for (int32_t c = 0; c < M_WC; c++) {
            uint16_t sum = cells[r][c] + cells[r + 1][c] + cells[r][c + 1] + cells[r + 1][c + 1];
            uint8_t hit = sum >= (uint16_t)area ? 1 : 0;
            found[r * M_WC + c] = hit;
            spots += hit;
        }
    }
    return spots;
}

float megann_motion_detect(
    MotionState *st,
    const uint8_t * restrict raw,
    int32_t *out_main_box,
    int32_t *out_has_main,
    int32_t *out_boxes,
    int32_t *out_num_boxes,
    int32_t *out_calibrating
) {
    if (st->has_prev_raw) {
        int32_t same = 1;
        const u64_ua *a = (const u64_ua *)raw, *b = (const u64_ua *)st->prev_raw;
        for (int32_t i = 0; i < M_N / 8; i++) if (a[i] != b[i]) { same = 0; break; }
        if (same) return -1.0f;
    }

    int32_t hist[256];
    memset(hist, 0, sizeof(hist));
    for (int32_t y = 0; y < M_H; y += 2) {
        const uint8_t *row = raw + y * M_W;
        for (int32_t x = 0; x < M_W; x += 2) hist[row[x]]++;
    }
    int32_t cum = 0;
    const int32_t total = (M_H / 2) * (M_W / 2);
    double t_low = total * 0.04, t_high = total * 0.96;
    int32_t low = 256, high = 256;
    for (int32_t i = 0; i < 256; i++) {
        cum += hist[i];
        if (low == 256 && (double)cum >= t_low) low = i;
        if (high == 256 && (double)cum >= t_high) high = i;
    }

    float *frame = st->cur_is_b ? st->buf_b : st->buf_a;
    float *prev_f = st->cur_is_b ? st->buf_a : st->buf_b;

    if (low < high) {
        if (st->contrast_at < 0) {
            for (int32_t i = 0; i < 50; i++) {
                st->contrast[i][0] = (float)low;
                st->contrast[i][1] = (float)high;
            }
        }
        st->contrast_at = (st->contrast_at + 1) % 50;
        st->contrast[st->contrast_at][0] = (float)low;
        st->contrast[st->contrast_at][1] = (float)high;
        float s_lo = 0.0f, s_hi = 0.0f;
        for (int32_t i = 0; i < 50; i++) { s_lo += st->contrast[i][0]; s_hi += st->contrast[i][1]; }
        float floor_v = s_lo / 50.0f, ceil_v = s_hi / 50.0f;
        if (ceil_v > floor_v) {
            float scale = (float)(255.0 / ((double)ceil_v - (double)floor_v));
            for (int32_t i = 0; i < M_N; i++) {
                float v = (float)raw[i];
                if (v < floor_v) v = floor_v;
                if (v > ceil_v) v = ceil_v;
                frame[i] = (v - floor_v) * scale;
            }
        } else {
            for (int32_t i = 0; i < M_N; i++) frame[i] = (float)raw[i];
        }
    } else {
        for (int32_t i = 0; i < M_N; i++) frame[i] = (float)raw[i];
    }

    if (st->has_mask) for (int32_t i = 0; i < M_N; i++) if (st->mask[i]) frame[i] = 0.0f;

    float thr = st->threshold;
    for (int32_t i = 0; i < M_N; i++) st->changed[i] = abs_f32(frame[i] - st->background[i]) > thr ? 1 : 0;
    motion_grow_or(st->changed, st->across, st->dilated);
    int32_t dil_cnt = 0;
    for (int32_t i = 0; i < M_N; i++) dil_cnt += st->dilated[i];
    double share = (double)dil_cnt / (double)M_N;

    motion_grow_and(st->dilated, st->across, st->eroded);
    uint8_t found[M_WN];
    int32_t spots = motion_windows(st->eroded, st->area, found);

    if (st->has_prev) {
        for (int32_t i = 0; i < M_N; i++) st->changed[i] = abs_f32(frame[i] - prev_f[i]) > thr ? 1 : 0;
        int32_t idx = st->lively_head;
        motion_windows(st->changed, st->area, st->lively[idx]);
        st->lively_head = (idx + 1) % 3;
        if (st->lively_len < 3) st->lively_len++;
    }

    memcpy(st->prev_raw, raw, M_N);
    st->has_prev_raw = 1;
    st->cur_is_b ^= 1;
    st->has_prev = 1;
    float *cur_saved = frame;

    uint8_t live[M_WN];
    int32_t has_live = 0, alive = 0;
    if (st->lively_len == 3) {
        has_live = 1;
        int32_t c0 = M_WC, r0 = M_WR, c1 = -1, r1 = -1;
        for (int32_t r = 0; r < M_WR; r++) {
            for (int32_t c = 0; c < M_WC; c++) {
                int32_t k = r * M_WC + c;
                uint8_t ok = (found[k] && (st->lively[0][k] + st->lively[1][k] + st->lively[2][k]) >= 2) ? 1 : 0;
                live[k] = ok;
                if (ok) {
                    alive = 1;
                    if (c < c0) c0 = c;
                    if (c > c1) c1 = c;
                    if (r < r0) r0 = r;
                    if (r > r1) r1 = r;
                }
            }
        }
        if (alive) {
            out_main_box[0] = c0 * M_CELL;
            out_main_box[1] = r0 * M_CELL;
            out_main_box[2] = (c1 + 2) * M_CELL;
            out_main_box[3] = (r1 + 2) * M_CELL;
        }
    }
    *out_has_main = alive;

    if (share < 0.05 && spots <= 4) st->calibrating = 0;
    if (share > (double)st->lightning) {
        st->calibrating = 1;
        st->contrast_at = -1;
    }
    float rate = st->calibrating ? 0.2f : st->alpha;
    st->moving_frames = spots ? (st->moving_frames + 1) : 0;
    if (!spots || st->moving_frames >= 10) {
        for (int32_t i = 0; i < M_N; i++) st->background[i] += (cur_saved[i] - st->background[i]) * rate;
    }

    *out_num_boxes = 0;
    if (st->calibrating) {
        *out_has_main = 0;
        st->hist_len = 0;
        st->hist_head = 0;
    } else if (has_live && st->need_boxes) {
        memcpy(st->live_hist[st->hist_head], live, M_WN);
        st->hist_head = (st->hist_head + 1) % 3;
        if (st->hist_len < 3) st->hist_len++;
        uint8_t uni[M_WN];
        int32_t any_u = 0;
        for (int32_t k = 0; k < M_WN; k++) {
            uint8_t u = 0;
            for (int32_t h = 0; h < st->hist_len; h++) u |= st->live_hist[h][k];
            uni[k] = u;
            any_u |= u;
        }
        if (any_u) {
            uint8_t seen[M_WN];
            memset(seen, 0, sizeof(seen));
            int32_t counts[M_WN], bx0[M_WN], by0[M_WN], bx1[M_WN], by1[M_WN], ncomp = 0;
            int16_t stack[M_WN];
            for (int32_t r = 0; r < M_WR; r++) {
                for (int32_t c = 0; c < M_WC; c++) {
                    int32_t start = r * M_WC + c;
                    if (!uni[start] || seen[start]) continue;
                    int32_t sp = 0, r0 = r, r1 = r, c0 = c, c1 = c, cnt = 0;
                    stack[sp++] = (int16_t)start;
                    seen[start] = 1;
                    while (sp > 0) {
                        int32_t cur = stack[--sp], cr = cur / M_WC, cc = cur % M_WC;
                        cnt++;
                        if (cr < r0) r0 = cr;
                        if (cr > r1) r1 = cr;
                        if (cc < c0) c0 = cc;
                        if (cc > c1) c1 = cc;
                        for (int32_t dr = -1; dr <= 1; dr++) {
                            int32_t nr = cr + dr;
                            if (nr < 0 || nr >= M_WR) continue;
                            for (int32_t dc = -1; dc <= 1; dc++) {
                                int32_t nc = cc + dc;
                                if (nc >= 0 && nc < M_WC) {
                                    int32_t nk = nr * M_WC + nc;
                                    if (uni[nk] && !seen[nk]) { seen[nk] = 1; stack[sp++] = (int16_t)nk; }
                                }
                            }
                        }
                    }
                    counts[ncomp] = cnt;
                    bx0[ncomp] = c0 * M_CELL;
                    by0[ncomp] = r0 * M_CELL;
                    bx1[ncomp] = (c1 + 2) * M_CELL;
                    by1[ncomp] = (r1 + 2) * M_CELL;
                    ncomp++;
                }
            }
            int32_t take = ncomp < 3 ? ncomp : 3;
            for (int32_t t = 0; t < take; t++) {
                int32_t best = t;
                for (int32_t j = t + 1; j < ncomp; j++) if (counts[j] > counts[best]) best = j;
                if (best != t) {
                    int32_t c_b = counts[best], x0_b = bx0[best], y0_b = by0[best], x1_b = bx1[best], y1_b = by1[best];
                    for (int32_t k = best; k > t; k--) {
                        counts[k] = counts[k - 1];
                        bx0[k] = bx0[k - 1];
                        by0[k] = by0[k - 1];
                        bx1[k] = bx1[k - 1];
                        by1[k] = by1[k - 1];
                    }
                    counts[t] = c_b;
                    bx0[t] = x0_b;
                    by0[t] = y0_b;
                    bx1[t] = x1_b;
                    by1[t] = y1_b;
                }
                out_boxes[t * 4 + 0] = bx0[t];
                out_boxes[t * 4 + 1] = by0[t];
                out_boxes[t * 4 + 2] = bx1[t];
                out_boxes[t * 4 + 3] = by1[t];
            }
            *out_num_boxes = take;
        }
    }
    *out_calibrating = st->calibrating;
    return (st->calibrating || !alive) ? 0.0f : (float)share;
}
