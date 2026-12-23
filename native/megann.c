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

__attribute__((visibility("hidden")))
void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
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
    return (ebx & (1U << 5)) ? 1 : 0;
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
    float32x4_t p = vfmaq_f32(vdupq_n_f32(0.041666668f), r, vdupq_n_f32(0.008333334f));
    p = vfmaq_f32(vdupq_n_f32(0.16666667f), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.5f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
    int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(exp_bits));
}

static inline float32x4_t apply_act4_neon(float32x4_t v, int32_t act, float32x4_t vzero, float32x4_t vpw) {
    if (act == ACT_RELU) return vmaxq_f32(v, vzero);
    if (act == ACT_RELU6) return vminq_f32(vmaxq_f32(v, vzero), vdupq_n_f32(6.0f));
    if (act == ACT_PRELU) return vfmaq_f32(vmaxq_f32(v, vzero), vminq_f32(v, vzero), vpw);
    if (act == ACT_SILU || act == ACT_SIGMOID) {
        float32x4_t vone = vdupq_n_f32(1.0f);
        float32x4_t num = (act == ACT_SILU) ? v : vone;
        return vdivq_f32(num, vaddq_f32(vone, fast_expf4_neon(vnegq_f32(v))));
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
    __m128 p = _mm_add_ps(_mm_set1_ps(0.041666668f), _mm_mul_ps(r, _mm_set1_ps(0.008333334f)));
    p = _mm_add_ps(_mm_set1_ps(0.16666667f), _mm_mul_ps(r, p));
    p = _mm_add_ps(_mm_set1_ps(0.5f), _mm_mul_ps(r, p));
    p = _mm_add_ps(_mm_set1_ps(1.0f), _mm_mul_ps(r, p));
    p = _mm_add_ps(_mm_set1_ps(1.0f), _mm_mul_ps(r, p));
    __m128i eb = _mm_slli_epi32(_mm_add_epi32(ki, _mm_set1_epi32(127)), 23);
    return _mm_mul_ps(p, _mm_castsi128_ps(eb));
}

static inline __m128 apply_act4_sse2(__m128 v, int32_t act, __m128 vzero, __m128 vone, __m128 vpw) {
    if (act == ACT_RELU) return _mm_max_ps(v, vzero);
    if (act == ACT_RELU6) return _mm_min_ps(_mm_max_ps(v, vzero), _mm_set1_ps(6.0f));
    if (act == ACT_PRELU) return _mm_add_ps(_mm_max_ps(v, vzero), _mm_mul_ps(_mm_min_ps(v, vzero), vpw));
    if (act == ACT_SILU || act == ACT_SIGMOID) {
        __m128 num = (act == ACT_SILU) ? v : vone;
        return _mm_div_ps(num, _mm_add_ps(vone, fast_expf4_sse2(_mm_sub_ps(vzero, v))));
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
    __m256 p = _mm256_fmadd_ps(r, _mm256_set1_ps(0.008333334f), _mm256_set1_ps(0.041666668f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.16666667f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f));
    __m256i eb = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(eb));
}

__attribute__((target("avx2,fma")))
static inline __m256 apply_act8_avx2(__m256 v, int32_t act, __m256 vzero, __m256 vone, __m256 vpw) {
    if (act == ACT_RELU) return _mm256_max_ps(v, vzero);
    if (act == ACT_RELU6) return _mm256_min_ps(_mm256_max_ps(v, vzero), _mm256_set1_ps(6.0f));
    if (act == ACT_PRELU) return _mm256_fmadd_ps(_mm256_min_ps(v, vzero), vpw, _mm256_max_ps(v, vzero));
    if (act == ACT_SILU || act == ACT_SIGMOID) {
        __m256 num = (act == ACT_SILU) ? v : vone;
        return _mm256_div_ps(num, _mm256_add_ps(vone, fast_expf8_avx2(_mm256_sub_ps(vzero, v))));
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
static void apply_bias_act_avx2(const float *src, float *dst, const float *bias, const float *act_w, int32_t C, int32_t HW, int32_t act, int32_t prelu_size) {
    __m256 vzero = _mm256_setzero_ps();
    __m256 vone = _mm256_set1_ps(1.0f);
    for (int32_t c = 0; c < C; c++) {
        const float *s = src + (size_t)c * HW;
        float *d = dst + (size_t)c * HW;
        float b = bias ? bias[c] : 0.0f;
        float pw = prelu_slope(act_w, prelu_size, c);
        __m256 vb = _mm256_set1_ps(b);
        __m256 vpw = _mm256_set1_ps(pw);
        int32_t i = 0;
        for (; i + 8 <= HW; i += 8) {
            __m256 v = _mm256_loadu_ps(s + i);
            if (bias) v = _mm256_add_ps(v, vb);
            v = apply_act8_avx2(v, act, vzero, vone, vpw);
            _mm256_storeu_ps(d + i, v);
        }
        for (; i < HW; i++) {
            float v = bias ? (s[i] + b) : s[i];
            d[i] = apply_act_scalar(v, act, pw);
        }
    }
}
#endif

__attribute__((noinline))
static void apply_bias_act_range(const float *src, float *dst, const float *bias, const float *act_w, int32_t C, int32_t HW, int32_t act, int32_t prelu_size, int32_t cpu_flags) {
    if (!bias && act == ACT_NONE) {
        if (src != dst) memcpy(dst, src, (size_t)C * (size_t)HW * sizeof(float));
        return;
    }
#ifdef __x86_64__
    if (cpu_flags & 1) {
        apply_bias_act_avx2(src, dst, bias, act_w, C, HW, act, prelu_size);
        return;
    }
    __m128 vzero = _mm_setzero_ps();
    __m128 vone = _mm_set1_ps(1.0f);
#elif defined(__ARM_NEON)
    (void)cpu_flags;
    float32x4_t vzero = vdupq_n_f32(0.0f);
#else
    (void)cpu_flags;
#endif
    for (int32_t c = 0; c < C; c++) {
        const float *s = src + (size_t)c * HW;
        float *d = dst + (size_t)c * HW;
        float b = bias ? bias[c] : 0.0f;
        float pw = prelu_slope(act_w, prelu_size, c);
        int32_t i = 0;
#ifdef __ARM_NEON
        float32x4_t vb = vdupq_n_f32(b), vpw = vdupq_n_f32(pw);
        for (; i + 4 <= HW; i += 4) {
            float32x4_t v = vld1q_f32(s + i);
            if (bias) v = vaddq_f32(v, vb);
            vst1q_f32(d + i, apply_act4_neon(v, act, vzero, vpw));
        }
#elif defined(__x86_64__)
        __m128 vb = _mm_set1_ps(b), vpw = _mm_set1_ps(pw);
        for (; i + 4 <= HW; i += 4) {
            __m128 v = _mm_loadu_ps(s + i);
            if (bias) v = _mm_add_ps(v, vb);
            _mm_storeu_ps(d + i, apply_act4_sse2(v, act, vzero, vone, vpw));
        }
#endif
        for (; i < HW; i++) {
            float v = bias ? (s[i] + b) : s[i];
            d[i] = apply_act_scalar(v, act, pw);
        }
    }
}

__attribute__((noinline))
static void im2col_3x3_p1(const float * restrict inp, int32_t C, int32_t H, int32_t W, int32_t s, float * restrict col) {
    int32_t oh = (H + 2 - 3) / s + 1;
    int32_t ow = (W + 2 - 3) / s + 1;
    int32_t ohow = oh * ow;
    for (int32_t c = 0; c < C; c++) {
        const float *ic = inp + (size_t)c * H * W;
        float *cbase = col + (size_t)c * 9 * ohow;
        for (int32_t ky = 0; ky < 3; ky++) {
            for (int32_t kx = 0; kx < 3; kx++) {
                float *kdst = cbase + (size_t)(ky * 3 + kx) * ohow;
                for (int32_t oy = 0; oy < oh; oy++) {
                    int32_t iy = oy * s - 1 + ky;
                    float *dst = kdst + (size_t)oy * ow;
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
__attribute__((noinline, target("avx2,fma")))
static void dw3x3_s1p1_avx2(const float * restrict inp, const float * restrict w, const float * restrict bias, const float * restrict act_w, float * restrict out, int32_t C, int32_t H, int32_t W, int32_t act, int32_t prelu_size) {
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
    float32x4_t vzero = vdupq_n_f32(0.0f);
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
#ifdef __ARM_NEON
        float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1), vw2 = vdupq_n_f32(w2);
        float32x4_t vw3 = vdupq_n_f32(w3), vw4 = vdupq_n_f32(w4), vw5 = vdupq_n_f32(w5);
        float32x4_t vw6 = vdupq_n_f32(w6), vw7 = vdupq_n_f32(w7), vw8 = vdupq_n_f32(w8);
        float32x4_t vb = vdupq_n_f32(b), vpw = vdupq_n_f32(pw);
#elif defined(__x86_64__)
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
#ifdef __ARM_NEON
                for (; x + 4 <= W - 1; x += 4) {
                    float32x4_t acc = vb;
                    acc = vfmaq_f32(acc, vld1q_f32(r0 + x - 1), vw0);
                    acc = vfmaq_f32(acc, vld1q_f32(r0 + x), vw1);
                    acc = vfmaq_f32(acc, vld1q_f32(r0 + x + 1), vw2);
                    acc = vfmaq_f32(acc, vld1q_f32(r1 + x - 1), vw3);
                    acc = vfmaq_f32(acc, vld1q_f32(r1 + x), vw4);
                    acc = vfmaq_f32(acc, vld1q_f32(r1 + x + 1), vw5);
                    acc = vfmaq_f32(acc, vld1q_f32(r2 + x - 1), vw6);
                    acc = vfmaq_f32(acc, vld1q_f32(r2 + x), vw7);
                    acc = vfmaq_f32(acc, vld1q_f32(r2 + x + 1), vw8);
                    vst1q_f32(dst + x, apply_act4_neon(acc, act, vzero, vpw));
                }
#elif defined(__x86_64__)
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
    float32x4_t vzero = vdupq_n_f32(0.0f);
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
#ifdef __ARM_NEON
        float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1), vw2 = vdupq_n_f32(w2);
        float32x4_t vw3 = vdupq_n_f32(w3), vw4 = vdupq_n_f32(w4), vw5 = vdupq_n_f32(w5);
        float32x4_t vw6 = vdupq_n_f32(w6), vw7 = vdupq_n_f32(w7), vw8 = vdupq_n_f32(w8);
        float32x4_t vb = vdupq_n_f32(b), vpw = vdupq_n_f32(pw);
#elif defined(__x86_64__)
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
#ifdef __ARM_NEON
                for (; ox + 4 <= ow && 2 * ox + 8 < W; ox += 4) {
                    int32_t ix = ox * 2;
                    float32x4x2_t p0 = vld2q_f32(r0 + ix - 1), q0 = vld2q_f32(r0 + ix + 1);
                    float32x4_t acc = vfmaq_f32(vb, p0.val[0], vw0);
                    acc = vfmaq_f32(acc, p0.val[1], vw1);
                    acc = vfmaq_f32(acc, q0.val[0], vw2);
                    float32x4x2_t p1 = vld2q_f32(r1 + ix - 1), q1 = vld2q_f32(r1 + ix + 1);
                    acc = vfmaq_f32(acc, p1.val[0], vw3);
                    acc = vfmaq_f32(acc, p1.val[1], vw4);
                    acc = vfmaq_f32(acc, q1.val[0], vw5);
                    float32x4x2_t p2 = vld2q_f32(r2 + ix - 1), q2 = vld2q_f32(r2 + ix + 1);
                    acc = vfmaq_f32(acc, p2.val[0], vw6);
                    acc = vfmaq_f32(acc, p2.val[1], vw7);
                    acc = vfmaq_f32(acc, q2.val[0], vw8);
                    vst1q_f32(dst + ox, apply_act4_neon(acc, act, vzero, vpw));
                }
#elif defined(__x86_64__)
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
                for (; ox + 4 <= ow; ox += 4) {
                    float32x4x2_t a = vld2q_f32(r0 + 2 * ox), b = vld2q_f32(r1 + 2 * ox);
                    vst1q_f32(dst + ox, vmaxq_f32(vmaxq_f32(a.val[0], a.val[1]), vmaxq_f32(b.val[0], b.val[1])));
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
        for (int32_t c = 0; c < C; c++) {
            const float *ic = inp + (size_t)c * HW;
            float *oc = out + (size_t)c * OHW;
            for (int32_t oy = 0; oy < oh; oy++) {
                const float *r0 = ic + (size_t)oy * W, *r1 = r0 + W;
                float *dst = oc + (size_t)oy * ow;
                for (int32_t ox = 0; ox < ow; ox++) {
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

#define MAX_TENSORS 512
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
        if (op->op == OP_CONV) {
            int32_t sh = in0.h + op->pt + op->pb, sw = in0.w + op->pl + op->pr;
            if (!op->w || (op->has_bias && !op->b) || op->kh <= 0 || op->kw <= 0 || op->stride <= 0) return -3;
            if (op->pt < 0 || op->pl < 0 || op->pb < 0 || op->pr < 0 || op->groups <= 0 || op->cout <= 0) return -3;
            if ((op->cout % op->groups) != 0 || op->cin_g <= 0 || in0.c != op->groups * op->cin_g) return -3;
            if (sh < op->kh || sw < op->kw) return -3;
            int32_t oh = (sh - op->kh) / op->stride + 1, ow = (sw - op->kw) / op->stride + 1;
            out.c = op->cout;
            out.h = oh;
            out.w = ow;
            if (op->groups == 1 && (op->kh > 1 || op->kw > 1 || op->stride > 1 || op->pt || op->pl || op->pb || op->pr)) {
                int64_t need = (int64_t)in0.c * op->kh * op->kw * oh * ow;
                if (need > scratch_floats) scratch_floats = need;
            } else if (op->groups > 1 && !(op->groups == op->cout && op->cin_g == 1) && !(op->kh == 3 && op->kw == 3 && op->stride == 1 && op->pt == 1 && op->pl == 1 && op->pb == 1 && op->pr == 1)) {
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

        if (op->op == OP_CONV) {
            const float *bias = op->has_bias ? op->b : NULL;
            if (op->groups == 1) {
                if (op->kh == 1 && op->kw == 1 && op->stride == 1 && !op->pt && !op->pl && !op->pb && !op->pr) {
                    int64_t HW = (int64_t)ts.h * ts.w;
                    do_sgemm(sgemm_mode, sgemm_ptr, op->cout, HW, in0.c, op->w, in0.c, inp, HW, out, HW);
                    apply_bias_act_range(out, out, bias, op->act_w, op->cout, (int32_t)HW, op->act, op->prelu_size, cpu_flags);
                } else {
                    if (op->kh == 3 && op->kw == 3 && op->pt == 1 && op->pl == 1 && op->pb == 1 && op->pr == 1) {
                        im2col_3x3_p1(inp, in0.c, in0.h, in0.w, op->stride, scratch);
                    } else {
                        im2col_gen(inp, in0.c, in0.h, in0.w, op->kh, op->kw, op->stride, op->pt, op->pl, ts.h, ts.w, scratch);
                    }
                    int64_t K = (int64_t)in0.c * op->kh * op->kw, OHW = (int64_t)ts.h * ts.w;
                    do_sgemm(sgemm_mode, sgemm_ptr, op->cout, OHW, K, op->w, K, scratch, OHW, out, OHW);
                    apply_bias_act_range(out, out, bias, op->act_w, op->cout, (int32_t)OHW, op->act, op->prelu_size, cpu_flags);
                }
            } else if (op->groups == op->cout && op->cin_g == 1) {
                if (op->kh == 3 && op->kw == 3 && op->pt == 1 && op->pl == 1 && op->pb == 1 && op->pr == 1) {
                    if (op->stride == 1) {
                        dw3x3_s1p1_fused(inp, op->w, bias, op->act_w, out, in0.c, in0.h, in0.w, op->act, op->prelu_size, cpu_flags);
                    } else if (op->stride == 2) {
                        dw3x3_s2p1_fused(inp, op->w, bias, op->act_w, out, in0.c, in0.h, in0.w, op->act, op->prelu_size, cpu_flags);
                    } else {
                        dw_gen_fused(inp, op->w, bias, op->act_w, out, in0.c, in0.h, in0.w, op->kh, op->kw, op->stride, op->pt, op->pl, ts.h, ts.w, op->act, op->prelu_size);
                    }
                } else {
                    dw_gen_fused(inp, op->w, bias, op->act_w, out, in0.c, in0.h, in0.w, op->kh, op->kw, op->stride, op->pt, op->pl, ts.h, ts.w, op->act, op->prelu_size);
                }
            } else {
                int32_t g = op->groups, cout_g = op->cout / g, cin_g = op->cin_g;
                if (op->kh == 3 && op->kw == 3 && op->stride == 1 && op->pt == 1 && op->pl == 1 && op->pb == 1 && op->pr == 1) {
                    conv3x3_grp_s1p1_fused(inp, op->w, bias, op->act_w, out, g, cout_g, cin_g, in0.h, in0.w, op->act, op->prelu_size, cpu_flags);
                } else {
                    int64_t K = (int64_t)cin_g * op->kh * op->kw, OHW = (int64_t)ts.h * ts.w, IHW = (int64_t)in0.h * in0.w;
                    for (int32_t gi = 0; gi < g; gi++) {
                        im2col_gen(inp + (size_t)gi * cin_g * IHW, cin_g, in0.h, in0.w, op->kh, op->kw, op->stride, op->pt, op->pl, ts.h, ts.w, scratch);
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
            if (inp != out) memcpy(out, inp, (size_t)in0.c * in0.h * in0.w * sizeof(float));
        } else if (op->op == OP_FC) {
            int64_t K = (int64_t)in0.c * in0.h * in0.w;
            do_sgemm(sgemm_mode, sgemm_ptr, op->cout, 1, K, op->w, K, inp, 1, out, 1);
            if (op->has_bias) for (int32_t c = 0; c < op->cout; c++) out[c] += op->b[c];
        } else if (op->op == OP_SLICE) {
            size_t plane = (size_t)in0.h * in0.w;
            memcpy(out, inp + (size_t)op->kh * plane, (size_t)(op->kw - op->kh) * plane * sizeof(float));
        } else if (op->op == OP_AVGPOOL) {
            op_avgpool(inp, out, in0.c, in0.h, in0.w, op->kh, op->stride, op->pt, op->pl, op->pb, op->pr);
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
    if (mw <= 0 || mh <= 0 || !out_bgr) return;
    int32_t plane = mw * mh;
    if (!rgb || w_px <= 0 || h_px <= 0) {
        for (int32_t i = 0; i < 3 * plane; i++) out_bgr[i] = pad_val;
        return;
    }
    if (nw < 1) nw = 1;
    if (nw > mw) nw = mw;
    if (nh < 1) nh = 1;
    if (nh > mh) nh = mh;
    int32_t pad_x = (mw - nw) / 2, pad_y = (mh - nh) / 2;
    float *out_b = out_bgr, *out_g = out_bgr + plane, *out_r = out_bgr + 2 * plane;
    if (nw != mw || nh != mh) for (int32_t i = 0; i < 3 * plane; i++) out_bgr[i] = pad_val;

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
        fx_arr[ox] = fx;
        omx_arr[ox] = 1.0f - fx;
    }

    int32_t stride = w_px * 3;
    for (int32_t oy = 0; oy < nh; oy++) {
        double sy = ((double)oy + 0.5) * (double)h_px / (double)nh - 0.5;
        if (sy < 0.0) sy = 0.0;
        if (sy > (double)(h_px - 1)) sy = (double)(h_px - 1);
        int32_t y0 = (int32_t)sy, y1 = y0 + 1 < h_px ? y0 + 1 : y0;
        float fy = (float)(sy - (double)y0), omy = 1.0f - fy;
        const uint8_t *row0 = rgb + (size_t)y0 * stride, *row1 = rgb + (size_t)y1 * stride;
        int32_t dst_row = (oy + pad_y) * mw + pad_x;
        float *db = out_b + dst_row, *dg = out_g + dst_row, *dr = out_r + dst_row;
        for (int32_t ox = 0; ox < nw; ox++) {
            int32_t i0 = x0_arr[ox], i1 = x1_arr[ox];
            float fx = fx_arr[ox], omx = omx_arr[ox];
            float w00 = omy * omx, w01 = omy * fx, w10 = fy * omx, w11 = fy * fx;
            dr[ox] = row0[i0] * w00 + row0[i1] * w01 + row1[i0] * w10 + row1[i1] * w11;
            dg[ox] = row0[i0+1] * w00 + row0[i1+1] * w01 + row1[i0+1] * w10 + row1[i1+1] * w11;
            db[ox] = row0[i0+2] * w00 + row0[i1+2] * w01 + row1[i0+2] * w10 + row1[i1+2] * w11;
        }
    }
}

#define M_W 176
#define M_H 96
#define M_N (M_W * M_H)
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
