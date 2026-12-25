/*
 * hospsfa_c.c — Matched C scalar & explicit <arm_neon.h> SIMD baselines for
 * Hospital Cost Stochastic Frontier Analysis (Normal/Half-Normal & Normal/Exponential
 * MLE, JLMS 1982, Battese-Coelli 1988, Translog Elasticities, State-Clustered Bootstrap).
 *
 * Under -DUSE_NEON, implements the exact same algorithmic & microarchitectural
 * workload as dist/hospsfa_arm64:
 *   - Pure <arm_neon.h> vectorized ln_2d, log1p_neg_2d, exp_2d, erfcx_2d,
 *     log_phi_only_2d, and log_phi_mills_2d (zero libm calls in hot loops)
 *   - 4-column register-blocked symmetric weighted_gram with L1 wxj precomputation
 *   - Fused 3-vector matvec_xt_3 (X^T * [wd, wabs, wabl] in one pass over X)
 *   - 4-column unrolled residual sweep & active-row bootstrap compaction
 *   - Active-set Projected Newton + boundary-aware multi-start bootstrap
 *
 * Build scalar:
 *   clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -fno-vectorize \
 *         -Wall -Wextra -Werror baselines/hospsfa_c.c -lm -o dist/hospsfa_c
 * Build NEON SIMD (matched workload):
 *   clang -O3 -mcpu=native -DUSE_NEON \
 *         -Wall -Wextra -Werror baselines/hospsfa_c.c -lm -o dist/hospsfa_c_simd
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef USE_NEON
#include <arm_neon.h>
#endif

#define INPUT_MAGIC  0x41465350534F4801ULL
#define OUTPUT_MAGIC 0x54554F4146535048ULL
#define VERSION_NUM  1U
#define MAX_FILE_SZ  (64ULL * 1024ULL * 1024ULL)
#define MAX_ALLOC_SZ (32ULL * 1024ULL * 1024ULL)

#define LOG_HALF_PI_HALF 0.22579135264472743236
#define LOG_2PI_HALF     0.91893853320467274178
#define INV_SQRT2        0.70710678118654752440
#define INV_SQRT_2PI     0.39894228040143267794
#define SQRT_2_OVER_PI   0.79788456080286535588
#define INV_SQRT_PI      0.56418958354775628695
#define LN2_VAL          0.69314718055994530942
#define BOUND_LO         (-4.5)
#define BOUND_HI         (4.0)
#define EXP_BOUND_LO     0.01110899653824230649
#define MAX_P            24
#define MAX_DIM          (MAX_P + 2)

typedef struct __attribute__((packed)) {
    uint64_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t N;
    uint32_t P;
    uint32_t B;
    uint32_t G;
    uint64_t seed;
    uint32_t max_iter;
    uint32_t boot_max_iter;
    uint32_t y1_col;
    uint32_t y2_col;
    uint32_t y1y1_col;
    uint32_t y2y2_col;
    uint32_t y1y2_col;
    uint32_t y1w_col;
    uint32_t y2w_col;
    uint32_t w_col;
    double   tol;
    uint64_t reserved;
} InputHeader;

typedef struct __attribute__((packed)) {
    uint64_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t N;
    uint32_t P;
    uint32_t B;
    uint32_t G;
    uint64_t elapsed_ns;
    uint32_t hn_iters;
    uint32_t exp_iters;
    uint32_t hn_converged;
    uint32_t exp_converged;
    uint64_t boot_converged;
} OutputHeader;

typedef struct __attribute__((packed)) {
    uint64_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t N;
    uint32_t pad;
    uint64_t elapsed_ns;
} ProbeOutHeader;

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\nmrs %0, CNTVCT_EL0" : "=r"(v));
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t f;
    __asm__ volatile("mrs %0, CNTFRQ_EL0" : "=r"(f));
    return f;
}

static inline uint64_t ticks_to_ns(uint64_t ticks, uint64_t freq) {
    return (ticks / freq) * 1000000000ULL + ((ticks % freq) * 1000000000ULL) / freq;
}

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

#ifdef USE_NEON
/* ============================================================================
 * Pure <arm_neon.h> Vector Transcendentals (Exact Match to dist/hospsfa_arm64)
 * ============================================================================ */

static inline float64x2_t neon_ln_2d(float64x2_t x) {
    const uint64x2_t min_norm_u = vdupq_n_u64(0x0010000000000000ULL);
    const float64x2_t min_norm = vreinterpretq_f64_u64(min_norm_u);
    uint64x2_t is_sub = vcgtq_f64(min_norm, x);
    float64x2_t x_sub = vmulq_f64(x, vdupq_n_f64(18014398509481984.0)); /* 2^54 */
    float64x2_t xs = vbslq_f64(is_sub, x_sub, x);
    float64x2_t sub_corr = vreinterpretq_f64_u64(
        vandq_u64(is_sub, vreinterpretq_u64_f64(vdupq_n_f64(54.0)))
    );

    uint64x2_t bits = vreinterpretq_u64_f64(xs);
    float64x2_t k = vcvtq_f64_s64(vreinterpretq_s64_u64(vshrq_n_u64(bits, 52)));
    k = vsubq_f64(vsubq_f64(k, vdupq_n_f64(1023.0)), sub_corr);

    uint64x2_t mbits = vorrq_u64(
        vandq_u64(bits, vdupq_n_u64(0x000FFFFFFFFFFFFFULL)),
        vdupq_n_u64(0x3FF0000000000000ULL)
    );
    float64x2_t m = vreinterpretq_f64_u64(mbits);

    uint64x2_t gt_s2 = vcgtq_f64(m, vdupq_n_f64(1.41421356237309504880));
    m = vbslq_f64(gt_s2, vmulq_f64(m, vdupq_n_f64(0.5)), m);
    float64x2_t one = vdupq_n_f64(1.0);
    k = vaddq_f64(k, vreinterpretq_f64_u64(vandq_u64(gt_s2, vreinterpretq_u64_f64(one))));

    float64x2_t s = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t w = vmulq_f64(s, s);
    float64x2_t w2 = vmulq_f64(w, w);
    float64x2_t w4 = vmulq_f64(w2, w2);

    float64x2_t p01 = vfmaq_f64(one, vdupq_n_f64(1.0 / 3.0), w);
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), vdupq_n_f64(1.0 / 7.0), w);
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), vdupq_n_f64(1.0 / 11.0), w);
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), vdupq_n_f64(1.0 / 15.0), w);
    float64x2_t p68 = vfmaq_f64(p67, vdupq_n_f64(1.0 / 17.0), w2);
    float64x2_t p03 = vfmaq_f64(p01, p23, w2);
    float64x2_t p48 = vfmaq_f64(p45, p68, w2);
    float64x2_t poly = vfmaq_f64(p03, p48, w4);

    float64x2_t lnm = vmulq_f64(vaddq_f64(s, s), poly);
    float64x2_t ln2_hi = vreinterpretq_f64_u64(vdupq_n_u64(0x3FE62E42FEE00000ULL));
    float64x2_t ln2_lo = vreinterpretq_f64_u64(vdupq_n_u64(0x3DEA39EF35793C76ULL));
    return vfmaq_f64(vfmaq_f64(lnm, k, ln2_lo), k, ln2_hi);
}

static inline float64x2_t neon_log1p_neg_2d(float64x2_t q) {
    /* Exact log1p(-q) = 2 * atanh(-q / (2 - q)) for q in [0, 0.25] (< 5e-16 rel err) */
    float64x2_t s = vdivq_f64(vnegq_f64(q), vsubq_f64(vdupq_n_f64(2.0), q));
    float64x2_t w = vmulq_f64(s, s);
    float64x2_t w2 = vmulq_f64(w, w);
    float64x2_t w4 = vmulq_f64(w2, w2);

    float64x2_t p01 = vfmaq_f64(vdupq_n_f64(1.0), vdupq_n_f64(1.0 / 3.0), w);
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), vdupq_n_f64(1.0 / 7.0), w);
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), vdupq_n_f64(1.0 / 11.0), w);
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), vdupq_n_f64(1.0 / 15.0), w);
    float64x2_t p68 = vfmaq_f64(p67, vdupq_n_f64(1.0 / 17.0), w2);
    float64x2_t p03 = vfmaq_f64(p01, p23, w2);
    float64x2_t p48 = vfmaq_f64(p45, p68, w2);
    float64x2_t poly = vfmaq_f64(p03, p48, w4);
    return vmulq_f64(vaddq_f64(s, s), poly);
}

static inline float64x2_t neon_exp_2d(float64x2_t x) {
    /* Split-k subnormal-safe exp; cap at 710.5 so x > 709.7827 overflows to +Inf */
    const float64x2_t lo_lim = vdupq_n_f64(-745.1332191019412);
    const float64x2_t hi_lim = vdupq_n_f64(710.5);
    uint64x2_t keep = vcgtq_f64(x, lo_lim);
    float64x2_t xc = vbslq_f64(keep, x, lo_lim);
    uint64x2_t gt_hi = vcgtq_f64(xc, hi_lim);
    xc = vbslq_f64(gt_hi, hi_lim, xc);

    float64x2_t k = vrndnq_f64(vmulq_f64(xc, vdupq_n_f64(1.44269504088896340736)));
    int64x2_t ki = vcvtnq_s64_f64(k);

    float64x2_t ln2_hi = vreinterpretq_f64_u64(vdupq_n_u64(0x3FE62E42FEE00000ULL));
    float64x2_t ln2_lo = vreinterpretq_f64_u64(vdupq_n_u64(0x3DEA39EF35793C76ULL));
    float64x2_t r = vfmsq_f64(vfmsq_f64(xc, k, ln2_hi), k, ln2_lo);
    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);

    float64x2_t p89 = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), vdupq_n_f64(1.0 / 362880.0), r);
    float64x2_t p1011 = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), vdupq_n_f64(1.0 / 39916800.0), r);
    float64x2_t p1012 = vfmaq_f64(p1011, vdupq_n_f64(1.0 / 479001600.0), r2);
    float64x2_t p8_12 = vfmaq_f64(p89, p1012, r2);

    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), vdupq_n_f64(1.0 / 120.0), r);
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), vdupq_n_f64(1.0 / 5040.0), r);
    float64x2_t p4_7 = vfmaq_f64(p45, p67, r2);
    float64x2_t p4_12 = vfmaq_f64(p4_7, p8_12, r4);

    float64x2_t p01 = vaddq_f64(vdupq_n_f64(1.0), r);
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(0.5), vdupq_n_f64(1.0 / 6.0), r);
    float64x2_t p = vfmaq_f64(vfmaq_f64(p01, p23, r2), p4_12, r4);

    int64x2_t k1 = vshrq_n_s64(ki, 1);
    int64x2_t k2 = vsubq_s64(ki, k1);
    int64x2_t bias = vdupq_n_s64(1023);
    float64x2_t s1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1, bias), 52));
    float64x2_t s2 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2, bias), 52));
    float64x2_t res = vmulq_f64(vmulq_f64(p, s1), s2);
    return vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(res), keep));
}

static inline float64x2_t neon_erfcx_2d(float64x2_t t) {
    uint64x2_t mask_hi = vcgtq_f64(t, vdupq_n_f64(4.0));
    uint64_t any_hi = vgetq_lane_u64(mask_hi, 0) | vgetq_lane_u64(mask_hi, 1);

    float64x2_t t2 = vmulq_f64(t, t);
    float64x2_t t4 = vmulq_f64(t2, t2);

    float64x2_t p01 = vfmaq_f64(vdupq_n_f64(1.0000000000000027), vdupq_n_f64(1.4442263447436423), t);
    float64x2_t q01 = vfmaq_f64(vdupq_n_f64(1.0),                vdupq_n_f64(2.572605511839796), t);
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(1.0494468559222256), vdupq_n_f64(0.4563088914627985), t);
    float64x2_t q23 = vfmaq_f64(vdupq_n_f64(2.9523213206122927), vdupq_n_f64(1.9672940308219615), t);
    float64x2_t p03 = vfmaq_f64(p01, p23, t2);
    float64x2_t q03 = vfmaq_f64(q01, q23, t2);

    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(0.12357336978918546), vdupq_n_f64(0.019649631288746333), t);
    float64x2_t q45 = vfmaq_f64(vdupq_n_f64(0.8263552891325169),  vdupq_n_f64(0.2202879794172408), t);
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(0.0014415610577734965), vdupq_n_f64(-1.0932556337772183e-09), t);
    float64x2_t q67 = vfmaq_f64(vdupq_n_f64(0.03482951587663427), vdupq_n_f64(0.0025550239255216992), t);
    float64x2_t p47 = vfmaq_f64(p45, p67, t2);
    float64x2_t q47 = vfmaq_f64(q45, q67, t2);

    float64x2_t res_lo = vdivq_f64(vfmaq_f64(p03, p47, t4), vfmaq_f64(q03, q47, t4));
    if (__builtin_expect(!any_hi, 1)) {
        return res_lo;
    }

    float64x2_t t_safe = vbslq_f64(mask_hi, t, vdupq_n_f64(4.0));
    float64x2_t s = vdivq_f64(vdupq_n_f64(1.0), vmulq_f64(t_safe, t_safe));
    float64x2_t s2 = vmulq_f64(s, s);
    float64x2_t s4 = vmulq_f64(s2, s2);

    float64x2_t hp01 = vfmaq_f64(vdupq_n_f64(1.0), vdupq_n_f64(21.670877345453423), s);
    float64x2_t hp23 = vfmaq_f64(vdupq_n_f64(149.65750019325185), vdupq_n_f64(381.1833521995046), s);
    float64x2_t hp45 = vfmaq_f64(vdupq_n_f64(303.97435628070616), vdupq_n_f64(34.156216824436655), s);
    float64x2_t hp = vfmaq_f64(vfmaq_f64(hp01, hp23, s2), hp45, s4);

    float64x2_t hq01 = vfmaq_f64(vdupq_n_f64(1.0), vdupq_n_f64(22.17087734545337), s);
    float64x2_t hq23 = vfmaq_f64(vdupq_n_f64(159.9929388660206), vdupq_n_f64(446.4266636102929), s);
    float64x2_t hq45 = vfmaq_f64(vdupq_n_f64(442.20088109376127), vdupq_n_f64(104.45807858886641), s);
    float64x2_t hq = vfmaq_f64(vfmaq_f64(hq01, hq23, s2), hq45, s4);

    float64x2_t res_hi = vdivq_f64(vmulq_f64(hp, vdupq_n_f64(INV_SQRT_PI)), vmulq_f64(hq, t_safe));
    return vbslq_f64(mask_hi, res_hi, res_lo);
}

static inline __attribute__((always_inline)) void neon_log_phi_mills_2d(
    float64x2_t z, float64x2_t *restrict out_lp, float64x2_t *restrict out_m
) {
    float64x2_t t = vmulq_f64(vabsq_f64(z), vdupq_n_f64(INV_SQRT2));
    float64x2_t ex = neon_erfcx_2d(t);
    float64x2_t neg_hz2 = vmulq_f64(vmulq_f64(z, z), vdupq_n_f64(-0.5));
    uint64x2_t mask_pos = vcgtzq_f64(z);
    uint64_t any_pos = vgetq_lane_u64(mask_pos, 0) | vgetq_lane_u64(mask_pos, 1);

    if (!any_pos) {
        *out_lp = vaddq_f64(vaddq_f64(vdupq_n_f64(-LN2_VAL), neg_hz2), neon_ln_2d(ex));
        *out_m = vdivq_f64(vdupq_n_f64(SQRT_2_OVER_PI), ex);
        return;
    }

    float64x2_t e_half = neon_exp_2d(neg_hz2);
    float64x2_t q = vmulq_f64(vmulq_f64(e_half, ex), vdupq_n_f64(0.5));
    float64x2_t one_m_q = vsubq_f64(vdupq_n_f64(1.0), q);
    float64x2_t ln_arg = neon_ln_2d(vbslq_f64(mask_pos, one_m_q, ex));

    float64x2_t lp_neg = vaddq_f64(vaddq_f64(vdupq_n_f64(-LN2_VAL), neg_hz2), ln_arg);
    float64x2_t lp_small = neon_log1p_neg_2d(q);
    uint64x2_t q_small = vcgtq_f64(vdupq_n_f64(0.25), q);
    float64x2_t lp_pos = vbslq_f64(q_small, lp_small, ln_arg);
    *out_lp = vbslq_f64(mask_pos, lp_pos, lp_neg);

    float64x2_t num = vbslq_f64(mask_pos, vmulq_f64(vdupq_n_f64(INV_SQRT_2PI), e_half), vdupq_n_f64(SQRT_2_OVER_PI));
    float64x2_t den = vbslq_f64(mask_pos, one_m_q, ex);
    *out_m = vdivq_f64(num, den);
}

static inline __attribute__((always_inline)) float64x2_t neon_log_phi_only_2d(float64x2_t z) {
    float64x2_t t = vmulq_f64(vabsq_f64(z), vdupq_n_f64(INV_SQRT2));
    float64x2_t ex = neon_erfcx_2d(t);
    float64x2_t neg_hz2 = vmulq_f64(vmulq_f64(z, z), vdupq_n_f64(-0.5));
    uint64x2_t mask_pos = vcgtzq_f64(z);
    uint64_t any_pos = vgetq_lane_u64(mask_pos, 0) | vgetq_lane_u64(mask_pos, 1);

    if (!any_pos) {
        return vaddq_f64(vaddq_f64(vdupq_n_f64(-LN2_VAL), neg_hz2), neon_ln_2d(ex));
    }

    float64x2_t e_half = neon_exp_2d(neg_hz2);
    float64x2_t q = vmulq_f64(vmulq_f64(e_half, ex), vdupq_n_f64(0.5));
    float64x2_t one_m_q = vsubq_f64(vdupq_n_f64(1.0), q);
    float64x2_t ln_arg = neon_ln_2d(vbslq_f64(mask_pos, one_m_q, ex));

    float64x2_t lp_neg = vaddq_f64(vaddq_f64(vdupq_n_f64(-LN2_VAL), neg_hz2), ln_arg);
    float64x2_t lp_small = neon_log1p_neg_2d(q);
    uint64x2_t q_small = vcgtq_f64(vdupq_n_f64(0.25), q);
    float64x2_t lp_pos = vbslq_f64(q_small, lp_small, ln_arg);
    return vbslq_f64(mask_pos, lp_pos, lp_neg);
}
#else
/* Scalar libm tail-safe log_Phi(z) and inverse Mills ratio phi(z)/Phi(z) */
static inline void log_phi_and_mills(double z, double *out_lp, double *out_m) {
    if (z > 0.0) {
        double q = 0.5 * erfc(z * INV_SQRT2);
        *out_lp = log1p(-q);
        double pdf = INV_SQRT_2PI * exp(-0.5 * z * z);
        *out_m = pdf / (1.0 - q);
    } else if (z >= -8.0) {
        double p = 0.5 * erfc(-z * INV_SQRT2);
        *out_lp = log(p);
        double pdf = INV_SQRT_2PI * exp(-0.5 * z * z);
        *out_m = pdf / p;
    } else {
        double t = -z * INV_SQRT2;
        double s = 1.0 / (t * t);
        static const double hp[6] = {
            1.0, 21.670877345453423, 149.65750019325185,
            381.1833521995046, 303.97435628070616, 34.156216824436655
        };
        static const double hq[6] = {
            1.0, 22.17087734545337, 159.9929388660206,
            446.4266636102929, 442.20088109376127, 104.45807858886641
        };
        double num = hp[0] + s * (hp[1] + s * (hp[2] + s * (hp[3] + s * (hp[4] + s * hp[5]))));
        double den = hq[0] + s * (hq[1] + s * (hq[2] + s * (hq[3] + s * (hq[4] + s * hq[5]))));
        double ex = (num / den) * (INV_SQRT_PI / t);
        *out_lp = -LN2_VAL - 0.5 * z * z + log(ex);
        *out_m = SQRT_2_OVER_PI / ex;
    }
}

static inline double log_phi_only(double z) {
    if (z > 0.0) {
        double q = 0.5 * erfc(z * INV_SQRT2);
        return log1p(-q);
    }
    if (z >= -8.0) {
        return log(0.5 * erfc(-z * INV_SQRT2));
    }
    double t = -z * INV_SQRT2;
    double s = 1.0 / (t * t);
    static const double hp[6] = {
        1.0, 21.670877345453423, 149.65750019325185,
        381.1833521995046, 303.97435628070616, 34.156216824436655
    };
    static const double hq[6] = {
        1.0, 22.17087734545337, 159.9929388660206,
        446.4266636102929, 442.20088109376127, 104.45807858886641
    };
    double num = hp[0] + s * (hp[1] + s * (hp[2] + s * (hp[3] + s * (hp[4] + s * hp[5]))));
    double den = hq[0] + s * (hq[1] + s * (hq[2] + s * (hq[3] + s * (hq[4] + s * hq[5]))));
    double ex = (num / den) * (INV_SQRT_PI / t);
    return -LN2_VAL - 0.5 * z * z + log(ex);
}
#endif

/* ============================================================================
 * Linear Algebra Kernels (Column-Major X: P x N_pad)
 * ============================================================================ */

static void compute_resid(
    const double *restrict y, const double *restrict X, const double *restrict beta,
    double *restrict eps, uint32_t N, uint32_t N_pad, uint32_t P
) {
#ifdef USE_NEON
    (void)N;
    memcpy(eps, y, (size_t)N_pad * sizeof(double));
    uint32_t j = 0;
    for (; j + 4 <= P; j += 4) {
        float64x2_t b0 = vdupq_n_f64(beta[j]);
        float64x2_t b1 = vdupq_n_f64(beta[j + 1]);
        float64x2_t b2 = vdupq_n_f64(beta[j + 2]);
        float64x2_t b3 = vdupq_n_f64(beta[j + 3]);
        const double *x0 = X + (size_t)j * N_pad;
        const double *x1 = x0 + N_pad;
        const double *x2 = x1 + N_pad;
        const double *x3 = x2 + N_pad;
        for (uint32_t i = 0; i < N_pad; i += 4) {
            float64x2_t r0 = vld1q_f64(eps + i);
            float64x2_t r1 = vld1q_f64(eps + i + 2);
            r0 = vfmsq_f64(r0, b0, vld1q_f64(x0 + i));
            r1 = vfmsq_f64(r1, b0, vld1q_f64(x0 + i + 2));
            r0 = vfmsq_f64(r0, b1, vld1q_f64(x1 + i));
            r1 = vfmsq_f64(r1, b1, vld1q_f64(x1 + i + 2));
            r0 = vfmsq_f64(r0, b2, vld1q_f64(x2 + i));
            r1 = vfmsq_f64(r1, b2, vld1q_f64(x2 + i + 2));
            r0 = vfmsq_f64(r0, b3, vld1q_f64(x3 + i));
            r1 = vfmsq_f64(r1, b3, vld1q_f64(x3 + i + 2));
            vst1q_f64(eps + i, r0);
            vst1q_f64(eps + i + 2, r1);
        }
    }
    for (; j < P; ++j) {
        float64x2_t bj = vdupq_n_f64(beta[j]);
        const double *xj = X + (size_t)j * N_pad;
        for (uint32_t i = 0; i < N_pad; i += 4) {
            float64x2_t r0 = vfmsq_f64(vld1q_f64(eps + i), bj, vld1q_f64(xj + i));
            float64x2_t r1 = vfmsq_f64(vld1q_f64(eps + i + 2), bj, vld1q_f64(xj + i + 2));
            vst1q_f64(eps + i, r0);
            vst1q_f64(eps + i + 2, r1);
        }
    }
#else
    for (uint32_t i = 0; i < N; ++i) {
        double acc = y[i];
        for (uint32_t j = 0; j < P; ++j) {
            acc -= beta[j] * X[(size_t)j * N_pad + i];
        }
        eps[i] = acc;
    }
#endif
}

static void matvec_xt(
    const double *restrict X, const double *restrict v, double *restrict out,
    uint32_t N, uint32_t N_pad, uint32_t P
) {
#ifdef USE_NEON
    (void)N;
    for (uint32_t j = 0; j < P; ++j) {
        const double *xj = X + (size_t)j * N_pad;
        float64x2_t s0 = vdupq_n_f64(0.0);
        float64x2_t s1 = vdupq_n_f64(0.0);
        float64x2_t s2 = vdupq_n_f64(0.0);
        float64x2_t s3 = vdupq_n_f64(0.0);
        uint32_t i = 0;
        for (; i + 8 <= N_pad; i += 8) {
            s0 = vfmaq_f64(s0, vld1q_f64(xj + i),     vld1q_f64(v + i));
            s1 = vfmaq_f64(s1, vld1q_f64(xj + i + 2), vld1q_f64(v + i + 2));
            s2 = vfmaq_f64(s2, vld1q_f64(xj + i + 4), vld1q_f64(v + i + 4));
            s3 = vfmaq_f64(s3, vld1q_f64(xj + i + 6), vld1q_f64(v + i + 6));
        }
        for (; i < N_pad; i += 4) {
            s0 = vfmaq_f64(s0, vld1q_f64(xj + i),     vld1q_f64(v + i));
            s1 = vfmaq_f64(s1, vld1q_f64(xj + i + 2), vld1q_f64(v + i + 2));
        }
        out[j] = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
    }
#else
    for (uint32_t j = 0; j < P; ++j) {
        const double *xj = X + (size_t)j * N_pad;
        double acc = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            acc += xj[i] * v[i];
        }
        out[j] = acc;
    }
#endif
}

static void matvec_xt_3(
    const double *restrict X, const double *restrict v0, const double *restrict v1, const double *restrict v2,
    double *restrict out0, double *restrict out1, double *restrict out2,
    uint32_t N, uint32_t N_pad, uint32_t P
) {
#ifdef USE_NEON
    (void)N;
    for (uint32_t j = 0; j < P; ++j) {
        const double *xj = X + (size_t)j * N_pad;
        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
        float64x2_t b0 = vdupq_n_f64(0.0), b1 = vdupq_n_f64(0.0);
        float64x2_t c0 = vdupq_n_f64(0.0), c1 = vdupq_n_f64(0.0);
        for (uint32_t i = 0; i < N_pad; i += 4) {
            float64x2_t x0 = vld1q_f64(xj + i);
            float64x2_t x1 = vld1q_f64(xj + i + 2);
            a0 = vfmaq_f64(a0, x0, vld1q_f64(v0 + i));
            a1 = vfmaq_f64(a1, x1, vld1q_f64(v0 + i + 2));
            b0 = vfmaq_f64(b0, x0, vld1q_f64(v1 + i));
            b1 = vfmaq_f64(b1, x1, vld1q_f64(v1 + i + 2));
            c0 = vfmaq_f64(c0, x0, vld1q_f64(v2 + i));
            c1 = vfmaq_f64(c1, x1, vld1q_f64(v2 + i + 2));
        }
        out0[j] = vaddvq_f64(vaddq_f64(a0, a1));
        out1[j] = vaddvq_f64(vaddq_f64(b0, b1));
        out2[j] = vaddvq_f64(vaddq_f64(c0, c1));
    }
#else
    for (uint32_t j = 0; j < P; ++j) {
        const double *xj = X + (size_t)j * N_pad;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            double x = xj[i];
            s0 += x * v0[i];
            s1 += x * v1[i];
            s2 += x * v2[i];
        }
        out0[j] = s0;
        out1[j] = s1;
        out2[j] = s2;
    }
#endif
}

static void weighted_gram(
    const double *restrict X, const double *restrict wt, double *restrict wxj, double *restrict H,
    uint32_t N, uint32_t N_pad, uint32_t P, uint32_t stride
) {
#ifdef USE_NEON
    (void)N;
    for (uint32_t j = 0; j < P; ++j) {
        const double *xj = X + (size_t)j * N_pad;
        for (uint32_t i = 0; i < N_pad; i += 4) {
            vst1q_f64(wxj + i,     vmulq_f64(vld1q_f64(xj + i),     vld1q_f64(wt + i)));
            vst1q_f64(wxj + i + 2, vmulq_f64(vld1q_f64(xj + i + 2), vld1q_f64(wt + i + 2)));
        }
        uint32_t k = j;
        for (; k + 4 <= P; k += 4) {
            const double *x0 = X + (size_t)k * N_pad;
            const double *x1 = x0 + N_pad;
            const double *x2 = x1 + N_pad;
            const double *x3 = x2 + N_pad;
            float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
            float64x2_t b0 = vdupq_n_f64(0.0), b1 = vdupq_n_f64(0.0);
            float64x2_t c0 = vdupq_n_f64(0.0), c1 = vdupq_n_f64(0.0);
            float64x2_t d0 = vdupq_n_f64(0.0), d1 = vdupq_n_f64(0.0);
            for (uint32_t i = 0; i < N_pad; i += 4) {
                float64x2_t w0 = vld1q_f64(wxj + i);
                float64x2_t w1 = vld1q_f64(wxj + i + 2);
                a0 = vfmaq_f64(a0, w0, vld1q_f64(x0 + i));
                a1 = vfmaq_f64(a1, w1, vld1q_f64(x0 + i + 2));
                b0 = vfmaq_f64(b0, w0, vld1q_f64(x1 + i));
                b1 = vfmaq_f64(b1, w1, vld1q_f64(x1 + i + 2));
                c0 = vfmaq_f64(c0, w0, vld1q_f64(x2 + i));
                c1 = vfmaq_f64(c1, w1, vld1q_f64(x2 + i + 2));
                d0 = vfmaq_f64(d0, w0, vld1q_f64(x3 + i));
                d1 = vfmaq_f64(d1, w1, vld1q_f64(x3 + i + 2));
            }
            double v0 = vaddvq_f64(vaddq_f64(a0, a1));
            double v1 = vaddvq_f64(vaddq_f64(b0, b1));
            double v2 = vaddvq_f64(vaddq_f64(c0, c1));
            double v3 = vaddvq_f64(vaddq_f64(d0, d1));
            H[(size_t)j * stride + (k + 0)] = v0; H[(size_t)(k + 0) * stride + j] = v0;
            H[(size_t)j * stride + (k + 1)] = v1; H[(size_t)(k + 1) * stride + j] = v1;
            H[(size_t)j * stride + (k + 2)] = v2; H[(size_t)(k + 2) * stride + j] = v2;
            H[(size_t)j * stride + (k + 3)] = v3; H[(size_t)(k + 3) * stride + j] = v3;
        }
        for (; k < P; ++k) {
            const double *xk = X + (size_t)k * N_pad;
            float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
            for (uint32_t i = 0; i < N_pad; i += 4) {
                s0 = vfmaq_f64(s0, vld1q_f64(wxj + i),     vld1q_f64(xk + i));
                s1 = vfmaq_f64(s1, vld1q_f64(wxj + i + 2), vld1q_f64(xk + i + 2));
            }
            double val = vaddvq_f64(vaddq_f64(s0, s1));
            H[(size_t)j * stride + k] = val;
            H[(size_t)k * stride + j] = val;
        }
    }
#else
    for (uint32_t j = 0; j < P; ++j) {
        const double *xj = X + (size_t)j * N_pad;
        for (uint32_t i = 0; i < N; ++i) {
            wxj[i] = xj[i] * wt[i];
        }
        for (uint32_t k = j; k < P; ++k) {
            const double *xk = X + (size_t)k * N_pad;
            double val = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                val += wxj[i] * xk[i];
            }
            H[(size_t)j * stride + k] = val;
            H[(size_t)k * stride + j] = val;
        }
    }
#endif
}

static int cholesky_solve(
    const double *restrict A, const double *restrict rhs, double *restrict sol,
    uint32_t dim, double ridge
) {
    double L[MAX_DIM * MAX_DIM];
    for (uint32_t i = 0; i < dim; ++i) {
        for (uint32_t j = 0; j <= i; ++j) {
            double sum = A[(size_t)i * dim + j];
            if (i == j) sum += ridge;
            for (uint32_t k = 0; k < j; ++k) {
                sum -= L[i * dim + k] * L[j * dim + k];
            }
            if (i == j) {
                if (sum <= 1e-14 || !is_finite_f64(sum)) return 0;
                L[i * dim + i] = sqrt(sum);
            } else {
                L[i * dim + j] = sum / L[j * dim + j];
            }
        }
    }
    double tmp[MAX_DIM];
    for (uint32_t i = 0; i < dim; ++i) {
        double sum = rhs[i];
        for (uint32_t k = 0; k < i; ++k) sum -= L[i * dim + k] * tmp[k];
        tmp[i] = sum / L[i * dim + i];
    }
    for (int i = (int)dim - 1; i >= 0; --i) {
        double sum = tmp[i];
        for (uint32_t k = (uint32_t)i + 1; k < dim; ++k) sum -= L[k * dim + i] * sol[k];
        sol[i] = sum / L[i * dim + i];
    }
    return 1;
}

typedef struct {
    double *restrict eps;
    double *restrict wd;
    double *restrict wabb;
    double *restrict wabs;
    double *restrict wabl;
    double *restrict wxj;
} EvalScratch;

/* ============================================================================
 * SFA Objective, Gradient & Hessian Kernels (HN & EXP)
 * ============================================================================ */

static double eval_nll_hn(
    const double *restrict th, const double *restrict y, const double *restrict X, const double *restrict w,
    EvalScratch *restrict sc, uint32_t N, uint32_t N_pad, uint32_t P
) {
    double ls = th[P];
    double ll = th[P + 1];
    double sig = exp(ls);
    double lam = exp(ll);
    double inv_s = 1.0 / sig;
    double c0 = -ls - LOG_HALF_PI_HALF;
    compute_resid(y, X, th, sc->eps, N, N_pad, P);
#ifdef USE_NEON
    const double *restrict eps = sc->eps;
    float64x2_t v_inv_s = vdupq_n_f64(inv_s);
    float64x2_t v_lam = vdupq_n_f64(lam);
    float64x2_t v_c0 = vdupq_n_f64(c0);
    float64x2_t v_half = vdupq_n_f64(0.5);
    float64x2_t v_nll = vdupq_n_f64(0.0);
    for (uint32_t i = 0; i < N_pad; i += 2) {
        float64x2_t wi = vld1q_f64(w + i);
        float64x2_t s = vmulq_f64(vld1q_f64(eps + i), v_inv_s);
        float64x2_t lp = neon_log_phi_only_2d(vmulq_f64(v_lam, s));
        float64x2_t ll_i = vfmsq_f64(vaddq_f64(v_c0, lp), v_half, vmulq_f64(s, s));
        v_nll = vfmsq_f64(v_nll, wi, ll_i);
    }
    return vaddvq_f64(v_nll);
#else
    double nll = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        double wi = w[i];
        if (wi == 0.0) continue;
        double s = sc->eps[i] * inv_s;
        double z = lam * s;
        double lp = log_phi_only(z);
        nll -= wi * (c0 - 0.5 * s * s + lp);
    }
    return nll;
#endif
}

static double eval_fgh_hn(
    const double *restrict th, const double *restrict y, const double *restrict X, const double *restrict w,
    EvalScratch *restrict sc, double *restrict g, double *restrict H, uint32_t N, uint32_t N_pad, uint32_t P
) {
    uint32_t dim = P + 2;
    double ls = th[P];
    double ll = th[P + 1];
    double sig = exp(ls);
    double lam = exp(ll);
    double inv_s = 1.0 / sig;
    double inv_s2 = inv_s * inv_s;
    double lam2 = lam * lam;
    double lam_inv_s = lam * inv_s;
    double two_inv_s = 2.0 * inv_s;
    double c0 = -ls - LOG_HALF_PI_HALF;

    compute_resid(y, X, th, sc->eps, N, N_pad, P);

    double nll = 0.0, g_ls = 0.0, g_ll = 0.0;
    double h_ss = 0.0, h_sl = 0.0, h_ll = 0.0;

#ifdef USE_NEON
    const double *restrict eps = sc->eps;
    double *restrict wd = sc->wd;
    double *restrict wabb = sc->wabb;
    double *restrict wabs = sc->wabs;
    double *restrict wabl = sc->wabl;
    float64x2_t v_inv_s = vdupq_n_f64(inv_s);
    float64x2_t v_lam = vdupq_n_f64(lam);
    float64x2_t v_inv_s2 = vdupq_n_f64(inv_s2);
    float64x2_t v_lam2 = vdupq_n_f64(lam2);
    float64x2_t v_lam_invs = vdupq_n_f64(lam_inv_s);
    float64x2_t v_two_invs = vdupq_n_f64(two_inv_s);
    float64x2_t v_c0 = vdupq_n_f64(c0);
    float64x2_t v_half = vdupq_n_f64(0.5);
    float64x2_t v_one = vdupq_n_f64(1.0);
    float64x2_t a_nll = vdupq_n_f64(0.0), a_gls = vdupq_n_f64(0.0), a_gll = vdupq_n_f64(0.0);
    float64x2_t a_hss = vdupq_n_f64(0.0), a_hsl = vdupq_n_f64(0.0), a_hll = vdupq_n_f64(0.0);

    for (uint32_t i = 0; i < N_pad; i += 2) {
        float64x2_t wi = vld1q_f64(w + i);
        float64x2_t s = vmulq_f64(vld1q_f64(eps + i), v_inv_s);
        float64x2_t z = vmulq_f64(v_lam, s);
        float64x2_t lp, h;
        neon_log_phi_mills_2d(z, &lp, &h);
        float64x2_t s2 = vmulq_f64(s, s);
        float64x2_t zh = vmulq_f64(z, h);
        float64x2_t q = vmulq_f64(h, vaddq_f64(z, h));

        a_nll = vfmsq_f64(a_nll, wi, vfmsq_f64(vaddq_f64(v_c0, lp), v_half, s2));
        float64x2_t d = vmulq_f64(vfmaq_f64(vnegq_f64(s), v_lam, h), v_inv_s);
        vst1q_f64(wd + i, vmulq_f64(wi, d));

        a_gls = vfmaq_f64(a_gls, wi, vaddq_f64(vsubq_f64(v_one, s2), zh));
        a_gll = vfmsq_f64(a_gll, wi, zh);

        float64x2_t abb = vmulq_f64(vfmaq_f64(v_one, v_lam2, q), v_inv_s2);
        vst1q_f64(wabb + i, vmulq_f64(wi, abb));

        float64x2_t h_zq = vfmsq_f64(h, z, q);
        float64x2_t abl = vmulq_f64(v_lam_invs, h_zq);
        float64x2_t abs_v = vsubq_f64(vmulq_f64(v_two_invs, s), abl);
        vst1q_f64(wabs + i, vmulq_f64(wi, abs_v));
        vst1q_f64(wabl + i, vmulq_f64(wi, abl));

        float64x2_t t = vmulq_f64(z, h_zq);
        a_hss = vfmaq_f64(a_hss, wi, vsubq_f64(vaddq_f64(s2, s2), t));
        a_hsl = vfmaq_f64(a_hsl, wi, t);
        a_hll = vfmsq_f64(a_hll, wi, t);
    }
    nll = vaddvq_f64(a_nll);
    g_ls = vaddvq_f64(a_gls);
    g_ll = vaddvq_f64(a_gll);
    h_ss = vaddvq_f64(a_hss);
    h_sl = vaddvq_f64(a_hsl);
    h_ll = vaddvq_f64(a_hll);
#else
    for (uint32_t i = 0; i < N; ++i) {
        double wi = w[i];
        if (wi == 0.0) {
            sc->wd[i] = 0.0; sc->wabb[i] = 0.0; sc->wabs[i] = 0.0; sc->wabl[i] = 0.0;
            continue;
        }
        double s = sc->eps[i] * inv_s;
        double z = lam * s;
        double lp, h;
        log_phi_and_mills(z, &lp, &h);
        double q = h * (z + h);
        double s2 = s * s;
        double zh = z * h;

        nll -= wi * (c0 - 0.5 * s2 + lp);
        sc->wd[i] = wi * ((-s + lam * h) * inv_s);
        g_ls += wi * (1.0 - s2 + zh);
        g_ll += wi * (-zh);

        sc->wabb[i] = wi * ((1.0 + lam2 * q) * inv_s2);
        double h_zq = h - z * q;
        double abl = lam_inv_s * h_zq;
        sc->wabl[i] = wi * abl;
        sc->wabs[i] = wi * (two_inv_s * s - abl);
        double t = z * h_zq;
        h_ss += wi * (2.0 * s2 - t);
        h_sl += wi * t;
        h_ll += wi * (-t);
    }
    for (uint32_t i = N; i < N_pad; ++i) {
        sc->wd[i] = 0.0; sc->wabb[i] = 0.0; sc->wabs[i] = 0.0; sc->wabl[i] = 0.0;
    }
#endif

    double col_s[MAX_P], col_l[MAX_P];
    matvec_xt_3(X, sc->wd, sc->wabs, sc->wabl, g, col_s, col_l, N, N_pad, P);
    g[P] = g_ls;
    g[P + 1] = g_ll;

    weighted_gram(X, sc->wabb, sc->wxj, H, N, N_pad, P, dim);
    for (uint32_t j = 0; j < P; ++j) {
        H[(size_t)j * dim + P] = col_s[j];
        H[(size_t)P * dim + j] = col_s[j];
        H[(size_t)j * dim + (P + 1)] = col_l[j];
        H[(size_t)(P + 1) * dim + j] = col_l[j];
    }
    H[(size_t)P * dim + P] = h_ss;
    H[(size_t)P * dim + (P + 1)] = h_sl;
    H[(size_t)(P + 1) * dim + P] = h_sl;
    H[(size_t)(P + 1) * dim + (P + 1)] = h_ll;
    return nll;
}

static double eval_nll_exp(
    const double *restrict th, const double *restrict y, const double *restrict X, const double *restrict w,
    EvalScratch *restrict sc, uint32_t N, uint32_t N_pad, uint32_t P
) {
    double lv = th[P];
    double lu = th[P + 1];
    double sv = exp(lv);
    double su = exp(lu);
    double inv_sv = 1.0 / sv;
    double rho = sv / su;
    double c0 = lu - 0.5 * rho * rho;
    compute_resid(y, X, th, sc->eps, N, N_pad, P);
#ifdef USE_NEON
    const double *restrict eps = sc->eps;
    float64x2_t v_inv_sv = vdupq_n_f64(inv_sv);
    float64x2_t v_rho = vdupq_n_f64(rho);
    float64x2_t v_c0 = vdupq_n_f64(c0);
    float64x2_t v_nll = vdupq_n_f64(0.0);
    for (uint32_t i = 0; i < N_pad; i += 2) {
        float64x2_t wi = vld1q_f64(w + i);
        float64x2_t s = vmulq_f64(vld1q_f64(eps + i), v_inv_sv);
        float64x2_t lp = neon_log_phi_only_2d(vsubq_f64(s, v_rho));
        float64x2_t term = vsubq_f64(vfmaq_f64(v_c0, v_rho, s), lp);
        v_nll = vfmaq_f64(v_nll, wi, term);
    }
    return vaddvq_f64(v_nll);
#else
    double nll = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        double wi = w[i];
        if (wi == 0.0) continue;
        double s = sc->eps[i] * inv_sv;
        double a = s - rho;
        double lp = log_phi_only(a);
        nll += wi * (c0 + rho * s - lp);
    }
    return nll;
#endif
}

static double eval_fgh_exp(
    const double *restrict th, const double *restrict y, const double *restrict X, const double *restrict w,
    EvalScratch *restrict sc, double *restrict g, double *restrict H, uint32_t N, uint32_t N_pad, uint32_t P
) {
    uint32_t dim = P + 2;
    double lv = th[P];
    double lu = th[P + 1];
    double sv = exp(lv);
    double su = exp(lu);
    double inv_sv = 1.0 / sv;
    double inv_sv2 = inv_sv * inv_sv;
    double rho = sv / su;
    double rho2 = rho * rho;
    double rho_inv_sv = rho * inv_sv;
    double c0 = lu - 0.5 * rho2;

    compute_resid(y, X, th, sc->eps, N, N_pad, P);

    double nll = 0.0, g_lv = 0.0, g_lu = 0.0;
    double h_vv = 0.0, h_vu = 0.0, h_uu = 0.0;

#ifdef USE_NEON
    const double *restrict eps = sc->eps;
    double *restrict wd = sc->wd;
    double *restrict wabb = sc->wabb;
    double *restrict wabs = sc->wabs;
    double *restrict wabl = sc->wabl;
    float64x2_t v_inv_sv = vdupq_n_f64(inv_sv);
    float64x2_t v_rho = vdupq_n_f64(rho);
    float64x2_t v_inv_sv2 = vdupq_n_f64(inv_sv2);
    float64x2_t v_rho2 = vdupq_n_f64(rho2);
    float64x2_t v_two_rho2 = vdupq_n_f64(2.0 * rho2);
    float64x2_t v_rho_invsv = vdupq_n_f64(rho_inv_sv);
    float64x2_t v_c0 = vdupq_n_f64(c0);
    float64x2_t v_one = vdupq_n_f64(1.0);
    float64x2_t a_nll = vdupq_n_f64(0.0), a_glv = vdupq_n_f64(0.0), a_glu = vdupq_n_f64(0.0);
    float64x2_t a_hvv = vdupq_n_f64(0.0), a_hvu = vdupq_n_f64(0.0), a_huu = vdupq_n_f64(0.0);

    for (uint32_t i = 0; i < N_pad; i += 2) {
        float64x2_t wi = vld1q_f64(w + i);
        float64x2_t s = vmulq_f64(vld1q_f64(eps + i), v_inv_sv);
        float64x2_t a = vsubq_f64(s, v_rho);
        float64x2_t lp, h;
        neon_log_phi_mills_2d(a, &lp, &h);
        float64x2_t q = vmulq_f64(h, vaddq_f64(a, h));
        float64x2_t sp = vaddq_f64(s, v_rho);

        a_nll = vfmaq_f64(a_nll, wi, vsubq_f64(vfmaq_f64(v_c0, v_rho, s), lp));
        vst1q_f64(wd + i, vmulq_f64(wi, vmulq_f64(vsubq_f64(h, v_rho), v_inv_sv)));

        a_glv = vfmaq_f64(a_glv, wi, vfmaq_f64(vnegq_f64(v_rho2), sp, h));
        float64x2_t sh = vaddq_f64(s, h);
        a_glu = vfmaq_f64(a_glu, wi, vfmsq_f64(vaddq_f64(v_one, v_rho2), v_rho, sh));

        vst1q_f64(wabb + i, vmulq_f64(wi, vmulq_f64(q, v_inv_sv2)));
        vst1q_f64(wabs + i, vmulq_f64(wi, vmulq_f64(vfmaq_f64(vnegq_f64(h), sp, q), v_inv_sv)));
        vst1q_f64(wabl + i, vmulq_f64(wi, vmulq_f64(v_rho_invsv, vsubq_f64(v_one, q))));

        float64x2_t t_vv = vfmaq_f64(vfmaq_f64(vnegq_f64(v_two_rho2), vsubq_f64(v_rho, s), h), vmulq_f64(sp, sp), q);
        float64x2_t t_vu = vfmsq_f64(v_two_rho2, v_rho, vfmaq_f64(h, sp, q));
        float64x2_t t_uu = vfmaq_f64(vfmaq_f64(vnegq_f64(v_two_rho2), v_rho, sh), v_rho2, q);
        a_hvv = vfmaq_f64(a_hvv, wi, t_vv);
        a_hvu = vfmaq_f64(a_hvu, wi, t_vu);
        a_huu = vfmaq_f64(a_huu, wi, t_uu);
    }
    nll = vaddvq_f64(a_nll);
    g_lv = vaddvq_f64(a_glv);
    g_lu = vaddvq_f64(a_glu);
    h_vv = vaddvq_f64(a_hvv);
    h_vu = vaddvq_f64(a_hvu);
    h_uu = vaddvq_f64(a_huu);
#else
    for (uint32_t i = 0; i < N; ++i) {
        double wi = w[i];
        if (wi == 0.0) {
            sc->wd[i] = 0.0; sc->wabb[i] = 0.0; sc->wabs[i] = 0.0; sc->wabl[i] = 0.0;
            continue;
        }
        double s = sc->eps[i] * inv_sv;
        double a = s - rho;
        double lp, h;
        log_phi_and_mills(a, &lp, &h);
        double q = h * (a + h);
        double sp = s + rho;

        nll += wi * (c0 + rho * s - lp);
        sc->wd[i] = wi * ((h - rho) * inv_sv);
        g_lv += wi * (-rho2 + sp * h);
        g_lu += wi * (1.0 + rho2 - rho * s - rho * h);

        sc->wabb[i] = wi * (q * inv_sv2);
        sc->wabs[i] = wi * ((-h + sp * q) * inv_sv);
        sc->wabl[i] = wi * (rho_inv_sv * (1.0 - q));

        h_vv += wi * (-2.0 * rho2 + (-s + rho) * h + sp * sp * q);
        h_vu += wi * (2.0 * rho2 - rho * h - rho * sp * q);
        h_uu += wi * (-2.0 * rho2 + rho * s + rho * h + rho2 * q);
    }
    for (uint32_t i = N; i < N_pad; ++i) {
        sc->wd[i] = 0.0; sc->wabb[i] = 0.0; sc->wabs[i] = 0.0; sc->wabl[i] = 0.0;
    }
#endif

    double col_v[MAX_P], col_u[MAX_P];
    matvec_xt_3(X, sc->wd, sc->wabs, sc->wabl, g, col_v, col_u, N, N_pad, P);
    g[P] = g_lv;
    g[P + 1] = g_lu;

    weighted_gram(X, sc->wabb, sc->wxj, H, N, N_pad, P, dim);
    for (uint32_t j = 0; j < P; ++j) {
        H[(size_t)j * dim + P] = col_v[j];
        H[(size_t)P * dim + j] = col_v[j];
        H[(size_t)j * dim + (P + 1)] = col_u[j];
        H[(size_t)(P + 1) * dim + j] = col_u[j];
    }
    H[(size_t)P * dim + P] = h_vv;
    H[(size_t)P * dim + (P + 1)] = h_vu;
    H[(size_t)(P + 1) * dim + P] = h_vu;
    H[(size_t)(P + 1) * dim + (P + 1)] = h_uu;
    return nll;
}

static inline void clamp_theta(double *th, uint32_t P) {
    if (th[P] < BOUND_LO) th[P] = BOUND_LO;
    if (th[P] > BOUND_HI) th[P] = BOUND_HI;
    if (th[P + 1] < BOUND_LO) th[P + 1] = BOUND_LO;
    if (th[P + 1] > BOUND_HI) th[P + 1] = BOUND_HI;
}

static double projected_gnorm(const double *th, const double *g, uint32_t P) {
    double mx = 0.0;
    for (uint32_t j = 0; j < P + 2; ++j) {
        double gj = g[j];
        if (j >= P) {
            if ((th[j] <= BOUND_LO + 1e-12 && gj > 0.0) ||
                (th[j] >= BOUND_HI - 1e-12 && gj < 0.0)) {
                gj = 0.0;
            }
        }
        double ag = fabs(gj);
        if (ag > mx) mx = ag;
    }
    return mx;
}

static void solve_newton(
    const double *th0, const double *y, const double *X, const double *w,
    EvalScratch *sc, int is_exp, uint32_t N, uint32_t N_pad, uint32_t P,
    uint32_t max_iter, double tol,
    double *th_out, double *ll_out, double *gnorm_out, uint32_t *iters_out, uint32_t *conv_out
) {
    uint32_t dim = P + 2;
    double th[MAX_DIM], g[MAX_DIM], g_eff[MAX_DIM], neg_g[MAX_DIM];
    double H[MAX_DIM * MAX_DIM], delta[MAX_DIM], cand[MAX_DIM];
    memcpy(th, th0, dim * sizeof(double));
    clamp_theta(th, P);

    double f_val = is_exp
        ? eval_fgh_exp(th, y, X, w, sc, g, H, N, N_pad, P)
        : eval_fgh_hn(th, y, X, w, sc, g, H, N, N_pad, P);
    double gnorm = projected_gnorm(th, g, P);
    uint32_t iters = 0;
    uint32_t converged = 0;

    for (uint32_t it = 0; it < max_iter; ++it) {
        iters = it;
        if (gnorm < tol) {
            converged = 1;
            break;
        }
        memcpy(g_eff, g, dim * sizeof(double));
        for (uint32_t idx = P; idx < dim; ++idx) {
            if ((th[idx] <= BOUND_LO + 1e-12 && g[idx] > 0.0) ||
                (th[idx] >= BOUND_HI - 1e-12 && g[idx] < 0.0)) {
                g_eff[idx] = 0.0;
                for (uint32_t k = 0; k < dim; ++k) {
                    H[(size_t)idx * dim + k] = 0.0;
                    H[(size_t)k * dim + idx] = 0.0;
                }
                H[(size_t)idx * dim + idx] = 1.0;
            }
        }
        for (uint32_t j = 0; j < dim; ++j) neg_g[j] = -g_eff[j];

        int solved = 0;
        double mu = 0.0;
        for (int attempt = 0; attempt < 13; ++attempt) {
            if (cholesky_solve(H, neg_g, delta, dim, mu)) {
                solved = 1;
                break;
            }
            mu = (attempt == 0) ? 1e-8 : mu * 10.0;
        }
        if (solved) {
            for (uint32_t j = 0; j < dim; ++j) {
                if (!is_finite_f64(delta[j])) { solved = 0; break; }
            }
        }
        if (!solved) {
            double gn2 = 0.0;
            for (uint32_t j = 0; j < dim; ++j) gn2 += g_eff[j] * g_eff[j];
            double gn = sqrt(gn2);
            double inv_gn = 1.0 / (gn > 1.0 ? gn : 1.0);
            for (uint32_t j = 0; j < dim; ++j) delta[j] = -g_eff[j] * inv_gn;
        }

        double max_step = 0.0;
        for (uint32_t j = 0; j < dim; ++j) {
            double a = fabs(delta[j]);
            if (a > max_step) max_step = a;
        }
        if (max_step > 2.0) {
            double sc_f = 2.0 / max_step;
            for (uint32_t j = 0; j < dim; ++j) delta[j] *= sc_f;
        }

        double slope = 0.0;
        for (uint32_t j = 0; j < dim; ++j) slope += g_eff[j] * delta[j];
        if (slope >= 0.0) {
            double gn2 = 0.0;
            for (uint32_t j = 0; j < dim; ++j) gn2 += g_eff[j] * g_eff[j];
            double gn = sqrt(gn2);
            double inv_gn = 1.0 / (gn > 1.0 ? gn : 1.0);
            slope = 0.0;
            for (uint32_t j = 0; j < dim; ++j) {
                delta[j] = -g_eff[j] * inv_gn;
                slope += g_eff[j] * delta[j];
            }
        }

        double f_tol = 1e-12 * (1.0 + fabs(f_val));
        double alpha = 1.0;
        int accepted = 0;
        double th_best[MAX_DIM];
        memcpy(th_best, th, dim * sizeof(double));
        for (int ls = 0; ls < 16; ++ls) {
            for (uint32_t j = 0; j < dim; ++j) cand[j] = th[j] + alpha * delta[j];
            clamp_theta(cand, P);
            double f_cand = is_exp
                ? eval_nll_exp(cand, y, X, w, sc, N, N_pad, P)
                : eval_nll_hn(cand, y, X, w, sc, N, N_pad, P);
            if (is_finite_f64(f_cand) && f_cand <= f_val + 1e-4 * alpha * slope + f_tol) {
                memcpy(th_best, cand, dim * sizeof(double));
                accepted = 1;
                break;
            }
            alpha *= 0.5;
        }

        if (!accepted) {
            double amax = 0.0;
            for (uint32_t j = 0; j < dim; ++j) {
                double a = fabs(alpha * delta[j]);
                if (a > amax) amax = a;
            }
            if (amax < 1e-12 || gnorm < 1e-5) {
                converged = (gnorm < 1e-4) ? 1U : 0U;
                break;
            }
            double gn2 = 0.0;
            for (uint32_t j = 0; j < dim; ++j) gn2 += g_eff[j] * g_eff[j];
            double gn = sqrt(gn2);
            double inv_gn = 1e-6 / (gn > 1.0 ? gn : 1.0);
            for (uint32_t j = 0; j < dim; ++j) cand[j] = th[j] - g_eff[j] * inv_gn;
            clamp_theta(cand, P);
            double f_cand = is_exp
                ? eval_nll_exp(cand, y, X, w, sc, N, N_pad, P)
                : eval_nll_hn(cand, y, X, w, sc, N, N_pad, P);
            if (is_finite_f64(f_cand) && f_cand < f_val) {
                memcpy(th_best, cand, dim * sizeof(double));
            } else {
                converged = (gnorm < 1e-4) ? 1U : 0U;
                break;
            }
        }

        double step_diff = 0.0;
        for (uint32_t j = 0; j < dim; ++j) {
            double d = fabs(th_best[j] - th[j]);
            if (d > step_diff) step_diff = d;
        }
        memcpy(th, th_best, dim * sizeof(double));
        f_val = is_exp
            ? eval_fgh_exp(th, y, X, w, sc, g, H, N, N_pad, P)
            : eval_fgh_hn(th, y, X, w, sc, g, H, N, N_pad, P);
        gnorm = projected_gnorm(th, g, P);
        iters = it + 1;
        if (gnorm < tol || (step_diff < 1e-10 && gnorm < 1e-5)) {
            converged = 1;
            break;
        }
    }

    memcpy(th_out, th, dim * sizeof(double));
    *ll_out = -f_val;
    *gnorm_out = gnorm;
    *iters_out = iters;
    *conv_out = converged;
}

static void compute_scores_hn(
    const double *restrict th, const double *restrict y, const double *restrict X, EvalScratch *restrict sc,
    uint32_t N, uint32_t N_pad, uint32_t P, double *restrict jlms, double *restrict bc
) {
    double sig = exp(th[P]);
    double lam = exp(th[P + 1]);
    double sv = sig / sqrt(1.0 + lam * lam);
    double su = lam * sv;
    double ratio = (su * su) / (sig * sig);
    double sig_star = su * sv / sig;
    double inv_ss = 1.0 / sig_star;
    double half_ss2 = 0.5 * sig_star * sig_star;
    compute_resid(y, X, th, sc->eps, N, N_pad, P);
#ifdef USE_NEON
    const double *restrict eps = sc->eps;
    float64x2_t v_ratio = vdupq_n_f64(ratio);
    float64x2_t v_ss = vdupq_n_f64(sig_star);
    float64x2_t v_inv_ss = vdupq_n_f64(inv_ss);
    float64x2_t v_hss2 = vdupq_n_f64(half_ss2);
    for (uint32_t i = 0; i < N; i += 2) {
        float64x2_t mu_s = vmulq_f64(vld1q_f64(eps + i), v_ratio);
        float64x2_t r = vmulq_f64(mu_s, v_inv_ss);
        float64x2_t lp, h;
        neon_log_phi_mills_2d(r, &lp, &h);
        float64x2_t vj = vmulq_f64(v_ss, vaddq_f64(h, r));
        float64x2_t lp_sh = neon_log_phi_only_2d(vsubq_f64(r, v_ss));
        float64x2_t vb = neon_exp_2d(vaddq_f64(vsubq_f64(vsubq_f64(lp_sh, lp), mu_s), v_hss2));
        if (i + 2 <= N) {
            vst1q_f64(jlms + i, vj);
            vst1q_f64(bc + i, vb);
        } else {
            jlms[i] = vgetq_lane_f64(vj, 0);
            bc[i] = vgetq_lane_f64(vb, 0);
        }
    }
#else
    for (uint32_t i = 0; i < N; ++i) {
        double mu_s = sc->eps[i] * ratio;
        double r = mu_s * inv_ss;
        double lp, h;
        log_phi_and_mills(r, &lp, &h);
        jlms[i] = sig_star * (h + r);
        double lp_shift = log_phi_only(r - sig_star);
        bc[i] = exp(lp_shift - lp - mu_s + half_ss2);
    }
#endif
}

static void compute_scores_exp(
    const double *restrict th, const double *restrict y, const double *restrict X, EvalScratch *restrict sc,
    uint32_t N, uint32_t N_pad, uint32_t P, double *restrict jlms, double *restrict bc
) {
    double sv = exp(th[P]);
    double su = exp(th[P + 1]);
    double inv_sv = 1.0 / sv;
    double shift = (sv * sv) / su;
    double half_sv2 = 0.5 * sv * sv;
    compute_resid(y, X, th, sc->eps, N, N_pad, P);
#ifdef USE_NEON
    const double *restrict eps = sc->eps;
    float64x2_t v_shift = vdupq_n_f64(shift);
    float64x2_t v_sv = vdupq_n_f64(sv);
    float64x2_t v_inv_sv = vdupq_n_f64(inv_sv);
    float64x2_t v_hsv2 = vdupq_n_f64(half_sv2);
    for (uint32_t i = 0; i < N; i += 2) {
        float64x2_t mu_s = vsubq_f64(vld1q_f64(eps + i), v_shift);
        float64x2_t r = vmulq_f64(mu_s, v_inv_sv);
        float64x2_t lp, h;
        neon_log_phi_mills_2d(r, &lp, &h);
        float64x2_t vj = vmulq_f64(v_sv, vaddq_f64(h, r));
        float64x2_t lp_sh = neon_log_phi_only_2d(vsubq_f64(r, v_sv));
        float64x2_t vb = neon_exp_2d(vaddq_f64(vsubq_f64(vsubq_f64(lp_sh, lp), mu_s), v_hsv2));
        if (i + 2 <= N) {
            vst1q_f64(jlms + i, vj);
            vst1q_f64(bc + i, vb);
        } else {
            jlms[i] = vgetq_lane_f64(vj, 0);
            bc[i] = vgetq_lane_f64(vb, 0);
        }
    }
#else
    for (uint32_t i = 0; i < N; ++i) {
        double mu_s = sc->eps[i] - shift;
        double r = mu_s * inv_sv;
        double lp, h;
        log_phi_and_mills(r, &lp, &h);
        jlms[i] = sv * (h + r);
        double lp_shift = log_phi_only(r - sv);
        bc[i] = exp(lp_shift - lp - mu_s + half_sv2);
    }
#endif
}

static void weighted_group_means(
    const double *restrict vals, const uint32_t *restrict own, const double *restrict w, uint32_t N,
    double *restrict m_all, double *restrict m_np, double *restrict m_fp, double *restrict m_gov
) {
    double sw_all = 0.0, sv_all = 0.0;
    double sw[3] = {0.0, 0.0, 0.0};
    double sv[3] = {0.0, 0.0, 0.0};
    for (uint32_t i = 0; i < N; ++i) {
        double wi = w[i];
        double vi = vals[i];
        uint32_t g = own[i];
        sw_all += wi;
        sv_all += wi * vi;
        sw[g] += wi;
        sv[g] += wi * vi;
    }
    double all = sv_all / (sw_all > 1.0 ? sw_all : 1.0);
    *m_all = all;
    *m_np  = sw[0] > 0.0 ? sv[0] / sw[0] : all;
    *m_fp  = sw[1] > 0.0 ? sv[1] / sw[1] : all;
    *m_gov = sw[2] > 0.0 ? sv[2] / sw[2] : all;
}

static void compact_active(
    const double *restrict y_pad, const double *restrict X_pad, const double *restrict w_boot, const uint32_t *restrict own_raw,
    uint32_t N, uint32_t N_pad, uint32_t P,
    double *restrict y_act, double *restrict X_act, double *restrict w_act, uint32_t *restrict own_act, uint32_t *restrict act_idx,
    uint32_t *restrict out_n_act, uint32_t *restrict out_n_act_pad
) {
    uint32_t n_act = 0;
    for (uint32_t i = 0; i < N; ++i) {
        double wi = w_boot[i];
        if (wi > 0.0) {
            w_act[n_act] = wi;
            y_act[n_act] = y_pad[i];
            own_act[n_act] = own_raw[i];
            act_idx[n_act] = i;
            n_act++;
        }
    }
    uint32_t n_act_pad = (n_act + 3U) & ~3U;
    for (uint32_t k = n_act; k < n_act_pad; ++k) {
        w_act[k] = 0.0;
        y_act[k] = 0.0;
    }
    for (uint32_t j = 0; j < P; ++j) {
        const double *src = X_pad + (size_t)j * N_pad;
        double *dst = X_act + (size_t)j * n_act_pad;
        for (uint32_t k = 0; k < n_act; ++k) {
            dst[k] = src[act_idx[k]];
        }
        for (uint32_t k = n_act; k < n_act_pad; ++k) {
            dst[k] = 0.0;
        }
    }
    *out_n_act = n_act;
    *out_n_act_pad = n_act_pad;
}

static int read_all(int fd, uint8_t *buf, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, buf + got, n - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (r == 0) return 0;
        got += (size_t)r;
    }
    return 1;
}

static int write_all(int fd, const uint8_t *buf, size_t n) {
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = write(fd, buf + sent, n - sent);
        if (w < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        sent += (size_t)w;
    }
    return 1;
}

/* Open output WITHOUT O_TRUNC, check TOCTOU-free (st_dev, st_ino) against still-open in_fd */
static int open_output_checked(const char *out_path, const struct stat *st_in, int in_fd, int *out_fd_p) {
    int out_fd = open(out_path, O_WRONLY | O_CREAT, 0644);
    if (out_fd < 0) {
        close(in_fd);
        return 8;
    }
    struct stat st_out;
    if (fstat(out_fd, &st_out) != 0) {
        close(out_fd);
        close(in_fd);
        return 8;
    }
    if (st_in->st_dev == st_out.st_dev && st_in->st_ino == st_out.st_ino) {
        close(out_fd);
        close(in_fd);
        return 9;
    }
    if (close(in_fd) != 0) {
        close(out_fd);
        return 2;
    }
    *out_fd_p = out_fd;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;

    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) return 2;

    struct stat st_in;
    if (fstat(in_fd, &st_in) != 0) {
        close(in_fd);
        return 2;
    }
    if (!S_ISREG(st_in.st_mode) || st_in.st_size < (off_t)sizeof(InputHeader) ||
        (uint64_t)st_in.st_size > MAX_FILE_SZ) {
        close(in_fd);
        return 2;
    }
    size_t in_size = (size_t)st_in.st_size;
    uint8_t *in_buf = mmap(NULL, in_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (in_buf == MAP_FAILED) {
        close(in_fd);
        return 10;
    }
    if (!read_all(in_fd, in_buf, in_size)) {
        munmap(in_buf, in_size);
        close(in_fd);
        return 2;
    }

    InputHeader hdr;
    memcpy(&hdr, in_buf, sizeof(hdr));
    if (hdr.magic != INPUT_MAGIC || hdr.version != VERSION_NUM ||
        hdr.flags > 1U || hdr.reserved != 0ULL) {
        munmap(in_buf, in_size);
        close(in_fd);
        return 3;
    }

    /* Direct Math Probe Mode (flags == 1): validate ALL inputs BEFORE opening output! */
    if (hdr.flags == 1U) {
        if (hdr.N < 1U || hdr.N > 100000U) {
            munmap(in_buf, in_size);
            close(in_fd);
            return 4;
        }
        size_t expected = sizeof(InputHeader) + (size_t)hdr.N * 4ULL * sizeof(double);
        if (in_size != expected) {
            munmap(in_buf, in_size);
            close(in_fd);
            return 5;
        }
        const double *x_in = (const double *)(in_buf + sizeof(InputHeader));
        for (size_t k = 0; k < (size_t)hdr.N * 4ULL; ++k) {
            if (!is_finite_f64(x_in[k])) {
                munmap(in_buf, in_size);
                close(in_fd);
                return 7;
            }
        }
        for (uint32_t i = 0; i < hdr.N; ++i) {
            if (x_in[i] <= 0.0) {
                munmap(in_buf, in_size);
                close(in_fd);
                return 7;
            }
        }
        int out_fd = -1;
        int rc_open = open_output_checked(argv[2], &st_in, in_fd, &out_fd);
        if (rc_open != 0) {
            munmap(in_buf, in_size);
            return rc_open;
        }

        size_t out_bytes = sizeof(ProbeOutHeader) + (size_t)hdr.N * 4ULL * sizeof(double);
        uint8_t *out_buf = mmap(NULL, out_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (out_buf == MAP_FAILED) {
            close(out_fd);
            munmap(in_buf, in_size);
            return 10;
        }
        memset(out_buf, 0, out_bytes);
        double *y_out = (double *)(out_buf + sizeof(ProbeOutHeader));
        const double *x_ln = x_in;
        const double *x_exp = x_in + hdr.N;
        const double *x_lp = x_in + 2 * hdr.N;
        const double *x_m = x_in + 3 * hdr.N;

        uint64_t freq = read_cntfrq();
        uint64_t t0 = read_cntvct();
#ifdef USE_NEON
        for (uint32_t i = 0; i < hdr.N; i += 2) {
            uint32_t i1 = (i + 1U < hdr.N) ? (i + 1U) : i;
            float64x2_t vln = { x_ln[i], x_ln[i1] };
            vln = neon_ln_2d(vln);
            y_out[i] = vgetq_lane_f64(vln, 0);
            y_out[i1] = vgetq_lane_f64(vln, 1);

            float64x2_t vexp = { x_exp[i], x_exp[i1] };
            vexp = neon_exp_2d(vexp);
            y_out[hdr.N + i] = vgetq_lane_f64(vexp, 0);
            y_out[hdr.N + i1] = vgetq_lane_f64(vexp, 1);

            float64x2_t vlp = { x_lp[i], x_lp[i1] };
            vlp = neon_log_phi_only_2d(vlp);
            y_out[2 * hdr.N + i] = vgetq_lane_f64(vlp, 0);
            y_out[2 * hdr.N + i1] = vgetq_lane_f64(vlp, 1);

            float64x2_t vm_in = { x_m[i], x_m[i1] };
            float64x2_t tmp_lp, vm_out;
            neon_log_phi_mills_2d(vm_in, &tmp_lp, &vm_out);
            y_out[3 * hdr.N + i] = vgetq_lane_f64(vm_out, 0);
            y_out[3 * hdr.N + i1] = vgetq_lane_f64(vm_out, 1);
        }
#else
        for (uint32_t i = 0; i < hdr.N; ++i) {
            y_out[i] = log(x_ln[i]);
            y_out[hdr.N + i] = exp(x_exp[i]);
            double lp, m_tmp;
            y_out[2 * hdr.N + i] = log_phi_only(x_lp[i]);
            log_phi_and_mills(x_m[i], &lp, &m_tmp);
            y_out[3 * hdr.N + i] = m_tmp;
        }
#endif
        uint64_t t1 = read_cntvct();
        uint64_t elapsed_ns = ticks_to_ns(t1 - t0, freq);

        for (size_t k = 0; k < (size_t)hdr.N * 4ULL; ++k) {
            if (!is_finite_f64(y_out[k])) {
                munmap(out_buf, out_bytes);
                close(out_fd);
                munmap(in_buf, in_size);
                return 11;
            }
        }
        ProbeOutHeader ph = { OUTPUT_MAGIC, VERSION_NUM, 1U, hdr.N, 0U, elapsed_ns };
        memcpy(out_buf, &ph, sizeof(ph));
        if (ftruncate(out_fd, 0) != 0 || !write_all(out_fd, out_buf, out_bytes)) {
            munmap(out_buf, out_bytes);
            close(out_fd);
            munmap(in_buf, in_size);
            return 8;
        }
        munmap(out_buf, out_bytes);
        munmap(in_buf, in_size);
        return (close(out_fd) == 0) ? 0 : 8;
    }

    /* Full Estimation Mode (flags == 0): validate ALL inputs BEFORE opening output! */
    uint32_t N = hdr.N, P = hdr.P, B = hdr.B, G = hdr.G;
    if (N < 32U || N > 100000U || P < 3U || P > MAX_P || B > 5000U || G < 2U || G > 500U ||
        hdr.max_iter < 1U || hdr.max_iter > 500U || hdr.boot_max_iter < 1U || hdr.boot_max_iter > 200U ||
        hdr.y1_col >= P || hdr.y2_col >= P || hdr.y1y1_col >= P || hdr.y2y2_col >= P ||
        hdr.y1y2_col >= P || hdr.y1w_col >= P || hdr.y2w_col >= P || hdr.w_col >= P) {
        munmap(in_buf, in_size);
        close(in_fd);
        return 4;
    }
    if (!is_finite_f64(hdr.tol) || hdr.tol <= 0.0 || hdr.tol > 1e-2) {
        munmap(in_buf, in_size);
        close(in_fd);
        return 7;
    }

    size_t expected = sizeof(InputHeader) + 8ULL * (size_t)(P + 2U) * (size_t)N;
    if (in_size != expected) {
        munmap(in_buf, in_size);
        close(in_fd);
        return 5;
    }

    const double *y_raw = (const double *)(in_buf + sizeof(InputHeader));
    const double *X_raw = y_raw + N;
    const uint32_t *cid_raw = (const uint32_t *)(X_raw + (size_t)P * N);
    const uint32_t *own_raw = cid_raw + N;

    for (uint32_t i = 0; i < N; ++i) {
        if (!is_finite_f64(y_raw[i])) {
            munmap(in_buf, in_size);
            close(in_fd);
            return 7;
        }
    }
    for (size_t k = 0; k < (size_t)P * N; ++k) {
        if (!is_finite_f64(X_raw[k])) {
            munmap(in_buf, in_size);
            close(in_fd);
            return 7;
        }
    }
    uint32_t own_cnt[3] = {0, 0, 0};
    for (uint32_t i = 0; i < N; ++i) {
        if (cid_raw[i] >= G || own_raw[i] > 2U) {
            munmap(in_buf, in_size);
            close(in_fd);
            return 6;
        }
        own_cnt[own_raw[i]]++;
    }
    if (own_cnt[0] == 0 || own_cnt[1] == 0) {
        munmap(in_buf, in_size);
        close(in_fd);
        return 6;
    }

    int out_fd = -1;
    int rc_open = open_output_checked(argv[2], &st_in, in_fd, &out_fd);
    if (rc_open != 0) {
        munmap(in_buf, in_size);
        return rc_open;
    }

    /* Allocate padded aligned workspace & output buffer, pre-touch BEFORE timer */
    uint32_t N_pad = (N + 3U) & ~3U;
    size_t n_scalars = 48;
    size_t out_doubles = n_scalars + 5ULL * P + 6ULL * N + 14ULL * B;
    size_t out_bytes = sizeof(OutputHeader) + out_doubles * sizeof(double);

    size_t work_doubles = (size_t)(2U * P + 16U) * N_pad + 2ULL * (size_t)B * P + (size_t)G + 64ULL;
    size_t work_bytes = work_doubles * sizeof(double);

    if (work_bytes > MAX_ALLOC_SZ || out_bytes > MAX_ALLOC_SZ) {
        close(out_fd);
        munmap(in_buf, in_size);
        return 10;
    }

    uint8_t *work_mem = mmap(NULL, work_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    uint8_t *out_mem = mmap(NULL, out_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (work_mem == MAP_FAILED || out_mem == MAP_FAILED) {
        if (work_mem != MAP_FAILED) munmap(work_mem, work_bytes);
        if (out_mem != MAP_FAILED) munmap(out_mem, out_bytes);
        close(out_fd);
        munmap(in_buf, in_size);
        return 10;
    }
    memset(work_mem, 0, work_bytes);
    memset(out_mem, 0, out_bytes);

    double *wp = (double *)work_mem;
    double *y_pad = wp; wp += N_pad;
    double *X_pad = wp; wp += (size_t)P * N_pad;
    double *w_ones = wp; wp += N_pad;
    double *w_boot = wp; wp += N_pad;
    EvalScratch sc;
    sc.eps = wp; wp += N_pad;
    sc.wd = wp; wp += N_pad;
    sc.wabb = wp; wp += N_pad;
    sc.wabs = wp; wp += N_pad;
    sc.wabl = wp; wp += N_pad;
    sc.wxj = wp; wp += N_pad;
    double *tmp_jlms = wp; wp += N_pad;
    double *tmp_bc = wp; wp += N_pad;
    double *y_act = wp; wp += N_pad;
    double *X_act = wp; wp += (size_t)P * N_pad;
    double *w_act = wp; wp += N_pad;
    uint32_t *own_act = (uint32_t *)wp; wp += N_pad;
    uint32_t *act_idx = (uint32_t *)sc.wxj;
    double *boot_b_hn = wp; wp += (size_t)B * P;
    double *boot_b_exp = wp; wp += (size_t)B * P;
    double *clust_mult = wp;

    memcpy(y_pad, y_raw, N * sizeof(double));
    for (uint32_t j = 0; j < P; ++j) {
        memcpy(X_pad + (size_t)j * N_pad, X_raw + (size_t)j * N, N * sizeof(double));
    }
    for (uint32_t i = 0; i < N; ++i) w_ones[i] = 1.0;

    double *out_ptr = (double *)(out_mem + sizeof(OutputHeader));
    double *scalars = out_ptr; out_ptr += n_scalars;
    double *beta_ols = out_ptr; out_ptr += P;
    double *beta_hn = out_ptr; out_ptr += P;
    double *se_beta_hn = out_ptr; out_ptr += P;
    double *beta_exp = out_ptr; out_ptr += P;
    double *se_beta_exp = out_ptr; out_ptr += P;
    double *jlms_hn = out_ptr; out_ptr += N;
    double *bc_hn = out_ptr; out_ptr += N;
    double *jlms_exp = out_ptr; out_ptr += N;
    double *bc_exp = out_ptr; out_ptr += N;
    double *ey1_hn = out_ptr; out_ptr += N;
    double *ey2_hn = out_ptr; out_ptr += N;
    double *boot_hn_draws = out_ptr; out_ptr += 7ULL * B;
    double *boot_exp_draws = out_ptr;

    /* Start exact ARMv8 fixed-frequency architectural timer */
    uint64_t freq = read_cntfrq();
    uint64_t t0 = read_cntvct();

    /* 1. OLS */
    double XtX[MAX_P * MAX_P];
    double Xty[MAX_P];
    weighted_gram(X_pad, w_ones, sc.wxj, XtX, N, N_pad, P, P);
    matvec_xt(X_pad, y_pad, Xty, N, N_pad, P);
    if (!cholesky_solve(XtX, Xty, beta_ols, P, 0.0)) {
        munmap(work_mem, work_bytes);
        munmap(out_mem, out_bytes);
        close(out_fd);
        munmap(in_buf, in_size);
        return 11;
    }
    compute_resid(y_pad, X_pad, beta_ols, sc.eps, N, N_pad, P);
    double sum_e2 = 0.0, sum_e3 = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        double e = sc.eps[i];
        double e2 = e * e;
        sum_e2 += e2;
        sum_e3 += e2 * e;
    }
    double m2 = sum_e2 / (double)N;
    double s_ols = sqrt(m2);
    double m3 = sum_e3 / (double)N;
    double ols_skew = (s_ols > 0.0) ? m3 / (s_ols * s_ols * s_ols) : 0.0;
    double ll_ols = -(double)N * (LOG_2PI_HALF + log(s_ols) + 0.5);

    /* 2. COLS start + HN & EXP MLE */
    double c_skew = SQRT_2_OVER_PI * (4.0 / 3.14159265358979323846 - 1.0);
    double su0;
    if (m3 > 0.0) {
        su0 = cbrt(m3 / c_skew);
        if (su0 < 0.1 * s_ols) su0 = 0.1 * s_ols;
        if (su0 > 1.5 * s_ols) su0 = 1.5 * s_ols;
    } else {
        su0 = 0.5 * s_ols;
    }
    double sv0_sq = m2 - (1.0 - 2.0 / 3.14159265358979323846) * su0 * su0;
    if (sv0_sq < 0.05 * m2) sv0_sq = 0.05 * m2;
    double sv0 = sqrt(sv0_sq);
    double sig0 = hypot(su0, sv0);
    double lam0 = su0 / sv0;
    if (lam0 < 0.25) lam0 = 0.25;

    double th0_hn[MAX_DIM], th_hn[MAX_DIM];
    memcpy(th0_hn, beta_ols, P * sizeof(double));
    th0_hn[0] -= SQRT_2_OVER_PI * su0;
    th0_hn[P] = log(sig0);
    th0_hn[P + 1] = log(lam0);

    double ll_hn = 0.0, gnorm_hn = 0.0;
    uint32_t hn_iters = 0, hn_conv = 0;
    solve_newton(th0_hn, y_pad, X_pad, w_ones, &sc, 0, N, N_pad, P, hdr.max_iter, hdr.tol,
                 th_hn, &ll_hn, &gnorm_hn, &hn_iters, &hn_conv);

    double th0_exp[MAX_DIM], th_exp[MAX_DIM];
    memcpy(th0_exp, beta_ols, P * sizeof(double));
    th0_exp[0] -= 0.5 * s_ols;
    th0_exp[P] = log(0.75 * s_ols);
    th0_exp[P + 1] = log(0.5 * s_ols);

    double ll_exp = 0.0, gnorm_exp = 0.0;
    uint32_t exp_iters = 0, exp_conv = 0;
    solve_newton(th0_exp, y_pad, X_pad, w_ones, &sc, 1, N, N_pad, P, hdr.max_iter, hdr.tol,
                 th_exp, &ll_exp, &gnorm_exp, &exp_iters, &exp_conv);

    memcpy(beta_hn, th_hn, P * sizeof(double));
    memcpy(beta_exp, th_exp, P * sizeof(double));

    /* 3. Scores & Elasticities */
    double sig_hn = exp(th_hn[P]);
    double lam_hn = exp(th_hn[P + 1]);
    double sv_hn = sig_hn / sqrt(1.0 + lam_hn * lam_hn);
    double su_hn = lam_hn * sv_hn;
    double gamma_hn = (su_hn * su_hn) / (sig_hn * sig_hn);
    double lr_hn = 2.0 * (ll_hn - ll_ols);

    compute_scores_hn(th_hn, y_pad, X_pad, &sc, N, N_pad, P, jlms_hn, bc_hn);
    double m_jlms_hn, jlms_np_hn, jlms_fp_hn, jlms_gov_hn;
    double m_bc_hn, bc_np_hn, bc_fp_hn, bc_gov_hn;
    weighted_group_means(jlms_hn, own_raw, w_ones, N, &m_jlms_hn, &jlms_np_hn, &jlms_fp_hn, &jlms_gov_hn);
    weighted_group_means(bc_hn, own_raw, w_ones, N, &m_bc_hn, &bc_np_hn, &bc_fp_hn, &bc_gov_hn);

    const double *col_y1 = X_pad + (size_t)hdr.y1_col * N_pad;
    const double *col_y2 = X_pad + (size_t)hdr.y2_col * N_pad;
    const double *col_w  = X_pad + (size_t)hdr.w_col  * N_pad;
    double sum_ey1_hn = 0.0, sum_ey2_hn = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        double e1 = beta_hn[hdr.y1_col] + beta_hn[hdr.y1y1_col] * col_y1[i]
                  + beta_hn[hdr.y1y2_col] * col_y2[i] + beta_hn[hdr.y1w_col] * col_w[i];
        double e2 = beta_hn[hdr.y2_col] + beta_hn[hdr.y2y2_col] * col_y2[i]
                  + beta_hn[hdr.y1y2_col] * col_y1[i] + beta_hn[hdr.y2w_col] * col_w[i];
        ey1_hn[i] = e1;
        ey2_hn[i] = e2;
        sum_ey1_hn += e1;
        sum_ey2_hn += e2;
    }
    double mean_ey1_hn = sum_ey1_hn / (double)N;
    double mean_ey2_hn = sum_ey2_hn / (double)N;
    double rts_mean_hn = 1.0 / (beta_hn[hdr.y1_col] + beta_hn[hdr.y2_col]);

    double sv_exp = exp(th_exp[P]);
    double su_exp = exp(th_exp[P + 1]);
    double lam_eq_exp = su_exp / sv_exp;
    double lr_exp = 2.0 * (ll_exp - ll_ols);

    compute_scores_exp(th_exp, y_pad, X_pad, &sc, N, N_pad, P, jlms_exp, bc_exp);
    double m_jlms_exp, jlms_np_exp, jlms_fp_exp, jlms_gov_exp;
    double m_bc_exp, bc_np_exp, bc_fp_exp, bc_gov_exp;
    weighted_group_means(jlms_exp, own_raw, w_ones, N, &m_jlms_exp, &jlms_np_exp, &jlms_fp_exp, &jlms_gov_exp);
    weighted_group_means(bc_exp, own_raw, w_ones, N, &m_bc_exp, &bc_np_exp, &bc_fp_exp, &bc_gov_exp);

    double sum_ey1_exp = 0.0, sum_ey2_exp = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        sum_ey1_exp += beta_exp[hdr.y1_col] + beta_exp[hdr.y1y1_col] * col_y1[i]
                     + beta_exp[hdr.y1y2_col] * col_y2[i] + beta_exp[hdr.y1w_col] * col_w[i];
        sum_ey2_exp += beta_exp[hdr.y2_col] + beta_exp[hdr.y2y2_col] * col_y2[i]
                     + beta_exp[hdr.y1y2_col] * col_y1[i] + beta_exp[hdr.y2w_col] * col_w[i];
    }
    double mean_ey1_exp = sum_ey1_exp / (double)N;
    double mean_ey2_exp = sum_ey2_exp / (double)N;
    double rts_mean_exp = 1.0 / (beta_exp[hdr.y1_col] + beta_exp[hdr.y2_col]);

    /* 4. State-Clustered Pairs Bootstrap (Active-Row Compaction + Boundary-Aware Multi-Start) */
    uint64_t rng_state = hdr.seed;
    uint64_t boot_conv = 0;
    double boot_tol = hdr.tol > 1e-6 ? hdr.tol : 1e-6;

    for (uint32_t b = 0; b < B; ++b) {
        memset(clust_mult, 0, (size_t)G * sizeof(double));
        for (uint32_t g_i = 0; g_i < G; ++g_i) {
            uint64_t rnd = splitmix64_next(&rng_state);
            clust_mult[rnd % G] += 1.0;
        }
        for (uint32_t i = 0; i < N; ++i) w_boot[i] = clust_mult[cid_raw[i]];

        uint32_t n_act = 0, n_act_pad = 0;
        compact_active(
            y_pad, X_pad, w_boot, own_raw, N, N_pad, P,
            y_act, X_act, w_act, own_act, act_idx, &n_act, &n_act_pad
        );

        /* Weighted OLS on active rows for feasible near-OLS boundary candidates */
        double beta_w[MAX_P];
        weighted_gram(X_act, w_act, sc.wxj, XtX, n_act, n_act_pad, P, P);
        for (uint32_t i = 0; i < n_act_pad; ++i) sc.wd[i] = w_act[i] * y_act[i];
        matvec_xt(X_act, sc.wd, Xty, n_act, n_act_pad, P);
        if (!cholesky_solve(XtX, Xty, beta_w, P, 0.0)) {
            memcpy(beta_w, beta_ols, P * sizeof(double));
        }
        compute_resid(y_act, X_act, beta_w, sc.eps, n_act, n_act_pad, P);
        double sw = 0.0, se2 = 0.0;
        for (uint32_t i = 0; i < n_act; ++i) {
            double wi = w_act[i];
            double e = sc.eps[i];
            sw += wi;
            se2 += wi * e * e;
        }
        double m2_w = se2 / (sw > 1.0 ? sw : 1.0);
        double s_w = sqrt(m2_w > 1e-12 ? m2_w : 1e-12);
        double ln_sw = log(s_w);
        if (ln_sw < BOUND_LO) ln_sw = BOUND_LO;
        if (ln_sw > BOUND_HI) ln_sw = BOUND_HI;

        double th_bnd_hn[MAX_DIM], th_bnd_exp[MAX_DIM];
        memcpy(th_bnd_hn, beta_w, P * sizeof(double));
        th_bnd_hn[0] -= SQRT_2_OVER_PI * EXP_BOUND_LO * s_w;
        th_bnd_hn[P] = ln_sw;
        th_bnd_hn[P + 1] = BOUND_LO;
        double ll_bnd_hn = -eval_nll_hn(th_bnd_hn, y_act, X_act, w_act, &sc, n_act, n_act_pad, P);

        memcpy(th_bnd_exp, beta_w, P * sizeof(double));
        th_bnd_exp[0] -= EXP_BOUND_LO;
        th_bnd_exp[P] = ln_sw;
        th_bnd_exp[P + 1] = BOUND_LO;
        double ll_bnd_exp = -eval_nll_exp(th_bnd_exp, y_act, X_act, w_act, &sc, n_act, n_act_pad, P);

        double tb_hn[MAX_DIM], tb_exp[MAX_DIM], bll1, bgn1, bll2, bgn2;
        uint32_t bit1, bc1, bit2, bc2;

        solve_newton(th_hn, y_act, X_act, w_act, &sc, 0, n_act, n_act_pad, P,
                     hdr.boot_max_iter, boot_tol, tb_hn, &bll1, &bgn1, &bit1, &bc1);
        if (!bc1 || bll1 < ll_bnd_hn + 1e-2 || tb_hn[P + 1] < -2.0) {
            double tb_alt[MAX_DIM], bll_alt, bgn_alt;
            uint32_t bit_alt, bc_alt;
            solve_newton(th_bnd_hn, y_act, X_act, w_act, &sc, 0, n_act, n_act_pad, P,
                         hdr.boot_max_iter, boot_tol, tb_alt, &bll_alt, &bgn_alt, &bit_alt, &bc_alt);
            if (bll_alt > bll1 || (!bc1 && bc_alt && bll_alt >= bll1 - 1e-9)) {
                memcpy(tb_hn, tb_alt, (size_t)(P + 2) * sizeof(double));
                bll1 = bll_alt;
                bc1 = bc_alt;
            }
        }

        solve_newton(th_exp, y_act, X_act, w_act, &sc, 1, n_act, n_act_pad, P,
                     hdr.boot_max_iter, boot_tol, tb_exp, &bll2, &bgn2, &bit2, &bc2);
        if (!bc2 || bll2 < ll_bnd_exp + 1e-2 || tb_exp[P + 1] < -3.0) {
            double te_alt[MAX_DIM], ell_alt, egn_alt;
            uint32_t eit_alt, ec_alt;
            solve_newton(th_bnd_exp, y_act, X_act, w_act, &sc, 1, n_act, n_act_pad, P,
                         hdr.boot_max_iter, boot_tol, te_alt, &ell_alt, &egn_alt, &eit_alt, &ec_alt);
            if (ell_alt > bll2 || (!bc2 && ec_alt && ell_alt >= bll2 - 1e-9)) {
                memcpy(tb_exp, te_alt, (size_t)(P + 2) * sizeof(double));
                bll2 = ell_alt;
                bc2 = ec_alt;
            }
        }

        if (bc1 && bc2) boot_conv++;

        memcpy(boot_b_hn + (size_t)b * P, tb_hn, P * sizeof(double));
        memcpy(boot_b_exp + (size_t)b * P, tb_exp, P * sizeof(double));

        double bsig = exp(tb_hn[P]);
        double blam = exp(tb_hn[P + 1]);
        double bsu = blam * bsig / sqrt(1.0 + blam * blam);
        compute_scores_hn(tb_hn, y_act, X_act, &sc, n_act, n_act_pad, P, tmp_jlms, tmp_bc);
        double bmj, bnp_j, bfp_j, bgov_j, bmb, bnp_b, bfp_b, bgov_b;
        weighted_group_means(tmp_jlms, own_act, w_act, n_act, &bmj, &bnp_j, &bfp_j, &bgov_j);
        weighted_group_means(tmp_bc, own_act, w_act, n_act, &bmb, &bnp_b, &bfp_b, &bgov_b);
        double brts = 1.0 / (tb_hn[hdr.y1_col] + tb_hn[hdr.y2_col]);
        double *dh = boot_hn_draws + (size_t)b * 7ULL;
        dh[0] = bsig; dh[1] = blam; dh[2] = bsu; dh[3] = bmj;
        dh[4] = bmb; dh[5] = bnp_b - bfp_b; dh[6] = brts;

        double bsv_e = exp(tb_exp[P]);
        double bsu_e = exp(tb_exp[P + 1]);
        compute_scores_exp(tb_exp, y_act, X_act, &sc, n_act, n_act_pad, P, tmp_jlms, tmp_bc);
        weighted_group_means(tmp_jlms, own_act, w_act, n_act, &bmj, &bnp_j, &bfp_j, &bgov_j);
        weighted_group_means(tmp_bc, own_act, w_act, n_act, &bmb, &bnp_b, &bfp_b, &bgov_b);
        double brts_e = 1.0 / (tb_exp[hdr.y1_col] + tb_exp[hdr.y2_col]);
        double *de = boot_exp_draws + (size_t)b * 7ULL;
        de[0] = bsu_e; de[1] = bsv_e; de[2] = bsu_e / bsv_e; de[3] = bmj;
        de[4] = bmb; de[5] = bnp_b - bfp_b; de[6] = brts_e;
    }

    /* Bootstrap SEs (sample std, ddof=1) */
    double se_hn_7[7] = {0}, se_exp_7[7] = {0};
    if (B > 1U) {
        double inv_B = 1.0 / (double)B;
        double inv_Bm1 = 1.0 / (double)(B - 1U);
        for (uint32_t j = 0; j < P; ++j) {
            double mh = 0.0, me = 0.0;
            for (uint32_t b = 0; b < B; ++b) {
                mh += boot_b_hn[(size_t)b * P + j];
                me += boot_b_exp[(size_t)b * P + j];
            }
            mh *= inv_B; me *= inv_B;
            double vh = 0.0, ve = 0.0;
            for (uint32_t b = 0; b < B; ++b) {
                double dh = boot_b_hn[(size_t)b * P + j] - mh;
                double de = boot_b_exp[(size_t)b * P + j] - me;
                vh += dh * dh;
                ve += de * de;
            }
            se_beta_hn[j] = sqrt(vh * inv_Bm1);
            se_beta_exp[j] = sqrt(ve * inv_Bm1);
        }
        for (uint32_t k = 0; k < 7; ++k) {
            double mh = 0.0, me = 0.0;
            for (uint32_t b = 0; b < B; ++b) {
                mh += boot_hn_draws[(size_t)b * 7ULL + k];
                me += boot_exp_draws[(size_t)b * 7ULL + k];
            }
            mh *= inv_B; me *= inv_B;
            double vh = 0.0, ve = 0.0;
            for (uint32_t b = 0; b < B; ++b) {
                double dh = boot_hn_draws[(size_t)b * 7ULL + k] - mh;
                double de = boot_exp_draws[(size_t)b * 7ULL + k] - me;
                vh += dh * dh;
                ve += de * de;
            }
            se_hn_7[k] = sqrt(vh * inv_Bm1);
            se_exp_7[k] = sqrt(ve * inv_Bm1);
        }
    }

    uint64_t t1 = read_cntvct();
    uint64_t elapsed_ns = ticks_to_ns(t1 - t0, freq);

    scalars[0]  = ll_ols;       scalars[1]  = s_ols;        scalars[2]  = ols_skew;
    scalars[3]  = ll_hn;        scalars[4]  = sig_hn;       scalars[5]  = lam_hn;
    scalars[6]  = su_hn;        scalars[7]  = sv_hn;        scalars[8]  = gamma_hn;
    scalars[9]  = lr_hn;        scalars[10] = m_jlms_hn;    scalars[11] = m_bc_hn;
    scalars[12] = bc_np_hn;     scalars[13] = bc_fp_hn;     scalars[14] = bc_gov_hn;
    scalars[15] = jlms_np_hn;   scalars[16] = jlms_fp_hn;   scalars[17] = jlms_gov_hn;
    scalars[18] = rts_mean_hn;  scalars[19] = mean_ey1_hn;  scalars[20] = mean_ey2_hn;
    scalars[21] = gnorm_hn;     scalars[22] = ll_exp;       scalars[23] = su_exp;
    scalars[24] = sv_exp;       scalars[25] = lam_eq_exp;   scalars[26] = lr_exp;
    scalars[27] = m_jlms_exp;   scalars[28] = m_bc_exp;     scalars[29] = bc_np_exp;
    scalars[30] = bc_fp_exp;    scalars[31] = bc_gov_exp;   scalars[32] = jlms_np_exp;
    scalars[33] = jlms_fp_exp;  scalars[34] = jlms_gov_exp; scalars[35] = rts_mean_exp;
    scalars[36] = mean_ey1_exp; scalars[37] = mean_ey2_exp; scalars[38] = gnorm_exp;
    scalars[39] = se_hn_7[0];   scalars[40] = se_hn_7[1];   scalars[41] = se_hn_7[2];
    scalars[42] = se_hn_7[3];   scalars[43] = se_hn_7[4];   scalars[44] = se_hn_7[5];
    scalars[45] = se_hn_7[6];   scalars[46] = se_exp_7[0];  scalars[47] = se_exp_7[5];

    /* Post-compute output finiteness guard BEFORE ftruncate/write (Hardening Rule #3) */
    const double *all_out = (const double *)(out_mem + sizeof(OutputHeader));
    for (size_t k = 0; k < out_doubles; ++k) {
        if (!is_finite_f64(all_out[k])) {
            munmap(work_mem, work_bytes);
            munmap(out_mem, out_bytes);
            close(out_fd);
            munmap(in_buf, in_size);
            return 11;
        }
    }

    OutputHeader oh = {
        OUTPUT_MAGIC, VERSION_NUM, 0U, N, P, B, G,
        elapsed_ns, hn_iters, exp_iters, hn_conv, exp_conv, boot_conv
    };
    memcpy(out_mem, &oh, sizeof(oh));

    if (ftruncate(out_fd, 0) != 0 || !write_all(out_fd, out_mem, out_bytes)) {
        munmap(work_mem, work_bytes);
        munmap(out_mem, out_bytes);
        close(out_fd);
        munmap(in_buf, in_size);
        return 8;
    }

    munmap(work_mem, work_bytes);
    munmap(out_mem, out_bytes);
    munmap(in_buf, in_size);
    return (close(out_fd) == 0) ? 0 : 8;
}
