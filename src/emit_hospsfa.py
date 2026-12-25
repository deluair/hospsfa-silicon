#!/usr/bin/env python3
"""Emit standalone Apple Silicon ARM64+NEON Mach-O binary `dist/hospsfa_arm64`.

Zero libc / libm imports, <= 65,536 B, ad-hoc codesigned.
Implements:
  - Branchless subnormal-safe _ln_2d (2^54 scaling, 9-term Estrin, Cody-Waite)
  - Split-k subnormal/overflow-safe _exp_2d (degree-12 Estrin, [-745.13, +709.78])
  - Tail-safe _log_Phi_mills_2d & _log_Phi_only_2d (7/7 [0,4] & 5/5 Laplace CF [4,inf))
  - 4-column register-blocked symmetric weighted_gram (L1 wxj + 8 NEON accumulators)
  - Fused 3-vector matvec_xt (6 NEON accumulators in one pass over X)
  - Zero-spill v16..v31 Normal/Half-Normal & Normal/Exponential FGH Newton kernels
  - Active-row compacted state-clustered pairs bootstrap (B replications, SplitMix64)
  - All 8 zero-rework hardening rules (TOCTOU-free aliasing, private input copy,
    post-compute finiteness guard, exact exit codes 1..11, direct math probe mode).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from arm64_asm import SP, XZR, Arm64Asm

REPO_ROOT = Path(__file__).resolve().parent.parent
DIST_BIN = REPO_ROOT / "dist" / "hospsfa_arm64"

# Syscall numbers (macOS ARM64 BSD)
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

O_RDONLY = 0
O_WRONLY_CREAT = 0x201  # O_WRONLY | O_CREAT (NO O_TRUNC!)
MODE_0644 = 0x1A4
PROT_RW = 3
MAP_PRIV_ANON = 0x1002

# struct stat offsets on macOS arm64 (verified)
STAT_DEV_OFF = 0
STAT_MODE_OFF = 4
STAT_INO_OFF = 8
STAT_SIZE_OFF = 96

# Header constants
INPUT_MAGIC = 0x41465350534F4801
OUTPUT_MAGIC = 0x54554F4146535048
VERSION_NUM = 1
MAX_FILE_SZ = 64 * 1024 * 1024
MAX_ALLOC_SZ = 32 * 1024 * 1024

# CTX offsets off x27
CTX_N = 0
CTX_NPAD = 8
CTX_P = 16
CTX_B = 24
CTX_G = 32
CTX_SEED = 40
CTX_MAX_ITER = 48
CTX_BOOT_MAX_ITER = 56
CTX_Y1_COL = 64
CTX_Y2_COL = 72
CTX_Y1Y1_COL = 80
CTX_Y2Y2_COL = 88
CTX_Y1Y2_COL = 96
CTX_Y1W_COL = 104
CTX_Y2W_COL = 112
CTX_W_COL = 120
CTX_TOL = 128
CTX_IN_BUF = 136
CTX_IN_SIZE = 144
CTX_OUT_FD = 152
CTX_WORK_MEM = 160
CTX_WORK_BYTES = 168
CTX_OUT_MEM = 176
CTX_OUT_BYTES = 184
CTX_Y_PAD = 192
CTX_X_PAD = 200
CTX_W_ONES = 208
CTX_W_BOOT = 216
CTX_EPS = 224
CTX_WD = 232
CTX_WABB = 240
CTX_WABS = 248
CTX_WABL = 256
CTX_WXJ = 264
CTX_TMP_JLMS = 272
CTX_TMP_BC = 280
CTX_BOOT_B_HN = 288
CTX_BOOT_B_EXP = 296
CTX_CLUST_MULT = 304
CTX_CID_RAW = 312
CTX_OWN_RAW = 320
CTX_Y_ACT = 328
CTX_X_ACT = 336
CTX_W_ACT = 344
CTX_OWN_ACT = 352
CTX_OUT_DOUBLES = 360
CTX_FREQ = 368
CTX_T0 = 376
CTX_HN_ITERS = 384
CTX_EXP_ITERS = 392
CTX_HN_CONV = 400
CTX_EXP_CONV = 408
CTX_BOOT_CONV = 416
CTX_LL_HN = 424
CTX_GNORM_HN = 432
CTX_LL_EXP = 440
CTX_GNORM_EXP = 448
CTX_LL_OLS = 456
CTX_S_OLS = 464
CTX_OLS_SKEW = 472
CTX_ACT_Y = 480
CTX_ACT_X = 488
CTX_ACT_W = 496
CTX_ACT_N = 504
CTX_ACT_NPAD = 512

# Small solver arrays in CTX (off x27, < 4096)
CTX_TH_CUR = 544
CTX_TH_HN = 800
CTX_TH_EXP = 1056
CTX_G_VEC = 1312
CTX_NEG_G = 1568
CTX_DELTA = 1824
CTX_CAND = 2080
CTX_TH_BEST = 2336
CTX_COL_S = 2592
CTX_COL_L = 2848
CTX_CHOL_TMP = 3104
CTX_TH_BOOT_HN = 3360
CTX_TH_BOOT_EXP = 3616

# Matrices in CTX (4096-aligned off x27)
CTX_H_MAT_PAGE = 1   # offset 4096 (8192 bytes)
CTX_L_MAT_PAGE = 3   # offset 12288 (8192 bytes)
CTX_BND_PAGE = 5     # offset 20480 (th_bnd_hn=+0, th_bnd_exp=+256, th_alt=+512, beta_w=+768)
CTX_HEADER_BYTES = 24576  # dynamic arrays start here


class Consts:
    """Register all 16-byte NEON constants into the constant pool off x28."""

    def __init__(self, a: Arm64Asm) -> None:
        self.zero = a.const_2d(0.0)
        self.half = a.const_2d(0.5)
        self.one = a.const_2d(1.0)
        self.two = a.const_2d(2.0)
        self.neg_half = a.const_2d(-0.5)
        self.neg_one = a.const_2d(-1.0)
        self.four = a.const_2d(4.0)

        # _ln_2d constants
        self.min_norm = a.const_u64_pair(0x0010000000000000)  # 2^-1022
        self.two54 = a.const_2d(float(1 << 54))
        self.fifty4 = a.const_2d(54.0)
        self.bias1023 = a.const_2d(1023.0)
        self.mant_mask = a.const_u64_pair(0x000FFFFFFFFFFFFF)
        self.one_bits = a.const_u64_pair(0x3FF0000000000000)
        self.sqrt2 = a.const_2d(math.sqrt(2.0))
        self.ln2_hi = a.const_u64_pair(0x3FE62E42FEE00000)
        self.ln2_lo = a.const_u64_pair(0x3DEA39EF35793C76)
        self.ln_c1 = a.const_2d(1.0 / 3.0)
        self.ln_c2 = a.const_2d(1.0 / 5.0)
        self.ln_c3 = a.const_2d(1.0 / 7.0)
        self.ln_c4 = a.const_2d(1.0 / 9.0)
        self.ln_c5 = a.const_2d(1.0 / 11.0)
        self.ln_c6 = a.const_2d(1.0 / 13.0)
        self.ln_c7 = a.const_2d(1.0 / 15.0)
        self.ln_c8 = a.const_2d(1.0 / 17.0)

        # _exp_2d constants (cap at 710.5 so x > 709.7827 overflows naturally to +Inf!)
        self.inv_ln2 = a.const_2d(1.0 / math.log(2.0))
        self.exp_lo_lim = a.const_2d(-745.1332191019412)
        self.exp_hi_lim = a.const_2d(710.5)
        self.bias1023_i = a.const_u64_pair(1023)
        self.exp_c = [a.const_2d(1.0 / math.factorial(k)) for k in range(2, 13)]

        # _erfcx_2d (7/7) on [0, 4.0] (250-digit mpmath verified, < 3.1e-15 rel err)
        lo_p = [
            1.0000000000000027, 1.4442263447436423, 1.0494468559222256,
            0.4563088914627985, 0.12357336978918546, 0.019649631288746333,
            0.0014415610577734965, -1.0932556337772183e-09,
        ]
        lo_q = [
            1.0, 2.572605511839796, 2.9523213206122927,
            1.9672940308219615, 0.8263552891325169, 0.2202879794172408,
            0.03482951587663427, 0.0025550239255216992,
        ]
        self.erfcx_lo_p = [a.const_2d(v) for v in lo_p]
        self.erfcx_lo_q = [a.const_2d(v) for v in lo_q]

        # _erfcx_2d (5/5) Laplace CF on [4.0, inf) (< 5.7e-16 rel err)
        hi_p = [
            1.0, 21.670877345453423, 149.65750019325185,
            381.1833521995046, 303.97435628070616, 34.156216824436655,
        ]
        hi_q = [
            1.0, 22.17087734545337, 159.9929388660206,
            446.4266636102929, 442.20088109376127, 104.45807858886641,
        ]
        self.erfcx_hi_p = [a.const_2d(v) for v in hi_p]
        self.erfcx_hi_q = [a.const_2d(v) for v in hi_q]

        # Normal / SFA constants
        self.inv_sqrt2 = a.const_2d(1.0 / math.sqrt(2.0))
        self.inv_sqrt_pi = a.const_2d(1.0 / math.sqrt(math.pi))
        self.sqrt_2_over_pi = a.const_2d(math.sqrt(2.0 / math.pi))
        self.inv_sqrt_2pi = a.const_2d(1.0 / math.sqrt(2.0 * math.pi))
        self.ln2 = a.const_2d(math.log(2.0))
        self.neg_ln2 = a.const_2d(-math.log(2.0))
        self.q_thresh = a.const_2d(0.25)
        self.one_third = a.const_2d(1.0 / 3.0)
        self.quarter = a.const_2d(0.25)

        self.log_half_pi_half = a.const_2d(0.5 * math.log(math.pi / 2.0))
        self.log_2pi_half = a.const_2d(0.5 * math.log(2.0 * math.pi))
        self.bound_lo = a.const_2d(-4.5)
        self.bound_hi = a.const_2d(4.0)
        self.exp_bound_lo = a.const_2d(math.exp(-4.5))
        self.sqrt2pi_exp_lo = a.const_2d(math.sqrt(2.0 / math.pi) * math.exp(-4.5))
        self.neg_two = a.const_2d(-2.0)
        self.neg_three = a.const_2d(-3.0)
        self.eps_1e14 = a.const_2d(1e-14)
        self.eps_1e12 = a.const_2d(1e-12)
        self.eps_1e10 = a.const_2d(1e-10)
        self.eps_1e9 = a.const_2d(1e-9)
        self.eps_1e8 = a.const_2d(1e-8)
        self.eps_1e6 = a.const_2d(1e-6)
        self.eps_1e5 = a.const_2d(1e-5)
        self.eps_1e4 = a.const_2d(1e-4)
        self.eps_1e2 = a.const_2d(1e-2)
        self.ten = a.const_2d(10.0)
        self.c_skew = a.const_2d(math.sqrt(2.0 / math.pi) * (4.0 / math.pi - 1.0))
        self.one_m_2pi = a.const_2d(1.0 - 2.0 / math.pi)
        self.c_005 = a.const_2d(0.05)
        self.c_010 = a.const_2d(0.1)
        self.c_075 = a.const_2d(0.75)
        self.c_150 = a.const_2d(1.5)


# =============================================================================
# 1. Pure NEON Vector Math Library (Zero libc/libm, Subnormal & Tail Safe)
# =============================================================================

def emit_ln_2d(a: Arm64Asm, c: Consts) -> None:
    """_ln_2d: v0.2d = ln(v0.2d). Preserves v8..v31 and all GPRs!"""
    a.align_code(16)
    a.label("_ln_2d")
    # Branchless subnormal scaling: is_sub = (2^-1022 > x)
    a.ldr_q(1, 28, c.min_norm)
    a.fcmgt_2d(2, 1, 0)              # v2 = mask if x < 2^-1022
    a.ldr_q(3, 28, c.two54)
    a.fmul_2d(3, 0, 3)               # v3 = x * 2^54
    a.mov_v(4, 2)                    # v4 = is_sub mask
    a.bsl_16b(4, 3, 0)               # v4 = x_scaled (guaranteed normal)
    a.ldr_q(3, 28, c.fifty4)
    a.and_16b(2, 2, 3)               # v2 = is_sub ? 54.0 : 0.0

    # Extract biased exponent k = (bits >> 52) - 1023.0 - sub_corr
    a.ushr_2d(5, 4, 52)
    a.scvtf_2d(5, 5)
    a.ldr_q(6, 28, c.bias1023)
    a.fsub_2d(5, 5, 6)
    a.fsub_2d(5, 5, 2)               # v5 = k

    # Extract mantissa m in [1, 2)
    a.ldr_q(1, 28, c.mant_mask)
    a.ldr_q(2, 28, c.one_bits)
    a.and_16b(4, 4, 1)
    a.orr_16b(4, 4, 2)               # v4 = m in [1, 2)

    # Reduce m to [sqrt(2)/2, sqrt(2)]: if m > sqrt(2), m *= 0.5, k += 1.0
    a.ldr_q(1, 28, c.sqrt2)
    a.fcmgt_2d(2, 4, 1)              # v2 = mask (m > sqrt2)
    a.ldr_q(3, 28, c.half)
    a.fmul_2d(3, 4, 3)               # v3 = 0.5 * m
    a.mov_v(6, 2)
    a.bsl_16b(6, 3, 4)               # v6 = m_red
    a.ldr_q(1, 28, c.one)
    a.and_16b(2, 2, 1)               # v2 = mask ? 1.0 : 0.0
    a.fadd_2d(5, 5, 2)               # v5 = k_final

    # s = (m - 1) / (m + 1), w = s^2
    a.fsub_2d(0, 6, 1)               # v0 = m - 1
    a.fadd_2d(6, 6, 1)               # v6 = m + 1
    a.fdiv_2d(0, 0, 6)               # v0 = s
    a.fmul_2d(1, 0, 0)               # v1 = w = s^2
    a.fmul_2d(2, 1, 1)               # v2 = w^2

    # 9-term Estrin polynomial: 1 + c1*w + c2*w^2 + ... + c8*w^8
    # p01 = 1 + c1*w, p23 = c2 + c3*w, p45 = c4 + c5*w, p67 = c6 + c7*w
    a.ldr_q(3, 28, c.one)
    a.ldr_q(4, 28, c.ln_c1)
    a.fmla_2d(3, 4, 1)               # v3 = p01

    a.ldr_q(4, 28, c.ln_c2)
    a.ldr_q(6, 28, c.ln_c3)
    a.fmla_2d(4, 6, 1)               # v4 = p23

    a.ldr_q(6, 28, c.ln_c4)
    a.ldr_q(7, 28, c.ln_c5)
    a.fmla_2d(6, 7, 1)               # v6 = p45

    a.fmla_2d(3, 4, 2)               # v3 = p01 + p23*w^2 = p03

    a.ldr_q(4, 28, c.ln_c6)
    a.ldr_q(7, 28, c.ln_c7)
    a.fmla_2d(4, 7, 1)               # v4 = p67
    a.ldr_q(7, 28, c.ln_c8)
    a.fmla_2d(4, 7, 2)               # v4 = p67 + c8*w^2 = p68

    a.fmla_2d(6, 4, 2)               # v6 = p45 + p68*w^2 = p48
    a.fmul_2d(2, 2, 2)               # v2 = w^4
    a.fmla_2d(3, 6, 2)               # v3 = p03 + p48*w^4 = P(w)

    # ln(m) = 2 * s * P(w)
    a.fadd_2d(0, 0, 0)               # v0 = 2*s
    a.fmul_2d(0, 0, 3)               # v0 = ln(m)

    # Cody-Waite: (k * LN2_LO + ln(m)) + k * LN2_HI
    a.ldr_q(1, 28, c.ln2_lo)
    a.ldr_q(2, 28, c.ln2_hi)
    a.fmla_2d(0, 5, 1)
    a.fmla_2d(0, 5, 2)
    a.ret()


def emit_log1p_neg_2d(a: Arm64Asm, c: Consts) -> None:
    """_log1p_neg_2d: v0.2d = log1p(-v0.2d) = 2*atanh(-q/(2-q)) for q in [0, 0.25].
    Achieves < 5e-16 relative error across all small q. Preserves v8..v31 and all GPRs!"""
    a.align_code(16)
    a.label("_log1p_neg_2d")
    a.ldr_q(6, 28, c.two)
    a.fsub_2d(6, 6, 0)               # v6 = 2 - q
    a.fneg_2d(0, 0)                  # v0 = -q
    a.fdiv_2d(0, 0, 6)               # v0 = s = -q / (2 - q)
    a.fmul_2d(1, 0, 0)               # v1 = w = s^2
    a.fmul_2d(2, 1, 1)               # v2 = w^2

    a.ldr_q(3, 28, c.one)
    a.ldr_q(4, 28, c.ln_c1)
    a.fmla_2d(3, 4, 1)               # p01

    a.ldr_q(4, 28, c.ln_c2)
    a.ldr_q(6, 28, c.ln_c3)
    a.fmla_2d(4, 6, 1)               # p23

    a.ldr_q(6, 28, c.ln_c4)
    a.ldr_q(7, 28, c.ln_c5)
    a.fmla_2d(6, 7, 1)               # p45

    a.fmla_2d(3, 4, 2)               # p03

    a.ldr_q(4, 28, c.ln_c6)
    a.ldr_q(7, 28, c.ln_c7)
    a.fmla_2d(4, 7, 1)               # p67
    a.ldr_q(7, 28, c.ln_c8)
    a.fmla_2d(4, 7, 2)               # p68

    a.fmla_2d(6, 4, 2)               # p48
    a.fmul_2d(2, 2, 2)               # w^4
    a.fmla_2d(3, 6, 2)               # P(w)

    a.fadd_2d(0, 0, 0)               # 2*s
    a.fmul_2d(0, 0, 3)               # 2*s*P(w)
    a.ret()


def emit_exp_2d(a: Arm64Asm, c: Consts) -> None:
    """_exp_2d: v0.2d = exp(v0.2d). Split-k safe on [-745.133, +709.7827]. Preserves v8..v31 and all GPRs!"""
    a.align_code(16)
    a.label("_exp_2d")
    # Underflow mask: keep = (x > -745.1332191019412)
    a.ldr_q(1, 28, c.exp_lo_lim)
    a.fcmgt_2d(7, 0, 1)              # v7 = keep mask
    # Clamp x >= exp_lo_lim so k stays in [-1075, +1024]
    a.mov_v(2, 7)
    a.bsl_16b(2, 0, 1)               # v2 = max(x, -745.1332)
    # Clamp x <= exp_hi_lim
    a.ldr_q(1, 28, c.exp_hi_lim)
    a.fcmgt_2d(3, 2, 1)
    a.bsl_16b(3, 1, 2)               # v3 = x_clamped

    # k = round(x * INV_LN2)
    a.ldr_q(1, 28, c.inv_ln2)
    a.fmul_2d(1, 3, 1)
    a.frintn_2d(1, 1)                # v1 = k (float)
    a.fcvtns_2d(6, 1)                # v6 = ki (int64)

    # Cody-Waite: r = (x - k*LN2_HI) - k*LN2_LO
    a.ldr_q(2, 28, c.ln2_hi)
    a.fmls_2d(3, 1, 2)
    a.ldr_q(2, 28, c.ln2_lo)
    a.fmls_2d(3, 1, 2)               # v3 = r in [-0.3466, +0.3466]

    # Degree-12 Estrin polynomial for exp(r)
    a.fmul_2d(1, 3, 3)               # v1 = r^2
    a.fmul_2d(2, 1, 1)               # v2 = r^4

    # High half: c8 + c9*r + (c10 + c11*r)*r^2 + c12*r^4
    a.ldr_q(4, 28, c.exp_c[6])       # c8 = 1/8!
    a.ldr_q(5, 28, c.exp_c[7])       # c9 = 1/9!
    a.fmla_2d(4, 5, 3)               # v4 = c8 + c9*r
    a.ldr_q(0, 28, c.exp_c[8])       # c10 = 1/10!
    a.ldr_q(5, 28, c.exp_c[9])       # c11 = 1/11!
    a.fmla_2d(0, 5, 3)               # v0 = c10 + c11*r
    a.ldr_q(5, 28, c.exp_c[10])      # c12 = 1/12!
    a.fmla_2d(0, 5, 1)               # v0 = c10 + c11*r + c12*r^2
    a.fmla_2d(4, 0, 1)               # v4 = p8_12

    # Mid block: c4 + c5*r + (c6 + c7*r)*r^2
    a.ldr_q(0, 28, c.exp_c[2])       # c4 = 1/4!
    a.ldr_q(5, 28, c.exp_c[3])       # c5 = 1/5!
    a.fmla_2d(0, 5, 3)               # v0 = c4 + c5*r
    a.ldr_q(5, 28, c.exp_c[4])       # c6 = 1/6!
    a.fmla_2d(0, 5, 1)               # v0 = c4 + c5*r + c6*r^2 (add c7*r^3 below)
    a.ldr_q(5, 28, c.exp_c[5])       # c7 = 1/7!
    a.fmul_2d(5, 5, 3)               # c7*r
    a.fmla_2d(0, 5, 1)               # v0 = p4_7
    a.fmla_2d(0, 4, 2)               # v0 = p4_12

    # Low block: 1 + r + (c2 + c3*r)*r^2 + p4_12*r^4
    a.ldr_q(4, 28, c.one)
    a.fadd_2d(4, 4, 3)               # v4 = 1 + r
    a.ldr_q(5, 28, c.exp_c[0])       # c2 = 1/2!
    a.fmla_2d(4, 5, 1)               # v4 = 1 + r + c2*r^2
    a.ldr_q(5, 28, c.exp_c[1])       # c3 = 1/3!
    a.fmul_2d(5, 5, 3)               # c3*r
    a.fmla_2d(4, 5, 1)               # v4 = 1 + r + c2*r^2 + c3*r^3
    a.fmla_2d(4, 0, 2)               # v4 = p(r)

    # Split-k scaling: k1 = ki >> 1, k2 = ki - k1
    a.sshr_2d(1, 6, 1)               # v1 = k1
    a.sub_2d(2, 6, 1)                # v2 = k2
    a.ldr_q(5, 28, c.bias1023_i)
    a.add_2d(1, 1, 5)
    a.add_2d(2, 2, 5)
    a.shl_2d(1, 1, 52)               # v1 = 2^k1
    a.shl_2d(2, 2, 52)               # v2 = 2^k2
    a.fmul_2d(0, 4, 1)
    a.fmul_2d(0, 0, 2)
    a.and_16b(0, 0, 7)               # zero out lanes with x <= -745.1332
    a.ret()


def emit_erfcx_2d(a: Arm64Asm, c: Consts) -> None:
    """_erfcx_2d: v0.2d = erfcx(v0.2d) for t >= 0. Clobbers v0..v9, x9, x10."""
    a.align_code(16)
    a.label("_erfcx_2d")
    # Save t in v8
    a.mov_v(8, 0)
    # Check if either lane has t > 4.0
    a.ldr_q(1, 28, c.four)
    a.fcmgt_2d(9, 8, 1)              # v9 = mask (t > 4.0)
    a.umov_x(9, 9, 0)
    a.umov_x(10, 9, 1)
    a.orr_r(9, 9, 10)
    # Interleaved Estrin evaluation of P(t) and Q(t) (degree 7) to saturate all 4 M4 FP pipes!
    a.fmul_2d(1, 8, 8)               # v1 = t^2
    a.fmul_2d(2, 1, 1)               # v2 = t^4

    # Level 1: P01(v3), Q01(v4), P23(v5), Q23(v6) interleaved
    a.ldr_q(3, 28, c.erfcx_lo_p[0])
    a.ldr_q(4, 28, c.erfcx_lo_q[0])
    a.ldr_q(5, 28, c.erfcx_lo_p[2])
    a.ldr_q(6, 28, c.erfcx_lo_q[2])
    a.ldr_q(0, 28, c.erfcx_lo_p[1]); a.fmla_2d(3, 0, 8)   # v3 = P01
    a.ldr_q(7, 28, c.erfcx_lo_q[1]); a.fmla_2d(4, 7, 8)   # v4 = Q01
    a.ldr_q(0, 28, c.erfcx_lo_p[3]); a.fmla_2d(5, 0, 8)   # v5 = P23
    a.ldr_q(7, 28, c.erfcx_lo_q[3]); a.fmla_2d(6, 7, 8)   # v6 = Q23

    # Level 2: P0..3(v3) and Q0..3(v4)
    a.fmla_2d(3, 5, 1)               # v3 = P0..3
    a.fmla_2d(4, 6, 1)               # v4 = Q0..3

    # High half: P45(v5), Q45(v6), P67(v0), Q67(v7)
    a.ldr_q(5, 28, c.erfcx_lo_p[4])
    a.ldr_q(6, 28, c.erfcx_lo_q[4])
    a.ldr_q(0, 28, c.erfcx_lo_p[5]); a.fmla_2d(5, 0, 8)   # v5 = P45
    a.ldr_q(7, 28, c.erfcx_lo_q[5]); a.fmla_2d(6, 7, 8)   # v6 = Q45
    a.ldr_q(0, 28, c.erfcx_lo_p[6])
    a.ldr_q(7, 28, c.erfcx_lo_p[7]); a.fmla_2d(0, 7, 8)   # v0 = P67
    a.fmla_2d(5, 0, 1)               # v5 = P4..7
    a.ldr_q(0, 28, c.erfcx_lo_q[6])
    a.ldr_q(7, 28, c.erfcx_lo_q[7]); a.fmla_2d(0, 7, 8)   # v0 = Q67
    a.fmla_2d(6, 0, 1)               # v6 = Q4..7

    # Combine P = P0..3 + P4..7 * t^4; Q = Q0..3 + Q4..7 * t^4
    a.fmla_2d(3, 5, 2)               # v3 = P(t)
    a.fmla_2d(4, 6, 2)               # v4 = Q(t)
    a.fdiv_2d(0, 3, 4)               # v0 = erfcx_lo(t)
    a.cbnz(9, "_erfcx_tail")
    a.ret()

    # Rare tail path: evaluate (5/5) Laplace CF rational in s = 1/t^2 and blend with v9
    a.label("_erfcx_tail")
    # Clamp t_safe = max(t, 4.0) so lanes with t==0 never divide by zero!
    a.ldr_q(1, 28, c.four)
    a.mov_v(2, 9)
    a.bsl_16b(2, 8, 1)               # v2 = t_safe >= 4.0
    a.fmul_2d(1, 2, 2)               # v1 = t_safe^2
    a.ldr_q(3, 28, c.one)
    a.fdiv_2d(1, 3, 1)               # v1 = s = 1 / t^2
    a.fmul_2d(3, 1, 1)               # v3 = s^2
    a.fmul_2d(4, 3, 3)               # v4 = s^4

    # Numerator HP(s) degree 5
    a.ldr_q(5, 28, c.erfcx_hi_p[0])
    a.ldr_q(6, 28, c.erfcx_hi_p[1])
    a.fmla_2d(5, 6, 1)
    a.ldr_q(6, 28, c.erfcx_hi_p[2])
    a.ldr_q(7, 28, c.erfcx_hi_p[3])
    a.fmla_2d(6, 7, 1)
    a.fmla_2d(5, 6, 3)
    a.ldr_q(6, 28, c.erfcx_hi_p[4])
    a.ldr_q(7, 28, c.erfcx_hi_p[5])
    a.fmla_2d(6, 7, 1)
    a.fmla_2d(5, 6, 4)               # v5 = HP(s)

    # Denominator HQ(s) degree 5
    a.ldr_q(6, 28, c.erfcx_hi_q[0])
    a.ldr_q(7, 28, c.erfcx_hi_q[1])
    a.fmla_2d(6, 7, 1)
    a.ldr_q(7, 28, c.erfcx_hi_q[2])
    a.ldr_q(8, 28, c.erfcx_hi_q[3])
    a.fmla_2d(7, 8, 1)
    a.fmla_2d(6, 7, 3)
    a.ldr_q(7, 28, c.erfcx_hi_q[4])
    a.ldr_q(8, 28, c.erfcx_hi_q[5])
    a.fmla_2d(7, 8, 1)
    a.fmla_2d(6, 7, 4)               # v6 = HQ(s)

    # erfcx_hi = (HP / HQ) * (INV_SQRT_PI / t_safe)
    a.ldr_q(7, 28, c.inv_sqrt_pi)
    a.fmul_2d(5, 5, 7)
    a.fmul_2d(6, 6, 2)
    a.fdiv_2d(5, 5, 6)               # v5 = erfcx_hi
    a.bsl_16b(9, 5, 0)               # v9 = mask ? erfcx_hi : erfcx_lo
    a.mov_v(0, 9)
    a.ret()


def emit_log_phi_mills_2d(a: Arm64Asm, c: Consts) -> None:
    """_log_Phi_mills_2d: in v0=z -> out v0=log_Phi(z), v1=mills(z). Preserves v16..v31!"""
    a.align_code(16)
    a.label("_log_Phi_mills_2d")
    a.stp_x_pre(29, 30, SP, -16)
    a.mov_v(10, 0)                   # v10 = z
    a.fabs_2d(0, 10)
    a.ldr_q(1, 28, c.inv_sqrt2)
    a.fmul_2d(0, 0, 1)               # v0 = t = |z| / sqrt(2)
    a.bl("_erfcx_2d")
    a.mov_v(11, 0)                   # v11 = ex = erfcx(t)

    # v12 = -0.5 * z^2
    a.fmul_2d(12, 10, 10)
    a.ldr_q(1, 28, c.neg_half)
    a.fmul_2d(12, 12, 1)             # v12 = -0.5 * z^2

    # v13 = mask_pos (z > 0)
    a.fcmgt0_2d(13, 10)
    a.umov_x(9, 13, 0)
    a.umov_x(10, 13, 1)
    a.orr_r(9, 9, 10)
    a.cbz(9, "_lpm_both_neg")

    # At least one lane has z > 0: compute e_half = exp(-0.5 * z^2)
    a.mov_v(0, 12)
    a.bl("_exp_2d")
    a.mov_v(14, 0)                   # v14 = e_half

    # q = 0.5 * e_half * ex; one_m_q = 1.0 - q
    a.ldr_q(1, 28, c.half)
    a.fmul_2d(15, 14, 11)
    a.fmul_2d(15, 15, 1)             # v15 = q
    a.ldr_q(2, 28, c.one)
    a.fsub_2d(8, 2, 15)              # v8 = 1.0 - q

    # Single _ln_2d on blended arg = (z > 0) ? (1 - q) : ex
    a.mov_v(0, 13)
    a.bsl_16b(0, 8, 11)
    a.bl("_ln_2d")                   # v0 = ln_arg
    a.mov_v(9, 0)                    # save ln_arg in v9 (preserved by _log1p_neg_2d)

    # Positive-lane log_Phi: if q < 0.25 use exact _log1p_neg_2d(q), else ln(1-q)
    a.mov_v(0, 15)                   # v0 = q
    a.bl("_log1p_neg_2d")            # v0 = log1p(-q)
    a.ldr_q(3, 28, c.q_thresh)
    a.fcmgt_2d(3, 3, 15)             # v3 = mask (q < 0.25)
    a.bsl_16b(3, 0, 9)               # v3 = lp_pos

    # Negative-lane log_Phi: -LN2 - 0.5*z^2 + ln(ex)
    a.ldr_q(2, 28, c.neg_ln2)
    a.fadd_2d(2, 2, 12)
    a.fadd_2d(2, 2, 9)               # v2 = lp_neg

    # Final log_Phi: blend v3 (z > 0) and v2 (z <= 0)
    a.mov_v(0, 13)
    a.bsl_16b(0, 3, 2)               # v0 = final log_Phi(z)

    # Final mills: num = (z > 0) ? (INV_SQRT_2PI * e_half) : SQRT_2_OVER_PI
    #              den = (z > 0) ? (1 - q) : ex
    a.ldr_q(4, 28, c.inv_sqrt_2pi)
    a.fmul_2d(4, 4, 14)
    a.ldr_q(5, 28, c.sqrt_2_over_pi)
    a.mov_v(1, 13)
    a.bsl_16b(1, 4, 5)               # v1 = num
    a.mov_v(2, 13)
    a.bsl_16b(2, 8, 11)              # v2 = den
    a.fdiv_2d(1, 1, 2)               # v1 = final mills(z)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()

    # Fast shortcut when BOTH lanes have z <= 0 (skips _exp_2d completely!)
    a.label("_lpm_both_neg")
    a.mov_v(0, 11)
    a.bl("_ln_2d")                   # v0 = ln(ex)
    a.ldr_q(2, 28, c.neg_ln2)
    a.fadd_2d(2, 2, 12)
    a.fadd_2d(0, 0, 2)               # v0 = -LN2 - 0.5*z^2 + ln(ex)
    a.ldr_q(1, 28, c.sqrt_2_over_pi)
    a.fdiv_2d(1, 1, 11)              # v1 = SQRT_2_OVER_PI / ex
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()


def emit_log_phi_only_2d(a: Arm64Asm, c: Consts) -> None:
    """_log_Phi_only_2d: in v0=z -> out v0=log_Phi(z). Preserves v16..v31!"""
    a.align_code(16)
    a.label("_log_Phi_only_2d")
    a.stp_x_pre(29, 30, SP, -16)
    a.mov_v(10, 0)
    a.fabs_2d(0, 10)
    a.ldr_q(1, 28, c.inv_sqrt2)
    a.fmul_2d(0, 0, 1)
    a.bl("_erfcx_2d")
    a.mov_v(11, 0)                   # v11 = ex

    a.fmul_2d(12, 10, 10)
    a.ldr_q(1, 28, c.neg_half)
    a.fmul_2d(12, 12, 1)             # v12 = -0.5*z^2

    a.fcmgt0_2d(13, 10)
    a.umov_x(9, 13, 0)
    a.umov_x(10, 13, 1)
    a.orr_r(9, 9, 10)
    a.cbz(9, "_lpo_both_neg")

    a.mov_v(0, 12)
    a.bl("_exp_2d")
    a.ldr_q(1, 28, c.half)
    a.fmul_2d(15, 0, 11)
    a.fmul_2d(15, 15, 1)             # v15 = q
    a.ldr_q(2, 28, c.one)
    a.fsub_2d(8, 2, 15)              # v8 = 1 - q

    a.mov_v(0, 13)
    a.bsl_16b(0, 8, 11)
    a.bl("_ln_2d")
    a.mov_v(9, 0)                    # save ln_arg

    a.mov_v(0, 15)
    a.bl("_log1p_neg_2d")            # v0 = log1p(-q)
    a.ldr_q(3, 28, c.q_thresh)
    a.fcmgt_2d(3, 3, 15)             # mask (q < 0.25)
    a.bsl_16b(3, 0, 9)               # lp_pos

    a.ldr_q(2, 28, c.neg_ln2)
    a.fadd_2d(2, 2, 12)
    a.fadd_2d(2, 2, 9)               # lp_neg

    a.mov_v(0, 13)
    a.bsl_16b(0, 3, 2)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()

    a.label("_lpo_both_neg")
    a.mov_v(0, 11)
    a.bl("_ln_2d")
    a.ldr_q(2, 28, c.neg_ln2)
    a.fadd_2d(2, 2, 12)
    a.fadd_2d(0, 0, 2)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()


# =============================================================================
# 2. High-Throughput 4-Wide / 8-Accumulator NEON Linear Algebra Kernels
# =============================================================================

def emit_compute_resid(a: Arm64Asm) -> None:
    """_compute_resid(x0=y, x1=X, x2=beta, x3=eps, x4=N_pad, x5=P).
    4-wide (8 hospitals? 4 hospitals = 2x2d) unrolled with 4 columns of X in flight!"""
    a.align_code(16)
    a.label("_compute_resid")
    # x6 = col_stride = N_pad * 8
    a.lsl_i(6, 4, 3)
    # First pass: copy y -> eps (or initialize eps = y - b0*X0 - b1*X1 ...)
    # Better: process 4 hospitals (32 bytes) per outer i-step? NO!
    # Column-major X means iterating i inside j keeps X streaming sequentially in L1!
    # Step A: eps[i] = y[i] - beta[0]*X0[i] (or if P>=4, peel 4 cols at a time!)
    # First copy y -> eps (4 doubles/iter using LDP/STP post-index)
    a.mov_r(7, 0)   # src = y
    a.mov_r(8, 3)   # dst = eps
    a.mov_r(9, 4)   # cnt = N_pad (multiple of 4)
    a.label("_cr_copy")
    a.ldp_q_post(0, 1, 7, 32)
    a.stp_q_post(0, 1, 8, 32)
    a.subs_i(9, 9, 4)
    a.b_cond("gt", "_cr_copy")

    # Now subtract 4 columns of X at a time from eps!
    a.movz(10, 0)   # j = 0
    a.label("_cr_j4")
    a.add_i(11, 10, 4)
    a.cmp_r(11, 5)
    a.b_cond("gt", "_cr_j1")

    # Load 4 betas into v16..v19 (broadcast .2d)
    a.ldr_q(16, 2, 0)       # b[j], b[j+1]
    a.ldr_q(18, 2, 16)      # b[j+2], b[j+3]
    a.dup_2d(17, 16, 1)
    a.dup_2d(16, 16, 0)
    a.dup_2d(19, 18, 1)
    a.dup_2d(18, 18, 0)
    a.add_i(2, 2, 32)

    # Set 4 column pointers: x11..x14
    a.mov_r(11, 1)
    a.add_r(12, 11, 6)
    a.add_r(13, 12, 6)
    a.add_r(14, 13, 6)
    a.add_r(1, 14, 6)       # advance X by 4 columns

    a.mov_r(8, 3)           # eps ptr
    a.mov_r(9, 4)           # i_rem = N_pad
    a.label("_cr_i4")
    a.ldp_q(0, 1, 8, 0)     # eps[i..i+3]
    a.ldp_q_post(2, 3, 11, 32)
    a.ldp_q_post(4, 5, 12, 32)
    a.fmls_2d(0, 16, 2)
    a.fmls_2d(1, 16, 3)
    a.ldp_q_post(6, 7, 13, 32)
    a.fmls_2d(0, 17, 4)
    a.fmls_2d(1, 17, 5)
    a.ldp_q_post(2, 3, 14, 32)
    a.fmls_2d(0, 18, 6)
    a.fmls_2d(1, 18, 7)
    a.fmls_2d(0, 19, 2)
    a.fmls_2d(1, 19, 3)
    a.stp_q_post(0, 1, 8, 32)
    a.subs_i(9, 9, 4)
    a.b_cond("gt", "_cr_i4")

    a.add_i(10, 10, 4)
    a.b("_cr_j4")

    # Remainder columns (1 at a time)
    a.label("_cr_j1")
    a.cmp_r(10, 5)
    a.b_cond("ge", "_cr_done")
    a.ldr_d_post(16, 2, 8)
    a.dup_2d(16, 16, 0)
    a.mov_r(11, 1)
    a.add_r(1, 1, 6)
    a.mov_r(8, 3)
    a.mov_r(9, 4)
    a.label("_cr_i1")
    a.ldp_q(0, 1, 8, 0)
    a.ldp_q_post(2, 3, 11, 32)
    a.fmls_2d(0, 16, 2)
    a.fmls_2d(1, 16, 3)
    a.stp_q_post(0, 1, 8, 32)
    a.subs_i(9, 9, 4)
    a.b_cond("gt", "_cr_i1")
    a.add_i(10, 10, 1)
    a.b("_cr_j1")

    a.label("_cr_done")
    a.ret()


def emit_matvec_xt_1(a: Arm64Asm) -> None:
    """_matvec_xt_1(x0=X, x1=v, x2=out, x3=N_pad, x4=P): out[j] = dot(X_j, v). 4 NEON accumulators."""
    a.align_code(16)
    a.label("_matvec_xt_1")
    a.lsl_i(5, 3, 3)        # col_stride = N_pad * 8
    a.movz(6, 0)            # j = 0
    a.label("_mv1_j")
    a.cmp_r(6, 4)
    a.b_cond("ge", "_mv1_done")
    a.mov_r(7, 0)           # xj ptr
    a.add_r(0, 0, 5)        # advance X
    a.mov_r(8, 1)           # v ptr
    a.mov_r(9, 3)           # rem = N_pad
    a.movi_2d_zero(16)
    a.movi_2d_zero(17)
    a.movi_2d_zero(18)
    a.movi_2d_zero(19)
    a.cmp_i(9, 8)
    a.b_cond("lt", "_mv1_i4")
    a.label("_mv1_i8")
    a.ldp_q_post(0, 1, 7, 32)
    a.ldp_q_post(2, 3, 8, 32)
    a.fmla_2d(16, 0, 2)
    a.fmla_2d(17, 1, 3)
    a.ldp_q_post(4, 5, 7, 32)
    a.ldp_q_post(6, 7, 8, 32)
    a.fmla_2d(18, 4, 6)
    a.fmla_2d(19, 5, 7)
    a.sub_i(9, 9, 8)
    a.cmp_i(9, 8)
    a.b_cond("ge", "_mv1_i8")
    a.label("_mv1_i4")
    a.cbz(9, "_mv1_red")
    a.ldp_q_post(0, 1, 7, 32)
    a.ldp_q_post(2, 3, 8, 32)
    a.fmla_2d(16, 0, 2)
    a.fmla_2d(17, 1, 3)
    a.label("_mv1_red")
    a.fadd_2d(16, 16, 17)
    a.fadd_2d(18, 18, 19)
    a.fadd_2d(16, 16, 18)
    a.faddp_d(0, 16)
    a.str_d_post(0, 2, 8)
    a.add_i(6, 6, 1)
    a.b("_mv1_j")
    a.label("_mv1_done")
    a.ret()


def emit_matvec_xt_3(a: Arm64Asm) -> None:
    """_matvec_xt_3(x0=X, x1=v0, x2=v1, x3=v2, x4=out0, x5=out1, x6=out2, x7=N_pad, x8=P).
    Fused 3-vector X^T * [v0, v1, v2] in ONE pass over X with 6 independent NEON accumulators!"""
    a.align_code(16)
    a.label("_matvec_xt_3")
    a.lsl_i(9, 7, 3)        # col_stride = N_pad * 8
    a.movz(10, 0)           # j = 0
    a.label("_mv3_j")
    a.cmp_r(10, 8)
    a.b_cond("ge", "_mv3_done")
    a.mov_r(11, 0)          # xj ptr
    a.add_r(0, 0, 9)        # next X col
    a.mov_r(12, 1)          # v0 ptr
    a.mov_r(13, 2)          # v1 ptr
    a.mov_r(14, 3)          # v2 ptr
    a.mov_r(15, 7)          # rem = N_pad
    a.movi_2d_zero(16)
    a.movi_2d_zero(17)
    a.movi_2d_zero(18)
    a.movi_2d_zero(19)
    a.movi_2d_zero(20)
    a.movi_2d_zero(21)
    a.label("_mv3_i")
    a.ldp_q_post(0, 1, 11, 32)   # xj[i..i+3]
    a.ldp_q_post(2, 3, 12, 32)   # v0[i..i+3]
    a.ldp_q_post(4, 5, 13, 32)   # v1[i..i+3]
    a.fmla_2d(16, 0, 2)
    a.fmla_2d(17, 1, 3)
    a.ldp_q_post(6, 7, 14, 32)   # v2[i..i+3]
    a.fmla_2d(18, 0, 4)
    a.fmla_2d(19, 1, 5)
    a.fmla_2d(20, 0, 6)
    a.fmla_2d(21, 1, 7)
    a.subs_i(15, 15, 4)
    a.b_cond("gt", "_mv3_i")

    a.fadd_2d(16, 16, 17)
    a.faddp_d(0, 16)
    a.str_d_post(0, 4, 8)
    a.fadd_2d(18, 18, 19)
    a.faddp_d(1, 18)
    a.str_d_post(1, 5, 8)
    a.fadd_2d(20, 20, 21)
    a.faddp_d(2, 20)
    a.str_d_post(2, 6, 8)
    a.add_i(10, 10, 1)
    a.b("_mv3_j")
    a.label("_mv3_done")
    a.ret()


def emit_weighted_gram(a: Arm64Asm) -> None:
    """_weighted_gram(x0=X, x1=wt, x2=H, x3=N_pad, x4=P, x5=stride).
    4-column register-blocked symmetric outer product:
      For each j = 0..P-1:
        1) wxj[0..N_pad-1] = X_j * wt  (L1-resident, 1 pass!)
        2) For k = j..P-1 step 4: compute 4 dots simultaneously using 8 NEON accumulators (v16..v23)!
    Preserves x19..x28; uses stack to save x19..x24."""
    a.align_code(16)
    a.label("_weighted_gram")
    a.stp_x_pre(19, 20, SP, -48)
    a.stp_x(21, 22, SP, 16)
    a.stp_x(23, 24, SP, 32)

    a.lsl_i(19, 3, 3)       # x19 = col_stride = N_pad * 8
    a.lsl_i(20, 5, 3)       # x20 = H_row_bytes = stride * 8
    a.ldr_x(21, 27, CTX_WXJ) # x21 = wxj scratch buffer (L1-resident!)
    a.movz(22, 0)           # x22 = j = 0
    a.mov_r(23, 0)          # x23 = &X[j]

    a.label("_wg_j")
    a.cmp_r(22, 4)
    a.b_cond("ge", "_wg_done")

    # Step 1: wxj[i] = X_j[i] * wt[i] (4 doubles/iter)
    a.mov_r(6, 23)          # xj ptr
    a.mov_r(7, 1)           # wt ptr
    a.mov_r(8, 21)          # wxj ptr
    a.mov_r(9, 3)           # rem = N_pad
    a.label("_wg_mul")
    a.ldp_q_post(0, 1, 6, 32)
    a.ldp_q_post(2, 3, 7, 32)
    a.fmul_2d(0, 0, 2)
    a.fmul_2d(1, 1, 3)
    a.stp_q_post(0, 1, 8, 32)
    a.subs_i(9, 9, 4)
    a.b_cond("gt", "_wg_mul")

    # Step 2: k = j..P-1 in blocks of 4 columns!
    a.mov_r(24, 22)         # x24 = k = j
    a.mov_r(10, 23)         # x10 = &X[k]

    a.label("_wg_k4")
    a.add_i(11, 24, 4)
    a.cmp_r(11, 4)
    a.b_cond("gt", "_wg_k1")

    # 4 column pointers x11..x14 = &X[k..k+3]
    a.mov_r(11, 10)
    a.add_r(12, 11, 19)
    a.add_r(13, 12, 19)
    a.add_r(14, 13, 19)
    a.add_r(10, 14, 19)     # advance x10 by 4 cols

    a.mov_r(8, 21)          # wxj ptr
    a.mov_r(9, 3)           # rem = N_pad
    a.movi_2d_zero(16)
    a.movi_2d_zero(17)
    a.movi_2d_zero(18)
    a.movi_2d_zero(19)
    a.movi_2d_zero(20)
    a.movi_2d_zero(21)
    a.movi_2d_zero(22)
    a.movi_2d_zero(23)

    a.label("_wg_i4")
    a.ldp_q_post(0, 1, 8, 32)    # wxj[i..i+3] loaded ONCE for 4 columns!
    a.ldp_q_post(2, 3, 11, 32)   # X[k]
    a.ldp_q_post(4, 5, 12, 32)   # X[k+1]
    a.fmla_2d(16, 0, 2)
    a.fmla_2d(17, 1, 3)
    a.ldp_q_post(6, 7, 13, 32)   # X[k+2]
    a.fmla_2d(18, 0, 4)
    a.fmla_2d(19, 1, 5)
    a.ldp_q_post(2, 3, 14, 32)   # X[k+3]
    a.fmla_2d(20, 0, 6)
    a.fmla_2d(21, 1, 7)
    a.fmla_2d(22, 0, 2)
    a.fmla_2d(23, 1, 3)
    a.subs_i(9, 9, 4)
    a.b_cond("gt", "_wg_i4")

    # Reduce 4 dot products and store symmetrically to H[j, k+c] and H[k+c, j]
    a.fadd_2d(16, 16, 17); a.faddp_d(0, 16)
    a.fadd_2d(18, 18, 19); a.faddp_d(1, 18)
    a.fadd_2d(20, 20, 21); a.faddp_d(2, 20)
    a.fadd_2d(22, 22, 23); a.faddp_d(3, 22)

    # Row addr H[j, k] = H + j*H_row_bytes + k*8
    a.madd(15, 22, 20, 2)
    a.add_r(15, 15, 24, lsl=3)
    a.str_d(0, 15, 0)
    a.str_d(1, 15, 8)
    a.str_d(2, 15, 16)
    a.str_d(3, 15, 24)
    # Col addr H[k, j] = H + k*H_row_bytes + j*8
    a.madd(15, 24, 20, 2)
    a.add_r(15, 15, 22, lsl=3)
    a.str_d(0, 15, 0)
    a.add_r(15, 15, 20); a.str_d(1, 15, 0)
    a.add_r(15, 15, 20); a.str_d(2, 15, 0)
    a.add_r(15, 15, 20); a.str_d(3, 15, 0)

    a.add_i(24, 24, 4)
    a.b("_wg_k4")

    # Remainder k (1 column at a time, 4 accumulators)
    a.label("_wg_k1")
    a.cmp_r(24, 4)
    a.b_cond("ge", "_wg_next_j")
    a.mov_r(11, 10)
    a.add_r(10, 10, 19)
    a.mov_r(8, 21)
    a.mov_r(9, 3)
    a.movi_2d_zero(16)
    a.movi_2d_zero(17)
    a.label("_wg_i1")
    a.ldp_q_post(0, 1, 8, 32)
    a.ldp_q_post(2, 3, 11, 32)
    a.fmla_2d(16, 0, 2)
    a.fmla_2d(17, 1, 3)
    a.subs_i(9, 9, 4)
    a.b_cond("gt", "_wg_i1")
    a.fadd_2d(16, 16, 17)
    a.faddp_d(0, 16)
    a.madd(15, 22, 20, 2)
    a.add_r(15, 15, 24, lsl=3)
    a.str_d(0, 15, 0)
    a.madd(15, 24, 20, 2)
    a.add_r(15, 15, 22, lsl=3)
    a.str_d(0, 15, 0)
    a.add_i(24, 24, 1)
    a.b("_wg_k1")

    a.label("_wg_next_j")
    a.add_i(22, 22, 1)
    a.add_r(23, 23, 19)
    a.b("_wg_j")

    a.label("_wg_done")
    a.ldp_x(23, 24, SP, 32)
    a.ldp_x(21, 22, SP, 16)
    a.ldp_x_post(19, 20, SP, 48)
    a.ret()


def emit_cholesky_solve(a: Arm64Asm, c: Consts) -> None:
    """_cholesky_solve(x0=A, x1=rhs, x2=sol, x3=dim, d0=ridge) -> x0 (1=ok, 0=fail).
    Uses CTX_L_MAT (x27+12288) and CTX_CHOL_TMP (x27+3104)."""
    a.align_code(16)
    a.label("_cholesky_solve")
    a.stp_x_pre(19, 20, SP, -48)
    a.stp_x(21, 22, SP, 16)
    a.stp_x(23, 24, SP, 32)

    a.add_i(19, 27, CTX_L_MAT_PAGE, shift12=True)  # x19 = L
    a.add_i(20, 27, CTX_CHOL_TMP)                  # x20 = tmp
    a.lsl_i(21, 3, 3)                              # x21 = row_bytes = dim * 8
    a.fmov_d(8, 0)                                 # d8 = ridge
    a.ldr_d(9, 28, c.eps_1e14)                     # d9 = 1e-14
    a.mov_imm64(24, 0x7FF)                         # NaN/Inf exponent mask

    # Factorization: for i = 0..dim-1
    a.movz(4, 0)  # i
    a.label("_ch_i")
    a.cmp_r(4, 3)
    a.b_cond("ge", "_ch_fwd")
    a.movz(5, 0)  # j
    a.label("_ch_j")
    a.cmp_r(5, 4)
    a.b_cond("gt", "_ch_next_i")

    # sum = A[i*dim + j] + (i==j ? ridge : 0)
    a.mul(6, 4, 21)
    a.add_r(6, 0, 6)
    a.ldr_d_reg(0, 6, 5)
    a.cmp_r(4, 5)
    a.b_cond("ne", "_ch_no_ridge")
    a.fadd_d(0, 0, 8)
    a.label("_ch_no_ridge")

    # for k = 0..j-1: sum -= L[i, k] * L[j, k]
    a.mul(6, 4, 21)
    a.add_r(6, 19, 6)       # &L[i, 0]
    a.mul(7, 5, 21)
    a.add_r(7, 19, 7)       # &L[j, 0]
    a.cbz(5, "_ch_k_done")
    a.movz(10, 0)           # k
    a.label("_ch_k")
    a.ldr_d_reg(1, 6, 10)
    a.ldr_d_reg(2, 7, 10)
    a.fmsub_d(0, 1, 2, 0)   # d0 = d0 - d1*d2
    a.add_i(10, 10, 1)
    a.cmp_r(10, 5)
    a.b_cond("lt", "_ch_k")
    a.label("_ch_k_done")

    a.cmp_r(4, 5)
    a.b_cond("ne", "_ch_offdiag")
    # Diagonal: check sum > 1e-14 and finite
    a.fmov_d_to_x(11, 0)
    a.lsr_i(11, 11, 52)
    a.and_r(11, 11, 24)
    a.cmp_r(11, 24)
    a.b_cond("eq", "_ch_fail")
    a.fcmp_d(0, 9)
    a.b_cond("le", "_ch_fail")
    a.fsqrt_d(0, 0)
    a.str_d_reg(0, 6, 4)    # L[i, i]
    a.b("_ch_next_j")

    a.label("_ch_offdiag")
    a.ldr_d_reg(1, 7, 5)    # L[j, j]
    a.fdiv_d(0, 0, 1)
    a.str_d_reg(0, 6, 5)    # L[i, j]

    a.label("_ch_next_j")
    a.add_i(5, 5, 1)
    a.b("_ch_j")
    a.label("_ch_next_i")
    a.add_i(4, 4, 1)
    a.b("_ch_i")

    # Forward substitution: L * tmp = rhs
    a.label("_ch_fwd")
    a.movz(4, 0)
    a.label("_ch_fi")
    a.cmp_r(4, 3)
    a.b_cond("ge", "_ch_bwd")
    a.ldr_d_reg(0, 1, 4)    # rhs[i]
    a.mul(6, 4, 21)
    a.add_r(6, 19, 6)       # &L[i, 0]
    a.movz(10, 0)
    a.label("_ch_fk")
    a.cmp_r(10, 4)
    a.b_cond("ge", "_ch_fk_done")
    a.ldr_d_reg(1, 6, 10)
    a.ldr_d_reg(2, 20, 10)
    a.fmsub_d(0, 1, 2, 0)
    a.add_i(10, 10, 1)
    a.b("_ch_fk")
    a.label("_ch_fk_done")
    a.ldr_d_reg(1, 6, 4)
    a.fdiv_d(0, 0, 1)
    a.str_d_reg(0, 20, 4)
    a.add_i(4, 4, 1)
    a.b("_ch_fi")

    # Backward substitution: L^T * sol = tmp
    a.label("_ch_bwd")
    a.sub_i(4, 3, 1)        # i = dim - 1
    a.label("_ch_bi")
    a.ldr_d_reg(0, 20, 4)   # tmp[i]
    a.add_i(10, 4, 1)       # k = i + 1
    a.label("_ch_bk")
    a.cmp_r(10, 3)
    a.b_cond("ge", "_ch_bk_done")
    a.mul(6, 10, 21)
    a.add_r(6, 19, 6)       # &L[k, 0]
    a.ldr_d_reg(1, 6, 4)    # L[k, i]
    a.ldr_d_reg(2, 2, 10)   # sol[k]
    a.fmsub_d(0, 1, 2, 0)
    a.add_i(10, 10, 1)
    a.b("_ch_bk")
    a.label("_ch_bk_done")
    a.mul(6, 4, 21)
    a.add_r(6, 19, 6)
    a.ldr_d_reg(1, 6, 4)    # L[i, i]
    a.fdiv_d(0, 0, 1)
    a.str_d_reg(0, 2, 4)
    a.cbz(4, "_ch_ok")
    a.sub_i(4, 4, 1)
    a.b("_ch_bi")

    a.label("_ch_ok")
    a.movz(0, 1)
    a.b("_ch_ret")
    a.label("_ch_fail")
    a.movz(0, 0)
    a.label("_ch_ret")
    a.ldp_x(23, 24, SP, 32)
    a.ldp_x(21, 22, SP, 16)
    a.ldp_x_post(19, 20, SP, 48)
    a.ret()


# =============================================================================
# 3. Zero-Spill Vectorized SFA Objective, Gradient & Hessian Kernels
# =============================================================================

def emit_eval_nll_hn(a: Arm64Asm, c: Consts) -> None:
    """_eval_nll_hn(x0=th) -> d0 = nll. Uses CTX_ACT_*."""
    a.align_code(16)
    a.label("_eval_nll_hn")
    a.stp_x_pre(19, 20, SP, -48)
    a.stp_x(21, 22, SP, 16)
    a.stp_x(29, 30, SP, 32)

    a.mov_r(19, 0)                      # x19 = th
    a.ldr_x(20, 27, CTX_P)              # x20 = P
    a.ldr_x(21, 27, CTX_ACT_NPAD)       # x21 = N_pad

    # compute_resid(y, X, th, eps, N_pad, P)
    a.ldr_x(0, 27, CTX_ACT_Y)
    a.ldr_x(1, 27, CTX_ACT_X)
    a.mov_r(2, 19)
    a.ldr_x(3, 27, CTX_EPS)
    a.mov_r(4, 21)
    a.mov_r(5, 20)
    a.bl("_compute_resid")

    # v0 = [ls, ll] -> _exp_2d -> [sig, lam]
    a.add_r(6, 19, 20, lsl=3)
    a.ldr_q(0, 6, 0)                    # [ls, ll]
    a.dup_2d(18, 0, 0)                  # v18 = ls
    a.bl("_exp_2d")
    a.dup_2d(16, 0, 0)                  # v16 = sig
    a.dup_2d(17, 0, 1)                  # v17 = lam
    a.ldr_q(1, 28, c.one)
    a.fdiv_2d(16, 1, 16)                # v16 = inv_s
    # c0 = -ls - LOG_HALF_PI_HALF
    a.ldr_q(1, 28, c.log_half_pi_half)
    a.fadd_2d(18, 18, 1)
    a.fneg_2d(18, 18)                   # v18 = c0
    a.ldr_q(19, 28, c.half)             # v19 = 0.5
    a.movi_2d_zero(20)                  # v20 = nll_acc

    a.ldr_x(6, 27, CTX_EPS)             # x6 = eps ptr (preserved by _log_Phi_only_2d!)
    a.ldr_x(7, 27, CTX_ACT_W)           # x7 = w ptr
    a.mov_r(8, 21)                      # x8 = rem = N_pad

    a.label("_nll_hn_loop")
    a.ldr_q_post(21, 6, 16)             # v21 = eps
    a.ldr_q_post(22, 7, 16)             # v22 = w
    a.fmul_2d(21, 21, 16)               # v21 = s = eps * inv_s
    a.fmul_2d(0, 21, 17)                # v0 = z = lam * s
    a.bl("_log_Phi_only_2d")            # v0 = lp
    a.fadd_2d(0, 0, 18)                 # c0 + lp
    a.fmul_2d(21, 21, 21)               # s^2
    a.fmls_2d(0, 19, 21)                # c0 + lp - 0.5*s^2
    a.fmls_2d(20, 22, 0)                # nll -= w * ll_i
    a.subs_i(8, 8, 2)
    a.b_cond("gt", "_nll_hn_loop")

    a.faddp_d(0, 20)
    a.ldp_x(29, 30, SP, 32)
    a.ldp_x(21, 22, SP, 16)
    a.ldp_x_post(19, 20, SP, 48)
    a.ret()


def emit_eval_fgh_hn(a: Arm64Asm, c: Consts) -> None:
    """_eval_fgh_hn(x0=th, x1=g_out, x2=H_out) -> d0 = nll. Zero-spill v16..v31!"""
    a.align_code(16)
    a.label("_eval_fgh_hn")
    a.stp_x_pre(19, 20, SP, -64)
    a.stp_x(21, 22, SP, 16)
    a.stp_x(23, 24, SP, 32)
    a.stp_x(29, 30, SP, 48)

    a.mov_r(19, 0)                      # th
    a.mov_r(20, 1)                      # g_out
    a.mov_r(21, 2)                      # H_out
    a.ldr_x(22, 27, CTX_P)              # P
    a.ldr_x(23, 27, CTX_ACT_NPAD)       # N_pad

    a.ldr_x(0, 27, CTX_ACT_Y)
    a.ldr_x(1, 27, CTX_ACT_X)
    a.mov_r(2, 19)
    a.ldr_x(3, 27, CTX_EPS)
    a.mov_r(4, 23)
    a.mov_r(5, 22)
    a.bl("_compute_resid")

    a.add_r(6, 19, 22, lsl=3)
    a.ldr_q(0, 6, 0)                    # [ls, ll]
    a.dup_2d(22, 0, 0)                  # v22 = ls
    a.bl("_exp_2d")
    a.dup_2d(16, 0, 0)                  # sig
    a.dup_2d(17, 0, 1)                  # v17 = lam
    a.ldr_q(1, 28, c.one)
    a.fdiv_2d(16, 1, 16)                # v16 = inv_s
    a.fmul_2d(18, 16, 16)               # v18 = inv_s2
    a.fmul_2d(19, 17, 17)               # v19 = lam2
    a.fmul_2d(20, 17, 16)               # v20 = lam_inv_s
    a.fadd_2d(21, 16, 16)               # v21 = two_inv_s
    a.ldr_q(1, 28, c.log_half_pi_half)
    a.fadd_2d(22, 22, 1)
    a.fneg_2d(22, 22)                   # v22 = c0

    # Zero 6 vector accumulators v23..v28
    for r in range(23, 29):
        a.movi_2d_zero(r)

    # Pointers (x0..x6 preserved by _log_Phi_mills_2d!)
    a.ldr_x(0, 27, CTX_EPS)
    a.ldr_x(1, 27, CTX_ACT_W)
    a.ldr_x(2, 27, CTX_WD)
    a.ldr_x(3, 27, CTX_WABB)
    a.ldr_x(4, 27, CTX_WABS)
    a.ldr_x(5, 27, CTX_WABL)
    a.mov_r(6, 23)                      # rem = N_pad

    a.label("_fgh_hn_loop")
    a.ldr_q_post(29, 0, 16)             # eps
    a.ldr_q_post(31, 1, 16)             # v31 = w
    a.fmul_2d(29, 29, 16)               # v29 = s = eps * inv_s
    a.fmul_2d(30, 29, 17)               # v30 = z = lam * s
    a.mov_v(0, 30)
    a.bl("_log_Phi_mills_2d")           # v0 = lp, v1 = h

    # s2 = s*s (v2), zh = z*h (v3), q = h*(z + h) (v4)
    a.fmul_2d(2, 29, 29)                # v2 = s^2
    a.fmul_2d(3, 30, 1)                 # v3 = z*h
    a.fadd_2d(4, 30, 1)                 # z + h
    a.fmul_2d(4, 4, 1)                  # v4 = q = h*(z + h)

    # nll -= w * (c0 - 0.5*s2 + lp)
    a.fadd_2d(0, 0, 22)
    a.ldr_q(5, 28, c.half)
    a.fmls_2d(0, 5, 2)
    a.fmls_2d(23, 31, 0)                # v23 = nll

    # wd = w * ((-s + lam*h) * inv_s)
    a.fneg_2d(5, 29)
    a.fmla_2d(5, 17, 1)
    a.fmul_2d(5, 5, 16)
    a.fmul_2d(5, 5, 31)
    a.str_q_post(5, 2, 16)

    # g_ls += w * (1 - s2 + zh); g_ll -= w * zh
    a.ldr_q(5, 28, c.one)
    a.fsub_2d(5, 5, 2)
    a.fadd_2d(5, 5, 3)
    a.fmla_2d(24, 31, 5)                # v24 = g_ls
    a.fmls_2d(25, 31, 3)                # v25 = g_ll

    # wabb = w * ((1 + lam2*q) * inv_s2)
    a.ldr_q(5, 28, c.one)
    a.fmla_2d(5, 19, 4)
    a.fmul_2d(5, 5, 18)
    a.fmul_2d(5, 5, 31)
    a.str_q_post(5, 3, 16)

    # h_zq = h - z*q (v5); abl = lam_inv_s * h_zq (v6); abs = two_inv_s*s - abl (v7)
    a.mov_v(5, 1)
    a.fmls_2d(5, 30, 4)                 # v5 = h_zq
    a.fmul_2d(6, 20, 5)                 # v6 = abl
    a.fmul_2d(7, 21, 29)
    a.fsub_2d(7, 7, 6)                  # v7 = abs
    a.fmul_2d(6, 6, 31)
    a.fmul_2d(7, 7, 31)
    a.str_q_post(7, 4, 16)              # wabs
    a.str_q_post(6, 5, 16)              # wabl

    # t = z * h_zq (v5); h_ss += w*(2*s2 - t); h_sl += w*t; h_ll -= w*t
    a.fmul_2d(5, 30, 5)                 # v5 = t
    a.fadd_2d(6, 2, 2)                  # 2*s2
    a.fsub_2d(6, 6, 5)                  # 2*s2 - t
    a.fmla_2d(26, 31, 6)                # v26 = h_ss
    a.fmla_2d(27, 31, 5)                # v27 = h_sl
    a.fmls_2d(28, 31, 5)                # v28 = h_ll

    a.subs_i(6, 6, 2)
    a.b_cond("gt", "_fgh_hn_loop")

    # Reduce 6 scalar accumulators into d8..d13? Better: store straight to g[P..P+1] and H[P..P+1, P..P+1]
    # Reduce nll -> d23 (save to stack or d15 across matvec/gram)
    a.faddp_d(15, 23)                   # d15 = nll (preserve on stack!)
    a.faddp_d(8, 24)                    # g_ls
    a.faddp_d(9, 25)                    # g_ll
    a.faddp_d(10, 26)                   # h_ss
    a.faddp_d(11, 27)                   # h_sl
    a.faddp_d(12, 28)                   # h_ll

    a.add_r(6, 20, 22, lsl=3)
    a.str_d(8, 6, 0)                    # g[P]
    a.str_d(9, 6, 8)                    # g[P+1]

    # Store h_ss, h_sl, h_ll into H[P..P+1, P..P+1] (dim = P + 2)
    a.add_i(24, 22, 2)                  # x24 = dim = P + 2
    a.lsl_i(6, 24, 3)                   # row_bytes = dim * 8
    a.madd(7, 22, 6, 21)                # &H[P, 0]
    a.add_r(7, 7, 22, lsl=3)            # &H[P, P]
    a.str_d(10, 7, 0)                   # H[P, P]
    a.str_d(11, 7, 8)                   # H[P, P+1]
    a.add_r(7, 7, 6)                    # &H[P+1, P]
    a.str_d(11, 7, 0)                   # H[P+1, P]
    a.str_d(12, 7, 8)                   # H[P+1, P+1]

    # Save d15 (nll) to stack while calling fused matvec_xt_3 and weighted_gram
    a.sub_i(SP, SP, 16)
    a.str_d(15, SP, 0)

    # Fused 3-vector matvec_xt_3(X, wd, wabs, wabl, g, col_s, col_l, N_pad, P)
    a.ldr_x(0, 27, CTX_ACT_X)
    a.ldr_x(1, 27, CTX_WD)
    a.ldr_x(2, 27, CTX_WABS)
    a.ldr_x(3, 27, CTX_WABL)
    a.mov_r(4, 20)                      # out0 = g
    a.add_i(5, 27, CTX_COL_S)           # out1 = col_s
    a.add_i(6, 27, CTX_COL_L)           # out2 = col_l
    a.mov_r(7, 23)                      # N_pad
    a.mov_r(8, 22)                      # P
    a.bl("_matvec_xt_3")

    # Scatter col_s and col_l into H[:, P..P+1] and H[P..P+1, :]
    a.lsl_i(6, 24, 3)                   # row_bytes = dim * 8
    a.add_i(7, 27, CTX_COL_S)
    a.add_i(8, 27, CTX_COL_L)
    a.madd(9, 22, 6, 21)                # &H[P, 0]
    a.add_r(10, 9, 6)                   # &H[P+1, 0]
    a.add_r(11, 21, 22, lsl=3)          # &H[0, P]
    a.movz(12, 0)                       # j = 0
    a.label("_fgh_hn_scat")
    a.cmp_r(12, 22)
    a.b_cond("ge", "_fgh_hn_gram")
    a.ldr_d_post(0, 7, 8)               # col_s[j]
    a.ldr_d_post(1, 8, 8)               # col_l[j]
    a.str_d(0, 11, 0)                   # H[j, P]
    a.str_d(1, 11, 8)                   # H[j, P+1]
    a.add_r(11, 11, 6)
    a.str_d_post(0, 9, 8)               # H[P, j]
    a.str_d_post(1, 10, 8)              # H[P+1, j]
    a.add_i(12, 12, 1)
    a.b("_fgh_hn_scat")

    a.label("_fgh_hn_gram")
    a.ldr_x(0, 27, CTX_ACT_X)
    a.ldr_x(1, 27, CTX_WABB)
    a.mov_r(2, 21)                      # H
    a.mov_r(3, 23)                      # N_pad
    a.mov_r(4, 22)                      # P
    a.mov_r(5, 24)                      # stride = dim
    a.bl("_weighted_gram")

    a.ldr_d(0, SP, 0)                   # d0 = nll
    a.add_i(SP, SP, 16)
    a.ldp_x(29, 30, SP, 48)
    a.ldp_x(23, 24, SP, 32)
    a.ldp_x(21, 22, SP, 16)
    a.ldp_x_post(19, 20, SP, 64)
    a.ret()


def emit_eval_nll_exp(a: Arm64Asm, c: Consts) -> None:
    """_eval_nll_exp(x0=th) -> d0 = nll. Uses CTX_ACT_*."""
    a.align_code(16)
    a.label("_eval_nll_exp")
    a.stp_x_pre(19, 20, SP, -48)
    a.stp_x(21, 22, SP, 16)
    a.stp_x(29, 30, SP, 32)

    a.mov_r(19, 0)
    a.ldr_x(20, 27, CTX_P)
    a.ldr_x(21, 27, CTX_ACT_NPAD)

    a.ldr_x(0, 27, CTX_ACT_Y)
    a.ldr_x(1, 27, CTX_ACT_X)
    a.mov_r(2, 19)
    a.ldr_x(3, 27, CTX_EPS)
    a.mov_r(4, 21)
    a.mov_r(5, 20)
    a.bl("_compute_resid")

    a.add_r(6, 19, 20, lsl=3)
    a.ldr_q(0, 6, 0)                    # [lv, lu]
    a.dup_2d(18, 0, 1)                  # v18 = lu
    a.bl("_exp_2d")
    a.dup_2d(16, 0, 0)                  # sv
    a.dup_2d(17, 0, 1)                  # su
    a.fdiv_2d(17, 16, 17)               # v17 = rho = sv / su
    a.ldr_q(1, 28, c.one)
    a.fdiv_2d(16, 1, 16)                # v16 = inv_sv
    # c0 = lu - 0.5*rho^2
    a.fmul_2d(1, 17, 17)
    a.ldr_q(2, 28, c.half)
    a.fmls_2d(18, 2, 1)                 # v18 = c0
    a.movi_2d_zero(20)                  # v20 = nll_acc

    a.ldr_x(6, 27, CTX_EPS)
    a.ldr_x(7, 27, CTX_ACT_W)
    a.mov_r(8, 21)

    a.label("_nll_exp_loop")
    a.ldr_q_post(21, 6, 16)             # eps
    a.ldr_q_post(22, 7, 16)             # w
    a.fmul_2d(21, 21, 16)               # v21 = s = eps * inv_sv
    a.fsub_2d(0, 21, 17)                # v0 = a = s - rho
    a.bl("_log_Phi_only_2d")            # v0 = lp
    a.mov_v(1, 18)                      # c0
    a.fmla_2d(1, 17, 21)                # c0 + rho*s
    a.fsub_2d(1, 1, 0)                  # c0 + rho*s - lp
    a.fmla_2d(20, 22, 1)                # nll += w * (...)
    a.subs_i(8, 8, 2)
    a.b_cond("gt", "_nll_exp_loop")

    a.faddp_d(0, 20)
    a.ldp_x(29, 30, SP, 32)
    a.ldp_x(21, 22, SP, 16)
    a.ldp_x_post(19, 20, SP, 48)
    a.ret()


def emit_eval_fgh_exp(a: Arm64Asm, c: Consts) -> None:
    """_eval_fgh_exp(x0=th, x1=g_out, x2=H_out) -> d0 = nll. Zero-spill v16..v31!"""
    a.align_code(16)
    a.label("_eval_fgh_exp")
    a.stp_x_pre(19, 20, SP, -64)
    a.stp_x(21, 22, SP, 16)
    a.stp_x(23, 24, SP, 32)
    a.stp_x(29, 30, SP, 48)

    a.mov_r(19, 0)
    a.mov_r(20, 1)
    a.mov_r(21, 2)
    a.ldr_x(22, 27, CTX_P)
    a.ldr_x(23, 27, CTX_ACT_NPAD)

    a.ldr_x(0, 27, CTX_ACT_Y)
    a.ldr_x(1, 27, CTX_ACT_X)
    a.mov_r(2, 19)
    a.ldr_x(3, 27, CTX_EPS)
    a.mov_r(4, 23)
    a.mov_r(5, 22)
    a.bl("_compute_resid")

    a.add_r(6, 19, 22, lsl=3)
    a.ldr_q(0, 6, 0)                    # [lv, lu]
    a.dup_2d(21, 0, 1)                  # v21 = lu
    a.bl("_exp_2d")
    a.dup_2d(16, 0, 0)                  # sv
    a.dup_2d(17, 0, 1)                  # su
    a.fdiv_2d(17, 16, 17)               # v17 = rho = sv / su
    a.ldr_q(31, 28, c.one)              # v31 = 1.0
    a.fdiv_2d(16, 31, 16)               # v16 = inv_sv
    a.fmul_2d(18, 16, 16)               # v18 = inv_sv2
    a.fmul_2d(19, 17, 17)               # v19 = rho2
    a.fmul_2d(20, 17, 16)               # v20 = rho_inv_sv
    a.ldr_q(1, 28, c.half)
    a.fmls_2d(21, 1, 19)                # v21 = c0 = lu - 0.5*rho2

    for r in range(22, 28):
        a.movi_2d_zero(r)

    a.ldr_x(0, 27, CTX_EPS)
    a.ldr_x(1, 27, CTX_ACT_W)
    a.ldr_x(2, 27, CTX_WD)
    a.ldr_x(3, 27, CTX_WABB)
    a.ldr_x(4, 27, CTX_WABS)
    a.ldr_x(5, 27, CTX_WABL)
    a.mov_r(6, 23)

    a.label("_fgh_exp_loop")
    a.ldr_q_post(28, 0, 16)             # eps
    a.ldr_q_post(30, 1, 16)             # v30 = w
    a.fmul_2d(28, 28, 16)               # v28 = s = eps * inv_sv
    a.fsub_2d(29, 28, 17)               # v29 = a = s - rho
    a.mov_v(0, 29)
    a.bl("_log_Phi_mills_2d")           # v0 = lp, v1 = h

    # q = h*(a + h) (v2), sp = s + rho (v3)
    a.fadd_2d(2, 29, 1)
    a.fmul_2d(2, 2, 1)                  # v2 = q
    a.fadd_2d(3, 28, 17)                # v3 = sp = s + rho

    # nll += w * (c0 + rho*s - lp)
    a.mov_v(4, 21)
    a.fmla_2d(4, 17, 28)
    a.fsub_2d(4, 4, 0)
    a.fmla_2d(22, 30, 4)                # v22 = nll

    # wd = w * ((h - rho) * inv_sv)
    a.fsub_2d(4, 1, 17)
    a.fmul_2d(4, 4, 16)
    a.fmul_2d(4, 4, 30)
    a.str_q_post(4, 2, 16)

    # g_lv += w * (-rho2 + sp*h)
    a.fneg_2d(4, 19)
    a.fmla_2d(4, 3, 1)
    a.fmla_2d(23, 30, 4)                # v23 = g_lv

    # g_lu += w * (1 + rho2 - rho*(s + h))
    a.fadd_2d(4, 31, 19)
    a.fadd_2d(5, 28, 1)                 # s + h
    a.fmls_2d(4, 17, 5)
    a.fmla_2d(24, 30, 4)                # v24 = g_lu

    # wabb = w * (q * inv_sv2)
    a.fmul_2d(4, 2, 18)
    a.fmul_2d(4, 4, 30)
    a.str_q_post(4, 3, 16)

    # wabs = w * ((-h + sp*q) * inv_sv)
    a.fneg_2d(4, 1)
    a.fmla_2d(4, 3, 2)
    a.fmul_2d(4, 4, 16)
    a.fmul_2d(4, 4, 30)
    a.str_q_post(4, 4, 16)

    # wabl = w * (rho_inv_sv * (1 - q))
    a.fsub_2d(4, 31, 2)
    a.fmul_2d(4, 4, 20)
    a.fmul_2d(4, 4, 30)
    a.str_q_post(4, 5, 16)

    # two_rho2 = 2*rho2 (v4)
    a.fadd_2d(4, 19, 19)
    # h_vv += w * (-2*rho2 + (-s + rho)*h + sp^2 * q)
    a.fneg_2d(5, 4)
    a.fsub_2d(6, 17, 28)                # rho - s
    a.fmla_2d(5, 6, 1)
    a.fmul_2d(6, 3, 3)                  # sp^2
    a.fmla_2d(5, 6, 2)
    a.fmla_2d(25, 30, 5)                # v25 = h_vv

    # h_vu += w * (2*rho2 - rho*(h + sp*q))
    a.mov_v(5, 4)
    a.mov_v(6, 1)
    a.fmla_2d(6, 3, 2)                  # h + sp*q
    a.fmls_2d(5, 17, 6)
    a.fmla_2d(26, 30, 5)                # v26 = h_vu

    # h_uu += w * (-2*rho2 + rho*(s + h) + rho2*q)
    a.fneg_2d(5, 4)
    a.fadd_2d(6, 28, 1)                 # s + h
    a.fmla_2d(5, 17, 6)
    a.fmla_2d(5, 19, 2)
    a.fmla_2d(27, 30, 5)                # v27 = h_uu

    a.subs_i(6, 6, 2)
    a.b_cond("gt", "_fgh_exp_loop")

    a.faddp_d(15, 22)                   # nll
    a.faddp_d(8, 23)                    # g_lv
    a.faddp_d(9, 24)                    # g_lu
    a.faddp_d(10, 25)                   # h_vv
    a.faddp_d(11, 26)                   # h_vu
    a.faddp_d(12, 27)                   # h_uu

    a.add_r(6, 20, 22, lsl=3)
    a.str_d(8, 6, 0)
    a.str_d(9, 6, 8)

    a.add_i(24, 22, 2)                  # dim = P + 2
    a.lsl_i(6, 24, 3)
    a.madd(7, 22, 6, 21)
    a.add_r(7, 7, 22, lsl=3)
    a.str_d(10, 7, 0)
    a.str_d(11, 7, 8)
    a.add_r(7, 7, 6)
    a.str_d(11, 7, 0)
    a.str_d(12, 7, 8)

    a.sub_i(SP, SP, 16)
    a.str_d(15, SP, 0)

    a.ldr_x(0, 27, CTX_ACT_X)
    a.ldr_x(1, 27, CTX_WD)
    a.ldr_x(2, 27, CTX_WABS)
    a.ldr_x(3, 27, CTX_WABL)
    a.mov_r(4, 20)
    a.add_i(5, 27, CTX_COL_S)
    a.add_i(6, 27, CTX_COL_L)
    a.mov_r(7, 23)
    a.mov_r(8, 22)
    a.bl("_matvec_xt_3")

    a.lsl_i(6, 24, 3)
    a.add_i(7, 27, CTX_COL_S)
    a.add_i(8, 27, CTX_COL_L)
    a.madd(9, 22, 6, 21)
    a.add_r(10, 9, 6)
    a.add_r(11, 21, 22, lsl=3)
    a.movz(12, 0)
    a.label("_fgh_exp_scat")
    a.cmp_r(12, 22)
    a.b_cond("ge", "_fgh_exp_gram")
    a.ldr_d_post(0, 7, 8)
    a.ldr_d_post(1, 8, 8)
    a.str_d(0, 11, 0)
    a.str_d(1, 11, 8)
    a.add_r(11, 11, 6)
    a.str_d_post(0, 9, 8)
    a.str_d_post(1, 10, 8)
    a.add_i(12, 12, 1)
    a.b("_fgh_exp_scat")

    a.label("_fgh_exp_gram")
    a.ldr_x(0, 27, CTX_ACT_X)
    a.ldr_x(1, 27, CTX_WABB)
    a.mov_r(2, 21)
    a.mov_r(3, 23)
    a.mov_r(4, 22)
    a.mov_r(5, 24)
    a.bl("_weighted_gram")

    a.ldr_d(0, SP, 0)
    a.add_i(SP, SP, 16)
    a.ldp_x(29, 30, SP, 48)
    a.ldp_x(23, 24, SP, 32)
    a.ldp_x(21, 22, SP, 16)
    a.ldp_x_post(19, 20, SP, 64)
    a.ret()


# =============================================================================
# 4. Damped Newton-Raphson Optimizer, JLMS/BC Scores, Group Means, Compaction
# =============================================================================

def emit_solve_newton(a: Arm64Asm, c: Consts) -> None:
    """_solve_newton(x0=th0, x1=th_out, x2=is_exp, x3=max_iter, d0=tol)
    Returns: d0=ll, d1=gnorm, x0=iters, x1=converged. Uses CTX_ACT_*."""
    a.align_code(16)
    a.label("_solve_newton")
    a.stp_x_pre(19, 20, SP, -96)
    a.stp_x(21, 22, SP, 16)
    a.stp_x(23, 24, SP, 32)
    a.stp_x(25, 26, SP, 48)
    a.stp_x(29, 30, SP, 64)
    # Local float spills at [SP, 80]: tol (80), f_val (88)
    a.str_d(0, SP, 80)

    a.mov_r(19, 1)                      # x19 = th_out
    a.mov_r(20, 2)                      # x20 = is_exp
    a.mov_r(21, 3)                      # x21 = max_iter
    a.ldr_x(22, 27, CTX_P)              # x22 = P
    a.add_i(23, 22, 2)                  # x23 = dim = P + 2
    a.add_i(24, 27, CTX_TH_CUR)         # x24 = th

    # Copy th0 -> th and clamp th[P..P+1] to [-4.5, 4.0]
    a.movz(4, 0)
    a.label("_sn_cp0")
    a.cmp_r(4, 23)
    a.b_cond("ge", "_sn_clamp0")
    a.ldr_d_reg(1, 0, 4)
    a.str_d_reg(1, 24, 4)
    a.add_i(4, 4, 1)
    a.b("_sn_cp0")

    a.label("_sn_clamp0")
    a.mov_r(0, 24)
    a.bl("_clamp_theta")

    # Initial FGH evaluation
    a.mov_r(0, 24)
    a.add_i(1, 27, CTX_G_VEC)
    a.add_i(2, 27, CTX_H_MAT_PAGE, shift12=True)
    a.cbnz(20, "_sn_init_exp")
    a.bl("_eval_fgh_hn")
    a.b("_sn_init_done")
    a.label("_sn_init_exp")
    a.bl("_eval_fgh_exp")
    a.label("_sn_init_done")
    a.str_d(0, SP, 88)                  # f_val

    a.mov_r(0, 24)
    a.add_i(1, 27, CTX_G_VEC)
    a.bl("_projected_gnorm")            # d0 = gnorm
    a.fmov_d(14, 0)                     # d14 = gnorm (Note: keep across calls via stack? Let's spill gnorm to CTX_GNORM_HN? No, use SP or save! Let's allocate 16 more bytes on stack!)
    # Wait: d8..d15 are clobbered by _eval_fgh_* and _cholesky_solve! Let's store gnorm in x25 (as bit pattern via fmov_d_to_x)!
    a.fmov_d_to_x(25, 0)                # x25 = gnorm bits (preserved across ALL calls!)
    a.movz(26, 0)                       # x26 = iters = 0 (pack converged in bit 32! low 32 = iters, bit 32 = conv)

    # Outer Newton loop: for it = 0..max_iter-1
    a.label("_sn_loop")
    a.and_r(4, 26, 26)
    a.cmp_r(4, 21)
    a.b_cond("ge", "_sn_finish")

    a.fmov_x_to_d(0, 25)                # gnorm
    a.ldr_d(1, SP, 80)                  # tol
    a.fcmp_d(0, 1)
    a.b_cond("ge", "_sn_try_chol")
    a.movz(5, 1)
    a.lsl_i(5, 5, 32)
    a.orr_r(26, 26, 5)                  # converged = 1
    a.b("_sn_finish")

    # Active-set Projected Newton for box constraints on variance params (P, P+1), then neg_g = -g
    a.label("_sn_try_chol")
    a.add_i(4, 27, CTX_G_VEC)
    a.add_i(5, 27, CTX_H_MAT_PAGE, shift12=True)
    a.ldr_d(2, 28, c.bound_lo)
    a.ldr_d(3, 28, c.bound_hi)
    a.ldr_d(6, 28, c.eps_1e12)
    a.fadd_d(2, 2, 6)                   # d2 = bound_lo + 1e-12
    a.fsub_d(3, 3, 6)                   # d3 = bound_hi - 1e-12
    a.ldr_d(4, 28, c.zero)              # d4 = 0.0
    a.ldr_d(5, 28, c.one)               # d5 = 1.0
    a.lsl_i(8, 23, 3)                   # x8 = dim * 8
    a.mov_r(6, 22)                      # idx = P
    a.label("_sn_act_l")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_ng_init")
    a.ldr_d_reg(0, 24, 6)               # th[idx]
    a.ldr_d_reg(1, 4, 6)                # g[idx]
    a.fcmp_d(0, 2)
    a.b_cond("gt", "_sn_act_hi")
    a.fcmp_d0(1)
    a.b_cond("gt", "_sn_act_do")
    a.b("_sn_act_next")
    a.label("_sn_act_hi")
    a.fcmp_d(0, 3)
    a.b_cond("lt", "_sn_act_next")
    a.fcmp_d0(1)
    a.b_cond("ge", "_sn_act_next")
    a.label("_sn_act_do")
    a.str_d_reg(4, 4, 6)                # g[idx] = 0.0
    a.madd(9, 6, 8, 5)                  # &H[idx, 0]
    a.add_r(10, 5, 6, lsl=3)            # &H[0, idx]
    a.movz(7, 0)                        # k = 0
    a.label("_sn_act_z")
    a.cmp_r(7, 23)
    a.b_cond("ge", "_sn_act_diag")
    a.str_d_reg(4, 9, 7)                # H[idx, k] = 0.0
    a.str_d(4, 10, 0)                   # H[k, idx] = 0.0
    a.add_r(10, 10, 8)
    a.add_i(7, 7, 1)
    a.b("_sn_act_z")
    a.label("_sn_act_diag")
    a.str_d_reg(5, 9, 6)                # H[idx, idx] = 1.0
    a.label("_sn_act_next")
    a.add_i(6, 6, 1)
    a.b("_sn_act_l")

    a.label("_sn_ng_init")
    a.add_i(4, 27, CTX_G_VEC)
    a.add_i(5, 27, CTX_NEG_G)
    a.movz(6, 0)
    a.label("_sn_ng")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_chol_loop_init")
    a.ldr_d_reg(0, 4, 6)
    a.fneg_d(0, 0)
    a.str_d_reg(0, 5, 6)
    a.add_i(6, 6, 1)
    a.b("_sn_ng")

    # Damped Cholesky: up to 13 attempts (mu = 0, 1e-8, 1e-7, ..., 1e3)
    a.label("_sn_chol_loop_init")
    a.sub_i(SP, SP, 32)                 # SP scratch: mu(0), attempt(8), solved(16)
    a.str_x(XZR, SP, 0)                 # mu = 0.0
    a.str_x(XZR, SP, 8)                 # attempt = 0
    a.str_x(XZR, SP, 16)                # solved = 0

    a.label("_sn_chol_try")
    a.ldr_x(4, SP, 8)
    a.cmp_i(4, 13)
    a.b_cond("ge", "_sn_chol_after")
    a.add_i(0, 27, CTX_H_MAT_PAGE, shift12=True)
    a.add_i(1, 27, CTX_NEG_G)
    a.add_i(2, 27, CTX_DELTA)
    a.mov_r(3, 23)
    a.ldr_d(0, SP, 0)                   # mu
    a.bl("_cholesky_solve")
    a.cbnz(0, "_sn_chol_ok")
    a.ldr_x(4, SP, 8)
    a.cbnz(4, "_sn_mu_mul")
    a.ldr_d(0, 28, c.eps_1e8)
    a.b("_sn_mu_st")
    a.label("_sn_mu_mul")
    a.ldr_d(0, SP, 0)
    a.ldr_d(1, 28, c.ten)
    a.fmul_d(0, 0, 1)
    a.label("_sn_mu_st")
    a.str_d(0, SP, 0)
    a.add_i(4, 4, 1)
    a.str_x(4, SP, 8)
    a.b("_sn_chol_try")

    a.label("_sn_chol_ok")
    # Check delta finiteness
    a.add_i(4, 27, CTX_DELTA)
    a.mov_imm64(5, 0x7FF)
    a.movz(6, 0)
    a.label("_sn_chk_dfin")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_chol_set_ok")
    a.ldr_x_reg(7, 4, 6)
    a.lsr_i(7, 7, 52)
    a.and_r(7, 7, 5)
    a.cmp_r(7, 5)
    a.b_cond("eq", "_sn_chol_after")
    a.add_i(6, 6, 1)
    a.b("_sn_chk_dfin")
    a.label("_sn_chol_set_ok")
    a.movz(4, 1)
    a.str_x(4, SP, 16)

    a.label("_sn_chol_after")
    a.ldr_x(4, SP, 16)
    a.add_i(SP, SP, 32)
    a.cbnz(4, "_sn_clip_step")

    # Fallback steepest descent: delta = -g / max(1.0, ||g||_2)
    a.label("_sn_steepest")
    a.add_i(4, 27, CTX_G_VEC)
    a.add_i(5, 27, CTX_DELTA)
    a.ldr_d(0, 28, c.zero)
    a.movz(6, 0)
    a.label("_sn_gn2")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_gn2_done")
    a.ldr_d_reg(1, 4, 6)
    a.fmadd_d(0, 1, 1, 0)
    a.add_i(6, 6, 1)
    a.b("_sn_gn2")
    a.label("_sn_gn2_done")
    a.fsqrt_d(0, 0)
    a.ldr_d(1, 28, c.one)
    a.fcmp_d(0, 1)
    a.fcsel_d(0, 0, 1, "gt")
    a.fdiv_d(0, 1, 0)                   # inv_gn
    a.fneg_d(0, 0)                      # -inv_gn
    a.movz(6, 0)
    a.label("_sn_sd_sc")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_clip_step")
    a.ldr_d_reg(1, 4, 6)
    a.fmul_d(1, 1, 0)
    a.str_d_reg(1, 5, 6)
    a.add_i(6, 6, 1)
    a.b("_sn_sd_sc")

    # Clip max |delta| <= 2.0
    a.label("_sn_clip_step")
    a.add_i(5, 27, CTX_DELTA)
    a.ldr_d(0, 28, c.zero)
    a.movz(6, 0)
    a.label("_sn_mstep")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_mstep_chk")
    a.ldr_d_reg(1, 5, 6)
    a.fabs_d(1, 1)
    a.fcmp_d(1, 0)
    a.fcsel_d(0, 1, 0, "gt")
    a.add_i(6, 6, 1)
    a.b("_sn_mstep")
    a.label("_sn_mstep_chk")
    a.ldr_d(1, 28, c.two)
    a.fcmp_d(0, 1)
    a.b_cond("le", "_sn_slope")
    a.fdiv_d(0, 1, 0)                   # 2.0 / max_step
    a.movz(6, 0)
    a.label("_sn_clip_do")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_slope")
    a.ldr_d_reg(1, 5, 6)
    a.fmul_d(1, 1, 0)
    a.str_d_reg(1, 5, 6)
    a.add_i(6, 6, 1)
    a.b("_sn_clip_do")

    # slope = dot(g, delta)
    a.label("_sn_slope")
    a.add_i(4, 27, CTX_G_VEC)
    a.add_i(5, 27, CTX_DELTA)
    a.ldr_d(0, 28, c.zero)
    a.movz(6, 0)
    a.label("_sn_sl_l")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_sl_chk")
    a.ldr_d_reg(1, 4, 6)
    a.ldr_d_reg(2, 5, 6)
    a.fmadd_d(0, 1, 2, 0)
    a.add_i(6, 6, 1)
    a.b("_sn_sl_l")
    a.label("_sn_sl_chk")
    a.fcmp_d0(0)
    a.b_cond("lt", "_sn_ls_init")
    # Reset delta = -g / max(1, ||g||) and recompute slope
    a.ldr_d(0, 28, c.zero)
    a.movz(6, 0)
    a.label("_sn_sl_gn")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_sl_gn_done")
    a.ldr_d_reg(1, 4, 6)
    a.fmadd_d(0, 1, 1, 0)
    a.add_i(6, 6, 1)
    a.b("_sn_sl_gn")
    a.label("_sn_sl_gn_done")
    a.fsqrt_d(2, 0)
    a.ldr_d(1, 28, c.one)
    a.fcmp_d(2, 1)
    a.fcsel_d(2, 2, 1, "gt")
    a.fdiv_d(2, 1, 2)
    a.fneg_d(2, 2)                      # -inv_gn
    a.ldr_d(0, 28, c.zero)              # new slope
    a.movz(6, 0)
    a.label("_sn_sl_set")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_ls_init")
    a.ldr_d_reg(1, 4, 6)
    a.fmul_d(3, 1, 2)
    a.str_d_reg(3, 5, 6)
    a.fmadd_d(0, 1, 3, 0)
    a.add_i(6, 6, 1)
    a.b("_sn_sl_set")

    # Armijo backtracking line search (16 tries)
    # Stack frame -32: [0]=slope, [8]=alpha, [16]=f_tol, [24]=ls_idx
    a.label("_sn_ls_init")
    a.sub_i(SP, SP, 32)
    a.str_d(0, SP, 0)                   # slope
    a.ldr_d(1, 28, c.one)
    a.str_d(1, SP, 8)                   # alpha = 1.0
    # f_tol = 1e-12 * (1.0 + |f_val|)
    a.ldr_d(2, SP, 32 + 88)             # f_val
    a.fabs_d(2, 2)
    a.fadd_d(2, 2, 1)
    a.ldr_d(3, 28, c.eps_1e12)
    a.fmul_d(2, 2, 3)
    a.str_d(2, SP, 16)                  # f_tol
    a.str_x(XZR, SP, 24)                # ls = 0

    a.label("_sn_ls_loop")
    a.ldr_x(4, SP, 24)
    a.cmp_i(4, 16)
    a.b_cond("ge", "_sn_ls_reject")
    # cand = clamp(th + alpha * delta)
    a.ldr_d(0, SP, 8)                   # alpha
    a.add_i(5, 27, CTX_DELTA)
    a.add_i(6, 27, CTX_CAND)
    a.movz(7, 0)
    a.label("_sn_ls_cand")
    a.cmp_r(7, 23)
    a.b_cond("ge", "_sn_ls_eval")
    a.ldr_d_reg(1, 24, 7)
    a.ldr_d_reg(2, 5, 7)
    a.fmadd_d(1, 0, 2, 1)
    a.str_d_reg(1, 6, 7)
    a.add_i(7, 7, 1)
    a.b("_sn_ls_cand")

    a.label("_sn_ls_eval")
    a.add_i(0, 27, CTX_CAND)
    a.bl("_clamp_theta")
    a.add_i(0, 27, CTX_CAND)
    a.cbnz(20, "_sn_ls_exp")
    a.bl("_eval_nll_hn")
    a.b("_sn_ls_chk")
    a.label("_sn_ls_exp")
    a.bl("_eval_nll_exp")

    a.label("_sn_ls_chk")
    # Check finite(f_cand) and f_cand <= f_val + 1e-4 * alpha * slope + f_tol
    a.fmov_d_to_x(4, 0)
    a.lsr_i(4, 4, 52)
    a.mov_imm64(5, 0x7FF)
    a.and_r(4, 4, 5)
    a.cmp_r(4, 5)
    a.b_cond("eq", "_sn_ls_half")
    a.ldr_d(1, SP, 32 + 88)             # f_val
    a.ldr_d(2, SP, 8)                   # alpha
    a.ldr_d(3, SP, 0)                   # slope
    a.ldr_d(4, 28, c.eps_1e4)
    a.fmul_d(2, 2, 3)
    a.fmadd_d(1, 4, 2, 1)
    a.ldr_d(5, SP, 16)                  # f_tol
    a.fadd_d(1, 1, 5)
    a.fcmp_d(0, 1)
    a.b_cond("le", "_sn_ls_accept")

    a.label("_sn_ls_half")
    a.ldr_d(0, SP, 8)
    a.ldr_d(1, 28, c.half)
    a.fmul_d(0, 0, 1)
    a.str_d(0, SP, 8)
    a.ldr_x(4, SP, 24)
    a.add_i(4, 4, 1)
    a.str_x(4, SP, 24)
    a.b("_sn_ls_loop")

    a.label("_sn_ls_accept")
    a.add_i(SP, SP, 32)
    # Copy cand -> th_best
    a.add_i(4, 27, CTX_CAND)
    a.add_i(5, 27, CTX_TH_BEST)
    a.movz(6, 0)
    a.label("_sn_cp_acc")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_update")
    a.ldr_d_reg(0, 4, 6)
    a.str_d_reg(0, 5, 6)
    a.add_i(6, 6, 1)
    a.b("_sn_cp_acc")

    a.label("_sn_ls_reject")
    # Check amax < 1e-12 || gnorm < 1e-5
    a.ldr_d(0, SP, 8)                   # alpha
    a.add_i(SP, SP, 32)
    a.add_i(5, 27, CTX_DELTA)
    a.ldr_d(1, 28, c.zero)
    a.movz(6, 0)
    a.label("_sn_amax")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_amax_chk")
    a.ldr_d_reg(2, 5, 6)
    a.fmul_d(2, 2, 0)
    a.fabs_d(2, 2)
    a.fcmp_d(2, 1)
    a.fcsel_d(1, 2, 1, "gt")
    a.add_i(6, 6, 1)
    a.b("_sn_amax")
    a.label("_sn_amax_chk")
    a.ldr_d(2, 28, c.eps_1e12)
    a.fcmp_d(1, 2)
    a.b_cond("lt", "_sn_rej_stop")
    a.fmov_x_to_d(0, 25)
    a.ldr_d(2, 28, c.eps_1e5)
    a.fcmp_d(0, 2)
    a.b_cond("lt", "_sn_rej_stop")

    # Small gradient step fallback: cand = clamp(th - 1e-6 * g / max(1, ||g||))
    a.add_i(4, 27, CTX_G_VEC)
    a.ldr_d(0, 28, c.zero)
    a.movz(6, 0)
    a.label("_sn_fb_gn")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_fb_do")
    a.ldr_d_reg(1, 4, 6)
    a.fmadd_d(0, 1, 1, 0)
    a.add_i(6, 6, 1)
    a.b("_sn_fb_gn")
    a.label("_sn_fb_do")
    a.fsqrt_d(0, 0)
    a.ldr_d(1, 28, c.one)
    a.fcmp_d(0, 1)
    a.fcsel_d(0, 0, 1, "gt")
    a.ldr_d(2, 28, c.eps_1e6)
    a.fdiv_d(0, 2, 0)
    a.add_i(5, 27, CTX_CAND)
    a.movz(6, 0)
    a.label("_sn_fb_c")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_fb_eval")
    a.ldr_d_reg(1, 24, 6)
    a.ldr_d_reg(2, 4, 6)
    a.fmsub_d(1, 0, 2, 1)
    a.str_d_reg(1, 5, 6)
    a.add_i(6, 6, 1)
    a.b("_sn_fb_c")
    a.label("_sn_fb_eval")
    a.add_i(0, 27, CTX_CAND)
    a.bl("_clamp_theta")
    a.add_i(0, 27, CTX_CAND)
    a.cbnz(20, "_sn_fb_exp")
    a.bl("_eval_nll_hn")
    a.b("_sn_fb_chk")
    a.label("_sn_fb_exp")
    a.bl("_eval_nll_exp")
    a.label("_sn_fb_chk")
    a.fmov_d_to_x(4, 0)
    a.lsr_i(4, 4, 52)
    a.mov_imm64(5, 0x7FF)
    a.and_r(4, 4, 5)
    a.cmp_r(4, 5)
    a.b_cond("eq", "_sn_rej_stop")
    a.ldr_d(1, SP, 88)
    a.fcmp_d(0, 1)
    a.b_cond("ge", "_sn_rej_stop")
    a.add_i(4, 27, CTX_CAND)
    a.add_i(5, 27, CTX_TH_BEST)
    a.movz(6, 0)
    a.label("_sn_fb_cp")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_update")
    a.ldr_d_reg(0, 4, 6)
    a.str_d_reg(0, 5, 6)
    a.add_i(6, 6, 1)
    a.b("_sn_fb_cp")

    a.label("_sn_rej_stop")
    a.fmov_x_to_d(0, 25)
    a.ldr_d(1, 28, c.eps_1e4)
    a.fcmp_d(0, 1)
    a.b_cond("ge", "_sn_finish")
    a.movz(5, 1)
    a.lsl_i(5, 5, 32)
    a.orr_r(26, 26, 5)
    a.b("_sn_finish")

    # Update th = th_best, compute step_diff, re-evaluate FGH
    a.label("_sn_update")
    a.add_i(4, 27, CTX_TH_BEST)
    a.ldr_d(0, 28, c.zero)              # step_diff
    a.movz(6, 0)
    a.label("_sn_upd_l")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_upd_eval")
    a.ldr_d_reg(1, 4, 6)
    a.ldr_d_reg(2, 24, 6)
    a.fsub_d(2, 1, 2)
    a.fabs_d(2, 2)
    a.fcmp_d(2, 0)
    a.fcsel_d(0, 2, 0, "gt")
    a.str_d_reg(1, 24, 6)
    a.add_i(6, 6, 1)
    a.b("_sn_upd_l")

    a.label("_sn_upd_eval")
    a.sub_i(SP, SP, 16)
    a.str_d(0, SP, 0)                   # save step_diff
    a.mov_r(0, 24)
    a.add_i(1, 27, CTX_G_VEC)
    a.add_i(2, 27, CTX_H_MAT_PAGE, shift12=True)
    a.cbnz(20, "_sn_upd_exp")
    a.bl("_eval_fgh_hn")
    a.b("_sn_upd_fgh_done")
    a.label("_sn_upd_exp")
    a.bl("_eval_fgh_exp")
    a.label("_sn_upd_fgh_done")
    a.str_d(0, SP, 16 + 88)             # f_val

    a.mov_r(0, 24)
    a.add_i(1, 27, CTX_G_VEC)
    a.bl("_projected_gnorm")
    a.fmov_d_to_x(25, 0)                # gnorm
    a.add_i(26, 26, 1)                  # iters++
    a.ldr_d(2, SP, 0)                   # d2 = step_diff
    a.add_i(SP, SP, 16)

    # Converged if gnorm < tol || (step_diff < 1e-10 && gnorm < 1e-5)
    a.ldr_d(1, SP, 80)                  # tol
    a.fcmp_d(0, 1)
    a.b_cond("lt", "_sn_conv_yes")
    a.ldr_d(3, 28, c.eps_1e10)
    a.fcmp_d(2, 3)
    a.b_cond("ge", "_sn_loop")
    a.ldr_d(3, 28, c.eps_1e5)
    a.fcmp_d(0, 3)
    a.b_cond("ge", "_sn_loop")

    a.label("_sn_conv_yes")
    a.movz(5, 1)
    a.lsl_i(5, 5, 32)
    a.orr_r(26, 26, 5)

    a.label("_sn_finish")
    # Copy th -> th_out
    a.movz(6, 0)
    a.label("_sn_out_cp")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_sn_ret")
    a.ldr_d_reg(0, 24, 6)
    a.str_d_reg(0, 19, 6)
    a.add_i(6, 6, 1)
    a.b("_sn_out_cp")

    a.label("_sn_ret")
    a.ldr_d(0, SP, 88)
    a.fneg_d(0, 0)                      # d0 = ll = -f_val
    a.fmov_x_to_d(1, 25)                # d1 = gnorm
    a.mov_r(0, 26, is64=False)          # x0 = iters (low 32)
    a.lsr_i(1, 26, 32)                  # x1 = converged
    a.ldp_x(29, 30, SP, 64)
    a.ldp_x(25, 26, SP, 48)
    a.ldp_x(23, 24, SP, 32)
    a.ldp_x(21, 22, SP, 16)
    a.ldp_x_post(19, 20, SP, 96)
    a.ret()


def emit_clamp_and_gnorm(a: Arm64Asm, c: Consts) -> None:
    """_clamp_theta(x0=th) and _projected_gnorm(x0=th, x1=g) -> d0."""
    a.align_code(16)
    a.label("_clamp_theta")
    a.ldr_x(4, 27, CTX_P)
    a.add_r(5, 0, 4, lsl=3)
    a.ldr_d(2, 28, c.bound_lo)
    a.ldr_d(3, 28, c.bound_hi)
    for off in (0, 8):
        a.ldr_d(0, 5, off)
        a.fcmp_d(0, 2)
        a.fcsel_d(0, 2, 0, "lt")
        a.fcmp_d(0, 3)
        a.fcsel_d(0, 3, 0, "gt")
        a.str_d(0, 5, off)
    a.ret()

    a.align_code(16)
    a.label("_projected_gnorm")
    a.ldr_x(4, 27, CTX_P)
    a.add_i(5, 4, 2)
    a.ldr_d(0, 28, c.zero)              # mx = 0.0
    a.ldr_d(4, 28, c.bound_lo)
    a.ldr_d(5, 28, c.bound_hi)
    a.ldr_d(6, 28, c.eps_1e12)
    a.fadd_d(4, 4, 6)                   # bound_lo + 1e-12
    a.fsub_d(5, 5, 6)                   # bound_hi - 1e-12
    a.ldr_d(7, 28, c.zero)
    a.movz(6, 0)
    a.label("_pg_loop")
    a.cmp_r(6, 5)
    a.b_cond("ge", "_pg_done")
    a.ldr_d_reg(1, 1, 6)                # gj
    a.cmp_r(6, 4)
    a.b_cond("lt", "_pg_abs")
    a.ldr_d_reg(2, 0, 6)                # th[j]
    a.fcmp_d(2, 4)
    a.b_cond("gt", "_pg_chk_hi")
    a.fcmp_d0(1)
    a.fcsel_d(1, 7, 1, "gt")
    a.b("_pg_abs")
    a.label("_pg_chk_hi")
    a.fcmp_d(2, 5)
    a.b_cond("lt", "_pg_abs")
    a.fcmp_d0(1)
    a.fcsel_d(1, 7, 1, "lt")
    a.label("_pg_abs")
    a.fabs_d(1, 1)
    a.fcmp_d(1, 0)
    a.fcsel_d(0, 1, 0, "gt")
    a.add_i(6, 6, 1)
    a.b("_pg_loop")
    a.label("_pg_done")
    a.ret()


def emit_compute_scores(a: Arm64Asm, c: Consts) -> None:
    """_compute_scores_hn / _compute_scores_exp(x0=th, x1=jlms, x2=bc). Uses CTX_ACT_*."""
    for is_exp, name in ((0, "_compute_scores_hn"), (1, "_compute_scores_exp")):
        a.align_code(16)
        a.label(name)
        a.stp_x_pre(19, 20, SP, -48)
        a.stp_x(21, 22, SP, 16)
        a.stp_x(29, 30, SP, 32)
        a.mov_r(19, 0)                  # th
        a.mov_r(20, 1)                  # jlms
        a.mov_r(21, 2)                  # bc
        a.ldr_x(22, 27, CTX_P)

        # compute_resid
        a.ldr_x(0, 27, CTX_ACT_Y)
        a.ldr_x(1, 27, CTX_ACT_X)
        a.mov_r(2, 19)
        a.ldr_x(3, 27, CTX_EPS)
        a.ldr_x(4, 27, CTX_ACT_NPAD)
        a.mov_r(5, 22)
        a.bl("_compute_resid")

        a.add_r(6, 19, 22, lsl=3)
        a.ldr_q(0, 6, 0)
        a.bl("_exp_2d")
        if is_exp == 0:
            # v0 = [sig, lam]
            a.dup_2d(16, 0, 0)          # sig
            a.dup_2d(17, 0, 1)          # lam
            a.ldr_q(1, 28, c.one)
            a.fmul_2d(2, 17, 17)        # lam^2
            a.fadd_2d(2, 2, 1)          # 1 + lam^2
            a.fsqrt_2d(2, 2)
            a.fdiv_2d(3, 16, 2)         # sv
            a.fmul_2d(4, 17, 3)         # su
            a.fmul_2d(5, 4, 4)          # su^2
            a.fmul_2d(6, 16, 16)        # sig^2
            a.fdiv_2d(18, 5, 6)         # v18 = ratio = su^2/sig^2
            a.fmul_2d(19, 4, 3)
            a.fdiv_2d(19, 19, 16)       # v19 = sig_star
            a.fdiv_2d(20, 1, 19)        # v20 = inv_ss
            a.ldr_q(2, 28, c.half)
            a.fmul_2d(21, 19, 19)
            a.fmul_2d(21, 21, 2)        # v21 = 0.5*sig_star^2
        else:
            # v0 = [sv, su]
            a.dup_2d(19, 0, 0)          # v19 = sv (= sig_star)
            a.dup_2d(17, 0, 1)          # su
            a.ldr_q(1, 28, c.one)
            a.fdiv_2d(20, 1, 19)        # v20 = inv_sv
            a.fmul_2d(18, 19, 19)
            a.fdiv_2d(18, 18, 17)       # v18 = shift = sv^2 / su
            a.ldr_q(2, 28, c.half)
            a.fmul_2d(21, 19, 19)
            a.fmul_2d(21, 21, 2)        # v21 = 0.5*sv^2

        a.ldr_x(0, 27, CTX_EPS)
        a.mov_r(1, 20)                  # jlms ptr
        a.mov_r(2, 21)                  # bc ptr
        a.ldr_x(3, 27, CTX_ACT_N)       # N (exact count so we never overflow N-sized output!)
        a.movz(4, 0)                    # i = 0

        a.label(f"{name}_loop")
        a.cmp_r(4, 3)
        a.b_cond("ge", f"{name}_done")
        a.ldr_q_post(22, 0, 16)         # eps[i..i+1]
        if is_exp == 0:
            a.fmul_2d(22, 22, 18)       # v22 = mu_s = eps * ratio
        else:
            a.fsub_2d(22, 22, 18)       # v22 = mu_s = eps - shift
        a.fmul_2d(23, 22, 20)           # v23 = r = mu_s * inv_ss
        a.mov_v(0, 23)
        a.bl("_log_Phi_mills_2d")       # v0 = lp(r), v1 = h(r)
        a.mov_v(24, 0)                  # v24 = lp(r)
        a.fadd_2d(25, 1, 23)            # h + r
        a.fmul_2d(25, 25, 19)           # v25 = jlms

        a.fsub_2d(0, 23, 19)            # r - sig_star
        a.bl("_log_Phi_only_2d")        # v0 = lp(r - sig_star)
        a.fsub_2d(0, 0, 24)
        a.fsub_2d(0, 0, 22)
        a.fadd_2d(0, 0, 21)
        a.bl("_exp_2d")                 # v0 = bc

        # Store 2 lanes if i+2 <= N, else store 1 scalar double!
        a.add_i(5, 4, 2)
        a.cmp_r(5, 3)
        a.b_cond("gt", f"{name}_last1")
        a.str_q_post(25, 1, 16)
        a.str_q_post(0, 2, 16)
        a.add_i(4, 4, 2)
        a.b(f"{name}_loop")

        a.label(f"{name}_last1")
        a.str_d(25, 1, 0)
        a.str_d(0, 2, 0)

        a.label(f"{name}_done")
        a.ldp_x(29, 30, SP, 32)
        a.ldp_x(21, 22, SP, 16)
        a.ldp_x_post(19, 20, SP, 48)
        a.ret()


def emit_weighted_group_means(a: Arm64Asm, c: Consts) -> None:
    """_weighted_group_means(x0=vals, x1=own, x2=w, x3=N) -> d0=all, d1=np, d2=fp, d3=gov."""
    a.align_code(16)
    a.label("_weighted_group_means")
    # d8..d15: sw_all(0), sv_all(1), sw0(2), sv0(3), sw1(4), sv1(5), sw2(6), sv2(7)
    # Wait: use d0..d7 directly (leaf function!)
    for r in range(8):
        a.ldr_d(r, 28, c.zero)
    a.movz(4, 0)
    a.label("_wgm_loop")
    a.cmp_r(4, 3)
    a.b_cond("ge", "_wgm_fin")
    a.ldr_d_reg(8, 2, 4)                # wi
    a.ldr_d_reg(9, 0, 4)                # vi
    a.ldr_w_reg(5, 1, 4)                # g in {0,1,2}
    a.fadd_d(0, 0, 8)
    a.fmadd_d(1, 8, 9, 1)
    a.cbnz(5, "_wgm_g1")
    a.fadd_d(2, 2, 8)
    a.fmadd_d(3, 8, 9, 3)
    a.b("_wgm_next")
    a.label("_wgm_g1")
    a.cmp_i(5, 1)
    a.b_cond("ne", "_wgm_g2")
    a.fadd_d(4, 4, 8)
    a.fmadd_d(5, 8, 9, 5)
    a.b("_wgm_next")
    a.label("_wgm_g2")
    a.fadd_d(6, 6, 8)
    a.fmadd_d(7, 8, 9, 7)
    a.label("_wgm_next")
    a.add_i(4, 4, 1)
    a.b("_wgm_loop")

    a.label("_wgm_fin")
    a.ldr_d(10, 28, c.one)
    a.fcmp_d(0, 10)
    a.fcsel_d(0, 0, 10, "gt")
    a.fdiv_d(0, 1, 0)                   # d0 = all

    a.fcmp_d0(2)
    a.b_cond("le", "_wgm_np_fb")
    a.fdiv_d(1, 3, 2)
    a.b("_wgm_fp")
    a.label("_wgm_np_fb")
    a.fmov_d(1, 0)

    a.label("_wgm_fp")
    a.fcmp_d0(4)
    a.b_cond("le", "_wgm_fp_fb")
    a.fdiv_d(2, 5, 4)
    a.b("_wgm_gov")
    a.label("_wgm_fp_fb")
    a.fmov_d(2, 0)

    a.label("_wgm_gov")
    a.fcmp_d0(6)
    a.b_cond("le", "_wgm_gov_fb")
    a.fdiv_d(3, 7, 6)
    a.ret()
    a.label("_wgm_gov_fb")
    a.fmov_d(3, 0)
    a.ret()


def emit_compact_active(a: Arm64Asm) -> None:
    """_compact_active(): copies rows with w_boot[i] > 0 from y_pad/X_pad/w_boot/own_raw
    into y_act/X_act/w_act/own_act (padded to N_act_pad multiple of 4 with 0.0) and sets CTX_ACT_*."""
    a.align_code(16)
    a.label("_compact_active")
    a.stp_x_pre(19, 20, SP, -48)
    a.stp_x(21, 22, SP, 16)
    a.stp_x(23, 24, SP, 32)

    a.ldr_x(19, 27, CTX_N)              # N
    a.ldr_x(20, 27, CTX_P)              # P
    a.ldr_x(21, 27, CTX_NPAD)           # N_pad_full
    a.ldr_x(0, 27, CTX_W_BOOT)          # w_boot
    a.ldr_x(1, 27, CTX_Y_PAD)           # y_pad
    a.ldr_x(2, 27, CTX_OWN_RAW)         # own_raw
    a.ldr_x(3, 27, CTX_W_ACT)           # w_act
    a.ldr_x(4, 27, CTX_Y_ACT)           # y_act
    a.ldr_x(5, 27, CTX_OWN_ACT)         # own_act

    # Pass 1: count & compact w_act, y_act, own_act, and record act_idx[k] = i in CTX_WXJ!
    a.ldr_x(24, 27, CTX_WXJ)            # x24 = act_idx (uint32*, free scratch during compaction!)
    a.movz(6, 0)                        # i = 0
    a.movz(22, 0)                       # n_act = 0
    a.label("_ca_p1")
    a.cmp_r(6, 19)
    a.b_cond("ge", "_ca_pad1")
    a.ldr_d_reg(0, 0, 6)
    a.fcmp_d0(0)
    a.b_cond("le", "_ca_p1_next")
    a.str_d_reg(0, 3, 22)
    a.ldr_d_reg(1, 1, 6)
    a.str_d_reg(1, 4, 22)
    a.ldr_w_reg(7, 2, 6)
    a.str_w_reg(7, 5, 22)
    a.str_w_reg(6, 24, 22)              # act_idx[n_act] = i
    a.add_i(22, 22, 1)
    a.label("_ca_p1_next")
    a.add_i(6, 6, 1)
    a.b("_ca_p1")

    # Compute N_act_pad = (n_act + 3) & ~3, zero pad w_act and y_act
    a.label("_ca_pad1")
    a.add_i(23, 22, 3)
    a.mov_imm64(7, ~3)
    a.and_r(23, 23, 7)                  # x23 = N_act_pad
    a.mov_r(6, 22)
    a.label("_ca_z1")
    a.cmp_r(6, 23)
    a.b_cond("ge", "_ca_x")
    a.add_r(8, 3, 6, lsl=3)
    a.str_x(XZR, 8, 0)
    a.add_r(8, 4, 6, lsl=3)
    a.str_x(XZR, 8, 0)
    a.add_i(6, 6, 1)
    a.b("_ca_z1")

    # Pass 2: branchless indexed gather of X_pad -> X_act (2x unrolled, ZERO branches!)
    a.label("_ca_x")
    a.ldr_x(1, 27, CTX_X_PAD)           # src col ptr
    a.ldr_x(2, 27, CTX_X_ACT)           # dst col ptr
    a.lsl_i(9, 21, 3)                   # src col stride
    a.lsl_i(10, 23, 3)                  # dst col stride
    a.movz(11, 0)                       # j = 0
    a.label("_ca_xj")
    a.cmp_r(11, 20)
    a.b_cond("ge", "_ca_set")
    a.movz(6, 0)                        # k = 0
    a.mov_r(12, 2)                      # dst write ptr
    a.sub_i(14, 22, 1)                  # n_act - 1
    a.cmp_r(6, 14)
    a.b_cond("ge", "_ca_xi1")
    a.label("_ca_xi2")
    a.ldr_w_reg(7, 24, 6)
    a.add_i(15, 6, 1)
    a.ldr_w_reg(8, 24, 15)
    a.ldr_d_reg(0, 1, 7)
    a.ldr_d_reg(1, 1, 8)
    a.str_d_post(0, 12, 8)
    a.str_d_post(1, 12, 8)
    a.add_i(6, 6, 2)
    a.cmp_r(6, 14)
    a.b_cond("lt", "_ca_xi2")
    a.label("_ca_xi1")
    a.cmp_r(6, 22)
    a.b_cond("ge", "_ca_xpad")
    a.ldr_w_reg(7, 24, 6)
    a.ldr_d_reg(0, 1, 7)
    a.str_d_post(0, 12, 8)
    a.label("_ca_xpad")
    a.add_r(13, 2, 10)                  # end of dst col
    a.label("_ca_xz")
    a.cmp_r(12, 13)
    a.b_cond("ge", "_ca_xnext")
    a.str_x_post(XZR, 12, 8)
    a.b("_ca_xz")
    a.label("_ca_xnext")
    a.add_r(1, 1, 9)
    a.add_r(2, 2, 10)
    a.add_i(11, 11, 1)
    a.b("_ca_xj")

    a.label("_ca_set")
    a.str_x(4, 27, CTX_ACT_Y)
    a.ldr_x(2, 27, CTX_X_ACT)
    a.str_x(2, 27, CTX_ACT_X)
    a.str_x(3, 27, CTX_ACT_W)
    a.str_x(22, 27, CTX_ACT_N)
    a.str_x(23, 27, CTX_ACT_NPAD)

    a.ldp_x(23, 24, SP, 32)
    a.ldp_x(21, 22, SP, 16)
    a.ldp_x_post(19, 20, SP, 48)
    a.ret()


# =============================================================================
# 5. Syscall I/O Helpers, Math Probe Mode, and _main Orchestrator
# =============================================================================

def emit_io_helpers(a: Arm64Asm) -> None:
    """_exit(x0=code), _read_all(x0=fd, x1=buf, x2=len)->x0(1/0), _write_all(x0=fd, x1=buf, x2=len)->x0(1/0)."""
    a.align_code(16)
    a.label("_exit")
    a.movz(16, SYS_EXIT)
    a.svc(0x80)

    a.align_code(16)
    a.label("_read_all")
    a.mov_r(9, 0)   # fd
    a.mov_r(10, 1)  # ptr
    a.mov_r(11, 2)  # rem
    a.label("_ra_l")
    a.cbz(11, "_ra_ok")
    a.mov_r(0, 9)
    a.mov_r(1, 10)
    a.mov_r(2, 11)
    a.movz(16, SYS_READ)
    a.svc(0x80)
    a.b_cond("cc", "_ra_got")
    a.cmp_i(0, 4)   # EINTR
    a.b_cond("eq", "_ra_l")
    a.movz(0, 0)
    a.ret()
    a.label("_ra_got")
    a.cbz(0, "_ra_fail")
    a.add_r(10, 10, 0)
    a.sub_r(11, 11, 0)
    a.b("_ra_l")
    a.label("_ra_fail")
    a.movz(0, 0)
    a.ret()
    a.label("_ra_ok")
    a.movz(0, 1)
    a.ret()

    a.align_code(16)
    a.label("_write_all")
    a.mov_r(9, 0)
    a.mov_r(10, 1)
    a.mov_r(11, 2)
    a.label("_wa_l")
    a.cbz(11, "_wa_ok")
    a.mov_r(0, 9)
    a.mov_r(1, 10)
    a.mov_r(2, 11)
    a.movz(16, SYS_WRITE)
    a.svc(0x80)
    a.b_cond("cc", "_wa_sent")
    a.cmp_i(0, 4)   # EINTR
    a.b_cond("eq", "_wa_l")
    a.movz(0, 0)
    a.ret()
    a.label("_wa_sent")
    a.cbz(0, "_wa_fail")
    a.add_r(10, 10, 0)
    a.sub_r(11, 11, 0)
    a.b("_wa_l")
    a.label("_wa_fail")
    a.movz(0, 0)
    a.ret()
    a.label("_wa_ok")
    a.movz(0, 1)
    a.ret()

    # _open_out_checked(x0=out_path, x1=&st_in, x2=&st_out, x3=in_fd) -> x0=out_fd, x1=err (0=ok)
    # Opens output WITHOUT O_TRUNC while in_fd is still open, verifies (st_dev, st_ino) != alias, closes in_fd.
    a.align_code(16)
    a.label("_open_out_checked")
    a.stp_x_pre(19, 20, SP, -32)
    a.stp_x(21, 22, SP, 16)
    a.mov_r(19, 1)                      # &st_in
    a.mov_r(20, 2)                      # &st_out
    a.mov_r(21, 3)                      # in_fd

    a.movz(1, O_WRONLY_CREAT)
    a.movz(2, MODE_0644)
    a.movz(16, SYS_OPEN)
    a.svc(0x80)
    a.b_cond("cs", "_ooc_e8")
    a.mov_r(22, 0)                      # out_fd

    a.mov_r(0, 22)
    a.mov_r(1, 20)
    a.movz(16, SYS_FSTAT64)
    a.svc(0x80)
    a.b_cond("cs", "_ooc_e8")

    a.ldr_w(4, 19, STAT_DEV_OFF)
    a.ldr_w(5, 20, STAT_DEV_OFF)
    a.cmp_r(4, 5)
    a.b_cond("ne", "_ooc_no_alias")
    a.ldr_x(4, 19, STAT_INO_OFF)
    a.ldr_x(5, 20, STAT_INO_OFF)
    a.cmp_r(4, 5)
    a.b_cond("eq", "_ooc_e9")

    a.label("_ooc_no_alias")
    a.mov_r(0, 21)
    a.movz(16, SYS_CLOSE)
    a.svc(0x80)
    a.b_cond("cs", "_ooc_e2")
    a.mov_r(0, 22)
    a.movz(1, 0)
    a.b("_ooc_ret")

    a.label("_ooc_e2")
    a.movz(1, 2)
    a.b("_ooc_ret")
    a.label("_ooc_e8")
    a.movz(1, 8)
    a.b("_ooc_ret")
    a.label("_ooc_e9")
    a.movz(1, 9)
    a.label("_ooc_ret")
    a.ldp_x(21, 22, SP, 16)
    a.ldp_x_post(19, 20, SP, 32)
    a.ret()


def emit_math_probe(a: Arm64Asm) -> None:
    """_run_math_probe: handles flags == 1.
    Entry state: x19=in_buf, x20=in_size, SP+0=st_in, SP+144=st_out, SP+296=out_path, SP+304=in_fd.
    Validates ALL inputs BEFORE opening output file!"""
    a.align_code(16)
    a.label("_run_math_probe")
    # Load N from header offset 16
    a.ldr_w(22, 19, 16)                 # x22 = N
    a.cmp_i(22, 1)
    a.b_cond("lt", "_mp_e4")
    a.mov_imm64(4, 100000)
    a.cmp_r(22, 4)
    a.b_cond("gt", "_mp_e4")

    # expected = 96 + 32 * N
    a.lsl_i(4, 22, 5)
    a.add_i(4, 4, 96)
    a.cmp_r(20, 4)
    a.b_cond("ne", "_mp_e5")

    # Validate all 4*N doubles finite, and first N doubles (x_ln) > 0.0
    a.add_i(5, 19, 96)
    a.lsl_i(6, 22, 2)                   # 4 * N
    a.mov_imm64(7, 0x7FF)
    a.movz(8, 0)
    a.label("_mp_fin_in")
    a.cmp_r(8, 6)
    a.b_cond("ge", "_mp_pos_ln")
    a.ldr_x_reg(9, 5, 8)
    a.lsr_i(9, 9, 52)
    a.and_r(9, 9, 7)
    a.cmp_r(9, 7)
    a.b_cond("eq", "_mp_e7")
    a.add_i(8, 8, 1)
    a.b("_mp_fin_in")

    a.label("_mp_pos_ln")
    a.movz(8, 0)
    a.label("_mp_pos_l")
    a.cmp_r(8, 22)
    a.b_cond("ge", "_mp_open_out")
    a.ldr_d_reg(0, 5, 8)
    a.fcmp_d0(0)
    a.b_cond("le", "_mp_e7")
    a.add_i(8, 8, 1)
    a.b("_mp_pos_l")

    # Open output ONLY AFTER all input validation succeeds (TOCTOU-free alias check)
    a.label("_mp_open_out")
    a.ldr_x(0, SP, 296)
    a.mov_sp(1, SP)
    a.add_i(2, SP, 144)
    a.ldr_x(3, SP, 304)
    a.bl("_open_out_checked")
    a.cbz(1, "_mp_open_ok")
    a.mov_r(0, 1)
    a.b("_exit")
    a.label("_mp_open_ok")
    a.mov_r(21, 0)                      # x21 = out_fd

    # Allocate output buffer: 32 + 32 * N bytes
    a.label("_mp_alloc")
    a.lsl_i(23, 22, 5)
    a.add_i(23, 23, 32)                 # x23 = out_bytes
    a.movz(0, 0)
    a.mov_r(1, 23)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIV_ANON)
    a.mov_imm64(4, -1)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc(0x80)
    a.b_cond("cs", "_mp_e10")
    a.mov_r(24, 0)                      # x24 = out_buf

    # Start timer
    a.mrs_cntfrq(25)
    a.isb()
    a.mrs_cntvct(26)

    # Compute 4 arrays using exact vector _ln_2d, _exp_2d, _log_Phi_only_2d, _log_Phi_mills_2d!
    a.add_i(0, 19, 96)                  # x_ln
    a.add_i(1, 24, 32)                  # y_ln
    a.lsl_i(2, 22, 3)                   # N * 8 (stride between arrays)
    a.movz(3, 0)                        # i = 0
    a.label("_mp_comp")
    a.cmp_r(3, 22)
    a.b_cond("ge", "_mp_stop")

    # Lane 0 = i; lane 1 = min(i+1, N-1) (safe duplicate for odd tail!)
    a.add_i(4, 3, 1)
    a.cmp_r(4, 22)
    a.csel(4, 3, 4, "ge")               # x4 = idx1

    # 1) _ln_2d
    a.ldr_d_reg(0, 0, 3)
    a.ldr_d_reg(1, 0, 4)
    a.ins_d(0, 1, 1, 0)
    a.bl("_ln_2d")
    a.str_d_reg(0, 1, 3)
    a.ins_d(1, 0, 0, 1)
    a.str_d_reg(1, 1, 4)

    # 2) _exp_2d
    a.add_r(5, 0, 2)
    a.add_r(6, 1, 2)
    a.ldr_d_reg(0, 5, 3)
    a.ldr_d_reg(1, 5, 4)
    a.ins_d(0, 1, 1, 0)
    a.bl("_exp_2d")
    a.str_d_reg(0, 6, 3)
    a.ins_d(1, 0, 0, 1)
    a.str_d_reg(1, 6, 4)

    # 3) _log_Phi_only_2d
    a.add_r(5, 5, 2)
    a.add_r(6, 6, 2)
    a.ldr_d_reg(0, 5, 3)
    a.ldr_d_reg(1, 5, 4)
    a.ins_d(0, 1, 1, 0)
    a.bl("_log_Phi_only_2d")
    a.str_d_reg(0, 6, 3)
    a.ins_d(1, 0, 0, 1)
    a.str_d_reg(1, 6, 4)

    # 4) _log_Phi_mills_2d -> mills in v1!
    a.add_r(5, 5, 2)
    a.add_r(6, 6, 2)
    a.ldr_d_reg(0, 5, 3)
    a.ldr_d_reg(1, 5, 4)
    a.ins_d(0, 1, 1, 0)
    a.bl("_log_Phi_mills_2d")
    a.str_d_reg(1, 6, 3)
    a.ins_d(0, 0, 1, 1)
    a.str_d_reg(0, 6, 4)

    a.add_i(3, 3, 2)
    a.b("_mp_comp")

    a.label("_mp_stop")
    a.isb()
    a.mrs_cntvct(4)
    a.sub_r(4, 4, 26)
    # elapsed_ns = (ticks/freq)*1e9 + ((ticks%freq)*1e9)/freq
    a.udiv(5, 4, 25)
    a.msub(6, 5, 25, 4)
    a.mov_imm64(7, 1000000000)
    a.mul(5, 5, 7)
    a.mul(6, 6, 7)
    a.udiv(6, 6, 25)
    a.add_r(5, 5, 6)                    # x5 = elapsed_ns

    # Post-compute output finiteness guard!
    a.add_i(6, 24, 32)
    a.lsl_i(7, 22, 2)
    a.mov_imm64(8, 0x7FF)
    a.movz(9, 0)
    a.label("_mp_fin_out")
    a.cmp_r(9, 7)
    a.b_cond("ge", "_mp_write")
    a.ldr_x_reg(10, 6, 9)
    a.lsr_i(10, 10, 52)
    a.and_r(10, 10, 8)
    a.cmp_r(10, 8)
    a.b_cond("eq", "_mp_e11")
    a.add_i(9, 9, 1)
    a.b("_mp_fin_out")

    a.label("_mp_write")
    a.mov_imm64(6, OUTPUT_MAGIC)
    a.str_x(6, 24, 0)
    a.movz(6, VERSION_NUM)
    a.str_w(6, 24, 8)
    a.movz(6, 1)
    a.str_w(6, 24, 12)
    a.str_w(22, 24, 16)
    a.str_w(XZR, 24, 20)
    a.str_x(5, 24, 24)

    a.mov_r(0, 21)
    a.movz(1, 0)
    a.movz(16, SYS_FTRUNCATE)
    a.svc(0x80)
    a.b_cond("cs", "_mp_e8")

    a.mov_r(0, 21)
    a.mov_r(1, 24)
    a.mov_r(2, 23)
    a.bl("_write_all")
    a.cbz(0, "_mp_e8")

    a.mov_r(0, 21)
    a.movz(16, SYS_CLOSE)
    a.svc(0x80)
    a.b_cond("cs", "_mp_e8")
    a.movz(0, 0)
    a.b("_exit")

    for code, lbl in ((4, "_mp_e4"), (5, "_mp_e5"), (7, "_mp_e7"), (8, "_mp_e8"), (10, "_mp_e10"), (11, "_mp_e11")):
        a.label(lbl)
        a.movz(0, code)
        a.b("_exit")


def emit_main(a: Arm64Asm, c: Consts) -> None:
    """_main(x0=argc, x1=argv): Full hardened entry, estimation, bootstrap, and write."""
    a.align_code(16)
    a.label("_main")
    a.adr_label(28, "__const_pool")
    # Allocate 512 bytes stack for st_in (0..143), st_out (144..287), argv/locals (288..511)
    a.sub_i(SP, SP, 512)

    # 1. Check argc == 3
    a.cmp_i(0, 3)
    a.b_cond("ne", "_fail_1")
    a.ldr_x(19, 1, 8)                   # argv[1] = in_path
    a.ldr_x(20, 1, 16)                  # argv[2] = out_path
    a.str_x(19, SP, 288)
    a.str_x(20, SP, 296)

    # 2. open(in_path, O_RDONLY)
    a.mov_r(0, 19)
    a.movz(1, O_RDONLY)
    a.movz(2, 0)
    a.movz(16, SYS_OPEN)
    a.svc(0x80)
    a.b_cond("cs", "_fail_2")
    a.mov_r(21, 0)                      # x21 = in_fd
    a.str_x(21, SP, 304)

    # 3. fstat64(in_fd, &st_in)
    a.mov_r(0, 21)
    a.mov_sp(1, SP)                     # &st_in at SP+0
    a.movz(16, SYS_FSTAT64)
    a.svc(0x80)
    a.b_cond("cs", "_fail_2")

    # Check S_ISREG and 96 <= st_size <= MAX_FILE_SZ
    a.ldrh(4, SP, STAT_MODE_OFF)
    a.mov_imm64(5, 0xF000)
    a.and_r(4, 4, 5)
    a.mov_imm64(5, 0x8000)
    a.cmp_r(4, 5)
    a.b_cond("ne", "_fail_2")

    a.ldr_x(22, SP, STAT_SIZE_OFF)      # x22 = in_size
    a.cmp_i(22, 96)
    a.b_cond("lt", "_fail_2")
    a.mov_imm64(5, MAX_FILE_SZ)
    a.cmp_r(22, 5)
    a.b_cond("gt", "_fail_2")

    # 4. Private input copy via mmap + read loop (Hardening Rule #2)
    a.movz(0, 0)
    a.mov_r(1, 22)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIV_ANON)
    a.mov_imm64(4, -1)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc(0x80)
    a.b_cond("cs", "_fail_10")
    a.mov_r(23, 0)                      # x23 = in_buf

    a.mov_r(0, 21)
    a.mov_r(1, 23)
    a.mov_r(2, 22)
    a.bl("_read_all")
    a.cbz(0, "_fail_2")

    # 5. Validate header magic, version, flags <= 1, reserved == 0
    a.ldr_x(4, 23, 0)
    a.mov_imm64(5, INPUT_MAGIC)
    a.cmp_r(4, 5)
    a.b_cond("ne", "_fail_3")
    a.ldr_w(4, 23, 8)
    a.cmp_i(4, VERSION_NUM)
    a.b_cond("ne", "_fail_3")
    a.ldr_w(24, 23, 12)                 # x24 = flags
    a.cmp_i(24, 1)
    a.b_cond("hi", "_fail_3")
    a.ldr_x(4, 23, 88)
    a.cbnz(4, "_fail_3")

    # Dispatch Direct Math Probe Mode if flags == 1 (output opened ONLY AFTER input validation!)
    a.cbz(24, "_est_mode")
    a.mov_r(19, 23)                     # in_buf
    a.mov_r(20, 22)                     # in_size
    a.b("_run_math_probe")

    # 7. Estimation Mode (flags == 0): validate ALL inputs BEFORE opening output!
    a.label("_est_mode")
    # Load header fields: x19=N, x20=P, x21=B, x24=G (x22=in_size, x23=in_buf)
    a.ldr_w(19, 23, 16)                 # N
    a.ldr_w(20, 23, 20)                 # P
    a.ldr_w(21, 23, 24)                 # B
    a.ldr_w(24, 23, 28)                 # G

    a.cmp_i(19, 32)
    a.b_cond("lt", "_fail_4")
    a.mov_imm64(4, 100000)
    a.cmp_r(19, 4)
    a.b_cond("gt", "_fail_4")
    a.cmp_i(20, 3)
    a.b_cond("lt", "_fail_4")
    a.cmp_i(20, 24)
    a.b_cond("gt", "_fail_4")
    a.mov_imm64(4, 5000)
    a.cmp_r(21, 4)
    a.b_cond("gt", "_fail_4")
    a.cmp_i(24, 2)
    a.b_cond("lt", "_fail_4")
    a.cmp_i(24, 500)
    a.b_cond("gt", "_fail_4")

    # max_iter in [1, 500], boot_max_iter in [1, 200]
    a.ldr_w(4, 23, 40)
    a.cmp_i(4, 1)
    a.b_cond("lt", "_fail_4")
    a.cmp_i(4, 500)
    a.b_cond("gt", "_fail_4")
    a.ldr_w(4, 23, 44)
    a.cmp_i(4, 1)
    a.b_cond("lt", "_fail_4")
    a.cmp_i(4, 200)
    a.b_cond("gt", "_fail_4")

    # Validate all 8 elasticity col indices < P (offsets 48..76)
    for off in range(48, 80, 4):
        a.ldr_w(4, 23, off)
        a.cmp_r(4, 20)
        a.b_cond("ge", "_fail_4")

    # Validate tol finite and 0 < tol <= 1e-2
    a.ldr_x(4, 23, 80)
    a.lsr_i(4, 4, 52)
    a.mov_imm64(5, 0x7FF)
    a.and_r(4, 4, 5)
    a.cmp_r(4, 5)
    a.b_cond("eq", "_fail_7")
    a.ldr_d(0, 23, 80)
    a.fcmp_d0(0)
    a.b_cond("le", "_fail_7")
    a.ldr_d(1, 28, c.eps_1e2)
    a.fcmp_d(0, 1)
    a.b_cond("gt", "_fail_7")

    # Exact input size check: 96 + 8 * (P + 2) * N
    a.add_i(4, 20, 2)
    a.mul(4, 4, 19)
    a.lsl_i(4, 4, 3)
    a.add_i(4, 4, 96)
    a.cmp_r(22, 4)
    a.b_cond("ne", "_fail_5")

    # Validate finiteness of y[0..N-1] and X[0..P*N-1] ((P+1)*N doubles)
    a.add_i(4, 20, 1)
    a.mul(4, 4, 19)                     # total doubles = (P+1)*N
    a.add_i(5, 23, 96)                  # ptr
    a.mov_imm64(6, 0x7FF)
    a.movz(7, 0)
    a.label("_in_fin_l")
    a.cmp_r(7, 4)
    a.b_cond("ge", "_in_cat_chk")
    a.ldr_x_reg(8, 5, 7)
    a.lsr_i(8, 8, 52)
    a.and_r(8, 8, 6)
    a.cmp_r(8, 6)
    a.b_cond("eq", "_fail_7")
    a.add_i(7, 7, 1)
    a.b("_in_fin_l")

    # Validate cluster_id[i] < G and ownership[i] <= 2, own_cnt[0]>0, own_cnt[1]>0
    a.label("_in_cat_chk")
    a.add_r(5, 5, 4, lsl=3)             # cid_raw ptr
    a.add_r(6, 5, 19, lsl=2)            # own_raw ptr
    a.movz(7, 0)                        # i
    a.movz(8, 0)                        # np_cnt
    a.movz(9, 0)                        # fp_cnt
    a.label("_in_cat_l")
    a.cmp_r(7, 19)
    a.b_cond("ge", "_in_cat_done")
    a.ldr_w_reg(10, 5, 7)
    a.cmp_r(10, 24)
    a.b_cond("ge", "_fail_6")
    a.ldr_w_reg(11, 6, 7)
    a.cmp_i(11, 2)
    a.b_cond("hi", "_fail_6")
    a.cbnz(11, "_in_cat_fp")
    a.add_i(8, 8, 1)
    a.b("_in_cat_n")
    a.label("_in_cat_fp")
    a.cmp_i(11, 1)
    a.b_cond("ne", "_in_cat_n")
    a.add_i(9, 9, 1)
    a.label("_in_cat_n")
    a.add_i(7, 7, 1)
    a.b("_in_cat_l")
    a.label("_in_cat_done")
    a.cbz(8, "_fail_6")
    a.cbz(9, "_fail_6")

    # 7b. Open output ONLY AFTER all input validation succeeds (TOCTOU-free alias check)
    a.ldr_x(0, SP, 296)
    a.mov_sp(1, SP)
    a.add_i(2, SP, 144)
    a.ldr_x(3, SP, 304)
    a.bl("_open_out_checked")
    a.cbz(1, "_est_open_ok")
    a.mov_r(0, 1)
    a.b("_exit")
    a.label("_est_open_ok")
    a.mov_r(25, 0)                      # x25 = out_fd

    # 8. Allocate work_mem (CTX + dynamic arrays) and out_mem via mmap, pre-touch!
    a.add_i(26, 19, 3)
    a.mov_imm64(4, ~3)
    a.and_r(26, 26, 4)                  # x26 = N_pad

    # work_doubles = (2*P + 16)*N_pad + 2*B*P + G + 64
    a.lsl_i(4, 20, 1)
    a.add_i(4, 4, 16)
    a.mul(4, 4, 26)
    a.mul(7, 21, 20)
    a.lsl_i(7, 7, 1)
    a.add_r(4, 4, 7)
    a.add_r(4, 4, 24)
    a.add_i(4, 4, 64)
    a.lsl_i(4, 4, 3)
    a.mov_imm64(7, CTX_HEADER_BYTES)
    a.add_r(4, 4, 7)                    # x4 = work_bytes
    a.mov_imm64(7, MAX_ALLOC_SZ)
    a.cmp_r(4, 7)
    a.b_cond("hi", "_fail_10")
    a.str_x(4, SP, 312)

    # Check out_bytes <= MAX_ALLOC_SZ BEFORE allocating
    a.movz(5, 48)
    a.movz(7, 5); a.madd(5, 20, 7, 5)
    a.movz(7, 6); a.madd(5, 19, 7, 5)
    a.movz(7, 14); a.madd(5, 21, 7, 5)  # x5 = out_doubles
    a.lsl_i(6, 5, 3)
    a.add_i(6, 6, 64)                   # x6 = out_bytes
    a.mov_imm64(7, MAX_ALLOC_SZ)
    a.cmp_r(6, 7)
    a.b_cond("hi", "_fail_10")

    a.movz(0, 0)
    a.mov_r(1, 4)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIV_ANON)
    a.mov_imm64(4, -1)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc(0x80)
    a.b_cond("cs", "_fail_10")
    a.mov_r(27, 0)                      # x27 = CTX = work_mem!

    # out_doubles = 48 + 5*P + 6*N + 14*B; out_bytes = 64 + 8*out_doubles
    a.movz(4, 48)
    a.movz(7, 5); a.madd(4, 20, 7, 4)
    a.movz(7, 6); a.madd(4, 19, 7, 4)
    a.movz(7, 14); a.madd(4, 21, 7, 4)  # x4 = out_doubles
    a.str_x(4, 27, CTX_OUT_DOUBLES)
    a.lsl_i(7, 4, 3)
    a.add_i(7, 7, 64)                   # x7 = out_bytes
    a.str_x(7, 27, CTX_OUT_BYTES)

    a.movz(0, 0)
    a.mov_r(1, 7)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIV_ANON)
    a.mov_imm64(4, -1)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc(0x80)
    a.b_cond("cs", "_fail_10")
    a.str_x(0, 27, CTX_OUT_MEM)

    # Pre-touch work_mem and out_mem (4KB page stride) BEFORE starting timer!
    a.ldr_x(4, SP, 312)
    a.str_x(27, 27, CTX_WORK_MEM)
    a.str_x(4, 27, CTX_WORK_BYTES)
    a.movz(7, 0)
    a.label("_pt_work")
    a.cmp_r(7, 4)
    a.b_cond("ge", "_pt_out_init")
    a.add_r(8, 27, 7)
    a.ldr_x(9, 8, 0)
    a.str_x(9, 8, 0)
    a.add_i(7, 7, 1, shift12=True)
    a.b("_pt_work")

    a.label("_pt_out_init")
    a.ldr_x(8, 27, CTX_OUT_MEM)
    a.ldr_x(4, 27, CTX_OUT_BYTES)
    a.movz(7, 0)
    a.label("_pt_out")
    a.cmp_r(7, 4)
    a.b_cond("ge", "_ctx_populate")
    a.add_r(9, 8, 7)
    a.str_x(XZR, 9, 0)
    a.add_i(7, 7, 1, shift12=True)
    a.b("_pt_out")

    # Populate CTX scalars & carve dynamic workspace pointers
    a.label("_ctx_populate")
    a.str_x(19, 27, CTX_N)
    a.str_x(26, 27, CTX_NPAD)
    a.str_x(20, 27, CTX_P)
    a.str_x(21, 27, CTX_B)
    a.str_x(24, 27, CTX_G)
    a.str_x(23, 27, CTX_IN_BUF)
    a.str_x(22, 27, CTX_IN_SIZE)
    a.str_x(25, 27, CTX_OUT_FD)
    a.ldr_x(4, 23, 32); a.str_x(4, 27, CTX_SEED)
    a.ldr_w(4, 23, 40); a.str_x(4, 27, CTX_MAX_ITER)
    a.ldr_w(4, 23, 44); a.str_x(4, 27, CTX_BOOT_MAX_ITER)
    for idx, ctx_off in enumerate((
        CTX_Y1_COL, CTX_Y2_COL, CTX_Y1Y1_COL, CTX_Y2Y2_COL,
        CTX_Y1Y2_COL, CTX_Y1W_COL, CTX_Y2W_COL, CTX_W_COL,
    )):
        a.ldr_w(4, 23, 48 + idx * 4)
        a.str_x(4, 27, ctx_off)
    a.ldr_x(4, 23, 80); a.str_x(4, 27, CTX_TOL)
    # Recompute cid_raw = in_buf + 96 + 8*(P+1)*N, own_raw = cid_raw + 4*N
    a.add_i(4, 20, 1)
    a.mul(4, 4, 19)
    a.add_i(5, 23, 96)
    a.add_r(5, 5, 4, lsl=3)
    a.add_r(6, 5, 19, lsl=2)
    a.str_x(5, 27, CTX_CID_RAW)
    a.str_x(6, 27, CTX_OWN_RAW)

    # Carve dynamic pointers starting at CTX + CTX_HEADER_BYTES
    a.mov_imm64(7, CTX_HEADER_BYTES)
    a.add_r(7, 27, 7)
    a.lsl_i(8, 26, 3)                   # x8 = N_pad * 8
    a.mul(9, 20, 8)                     # x9 = P * N_pad * 8

    def carve(ctx_off: int, size_reg: int) -> None:
        a.str_x(7, 27, ctx_off)
        a.add_r(7, 7, size_reg)

    carve(CTX_Y_PAD, 8)
    carve(CTX_X_PAD, 9)
    carve(CTX_W_ONES, 8)
    carve(CTX_W_BOOT, 8)
    carve(CTX_EPS, 8)
    carve(CTX_WD, 8)
    carve(CTX_WABB, 8)
    carve(CTX_WABS, 8)
    carve(CTX_WABL, 8)
    carve(CTX_WXJ, 8)
    carve(CTX_TMP_JLMS, 8)
    carve(CTX_TMP_BC, 8)
    carve(CTX_Y_ACT, 8)
    carve(CTX_X_ACT, 9)
    carve(CTX_W_ACT, 8)
    carve(CTX_OWN_ACT, 8)               # N_pad * 8 >= N_pad * 4

    a.mul(10, 21, 20)
    a.lsl_i(10, 10, 3)                  # B * P * 8
    carve(CTX_BOOT_B_HN, 10)
    carve(CTX_BOOT_B_EXP, 10)
    a.str_x(7, 27, CTX_CLUST_MULT)

    # Copy y_raw -> y_pad, X_raw -> X_pad, fill w_ones = 1.0 (padding already 0.0!)
    a.add_i(4, 23, 96)                  # y_raw
    a.ldr_x(5, 27, CTX_Y_PAD)
    a.ldr_x(6, 27, CTX_W_ONES)
    a.ldr_d(1, 28, c.one)
    a.movz(7, 0)
    a.label("_cp_y")
    a.cmp_r(7, 19)
    a.b_cond("ge", "_cp_x_init")
    a.ldr_d_reg(0, 4, 7)
    a.str_d_reg(0, 5, 7)
    a.str_d_reg(1, 6, 7)
    a.add_i(7, 7, 1)
    a.b("_cp_y")

    a.label("_cp_x_init")
    a.add_r(4, 4, 19, lsl=3)            # X_raw
    a.ldr_x(5, 27, CTX_X_PAD)
    a.lsl_i(8, 26, 3)                   # N_pad * 8
    a.movz(9, 0)                        # j = 0
    a.label("_cp_xj")
    a.cmp_r(9, 20)
    a.b_cond("ge", "_start_timer")
    a.movz(7, 0)
    a.label("_cp_xi")
    a.cmp_r(7, 19)
    a.b_cond("ge", "_cp_xj_next")
    a.ldr_d_post(0, 4, 8)
    a.str_d_reg(0, 5, 7)
    a.add_i(7, 7, 1)
    a.b("_cp_xi")
    a.label("_cp_xj_next")
    a.add_r(5, 5, 8)
    a.add_i(9, 9, 1)
    a.b("_cp_xj")

    # =========================================================================
    # TIMED COMPUTE KERNEL START
    # =========================================================================
    a.label("_start_timer")
    a.mrs_cntfrq(4)
    a.str_x(4, 27, CTX_FREQ)
    a.isb()
    a.mrs_cntvct(4)
    a.str_x(4, 27, CTX_T0)

    # Set CTX_ACT_* to full sample
    a.ldr_x(4, 27, CTX_Y_PAD); a.str_x(4, 27, CTX_ACT_Y)
    a.ldr_x(4, 27, CTX_X_PAD); a.str_x(4, 27, CTX_ACT_X)
    a.ldr_x(4, 27, CTX_W_ONES); a.str_x(4, 27, CTX_ACT_W)
    a.str_x(19, 27, CTX_ACT_N)
    a.str_x(26, 27, CTX_ACT_NPAD)

    # Output array base pointers helper:
    # scalars = out_mem + 64
    # beta_ols = scalars + 48*8 = out_mem + 448
    # beta_hn  = beta_ols + P*8
    # se_b_hn  = beta_hn + P*8
    # beta_exp = se_b_hn + P*8
    # se_b_exp = beta_exp + P*8
    # jlms_hn  = se_b_exp + P*8

    # 1. OLS: XtX = weighted_gram(X_pad, w_ones, H_mat, N_pad, P, P)
    a.ldr_x(0, 27, CTX_X_PAD)
    a.ldr_x(1, 27, CTX_W_ONES)
    a.add_i(2, 27, CTX_H_MAT_PAGE, shift12=True)
    a.mov_r(3, 26)
    a.mov_r(4, 20)
    a.mov_r(5, 20)
    a.bl("_weighted_gram")

    # Xty = matvec_xt_1(X_pad, y_pad, col_s, N_pad, P)
    a.ldr_x(0, 27, CTX_X_PAD)
    a.ldr_x(1, 27, CTX_Y_PAD)
    a.add_i(2, 27, CTX_COL_S)
    a.mov_r(3, 26)
    a.mov_r(4, 20)
    a.bl("_matvec_xt_1")

    # beta_ols -> out_mem + 448
    a.ldr_x(2, 27, CTX_OUT_MEM)
    a.add_i(2, 2, 448)                  # beta_ols ptr
    a.add_i(0, 27, CTX_H_MAT_PAGE, shift12=True)
    a.add_i(1, 27, CTX_COL_S)
    a.mov_r(3, 20)
    a.ldr_d(0, 28, c.zero)
    a.bl("_cholesky_solve")
    a.cbz(0, "_fail_11")

    # OLS residuals, m2, s_ols, m3, ols_skew, ll_ols
    a.ldr_x(0, 27, CTX_Y_PAD)
    a.ldr_x(1, 27, CTX_X_PAD)
    a.ldr_x(2, 27, CTX_OUT_MEM)
    a.add_i(2, 2, 448)
    a.ldr_x(3, 27, CTX_EPS)
    a.mov_r(4, 26)
    a.mov_r(5, 20)
    a.bl("_compute_resid")

    a.ldr_x(4, 27, CTX_EPS)
    a.ldr_d(0, 28, c.zero)              # sum_e2
    a.ldr_d(1, 28, c.zero)              # sum_e3
    a.movz(5, 0)
    a.label("_ols_mom")
    a.cmp_r(5, 19)
    a.b_cond("ge", "_ols_mom_done")
    a.ldr_d_reg(2, 4, 5)
    a.fmul_d(3, 2, 2)
    a.fadd_d(0, 0, 3)
    a.fmadd_d(1, 3, 2, 1)
    a.add_i(5, 5, 1)
    a.b("_ols_mom")

    a.label("_ols_mom_done")
    a.ucvtf_d(4, 19)                    # d4 = (double)N
    a.fdiv_d(16, 0, 4)                  # d16 = m2
    a.fsqrt_d(17, 16)                   # d17 = s_ols
    a.fdiv_d(18, 1, 4)                  # d18 = m3
    a.fmul_d(5, 17, 16)                 # s_ols^3
    a.fdiv_d(19, 18, 5)                 # d19 = ols_skew
    a.str_d(17, 27, CTX_S_OLS)
    a.str_d(19, 27, CTX_OLS_SKEW)

    # ll_ols = -N * (LOG_2PI_HALF + ln(s_ols) + 0.5)
    a.dup_2d(0, 17, 0)
    a.bl("_ln_2d")                      # d0 = ln(s_ols)
    a.ldr_d(1, 28, c.log_2pi_half)
    a.ldr_d(2, 28, c.half)
    a.fadd_d(0, 0, 1)
    a.fadd_d(0, 0, 2)
    a.ucvtf_d(4, 19)
    a.fmul_d(0, 0, 4)
    a.fneg_d(0, 0)
    a.str_d(0, 27, CTX_LL_OLS)

    # 2. COLS starting values -> th0_hn in CTX_TH_CUR
    # if m3 > 0: su0 = clamp(exp(ln(m3/c_skew)/3), 0.1*s_ols, 1.5*s_ols) else 0.5*s_ols
    a.fcmp_d0(18)
    a.b_cond("le", "_cols_neg")
    a.ldr_d(1, 28, c.c_skew)
    a.fdiv_d(0, 18, 1)
    a.dup_2d(0, 0, 0)
    a.bl("_ln_2d")
    a.ldr_d(1, 28, c.one_third)
    a.fmul_d(0, 0, 1)
    a.dup_2d(0, 0, 0)
    a.bl("_exp_2d")                     # d0 = cbrt(m3 / c_skew)
    a.ldr_d(1, 28, c.c_010)
    a.fmul_d(1, 1, 17)
    a.fcmp_d(0, 1)
    a.fcsel_d(0, 1, 0, "lt")
    a.ldr_d(1, 28, c.c_150)
    a.fmul_d(1, 1, 17)
    a.fcmp_d(0, 1)
    a.fcsel_d(0, 1, 0, "gt")
    a.b("_cols_sv")

    a.label("_cols_neg")
    a.ldr_d(1, 28, c.half)
    a.fmul_d(0, 1, 17)                  # d0 = 0.5 * s_ols

    a.label("_cols_sv")
    a.fmov_d(20, 0)                     # d20 = su0
    a.fmul_d(1, 20, 20)                 # su0^2
    a.ldr_d(2, 28, c.one_m_2pi)
    a.fmsub_d(2, 1, 2, 16)              # m2 - (1 - 2/pi)*su0^2
    a.ldr_d(3, 28, c.c_005)
    a.fmul_d(3, 3, 16)                  # 0.05 * m2
    a.fcmp_d(2, 3)
    a.fcsel_d(2, 3, 2, "lt")
    a.fsqrt_d(21, 2)                    # d21 = sv0
    a.fmadd_d(3, 21, 21, 1)
    a.fsqrt_d(22, 3)                    # d22 = sig0 = hypot(su0, sv0)
    a.fdiv_d(23, 20, 21)                # d23 = lam0 = su0 / sv0
    a.ldr_d(3, 28, c.quarter)
    a.fcmp_d(23, 3)
    a.fcsel_d(23, 3, 23, "lt")

    # Pack th0_hn into CTX_CAND (tmp start)
    a.ldr_x(4, 27, CTX_OUT_MEM)
    a.add_i(4, 4, 448)                  # beta_ols
    a.add_i(5, 27, CTX_CAND)
    a.movz(6, 0)
    a.label("_cp_th0_hn")
    a.cmp_r(6, 20)
    a.b_cond("ge", "_th0_hn_v")
    a.ldr_d_reg(0, 4, 6)
    a.str_d_reg(0, 5, 6)
    a.add_i(6, 6, 1)
    a.b("_cp_th0_hn")

    a.label("_th0_hn_v")
    a.ldr_d(0, 5, 0)
    a.ldr_d(1, 28, c.sqrt_2_over_pi)
    a.fmsub_d(0, 1, 20, 0)              # b0 - sqrt(2/pi)*su0
    a.str_d(0, 5, 0)
    a.ins_d(0, 0, 22, 0)
    a.ins_d(0, 1, 23, 0)
    a.bl("_ln_2d")                      # [ln(sig0), ln(lam0)]
    a.add_r(6, 5, 20, lsl=3)
    a.str_q(0, 6, 0)

    # Full-sample HN MLE -> CTX_TH_HN
    a.add_i(0, 27, CTX_CAND)
    a.add_i(1, 27, CTX_TH_HN)
    a.movz(2, 0)
    a.ldr_x(3, 27, CTX_MAX_ITER)
    a.ldr_d(0, 27, CTX_TOL)
    a.bl("_solve_newton")
    a.str_d(0, 27, CTX_LL_HN)
    a.str_d(1, 27, CTX_GNORM_HN)
    a.str_x(0, 27, CTX_HN_ITERS)
    a.str_x(1, 27, CTX_HN_CONV)

    # Full-sample EXP start -> CTX_CAND
    a.ldr_x(4, 27, CTX_OUT_MEM)
    a.add_i(4, 4, 448)                  # beta_ols
    a.add_i(5, 27, CTX_CAND)
    a.movz(6, 0)
    a.label("_cp_th0_exp")
    a.cmp_r(6, 20)
    a.b_cond("ge", "_th0_exp_v")
    a.ldr_d_reg(0, 4, 6)
    a.str_d_reg(0, 5, 6)
    a.add_i(6, 6, 1)
    a.b("_cp_th0_exp")

    a.label("_th0_exp_v")
    a.ldr_d(17, 27, CTX_S_OLS)
    a.ldr_d(0, 5, 0)
    a.ldr_d(1, 28, c.half)
    a.fmsub_d(0, 1, 17, 0)
    a.str_d(0, 5, 0)
    a.ldr_d(2, 28, c.c_075)
    a.fmul_d(2, 2, 17)
    a.fmul_d(3, 1, 17)
    a.ins_d(0, 0, 2, 0)
    a.ins_d(0, 1, 3, 0)
    a.bl("_ln_2d")
    a.add_r(6, 5, 20, lsl=3)
    a.str_q(0, 6, 0)

    # Full-sample EXP MLE -> CTX_TH_EXP
    a.add_i(0, 27, CTX_CAND)
    a.add_i(1, 27, CTX_TH_EXP)
    a.movz(2, 1)
    a.ldr_x(3, 27, CTX_MAX_ITER)
    a.ldr_d(0, 27, CTX_TOL)
    a.bl("_solve_newton")
    a.str_d(0, 27, CTX_LL_EXP)
    a.str_d(1, 27, CTX_GNORM_EXP)
    a.str_x(0, 27, CTX_EXP_ITERS)
    a.str_x(1, 27, CTX_EXP_CONV)

    # Copy beta_hn and beta_exp to output arrays
    # beta_hn  = out_mem + 448 + P*8
    # beta_exp = out_mem + 448 + 3*P*8
    a.ldr_x(4, 27, CTX_OUT_MEM)
    a.add_i(4, 4, 448)
    a.add_r(5, 4, 20, lsl=3)            # beta_hn
    a.add_r(6, 5, 20, lsl=4)            # beta_exp (+2*P*8)
    a.add_i(7, 27, CTX_TH_HN)
    a.add_i(8, 27, CTX_TH_EXP)
    a.movz(9, 0)
    a.label("_cp_betas_out")
    a.cmp_r(9, 20)
    a.b_cond("ge", "_full_scores")
    a.ldr_d_reg(0, 7, 9); a.str_d_reg(0, 5, 9)
    a.ldr_d_reg(1, 8, 9); a.str_d_reg(1, 6, 9)
    a.add_i(9, 9, 1)
    a.b("_cp_betas_out")

    # 3. Full-sample scores, ownership means, elasticities, and scalars[0..38]
    a.label("_full_scores")
    # Compute output array bases:
    # jlms_hn  = out_mem + 448 + 5*P*8
    # bc_hn    = jlms_hn + N*8
    # jlms_exp = bc_hn + N*8
    # bc_exp   = jlms_exp + N*8
    # ey1_hn   = bc_exp + N*8
    # ey2_hn   = ey1_hn + N*8
    a.ldr_x(22, 27, CTX_OUT_MEM)        # x22 = out_mem (scalars at x22+64)
    a.add_i(23, 22, 448)
    a.movz(4, 5)
    a.mul(4, 4, 20)
    a.add_r(23, 23, 4, lsl=3)           # x23 = jlms_hn ptr!

    # HN scores
    a.add_i(0, 27, CTX_TH_HN)
    a.mov_r(1, 23)                      # jlms_hn
    a.add_r(2, 23, 19, lsl=3)           # bc_hn
    a.bl("_compute_scores_hn")

    # EXP scores
    a.add_i(0, 27, CTX_TH_EXP)
    a.add_r(1, 23, 19, lsl=4)           # jlms_exp (+2*N*8)
    a.add_r(2, 1, 19, lsl=3)            # bc_exp (+3*N*8)
    a.bl("_compute_scores_exp")

    # Populate scalars[0..21] (OLS + HN)
    a.add_i(24, 22, 64)                 # x24 = scalars ptr
    a.ldr_d(0, 27, CTX_LL_OLS);   a.str_d(0, 24, 0 * 8)
    a.ldr_d(1, 27, CTX_S_OLS);    a.str_d(1, 24, 1 * 8)
    a.ldr_d(2, 27, CTX_OLS_SKEW); a.str_d(2, 24, 2 * 8)
    a.ldr_d(3, 27, CTX_LL_HN);    a.str_d(3, 24, 3 * 8)
    a.fsub_d(4, 3, 0); a.fadd_d(4, 4, 4); a.str_d(4, 24, 9 * 8)  # lr_hn

    a.add_i(5, 27, CTX_TH_HN)
    a.add_r(5, 5, 20, lsl=3)
    a.ldr_q(0, 5, 0)
    a.bl("_exp_2d")                     # [sig_hn, lam_hn]
    a.fmov_d(16, 0)                     # sig_hn
    a.ins_d(17, 0, 0, 1)                # lam_hn
    a.str_d(16, 24, 4 * 8)
    a.str_d(17, 24, 5 * 8)
    a.ldr_d(1, 28, c.one)
    a.fmadd_d(2, 17, 17, 1)
    a.fsqrt_d(2, 2)
    a.fdiv_d(18, 16, 2)                 # sv_hn
    a.fmul_d(19, 17, 18)                # su_hn
    a.str_d(19, 24, 6 * 8)
    a.str_d(18, 24, 7 * 8)
    a.fmul_d(3, 19, 19)
    a.fmul_d(4, 16, 16)
    a.fdiv_d(3, 3, 4)                   # gamma_hn
    a.str_d(3, 24, 8 * 8)
    a.ldr_d(0, 27, CTX_GNORM_HN); a.str_d(0, 24, 21 * 8)

    # HN group means (jlms & bc)
    a.mov_r(0, 23)                      # jlms_hn
    a.ldr_x(1, 27, CTX_OWN_RAW)
    a.ldr_x(2, 27, CTX_W_ONES)
    a.mov_r(3, 19)
    a.bl("_weighted_group_means")
    a.str_d(0, 24, 10 * 8)
    a.str_d(1, 24, 15 * 8)
    a.str_d(2, 24, 16 * 8)
    a.str_d(3, 24, 17 * 8)

    a.add_r(0, 23, 19, lsl=3)           # bc_hn
    a.ldr_x(1, 27, CTX_OWN_RAW)
    a.ldr_x(2, 27, CTX_W_ONES)
    a.mov_r(3, 19)
    a.bl("_weighted_group_means")
    a.str_d(0, 24, 11 * 8)
    a.str_d(1, 24, 12 * 8)
    a.str_d(2, 24, 13 * 8)
    a.str_d(3, 24, 14 * 8)

    # HN translog elasticities ey1_hn, ey2_hn, rts_mean_hn
    a.add_i(5, 27, CTX_TH_HN)
    a.ldr_x(6, 27, CTX_Y1_COL);   a.ldr_d_reg(16, 5, 6)  # b_y1
    a.ldr_x(7, 27, CTX_Y2_COL);   a.ldr_d_reg(17, 5, 7)  # b_y2
    a.ldr_x(8, 27, CTX_Y1Y1_COL); a.ldr_d_reg(18, 5, 8)
    a.ldr_x(9, 27, CTX_Y2Y2_COL); a.ldr_d_reg(19, 5, 9)
    a.ldr_x(10, 27, CTX_Y1Y2_COL); a.ldr_d_reg(20, 5, 10)
    a.ldr_x(11, 27, CTX_Y1W_COL); a.ldr_d_reg(21, 5, 11)
    a.ldr_x(12, 27, CTX_Y2W_COL); a.ldr_d_reg(22, 5, 12)
    a.ldr_d(1, 28, c.one)
    a.fadd_d(2, 16, 17)
    a.fdiv_d(2, 1, 2)
    a.str_d(2, 24, 18 * 8)              # rts_mean_hn

    # Column pointers: col_y1(x6), col_y2(x7), col_w(x8)
    a.ldr_x(4, 27, CTX_X_PAD)
    a.lsl_i(5, 26, 3)                   # N_pad * 8
    a.ldr_x(6, 27, CTX_Y1_COL); a.madd(6, 6, 5, 4)
    a.ldr_x(7, 27, CTX_Y2_COL); a.madd(7, 7, 5, 4)
    a.ldr_x(8, 27, CTX_W_COL);  a.madd(8, 8, 5, 4)
    # ey1_hn = jlms_hn + 4*N*8, ey2_hn = ey1_hn + N*8
    a.add_r(9, 23, 19, lsl=5)           # +4*N*8
    a.add_r(10, 9, 19, lsl=3)           # +5*N*8
    a.ldr_d(0, 28, c.zero)              # sum_ey1
    a.ldr_d(1, 28, c.zero)              # sum_ey2
    a.movz(11, 0)
    a.label("_ey_hn_l")
    a.cmp_r(11, 19)
    a.b_cond("ge", "_ey_hn_done")
    a.ldr_d_reg(2, 6, 11)               # ly1
    a.ldr_d_reg(3, 7, 11)               # ly2
    a.ldr_d_reg(4, 8, 11)               # lw
    a.fmov_d(5, 16)
    a.fmadd_d(5, 18, 2, 5)
    a.fmadd_d(5, 20, 3, 5)
    a.fmadd_d(5, 21, 4, 5)
    a.str_d_reg(5, 9, 11)
    a.fadd_d(0, 0, 5)
    a.fmov_d(5, 17)
    a.fmadd_d(5, 19, 3, 5)
    a.fmadd_d(5, 20, 2, 5)
    a.fmadd_d(5, 22, 4, 5)
    a.str_d_reg(5, 10, 11)
    a.fadd_d(1, 1, 5)
    a.add_i(11, 11, 1)
    a.b("_ey_hn_l")
    a.label("_ey_hn_done")
    a.ucvtf_d(2, 19)
    a.fdiv_d(0, 0, 2); a.str_d(0, 24, 19 * 8)
    a.fdiv_d(1, 1, 2); a.str_d(1, 24, 20 * 8)

    # Populate scalars[22..38] (EXP)
    a.ldr_d(0, 27, CTX_LL_OLS)
    a.ldr_d(3, 27, CTX_LL_EXP); a.str_d(3, 24, 22 * 8)
    a.fsub_d(4, 3, 0); a.fadd_d(4, 4, 4); a.str_d(4, 24, 26 * 8)  # lr_exp
    a.add_i(5, 27, CTX_TH_EXP)
    a.add_r(5, 5, 20, lsl=3)
    a.ldr_q(0, 5, 0)
    a.bl("_exp_2d")                     # [sv_exp, su_exp]
    a.fmov_d(16, 0)                     # sv_exp
    a.ins_d(17, 0, 0, 1)                # su_exp
    a.str_d(17, 24, 23 * 8)
    a.str_d(16, 24, 24 * 8)
    a.fdiv_d(18, 17, 16)
    a.str_d(18, 24, 25 * 8)             # lam_eq_exp
    a.ldr_d(0, 27, CTX_GNORM_EXP); a.str_d(0, 24, 38 * 8)

    a.add_r(0, 23, 19, lsl=4)           # jlms_exp
    a.ldr_x(1, 27, CTX_OWN_RAW)
    a.ldr_x(2, 27, CTX_W_ONES)
    a.mov_r(3, 19)
    a.bl("_weighted_group_means")
    a.str_d(0, 24, 27 * 8)
    a.str_d(1, 24, 32 * 8)
    a.str_d(2, 24, 33 * 8)
    a.str_d(3, 24, 34 * 8)

    a.add_r(0, 23, 19, lsl=4)
    a.add_r(0, 0, 19, lsl=3)            # bc_exp
    a.ldr_x(1, 27, CTX_OWN_RAW)
    a.ldr_x(2, 27, CTX_W_ONES)
    a.mov_r(3, 19)
    a.bl("_weighted_group_means")
    a.str_d(0, 24, 28 * 8)
    a.str_d(1, 24, 29 * 8)
    a.str_d(2, 24, 30 * 8)
    a.str_d(3, 24, 31 * 8)

    # EXP elasticities & RTS
    a.add_i(5, 27, CTX_TH_EXP)
    a.ldr_x(6, 27, CTX_Y1_COL);   a.ldr_d_reg(16, 5, 6)
    a.ldr_x(7, 27, CTX_Y2_COL);   a.ldr_d_reg(17, 5, 7)
    a.ldr_x(8, 27, CTX_Y1Y1_COL); a.ldr_d_reg(18, 5, 8)
    a.ldr_x(9, 27, CTX_Y2Y2_COL); a.ldr_d_reg(19, 5, 9)
    a.ldr_x(10, 27, CTX_Y1Y2_COL); a.ldr_d_reg(20, 5, 10)
    a.ldr_x(11, 27, CTX_Y1W_COL); a.ldr_d_reg(21, 5, 11)
    a.ldr_x(12, 27, CTX_Y2W_COL); a.ldr_d_reg(22, 5, 12)
    a.ldr_d(1, 28, c.one)
    a.fadd_d(2, 16, 17)
    a.fdiv_d(2, 1, 2)
    a.str_d(2, 24, 35 * 8)              # rts_mean_exp

    a.ldr_x(4, 27, CTX_X_PAD)
    a.lsl_i(5, 26, 3)
    a.ldr_x(6, 27, CTX_Y1_COL); a.madd(6, 6, 5, 4)
    a.ldr_x(7, 27, CTX_Y2_COL); a.madd(7, 7, 5, 4)
    a.ldr_x(8, 27, CTX_W_COL);  a.madd(8, 8, 5, 4)
    a.ldr_d(0, 28, c.zero)
    a.ldr_d(1, 28, c.zero)
    a.movz(11, 0)
    a.label("_ey_exp_l")
    a.cmp_r(11, 19)
    a.b_cond("ge", "_ey_exp_done")
    a.ldr_d_reg(2, 6, 11)
    a.ldr_d_reg(3, 7, 11)
    a.ldr_d_reg(4, 8, 11)
    a.fmov_d(5, 16)
    a.fmadd_d(5, 18, 2, 5); a.fmadd_d(5, 20, 3, 5); a.fmadd_d(5, 21, 4, 5)
    a.fadd_d(0, 0, 5)
    a.fmov_d(5, 17)
    a.fmadd_d(5, 19, 3, 5); a.fmadd_d(5, 20, 2, 5); a.fmadd_d(5, 22, 4, 5)
    a.fadd_d(1, 1, 5)
    a.add_i(11, 11, 1)
    a.b("_ey_exp_l")
    a.label("_ey_exp_done")
    a.ucvtf_d(2, 19)
    a.fdiv_d(0, 0, 2); a.str_d(0, 24, 36 * 8)
    a.fdiv_d(1, 1, 2); a.str_d(1, 24, 37 * 8)

    # =========================================================================
    # 4. STATE-CLUSTERED PAIRS BOOTSTRAP (B reps, SplitMix64, Active-Row Compaction!)
    # =========================================================================
    # x21 = B, x22 = out_mem, x23 = jlms_hn, x24 = scalars
    # boot_hn_draws  = jlms_hn + 6*N*8
    # boot_exp_draws = boot_hn_draws + 7*B*8
    a.movz(4, 6)
    a.mul(4, 4, 19)
    a.add_r(25, 23, 4, lsl=3)           # x25 = boot_hn_draws
    a.movz(4, 7)
    a.mul(4, 4, 21)
    a.add_r(26, 25, 4, lsl=3)           # x26 = boot_exp_draws

    a.str_x(XZR, 27, CTX_BOOT_CONV)
    # Save boot_hn_draws(SP+320), boot_exp_draws(SP+328), rng_state(SP+336), b_idx(SP+344)
    a.str_x(25, SP, 320)
    a.str_x(26, SP, 328)
    a.ldr_x(4, 27, CTX_SEED)
    a.str_x(4, SP, 336)
    a.str_x(XZR, SP, 344)

    a.label("_boot_loop")
    a.ldr_x(4, SP, 344)                 # b_idx
    a.cmp_r(4, 21)
    a.b_cond("ge", "_boot_se")

    # Zero clust_mult[0..G-1]
    a.ldr_x(5, 27, CTX_CLUST_MULT)
    a.ldr_x(6, 27, CTX_G)
    a.movz(7, 0)
    a.label("_bm_z")
    a.cmp_r(7, 6)
    a.b_cond("ge", "_bm_draw")
    a.add_r(8, 5, 7, lsl=3)
    a.str_x(XZR, 8, 0)
    a.add_i(7, 7, 1)
    a.b("_bm_z")

    # Draw G cluster indices via SplitMix64
    a.label("_bm_draw")
    a.ldr_x(8, SP, 336)                 # rng_state
    a.mov_imm64(9, 0x9E3779B97F4A7C15)
    a.mov_imm64(10, 0xBF58476D1CE4E5B9)
    a.mov_imm64(11, 0x94D049BB133111EB)
    a.ldr_d(1, 28, c.one)
    a.movz(7, 0)
    a.label("_bm_dloop")
    a.cmp_r(7, 6)
    a.b_cond("ge", "_bm_expand")
    a.add_r(8, 8, 9)                    # state += 0x9E37...
    a.mov_r(12, 8)
    a.lsr_i(13, 12, 30)
    a.eor_r(12, 12, 13)
    a.mul(12, 12, 10)
    a.lsr_i(13, 12, 27)
    a.eor_r(12, 12, 13)
    a.mul(12, 12, 11)
    a.lsr_i(13, 12, 31)
    a.eor_r(12, 12, 13)                 # z = rnd
    a.udiv(13, 12, 6)
    a.msub(13, 13, 6, 12)               # c = rnd % G
    a.ldr_d_reg(0, 5, 13)
    a.fadd_d(0, 0, 1)
    a.str_d_reg(0, 5, 13)
    a.add_i(7, 7, 1)
    a.b("_bm_dloop")

    # Expand w_boot[i] = clust_mult[cid_raw[i]]
    a.label("_bm_expand")
    a.str_x(8, SP, 336)                 # save updated rng_state
    a.ldr_x(9, 27, CTX_CID_RAW)
    a.ldr_x(10, 27, CTX_W_BOOT)
    a.movz(7, 0)
    a.label("_bm_exp_l")
    a.cmp_r(7, 19)
    a.b_cond("ge", "_bm_compact")
    a.ldr_w_reg(11, 9, 7)
    a.ldr_d_reg(0, 5, 11)
    a.str_d_reg(0, 10, 7)
    a.add_i(7, 7, 1)
    a.b("_bm_exp_l")

    # Compact active rows into y_act/X_act/w_act/own_act! (~36.5% FLOP & L1/L2 reduction!)
    a.label("_bm_compact")
    a.bl("_compact_active")

    # Weighted OLS on active rows for feasible near-OLS boundary starts
    a.ldr_x(0, 27, CTX_ACT_X)
    a.ldr_x(1, 27, CTX_ACT_W)
    a.add_i(2, 27, CTX_H_MAT_PAGE, shift12=True)
    a.ldr_x(3, 27, CTX_ACT_NPAD)
    a.mov_r(4, 20)
    a.mov_r(5, 20)
    a.bl("_weighted_gram")

    # wd[i] = w_act[i] * y_act[i] (4 doubles/iter NEON)
    a.ldr_x(4, 27, CTX_ACT_W)
    a.ldr_x(5, 27, CTX_ACT_Y)
    a.ldr_x(6, 27, CTX_WD)
    a.ldr_x(7, 27, CTX_ACT_NPAD)
    a.label("_bm_wy")
    a.ldp_q_post(0, 1, 4, 32)
    a.ldp_q_post(2, 3, 5, 32)
    a.fmul_2d(0, 0, 2)
    a.fmul_2d(1, 1, 3)
    a.stp_q_post(0, 1, 6, 32)
    a.subs_i(7, 7, 4)
    a.b_cond("gt", "_bm_wy")

    a.ldr_x(0, 27, CTX_ACT_X)
    a.ldr_x(1, 27, CTX_WD)
    a.add_i(2, 27, CTX_COL_S)
    a.ldr_x(3, 27, CTX_ACT_NPAD)
    a.mov_r(4, 20)
    a.bl("_matvec_xt_1")

    a.add_i(25, 27, CTX_BND_PAGE, shift12=True)  # x25 = bnd_base
    a.add_i(0, 27, CTX_H_MAT_PAGE, shift12=True)
    a.add_i(1, 27, CTX_COL_S)
    a.add_i(2, 25, 768)                          # beta_w
    a.mov_r(3, 20)
    a.ldr_d(0, 28, c.zero)
    a.bl("_cholesky_solve")
    a.cbnz(0, "_bm_wols_ok")
    # Fallback: copy full-sample beta_ols into beta_w
    a.add_i(4, 22, 448)
    a.add_i(5, 25, 768)
    a.movz(6, 0)
    a.label("_bm_wols_fb")
    a.cmp_r(6, 20)
    a.b_cond("ge", "_bm_wols_ok")
    a.ldr_d_reg(0, 4, 6); a.str_d_reg(0, 5, 6)
    a.add_i(6, 6, 1)
    a.b("_bm_wols_fb")

    a.label("_bm_wols_ok")
    a.ldr_x(0, 27, CTX_ACT_Y)
    a.ldr_x(1, 27, CTX_ACT_X)
    a.add_i(2, 25, 768)                          # beta_w
    a.ldr_x(3, 27, CTX_EPS)
    a.ldr_x(4, 27, CTX_ACT_NPAD)
    a.mov_r(5, 20)
    a.bl("_compute_resid")

    # Compute sw, se2, s_w, ln_sw
    a.ldr_x(4, 27, CTX_ACT_W)
    a.ldr_x(5, 27, CTX_EPS)
    a.ldr_x(6, 27, CTX_ACT_N)
    a.ldr_d(0, 28, c.zero)                       # sw
    a.ldr_d(1, 28, c.zero)                       # se2
    a.movz(7, 0)
    a.label("_bm_m2_l")
    a.cmp_r(7, 6)
    a.b_cond("ge", "_bm_m2_done")
    a.ldr_d_reg(2, 4, 7)                         # wi
    a.ldr_d_reg(3, 5, 7)                         # ei
    a.fadd_d(0, 0, 2)
    a.fmul_d(3, 3, 3)
    a.fmadd_d(1, 2, 3, 1)
    a.add_i(7, 7, 1)
    a.b("_bm_m2_l")

    a.label("_bm_m2_done")
    a.ldr_d(2, 28, c.one)
    a.fcmp_d(0, 2)
    a.fcsel_d(0, 0, 2, "gt")                     # max(sw, 1.0)
    a.fdiv_d(1, 1, 0)                            # m2_w
    a.ldr_d(2, 28, c.eps_1e12)
    a.fcmp_d(1, 2)
    a.fcsel_d(1, 1, 2, "gt")                     # max(m2_w, 1e-12)
    a.fsqrt_d(16, 1)                             # d16 = s_w
    a.dup_2d(0, 16, 0)
    a.bl("_ln_2d")                               # d0 = ln(s_w)
    a.ldr_d(2, 28, c.bound_lo)
    a.ldr_d(3, 28, c.bound_hi)
    a.fcmp_d(0, 2); a.fcsel_d(0, 2, 0, "lt")
    a.fcmp_d(0, 3); a.fcsel_d(0, 3, 0, "gt")
    a.fmov_d(17, 0)                              # d17 = ln_sw

    # Populate th_bnd_hn (x25+0) and th_bnd_exp (x25+256)
    a.add_i(4, 25, 768)                          # beta_w
    a.mov_r(5, 25)                               # th_bnd_hn
    a.add_i(6, 25, 256)                          # th_bnd_exp
    a.movz(7, 0)
    a.label("_bm_cp_bnd")
    a.cmp_r(7, 20)
    a.b_cond("ge", "_bm_bnd_set")
    a.ldr_d_reg(0, 4, 7)
    a.str_d_reg(0, 5, 7)
    a.str_d_reg(0, 6, 7)
    a.add_i(7, 7, 1)
    a.b("_bm_cp_bnd")

    a.label("_bm_bnd_set")
    a.ldr_d(0, 5, 0)
    a.ldr_d(1, 28, c.sqrt2pi_exp_lo)
    a.fmsub_d(0, 1, 16, 0)                       # b0 - sqrt(2/pi)*exp(-4.5)*s_w
    a.str_d(0, 5, 0)
    a.str_d_reg(17, 5, 20)                       # th_bnd_hn[P] = ln_sw
    a.ldr_d(2, 28, c.bound_lo)
    a.add_i(8, 20, 1)
    a.str_d_reg(2, 5, 8)                         # th_bnd_hn[P+1] = -4.5

    a.ldr_d(0, 6, 0)
    a.ldr_d(1, 28, c.exp_bound_lo)
    a.fsub_d(0, 0, 1)                            # b0 - exp(-4.5)
    a.str_d(0, 6, 0)
    a.str_d_reg(17, 6, 20)                       # th_bnd_exp[P] = ln_sw
    a.str_d_reg(2, 6, 8)                         # th_bnd_exp[P+1] = -4.5

    # Evaluate near-OLS boundary log-likelihoods
    a.mov_r(0, 25)                               # th_bnd_hn
    a.bl("_eval_nll_hn")
    a.fneg_d(0, 0)
    a.str_d(0, SP, 368)                          # ll_bnd_hn

    a.add_i(0, 25, 256)                          # th_bnd_exp
    a.bl("_eval_nll_exp")
    a.fneg_d(0, 0)
    a.str_d(0, SP, 376)                          # ll_bnd_exp

    # boot_tol = max(tol, 1e-6)
    a.ldr_d(0, 27, CTX_TOL)
    a.ldr_d(1, 28, c.eps_1e6)
    a.fcmp_d(0, 1)
    a.fcsel_d(0, 0, 1, "gt")
    a.str_d(0, SP, 352)                          # boot_tol

    # Multi-start HN bootstrap solve
    a.add_i(0, 27, CTX_TH_HN)
    a.add_i(1, 27, CTX_TH_BOOT_HN)
    a.movz(2, 0)
    a.ldr_x(3, 27, CTX_BOOT_MAX_ITER)
    a.ldr_d(0, SP, 352)
    a.bl("_solve_newton")
    a.str_d(0, SP, 384)                          # bll1
    a.str_x(1, SP, 360)                          # c1

    a.cbz(1, "_bm_hn_alt")
    a.ldr_d(1, SP, 368)                          # ll_bnd_hn
    a.ldr_d(2, 28, c.eps_1e2)
    a.fadd_d(1, 1, 2)
    a.fcmp_d(0, 1)
    a.b_cond("lt", "_bm_hn_alt")
    a.add_i(4, 27, CTX_TH_BOOT_HN)
    a.add_i(5, 20, 1)
    a.ldr_d_reg(0, 4, 5)                         # tb_hn[P+1]
    a.ldr_d(1, 28, c.neg_two)
    a.fcmp_d(0, 1)
    a.b_cond("ge", "_bm_exp_start")

    a.label("_bm_hn_alt")
    a.add_i(0, 27, CTX_BND_PAGE, shift12=True)   # th_bnd_hn
    a.add_i(1, 0, 512)                           # th_alt
    a.movz(2, 0)
    a.ldr_x(3, 27, CTX_BOOT_MAX_ITER)
    a.ldr_d(0, SP, 352)
    a.bl("_solve_newton")                        # d0 = bll_alt, x1 = c_alt
    a.ldr_d(1, SP, 384)                          # bll1
    a.fcmp_d(0, 1)
    a.b_cond("gt", "_bm_hn_take_alt")
    a.ldr_x(4, SP, 360)                          # c1
    a.cbnz(4, "_bm_exp_start")
    a.cbz(1, "_bm_exp_start")
    a.ldr_d(2, 28, c.eps_1e9)
    a.fsub_d(1, 1, 2)
    a.fcmp_d(0, 1)
    a.b_cond("lt", "_bm_exp_start")

    a.label("_bm_hn_take_alt")
    a.str_x(1, SP, 360)                          # c1 = c_alt
    a.add_i(4, 27, CTX_BND_PAGE, shift12=True)
    a.add_i(4, 4, 512)                           # th_alt
    a.add_i(5, 27, CTX_TH_BOOT_HN)
    a.add_i(6, 20, 2)
    a.movz(7, 0)
    a.label("_bm_hn_cp_alt")
    a.cmp_r(7, 6)
    a.b_cond("ge", "_bm_exp_start")
    a.ldr_d_reg(0, 4, 7); a.str_d_reg(0, 5, 7)
    a.add_i(7, 7, 1)
    a.b("_bm_hn_cp_alt")

    # Multi-start EXP bootstrap solve
    a.label("_bm_exp_start")
    a.add_i(0, 27, CTX_TH_EXP)
    a.add_i(1, 27, CTX_TH_BOOT_EXP)
    a.movz(2, 1)
    a.ldr_x(3, 27, CTX_BOOT_MAX_ITER)
    a.ldr_d(0, SP, 352)
    a.bl("_solve_newton")
    a.str_d(0, SP, 392)                          # bll2
    a.str_x(1, SP, 400)                          # c2

    a.cbz(1, "_bm_exp_alt")
    a.ldr_d(1, SP, 376)                          # ll_bnd_exp
    a.ldr_d(2, 28, c.eps_1e2)
    a.fadd_d(1, 1, 2)
    a.fcmp_d(0, 1)
    a.b_cond("lt", "_bm_exp_alt")
    a.add_i(4, 27, CTX_TH_BOOT_EXP)
    a.add_i(5, 20, 1)
    a.ldr_d_reg(0, 4, 5)                         # tb_exp[P+1]
    a.ldr_d(1, 28, c.neg_three)
    a.fcmp_d(0, 1)
    a.b_cond("ge", "_bm_conv_chk")

    a.label("_bm_exp_alt")
    a.add_i(4, 27, CTX_BND_PAGE, shift12=True)
    a.add_i(0, 4, 256)                           # th_bnd_exp
    a.add_i(1, 4, 512)                           # th_alt
    a.movz(2, 1)
    a.ldr_x(3, 27, CTX_BOOT_MAX_ITER)
    a.ldr_d(0, SP, 352)
    a.bl("_solve_newton")                        # d0 = ell_alt, x1 = ec_alt
    a.ldr_d(1, SP, 392)                          # bll2
    a.fcmp_d(0, 1)
    a.b_cond("gt", "_bm_exp_take_alt")
    a.ldr_x(4, SP, 400)                          # c2
    a.cbnz(4, "_bm_conv_chk")
    a.cbz(1, "_bm_conv_chk")
    a.ldr_d(2, 28, c.eps_1e9)
    a.fsub_d(1, 1, 2)
    a.fcmp_d(0, 1)
    a.b_cond("lt", "_bm_conv_chk")

    a.label("_bm_exp_take_alt")
    a.str_x(1, SP, 400)                          # c2 = ec_alt
    a.add_i(4, 27, CTX_BND_PAGE, shift12=True)
    a.add_i(4, 4, 512)                           # th_alt
    a.add_i(5, 27, CTX_TH_BOOT_EXP)
    a.add_i(6, 20, 2)
    a.movz(7, 0)
    a.label("_bm_exp_cp_alt")
    a.cmp_r(7, 6)
    a.b_cond("ge", "_bm_conv_chk")
    a.ldr_d_reg(0, 4, 7); a.str_d_reg(0, 5, 7)
    a.add_i(7, 7, 1)
    a.b("_bm_exp_cp_alt")

    a.label("_bm_conv_chk")
    a.ldr_x(4, SP, 360)
    a.ldr_x(5, SP, 400)
    a.and_r(4, 4, 5)
    a.cbz(4, "_bm_store_b")
    a.ldr_x(5, 27, CTX_BOOT_CONV)
    a.add_i(5, 5, 1)
    a.str_x(5, 27, CTX_BOOT_CONV)

    # Store boot_b_hn[b] and boot_b_exp[b]
    a.label("_bm_store_b")
    a.ldr_x(4, SP, 344)                 # b_idx
    a.mul(5, 4, 20)                     # b * P
    a.ldr_x(6, 27, CTX_BOOT_B_HN)
    a.add_r(6, 6, 5, lsl=3)
    a.ldr_x(7, 27, CTX_BOOT_B_EXP)
    a.add_r(7, 7, 5, lsl=3)
    a.add_i(8, 27, CTX_TH_BOOT_HN)
    a.add_i(9, 27, CTX_TH_BOOT_EXP)
    a.movz(10, 0)
    a.label("_bm_cpb")
    a.cmp_r(10, 20)
    a.b_cond("ge", "_bm_scores_hn")
    a.ldr_d_reg(0, 8, 10); a.str_d_reg(0, 6, 10)
    a.ldr_d_reg(1, 9, 10); a.str_d_reg(1, 7, 10)
    a.add_i(10, 10, 1)
    a.b("_bm_cpb")

    # HN bootstrap 7 draws -> boot_hn_draws[b*7..b*7+6]
    a.label("_bm_scores_hn")
    a.add_i(0, 27, CTX_TH_BOOT_HN)
    a.ldr_x(1, 27, CTX_TMP_JLMS)
    a.ldr_x(2, 27, CTX_TMP_BC)
    a.bl("_compute_scores_hn")

    a.ldr_x(4, SP, 344)                 # b_idx
    a.movz(5, 7)
    a.mul(5, 4, 5)                      # b * 7
    a.ldr_x(6, SP, 320)                 # boot_hn_draws
    a.add_r(25, 6, 5, lsl=3)            # x25 = &boot_hn_draws[b*7]

    a.add_i(7, 27, CTX_TH_BOOT_HN)
    a.add_r(8, 7, 20, lsl=3)
    a.ldr_q(0, 8, 0)
    a.bl("_exp_2d")                     # [bsig, blam]
    a.fmov_d(16, 0)
    a.ins_d(17, 0, 0, 1)
    a.str_d(16, 25, 0)                  # [0] bsig
    a.str_d(17, 25, 8)                  # [1] blam
    a.ldr_d(1, 28, c.one)
    a.fmadd_d(2, 17, 17, 1)
    a.fsqrt_d(2, 2)
    a.fmul_d(3, 17, 16)
    a.fdiv_d(3, 3, 2)
    a.str_d(3, 25, 16)                  # [2] bsu
    a.ldr_x(8, 27, CTX_Y1_COL); a.ldr_d_reg(2, 7, 8)
    a.ldr_x(8, 27, CTX_Y2_COL); a.ldr_d_reg(3, 7, 8)
    a.fadd_d(2, 2, 3)
    a.fdiv_d(2, 1, 2)
    a.str_d(2, 25, 48)                  # [6] brts

    a.ldr_x(0, 27, CTX_TMP_JLMS)
    a.ldr_x(1, 27, CTX_OWN_ACT)
    a.ldr_x(2, 27, CTX_W_ACT)
    a.ldr_x(3, 27, CTX_ACT_N)
    a.bl("_weighted_group_means")
    a.str_d(0, 25, 24)                  # [3] bmj

    a.ldr_x(0, 27, CTX_TMP_BC)
    a.ldr_x(1, 27, CTX_OWN_ACT)
    a.ldr_x(2, 27, CTX_W_ACT)
    a.ldr_x(3, 27, CTX_ACT_N)
    a.bl("_weighted_group_means")
    a.str_d(0, 25, 32)                  # [4] bmb
    a.fsub_d(1, 1, 2)
    a.str_d(1, 25, 40)                  # [5] bnp - bfp

    # EXP bootstrap 7 draws -> boot_exp_draws[b*7..b*7+6]
    a.add_i(0, 27, CTX_TH_BOOT_EXP)
    a.ldr_x(1, 27, CTX_TMP_JLMS)
    a.ldr_x(2, 27, CTX_TMP_BC)
    a.bl("_compute_scores_exp")

    a.ldr_x(4, SP, 344)
    a.movz(5, 7)
    a.mul(5, 4, 5)
    a.ldr_x(6, SP, 328)                 # boot_exp_draws
    a.add_r(26, 6, 5, lsl=3)            # x26 = &boot_exp_draws[b*7]

    a.add_i(7, 27, CTX_TH_BOOT_EXP)
    a.add_r(8, 7, 20, lsl=3)
    a.ldr_q(0, 8, 0)
    a.bl("_exp_2d")                     # [bsv, bsu]
    a.fmov_d(16, 0)                     # bsv
    a.ins_d(17, 0, 0, 1)                # bsu
    a.str_d(17, 26, 0)                  # [0] bsu_e
    a.str_d(16, 26, 8)                  # [1] bsv_e
    a.fdiv_d(2, 17, 16)
    a.str_d(2, 26, 16)                  # [2] lam_eq
    a.ldr_d(1, 28, c.one)
    a.ldr_x(8, 27, CTX_Y1_COL); a.ldr_d_reg(2, 7, 8)
    a.ldr_x(8, 27, CTX_Y2_COL); a.ldr_d_reg(3, 7, 8)
    a.fadd_d(2, 2, 3)
    a.fdiv_d(2, 1, 2)
    a.str_d(2, 26, 48)                  # [6] brts_e

    a.ldr_x(0, 27, CTX_TMP_JLMS)
    a.ldr_x(1, 27, CTX_OWN_ACT)
    a.ldr_x(2, 27, CTX_W_ACT)
    a.ldr_x(3, 27, CTX_ACT_N)
    a.bl("_weighted_group_means")
    a.str_d(0, 26, 24)                  # [3] bmj

    a.ldr_x(0, 27, CTX_TMP_BC)
    a.ldr_x(1, 27, CTX_OWN_ACT)
    a.ldr_x(2, 27, CTX_W_ACT)
    a.ldr_x(3, 27, CTX_ACT_N)
    a.bl("_weighted_group_means")
    a.str_d(0, 26, 32)                  # [4] bmb
    a.fsub_d(1, 1, 2)
    a.str_d(1, 26, 40)                  # [5] bnp - bfp

    a.ldr_x(4, SP, 344)
    a.add_i(4, 4, 1)
    a.str_x(4, SP, 344)
    a.b("_boot_loop")

    # 5. Compute Bootstrap SEs (ddof=1 if B > 1)
    a.label("_boot_se")
    a.cmp_i(21, 1)
    a.b_cond("le", "_stop_timer")
    a.ucvtf_d(16, 21)                   # B
    a.sub_i(4, 21, 1)
    a.ucvtf_d(17, 4)                    # B - 1
    a.ldr_d(1, 28, c.one)
    a.fdiv_d(16, 1, 16)                 # inv_B
    a.fdiv_d(17, 1, 17)                 # inv_Bm1

    # se_beta_hn = out_mem + 448 + 2*P*8; se_beta_exp = out_mem + 448 + 4*P*8
    a.ldr_x(4, 27, CTX_OUT_MEM)
    a.add_i(4, 4, 448)
    a.add_r(5, 4, 20, lsl=4)            # se_beta_hn (+2*P*8)
    a.add_r(6, 5, 20, lsl=4)            # se_beta_exp (+4*P*8)
    a.ldr_x(7, 27, CTX_BOOT_B_HN)
    a.ldr_x(8, 27, CTX_BOOT_B_EXP)
    a.movz(9, 0)                        # j = 0
    a.label("_bse_bj")
    a.cmp_r(9, 20)
    a.b_cond("ge", "_bse_7")
    a.ldr_d(0, 28, c.zero)              # mh
    a.ldr_d(1, 28, c.zero)              # me
    a.movz(10, 0)
    a.label("_bse_bm")
    a.cmp_r(10, 21)
    a.b_cond("ge", "_bse_bv_init")
    a.madd(11, 10, 20, 9)
    a.ldr_d_reg(2, 7, 11); a.fadd_d(0, 0, 2)
    a.ldr_d_reg(3, 8, 11); a.fadd_d(1, 1, 3)
    a.add_i(10, 10, 1)
    a.b("_bse_bm")
    a.label("_bse_bv_init")
    a.fmul_d(0, 0, 16)
    a.fmul_d(1, 1, 16)
    a.ldr_d(4, 28, c.zero)              # vh
    a.ldr_d(5, 28, c.zero)              # ve
    a.movz(10, 0)
    a.label("_bse_bv")
    a.cmp_r(10, 21)
    a.b_cond("ge", "_bse_bst")
    a.madd(11, 10, 20, 9)
    a.ldr_d_reg(2, 7, 11); a.fsub_d(2, 2, 0); a.fmadd_d(4, 2, 2, 4)
    a.ldr_d_reg(3, 8, 11); a.fsub_d(3, 3, 1); a.fmadd_d(5, 3, 3, 5)
    a.add_i(10, 10, 1)
    a.b("_bse_bv")
    a.label("_bse_bst")
    a.fmul_d(4, 4, 17); a.fsqrt_d(4, 4); a.str_d_reg(4, 5, 9)
    a.fmul_d(5, 5, 17); a.fsqrt_d(5, 5); a.str_d_reg(5, 6, 9)
    a.add_i(9, 9, 1)
    a.b("_bse_bj")

    # 7 summary SEs into scalars[39..47]
    a.label("_bse_7")
    a.ldr_x(7, SP, 320)                 # boot_hn_draws
    a.ldr_x(8, SP, 328)                 # boot_exp_draws
    a.movz(12, 7)                       # stride 7
    a.movz(9, 0)                        # k = 0..6
    a.label("_bse_7k")
    a.cmp_i(9, 7)
    a.b_cond("ge", "_stop_timer")
    a.ldr_d(0, 28, c.zero)
    a.ldr_d(1, 28, c.zero)
    a.movz(10, 0)
    a.label("_bse_7m")
    a.cmp_r(10, 21)
    a.b_cond("ge", "_bse_7v_init")
    a.madd(11, 10, 12, 9)
    a.ldr_d_reg(2, 7, 11); a.fadd_d(0, 0, 2)
    a.ldr_d_reg(3, 8, 11); a.fadd_d(1, 1, 3)
    a.add_i(10, 10, 1)
    a.b("_bse_7m")
    a.label("_bse_7v_init")
    a.fmul_d(0, 0, 16)
    a.fmul_d(1, 1, 16)
    a.ldr_d(4, 28, c.zero)
    a.ldr_d(5, 28, c.zero)
    a.movz(10, 0)
    a.label("_bse_7v")
    a.cmp_r(10, 21)
    a.b_cond("ge", "_bse_7st")
    a.madd(11, 10, 12, 9)
    a.ldr_d_reg(2, 7, 11); a.fsub_d(2, 2, 0); a.fmadd_d(4, 2, 2, 4)
    a.ldr_d_reg(3, 8, 11); a.fsub_d(3, 3, 1); a.fmadd_d(5, 3, 3, 5)
    a.add_i(10, 10, 1)
    a.b("_bse_7v")
    a.label("_bse_7st")
    a.fmul_d(4, 4, 17); a.fsqrt_d(4, 4)
    a.fmul_d(5, 5, 17); a.fsqrt_d(5, 5)
    # Store se_hn_7[k] -> scalars[39 + k]
    a.add_i(13, 9, 39)
    a.str_d_reg(4, 24, 13)
    # If k == 0 -> scalars[46] = se_exp_7[0]; if k == 5 -> scalars[47] = se_exp_7[5]
    a.cbnz(9, "_bse_chk5")
    a.str_d(5, 24, 46 * 8)
    a.label("_bse_chk5")
    a.cmp_i(9, 5)
    a.b_cond("ne", "_bse_7next")
    a.str_d(5, 24, 47 * 8)
    a.label("_bse_7next")
    a.add_i(9, 9, 1)
    a.b("_bse_7k")

    # =========================================================================
    # TIMED COMPUTE KERNEL STOP + POST-COMPUTE FINITENESS GUARD + WRITE
    # =========================================================================
    a.label("_stop_timer")
    a.isb()
    a.mrs_cntvct(4)
    a.ldr_x(5, 27, CTX_T0)
    a.ldr_x(6, 27, CTX_FREQ)
    a.sub_r(4, 4, 5)                    # ticks
    a.udiv(7, 4, 6)
    a.msub(8, 7, 6, 4)
    a.mov_imm64(9, 1000000000)
    a.mul(7, 7, 9)
    a.mul(8, 8, 9)
    a.udiv(8, 8, 6)
    a.add_r(7, 7, 8)                    # x7 = elapsed_ns

    # Post-compute output finiteness guard BEFORE ftruncate/write (Hardening Rule #3)
    a.ldr_x(8, 27, CTX_OUT_MEM)
    a.add_i(9, 8, 64)                   # all_out
    a.ldr_x(10, 27, CTX_OUT_DOUBLES)
    a.mov_imm64(11, 0x7FF)
    a.movz(12, 0)
    a.label("_out_fin_l")
    a.cmp_r(12, 10)
    a.b_cond("ge", "_write_out")
    a.ldr_x_reg(13, 9, 12)
    a.lsr_i(13, 13, 52)
    a.and_r(13, 13, 11)
    a.cmp_r(13, 11)
    a.b_cond("eq", "_fail_11")
    a.add_i(12, 12, 1)
    a.b("_out_fin_l")

    # Populate 64-byte OutputHeader
    a.label("_write_out")
    a.mov_imm64(9, OUTPUT_MAGIC)
    a.str_x(9, 8, 0)
    a.movz(9, VERSION_NUM)
    a.str_w(9, 8, 8)
    a.str_w(XZR, 8, 12)                 # flags = 0
    a.str_w(19, 8, 16)                  # N
    a.str_w(20, 8, 20)                  # P
    a.str_w(21, 8, 24)                  # B
    a.ldr_x(9, 27, CTX_G); a.str_w(9, 8, 28)
    a.str_x(7, 8, 32)                   # elapsed_ns
    a.ldr_x(9, 27, CTX_HN_ITERS);  a.str_w(9, 8, 40)
    a.ldr_x(9, 27, CTX_EXP_ITERS); a.str_w(9, 8, 44)
    a.ldr_x(9, 27, CTX_HN_CONV);   a.str_w(9, 8, 48)
    a.ldr_x(9, 27, CTX_EXP_CONV);  a.str_w(9, 8, 52)
    a.ldr_x(9, 27, CTX_BOOT_CONV); a.str_x(9, 8, 56)

    # ftruncate(out_fd, 0) ONLY AFTER aliasing guard & finiteness check pass!
    a.ldr_x(19, 27, CTX_OUT_FD)
    a.mov_r(0, 19)
    a.movz(1, 0)
    a.movz(16, SYS_FTRUNCATE)
    a.svc(0x80)
    a.b_cond("cs", "_fail_8")

    a.mov_r(0, 19)
    a.ldr_x(1, 27, CTX_OUT_MEM)
    a.ldr_x(2, 27, CTX_OUT_BYTES)
    a.bl("_write_all")
    a.cbz(0, "_fail_8")

    a.mov_r(0, 19)
    a.movz(16, SYS_CLOSE)
    a.svc(0x80)
    a.b_cond("cs", "_fail_8")

    a.movz(0, 0)
    a.b("_exit")

    for code in range(1, 12):
        a.label(f"_fail_{code}")
        a.movz(0, code)
        a.b("_exit")


def build() -> dict[str, int]:
    a = Arm64Asm()
    c = Consts(a)
    emit_main(a, c)
    emit_math_probe(a)
    emit_io_helpers(a)
    emit_ln_2d(a, c)
    emit_log1p_neg_2d(a, c)
    emit_exp_2d(a, c)
    emit_erfcx_2d(a, c)
    emit_log_phi_mills_2d(a, c)
    emit_log_phi_only_2d(a, c)
    emit_compute_resid(a)
    emit_matvec_xt_1(a)
    emit_matvec_xt_3(a)
    emit_weighted_gram(a)
    emit_cholesky_solve(a, c)
    emit_eval_nll_hn(a, c)
    emit_eval_fgh_hn(a, c)
    emit_eval_nll_exp(a, c)
    emit_eval_fgh_exp(a, c)
    emit_clamp_and_gnorm(a, c)
    emit_solve_newton(a, c)
    emit_compute_scores(a, c)
    emit_weighted_group_means(a, c)
    emit_compact_active(a)
    return a.write_macho(DIST_BIN, entry_label="_main")


if __name__ == "__main__":
    info = build()
    print(
        f"Emitted {DIST_BIN.relative_to(REPO_ROOT)}: "
        f"{info['binary_bytes']} B (text={info['text_bytes']} B, "
        f"const={info['const_bytes']} B, insns={info['insn_count']})"
    )
    sys.exit(0)
