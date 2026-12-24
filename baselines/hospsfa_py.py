#!/usr/bin/env python3
"""Reference Python/NumPy/SciPy implementation of Hospital Cost SFA.

Implements the exact binary input/output contract shared with the C scalar,
C NEON SIMD, and standalone ARM64+NEON Mach-O kernels:
  - OLS + COLS initialization
  - Normal/Half-Normal MLE (Aigner-Lovell-Schmidt 1977) with exact analytic
    gradient & Hessian damped Newton-Raphson
  - Normal/Exponential MLE (Meeusen-van den Broeck 1977) with exact analytic
    gradient & Hessian damped Newton-Raphson
  - Hospital-level JLMS (1982) E[u_i | eps_i] and Battese-Coelli (1988)
    E[exp(-u_i) | eps_i] cost efficiency scores
  - Translog output cost elasticities & Returns to Scale (RTS)
  - State-clustered pairs bootstrap (B replications, SplitMix64 RNG)
"""

from __future__ import annotations

import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import special, stats

INPUT_MAGIC = 0x41465350534F4801
OUTPUT_MAGIC = 0x54554F4146535048
VERSION = 1

LOG_HALF_PI_HALF = 0.5 * math.log(math.pi / 2.0)
LOG_2PI_HALF = 0.5 * math.log(2.0 * math.pi)
BOUND_LO = -4.5
BOUND_HI = 4.0
EXP_BOUND_LO = math.exp(BOUND_LO)
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def log_phi(z: np.ndarray) -> np.ndarray:
    return special.log_ndtr(z)


def inv_mills(z: np.ndarray) -> np.ndarray:
    """Stable inverse Mills ratio phi(z) / Phi(z) across all z in [-40, +40]."""
    lp = special.log_ndtr(z)
    log_pdf = -LOG_2PI_HALF - 0.5 * z * z
    return np.exp(log_pdf - lp)


def splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return state, z


def _nll_hn(theta: np.ndarray, y: np.ndarray, X: np.ndarray, w: np.ndarray) -> float:
    P = X.shape[1]
    b = theta[:P]
    ls = float(theta[P])
    ll = float(theta[P + 1])
    sig = math.exp(ls)
    lam = math.exp(ll)
    s = (y - X @ b) / sig
    z = lam * s
    lp = log_phi(z)
    return float(-np.sum(w * (-ls - LOG_HALF_PI_HALF - 0.5 * s * s + lp)))


def _fgh_hn(
    theta: np.ndarray, y: np.ndarray, X: np.ndarray, w: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    P = X.shape[1]
    b = theta[:P]
    ls = float(theta[P])
    ll = float(theta[P + 1])
    sig = math.exp(ls)
    lam = math.exp(ll)
    inv_s = 1.0 / sig

    s = (y - X @ b) * inv_s
    z = lam * s
    lp = log_phi(z)
    h = inv_mills(z)
    q = h * (z + h)

    nll = float(-np.sum(w * (-ls - LOG_HALF_PI_HALF - 0.5 * s * s + lp)))

    d = (-s + lam * h) * inv_s
    g = np.empty(P + 2, dtype=np.float64)
    g[:P] = X.T @ (w * d)
    zh = z * h
    g[P] = float(np.sum(w * (1.0 - s * s + zh)))
    g[P + 1] = float(np.sum(w * (-zh)))

    a_bb = (1.0 + lam * lam * q) * (inv_s * inv_s)
    a_bl = (lam * inv_s) * (h - z * q)
    a_bs = (2.0 * inv_s) * s - a_bl
    t = z * (h - z * q)

    H = np.empty((P + 2, P + 2), dtype=np.float64)
    Xw = X * (w * a_bb)[:, None]
    H[:P, :P] = X.T @ Xw
    H[:P, P] = X.T @ (w * a_bs)
    H[P, :P] = H[:P, P]
    H[:P, P + 1] = X.T @ (w * a_bl)
    H[P + 1, :P] = H[:P, P + 1]
    H[P, P] = float(np.sum(w * (2.0 * s * s - t)))
    H[P, P + 1] = float(np.sum(w * t))
    H[P + 1, P] = H[P, P + 1]
    H[P + 1, P + 1] = float(np.sum(w * (-t)))
    return nll, g, H


def _nll_exp(theta: np.ndarray, y: np.ndarray, X: np.ndarray, w: np.ndarray) -> float:
    P = X.shape[1]
    b = theta[:P]
    lv = float(theta[P])
    lu = float(theta[P + 1])
    sv = math.exp(lv)
    su = math.exp(lu)
    rho = sv / su
    s = (y - X @ b) / sv
    a = s - rho
    lp = log_phi(a)
    return float(np.sum(w * (lu - 0.5 * rho * rho + rho * s - lp)))


def _fgh_exp(
    theta: np.ndarray, y: np.ndarray, X: np.ndarray, w: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    P = X.shape[1]
    b = theta[:P]
    lv = float(theta[P])
    lu = float(theta[P + 1])
    sv = math.exp(lv)
    su = math.exp(lu)
    inv_sv = 1.0 / sv
    rho = sv / su

    s = (y - X @ b) * inv_sv
    a = s - rho
    lp = log_phi(a)
    h = inv_mills(a)
    q = h * (a + h)

    nll = float(np.sum(w * (lu - 0.5 * rho * rho + rho * s - lp)))

    d = (h - rho) * inv_sv
    g = np.empty(P + 2, dtype=np.float64)
    g[:P] = X.T @ (w * d)
    sp = s + rho
    g[P] = float(np.sum(w * (-rho * rho + sp * h)))
    g[P + 1] = float(np.sum(w * (1.0 + rho * rho - rho * s - rho * h)))

    a_bb = q * (inv_sv * inv_sv)
    a_bv = (-h + sp * q) * inv_sv
    a_bu = (rho * inv_sv) * (1.0 - q)

    H = np.empty((P + 2, P + 2), dtype=np.float64)
    H[:P, :P] = X.T @ (X * (w * a_bb)[:, None])
    H[:P, P] = X.T @ (w * a_bv)
    H[P, :P] = H[:P, P]
    H[:P, P + 1] = X.T @ (w * a_bu)
    H[P + 1, :P] = H[:P, P + 1]
    H[P, P] = float(np.sum(w * (-2.0 * rho * rho + (-s + rho) * h + sp * sp * q)))
    H[P, P + 1] = float(np.sum(w * (2.0 * rho * rho - rho * h - rho * sp * q)))
    H[P + 1, P] = H[P, P + 1]
    H[P + 1, P + 1] = float(np.sum(w * (-2.0 * rho * rho + rho * s + rho * h + rho * rho * q)))
    return nll, g, H


def _clamp_theta(th: np.ndarray, P: int) -> np.ndarray:
    out = th.copy()
    out[P] = min(BOUND_HI, max(BOUND_LO, float(out[P])))
    out[P + 1] = min(BOUND_HI, max(BOUND_LO, float(out[P + 1])))
    return out


def _projected_gnorm(th: np.ndarray, g: np.ndarray, P: int) -> float:
    gp = g.copy()
    for idx in (P, P + 1):
        if (th[idx] <= BOUND_LO + 1e-12 and gp[idx] > 0.0) or (
            th[idx] >= BOUND_HI - 1e-12 and gp[idx] < 0.0
        ):
            gp[idx] = 0.0
    return float(np.max(np.abs(gp)))


def solve_newton(
    theta0: np.ndarray,
    y: np.ndarray,
    X: np.ndarray,
    w: np.ndarray,
    model: str,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, float, float, int, bool]:
    P = X.shape[1]
    dim = P + 2
    fgh_fn = _fgh_hn if model == "hn" else _fgh_exp
    nll_fn = _nll_hn if model == "hn" else _nll_exp

    th = _clamp_theta(theta0, P)
    converged = False
    iters = 0
    f_val, g, H = fgh_fn(th, y, X, w)
    gnorm = _projected_gnorm(th, g, P)

    for it in range(max_iter):
        iters = it
        if gnorm < tol:
            converged = True
            break

        # Active-set Projected Newton for box constraints on variance params (P, P+1)
        g_eff = g.copy()
        H_eff = H.copy()
        for idx in (P, P + 1):
            if (th[idx] <= BOUND_LO + 1e-12 and g[idx] > 0.0) or (
                th[idx] >= BOUND_HI - 1e-12 and g[idx] < 0.0
            ):
                g_eff[idx] = 0.0
                H_eff[idx, :] = 0.0
                H_eff[:, idx] = 0.0
                H_eff[idx, idx] = 1.0

        # Damped Cholesky solve (H_eff + mu * I) delta = -g_eff
        delta = None
        mu = 0.0
        eye = np.eye(dim, dtype=np.float64)
        for attempt in range(13):
            try:
                L = np.linalg.cholesky(H_eff + mu * eye)
                if np.min(np.diag(L)) <= 1e-12:
                    raise np.linalg.LinAlgError("small pivot")
                tmp = np.linalg.solve(L, -g_eff)
                delta = np.linalg.solve(L.T, tmp)
                break
            except np.linalg.LinAlgError:
                mu = 1e-8 if attempt == 0 else mu * 10.0

        if delta is None or not np.all(np.isfinite(delta)):
            gn = float(np.linalg.norm(g_eff))
            delta = -g_eff / max(1.0, gn)

        # Clip extreme step size
        max_step = float(np.max(np.abs(delta)))
        if max_step > 2.0:
            delta = delta * (2.0 / max_step)

        slope = float(np.dot(g_eff, delta))
        if slope >= 0.0:
            gn = float(np.linalg.norm(g_eff))
            delta = -g_eff / max(1.0, gn)
            slope = float(np.dot(g_eff, delta))

        # Armijo backtracking line search (with ULP rounding tolerance near optimum)
        f_tol = 1e-12 * (1.0 + abs(f_val))
        alpha = 1.0
        accepted = False
        th_best = th
        for _ in range(16):
            cand = _clamp_theta(th + alpha * delta, P)
            f_cand = nll_fn(cand, y, X, w)
            if math.isfinite(f_cand) and f_cand <= f_val + 1e-4 * alpha * slope + f_tol:
                th_best = cand
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            if float(np.max(np.abs(alpha * delta))) < 1e-12 or gnorm < 1e-5:
                converged = gnorm < 1e-4
                break
            # Small gradient step fallback
            cand = _clamp_theta(th - 1e-6 * g_eff / max(1.0, float(np.linalg.norm(g_eff))), P)
            f_cand = nll_fn(cand, y, X, w)
            if math.isfinite(f_cand) and f_cand < f_val:
                th_best = cand
            else:
                converged = gnorm < 1e-4
                break

        step_diff = float(np.max(np.abs(th_best - th)))
        th = th_best
        f_val, g, H = fgh_fn(th, y, X, w)
        gnorm = _projected_gnorm(th, g, P)
        iters = it + 1
        if gnorm < tol or (step_diff < 1e-10 and gnorm < 1e-5):
            converged = True
            break

    return th, -f_val, gnorm, iters, converged


def compute_scores_hn(
    theta: np.ndarray, y: np.ndarray, X: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    P = X.shape[1]
    b = theta[:P]
    sig = math.exp(float(theta[P]))
    lam = math.exp(float(theta[P + 1]))
    sv = sig / math.sqrt(1.0 + lam * lam)
    su = lam * sv
    eps = y - X @ b
    mu_star = eps * (su * su) / (sig * sig)
    sig_star = su * sv / sig
    r = mu_star / sig_star
    h = inv_mills(r)
    jlms = sig_star * (h + r)
    bc = np.exp(log_phi(r - sig_star) - log_phi(r) - mu_star + 0.5 * sig_star * sig_star)
    return jlms, bc


def compute_scores_exp(
    theta: np.ndarray, y: np.ndarray, X: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    P = X.shape[1]
    b = theta[:P]
    sv = math.exp(float(theta[P]))
    su = math.exp(float(theta[P + 1]))
    eps = y - X @ b
    mu_star = eps - (sv * sv) / su
    r = mu_star / sv
    h = inv_mills(r)
    jlms = sv * (h + r)
    bc = np.exp(log_phi(r - sv) - log_phi(r) - mu_star + 0.5 * sv * sv)
    return jlms, bc


def weighted_group_means(
    vals: np.ndarray, own: np.ndarray, w: np.ndarray
) -> tuple[float, float, float, float]:
    w_all = float(np.sum(w))
    m_all = float(np.sum(w * vals)) / max(1.0, w_all)
    out = [m_all]
    for grp in (0, 1, 2):
        mask = own == grp
        wg = float(np.sum(w[mask]))
        mg = float(np.sum(w[mask] * vals[mask])) / wg if wg > 0.0 else m_all
        out.append(mg)
    return out[0], out[1], out[2], out[3]


def read_input_bin(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) < 96:
        raise ValueError("Input file < 96 bytes")
    hdr = struct.unpack("<QIIIIIIQIIIIIIIIII dQ".replace(" ", ""), raw[:96])
    (
        magic, version, flags, N, P, B, G, seed, max_iter, boot_max_iter,
        y1_col, y2_col, y1y1_col, y2y2_col, y1y2_col, y1w_col, y2w_col, w_col,
        tol, reserved,
    ) = hdr
    if magic != INPUT_MAGIC or version != VERSION or flags != 0 or reserved != 0:
        raise ValueError("Invalid header")
    expected = 96 + 8 * (P + 2) * N
    if len(raw) != expected:
        raise ValueError(f"Size mismatch: {len(raw)} != {expected}")
    off = 96
    y = np.frombuffer(raw, dtype="<f8", count=N, offset=off).copy()
    off += 8 * N
    X_col = np.frombuffer(raw, dtype="<f8", count=P * N, offset=off).reshape(P, N).copy()
    X = X_col.T.copy()
    off += 8 * P * N
    cluster_id = np.frombuffer(raw, dtype="<u4", count=N, offset=off).copy()
    off += 4 * N
    ownership = np.frombuffer(raw, dtype="<u4", count=N, offset=off).copy()
    return {
        "N": N, "P": P, "B": B, "G": G, "seed": seed,
        "max_iter": max_iter, "boot_max_iter": boot_max_iter,
        "y1_col": y1_col, "y2_col": y2_col,
        "y1y1_col": y1y1_col, "y2y2_col": y2y2_col,
        "y1y2_col": y1y2_col, "y1w_col": y1w_col,
        "y2w_col": y2w_col, "w_col": w_col, "tol": tol,
        "y": y, "X": X, "cluster_id": cluster_id, "ownership": ownership,
    }


def run_estimation(data: dict[str, Any]) -> dict[str, Any]:
    N, P, B, G = data["N"], data["P"], data["B"], data["G"]
    y, X = data["y"], data["X"]
    cluster_id, own = data["cluster_id"], data["ownership"]
    tol = data["tol"]
    max_iter = data["max_iter"]
    boot_max_iter = data["boot_max_iter"]
    w_ones = np.ones(N, dtype=np.float64)

    t0 = time.perf_counter_ns()

    # 1. OLS via normal equations Cholesky
    XtX = X.T @ X
    Xty = X.T @ y
    L_ols = np.linalg.cholesky(XtX)
    beta_ols = np.linalg.solve(L_ols.T, np.linalg.solve(L_ols, Xty))
    resid_ols = y - X @ beta_ols
    m2 = float(np.mean(resid_ols * resid_ols))
    s_ols = math.sqrt(m2)
    m3 = float(np.mean(resid_ols ** 3))
    ols_skew = m3 / (s_ols ** 3) if s_ols > 0 else 0.0
    ll_ols = float(-N * (LOG_2PI_HALF + math.log(s_ols) + 0.5))

    # 2. COLS starting values
    c_skew = math.sqrt(2.0 / math.pi) * (4.0 / math.pi - 1.0)
    if m3 > 0.0:
        su0 = max((m3 / c_skew) ** (1.0 / 3.0), 0.1 * s_ols)
        su0 = min(su0, 1.5 * s_ols)
    else:
        su0 = 0.5 * s_ols
    sv0_sq = max(m2 - (1.0 - 2.0 / math.pi) * su0 * su0, 0.05 * m2)
    sv0 = math.sqrt(sv0_sq)
    sig0 = math.hypot(su0, sv0)
    lam0 = max(su0 / sv0, 0.25)

    th0_hn = np.empty(P + 2, dtype=np.float64)
    th0_hn[:P] = beta_ols
    th0_hn[0] -= math.sqrt(2.0 / math.pi) * su0
    th0_hn[P] = math.log(sig0)
    th0_hn[P + 1] = math.log(lam0)

    th_hn, ll_hn, gnorm_hn, hn_iters, hn_conv = solve_newton(
        th0_hn, y, X, w_ones, "hn", max_iter, tol
    )

    th0_exp = np.empty(P + 2, dtype=np.float64)
    th0_exp[:P] = beta_ols
    th0_exp[0] -= 0.5 * s_ols
    th0_exp[P] = math.log(0.75 * s_ols)
    th0_exp[P + 1] = math.log(0.5 * s_ols)

    th_exp, ll_exp, gnorm_exp, exp_iters, exp_conv = solve_newton(
        th0_exp, y, X, w_ones, "exp", max_iter, tol
    )

    # 3. Full-sample derived parameters & scores
    sig_hn = math.exp(float(th_hn[P]))
    lam_hn = math.exp(float(th_hn[P + 1]))
    sv_hn = sig_hn / math.sqrt(1.0 + lam_hn * lam_hn)
    su_hn = lam_hn * sv_hn
    gamma_hn = (su_hn * su_hn) / (sig_hn * sig_hn)
    lr_hn = 2.0 * (ll_hn - ll_ols)

    jlms_hn, bc_hn = compute_scores_hn(th_hn, y, X)
    m_jlms_hn, jlms_np_hn, jlms_fp_hn, jlms_gov_hn = weighted_group_means(jlms_hn, own, w_ones)
    m_bc_hn, bc_np_hn, bc_fp_hn, bc_gov_hn = weighted_group_means(bc_hn, own, w_ones)

    b_hn = th_hn[:P]
    y1c, y2c = data["y1_col"], data["y2_col"]
    y11c, y22c, y12c = data["y1y1_col"], data["y2y2_col"], data["y1y2_col"]
    y1wc, y2wc, wc = data["y1w_col"], data["y2w_col"], data["w_col"]

    ey1_hn = b_hn[y1c] + b_hn[y11c] * X[:, y1c] + b_hn[y12c] * X[:, y2c] + b_hn[y1wc] * X[:, wc]
    ey2_hn = b_hn[y2c] + b_hn[y22c] * X[:, y2c] + b_hn[y12c] * X[:, y1c] + b_hn[y2wc] * X[:, wc]
    mean_ey1_hn = float(np.mean(ey1_hn))
    mean_ey2_hn = float(np.mean(ey2_hn))
    rts_mean_hn = 1.0 / (float(b_hn[y1c]) + float(b_hn[y2c]))

    sv_exp = math.exp(float(th_exp[P]))
    su_exp = math.exp(float(th_exp[P + 1]))
    lam_eq_exp = su_exp / sv_exp
    lr_exp = 2.0 * (ll_exp - ll_ols)

    jlms_exp, bc_exp = compute_scores_exp(th_exp, y, X)
    m_jlms_exp, jlms_np_exp, jlms_fp_exp, jlms_gov_exp = weighted_group_means(jlms_exp, own, w_ones)
    m_bc_exp, bc_np_exp, bc_fp_exp, bc_gov_exp = weighted_group_means(bc_exp, own, w_ones)

    b_exp = th_exp[:P]
    ey1_exp = b_exp[y1c] + b_exp[y11c] * X[:, y1c] + b_exp[y12c] * X[:, y2c] + b_exp[y1wc] * X[:, wc]
    ey2_exp = b_exp[y2c] + b_exp[y22c] * X[:, y2c] + b_exp[y12c] * X[:, y1c] + b_exp[y2wc] * X[:, wc]
    mean_ey1_exp = float(np.mean(ey1_exp))
    mean_ey2_exp = float(np.mean(ey2_exp))
    rts_mean_exp = 1.0 / (float(b_exp[y1c]) + float(b_exp[y2c]))

    # 4. State-clustered pairs bootstrap (B replications, SplitMix64)
    rng_state = int(data["seed"])
    boot_hn_draws = np.zeros((B, 7), dtype=np.float64)
    boot_exp_draws = np.zeros((B, 7), dtype=np.float64)
    boot_b_hn = np.zeros((B, P), dtype=np.float64)
    boot_b_exp = np.zeros((B, P), dtype=np.float64)
    boot_conv = 0
    boot_tol = max(tol, 1e-6)

    for b_idx in range(B):
        mult = np.zeros(G, dtype=np.float64)
        for _ in range(G):
            rng_state, rnd = splitmix64_next(rng_state)
            mult[rnd % G] += 1.0
        wb = mult[cluster_id]

        # Compact active rows (w > 0) for fair algorithmic parity with native kernels
        act = wb > 0.0
        ya = y[act]
        Xa = X[act]
        wa = wb[act]
        oa = own[act]

        # Weighted OLS for feasible near-OLS boundary candidates
        try:
            L_w = np.linalg.cholesky(Xa.T @ (Xa * wa[:, None]))
            beta_w = np.linalg.solve(L_w.T, np.linalg.solve(L_w, Xa.T @ (wa * ya)))
        except np.linalg.LinAlgError:
            beta_w = beta_ols
        ew = ya - Xa @ beta_w
        sw = float(np.sum(wa))
        m2_w = float(np.sum(wa * ew * ew)) / max(1.0, sw)
        s_w = math.sqrt(max(m2_w, 1e-12))
        ln_sw = min(BOUND_HI, max(BOUND_LO, math.log(s_w)))

        th_bnd_hn = np.empty(P + 2, dtype=np.float64)
        th_bnd_hn[:P] = beta_w
        th_bnd_hn[0] -= SQRT_2_OVER_PI * EXP_BOUND_LO * s_w
        th_bnd_hn[P] = ln_sw
        th_bnd_hn[P + 1] = BOUND_LO
        ll_bnd_hn = -_nll_hn(th_bnd_hn, ya, Xa, wa)

        th_bnd_exp = np.empty(P + 2, dtype=np.float64)
        th_bnd_exp[:P] = beta_w
        th_bnd_exp[0] -= EXP_BOUND_LO
        th_bnd_exp[P] = ln_sw
        th_bnd_exp[P + 1] = BOUND_LO
        ll_bnd_exp = -_nll_exp(th_bnd_exp, ya, Xa, wa)

        # Boundary-aware multi-start HN solve
        tb_hn, ll_b_hn, _, _, c1 = solve_newton(th_hn, ya, Xa, wa, "hn", boot_max_iter, boot_tol)
        if (not c1) or (ll_b_hn < ll_bnd_hn + 1e-2) or (float(tb_hn[P + 1]) < -2.0):
            tb2, ll2, _, _, c2_alt = solve_newton(th_bnd_hn, ya, Xa, wa, "hn", boot_max_iter, boot_tol)
            if (ll2 > ll_b_hn) or ((not c1) and c2_alt and ll2 >= ll_b_hn - 1e-9):
                tb_hn, ll_b_hn, c1 = tb2, ll2, c2_alt

        # Boundary-aware multi-start EXP solve
        tb_exp, ll_b_exp, _, _, c2 = solve_newton(th_exp, ya, Xa, wa, "exp", boot_max_iter, boot_tol)
        if (not c2) or (ll_b_exp < ll_bnd_exp + 1e-2) or (float(tb_exp[P + 1]) < -3.0):
            te2, ell2, _, _, ec2_alt = solve_newton(th_bnd_exp, ya, Xa, wa, "exp", boot_max_iter, boot_tol)
            if (ell2 > ll_b_exp) or ((not c2) and ec2_alt and ell2 >= ll_b_exp - 1e-9):
                tb_exp, ll_b_exp, c2 = te2, ell2, ec2_alt

        if c1 and c2:
            boot_conv += 1

        boot_b_hn[b_idx] = tb_hn[:P]
        boot_b_exp[b_idx] = tb_exp[:P]

        bsig = math.exp(float(tb_hn[P]))
        blam = math.exp(float(tb_hn[P + 1]))
        bsu = blam * bsig / math.sqrt(1.0 + blam * blam)
        bj_hn, bbc_hn = compute_scores_hn(tb_hn, ya, Xa)
        bmj_hn, _, _, _ = weighted_group_means(bj_hn, oa, wa)
        bmb_hn, bnp_hn, bfp_hn, _ = weighted_group_means(bbc_hn, oa, wa)
        brts_hn = 1.0 / (float(tb_hn[y1c]) + float(tb_hn[y2c]))
        boot_hn_draws[b_idx] = [bsig, blam, bsu, bmj_hn, bmb_hn, bnp_hn - bfp_hn, brts_hn]

        bsv_e = math.exp(float(tb_exp[P]))
        bsu_e = math.exp(float(tb_exp[P + 1]))
        bj_e, bbc_e = compute_scores_exp(tb_exp, ya, Xa)
        bmj_e, _, _, _ = weighted_group_means(bj_e, oa, wa)
        bmb_e, bnp_e, bfp_e, _ = weighted_group_means(bbc_e, oa, wa)
        brts_e = 1.0 / (float(tb_exp[y1c]) + float(tb_exp[y2c]))
        boot_exp_draws[b_idx] = [bsu_e, bsv_e, bsu_e / bsv_e, bmj_e, bmb_e, bnp_e - bfp_e, brts_e]

    ddof = 1 if B > 1 else 0
    if B > 1:
        se_beta_hn = np.std(boot_b_hn, axis=0, ddof=ddof)
        se_beta_exp = np.std(boot_b_exp, axis=0, ddof=ddof)
        se_hn_7 = np.std(boot_hn_draws, axis=0, ddof=ddof)
        se_exp_7 = np.std(boot_exp_draws, axis=0, ddof=ddof)
    else:
        se_beta_hn = np.zeros(P, dtype=np.float64)
        se_beta_exp = np.zeros(P, dtype=np.float64)
        se_hn_7 = np.zeros(7, dtype=np.float64)
        se_exp_7 = np.zeros(7, dtype=np.float64)

    elapsed_ns = time.perf_counter_ns() - t0

    scalars = np.array([
        ll_ols, s_ols, ols_skew,
        ll_hn, sig_hn, lam_hn, su_hn, sv_hn, gamma_hn, lr_hn,
        m_jlms_hn, m_bc_hn, bc_np_hn, bc_fp_hn, bc_gov_hn,
        jlms_np_hn, jlms_fp_hn, jlms_gov_hn,
        rts_mean_hn, mean_ey1_hn, mean_ey2_hn, gnorm_hn,
        ll_exp, su_exp, sv_exp, lam_eq_exp, lr_exp,
        m_jlms_exp, m_bc_exp, bc_np_exp, bc_fp_exp, bc_gov_exp,
        jlms_np_exp, jlms_fp_exp, jlms_gov_exp,
        rts_mean_exp, mean_ey1_exp, mean_ey2_exp, gnorm_exp,
        se_hn_7[0], se_hn_7[1], se_hn_7[2], se_hn_7[3], se_hn_7[4], se_hn_7[5], se_hn_7[6],
        se_exp_7[0], se_exp_7[5],
    ], dtype=np.float64)
    assert len(scalars) == 48

    return {
        "N": N, "P": P, "B": B, "G": G,
        "elapsed_ns": elapsed_ns,
        "hn_iters": hn_iters, "exp_iters": exp_iters,
        "hn_converged": 1 if hn_conv else 0,
        "exp_converged": 1 if exp_conv else 0,
        "boot_converged": boot_conv,
        "scalars": scalars,
        "beta_ols": beta_ols,
        "beta_hn": b_hn,
        "se_beta_hn": se_beta_hn,
        "beta_exp": b_exp,
        "se_beta_exp": se_beta_exp,
        "jlms_hn": jlms_hn,
        "bc_hn": bc_hn,
        "jlms_exp": jlms_exp,
        "bc_exp": bc_exp,
        "ey1_hn": ey1_hn,
        "ey2_hn": ey2_hn,
        "boot_hn_draws": boot_hn_draws,
        "boot_exp_draws": boot_exp_draws,
    }


def write_output_bin(path: Path, res: dict[str, Any]) -> None:
    hdr = struct.pack(
        "<QIIIIIIQIIIIQ",
        OUTPUT_MAGIC,
        VERSION,
        0,
        res["N"],
        res["P"],
        res["B"],
        res["G"],
        res["elapsed_ns"],
        res["hn_iters"],
        res["exp_iters"],
        res["hn_converged"],
        res["exp_converged"],
        res["boot_converged"],
    )
    assert len(hdr) == 64
    with path.open("wb") as f:
        f.write(hdr)
        for key in (
            "scalars",
            "beta_ols", "beta_hn", "se_beta_hn", "beta_exp", "se_beta_exp",
            "jlms_hn", "bc_hn", "jlms_exp", "bc_exp", "ey1_hn", "ey2_hn",
            "boot_hn_draws", "boot_exp_draws",
        ):
            f.write(np.ascontiguousarray(res[key], dtype="<f8").tobytes())


def read_output_bin(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    hdr = struct.unpack("<QIIIIIIQIIIIQ", raw[:64])
    magic, version, flags, N, P, B, G, elapsed_ns, hn_it, exp_it, hn_c, exp_c, b_c = hdr
    assert magic == OUTPUT_MAGIC and version == VERSION and flags == 0
    off = 64

    def take(count: int) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw, dtype="<f8", count=count, offset=off).copy()
        off += 8 * count
        return arr

    out = {
        "N": N, "P": P, "B": B, "G": G,
        "elapsed_ns": elapsed_ns,
        "hn_iters": hn_it, "exp_iters": exp_it,
        "hn_converged": hn_c, "exp_converged": exp_c,
        "boot_converged": b_c,
        "scalars": take(48),
        "beta_ols": take(P),
        "beta_hn": take(P),
        "se_beta_hn": take(P),
        "beta_exp": take(P),
        "se_beta_exp": take(P),
        "jlms_hn": take(N),
        "bc_hn": take(N),
        "jlms_exp": take(N),
        "bc_exp": take(N),
        "ey1_hn": take(N),
        "ey2_hn": take(N),
        "boot_hn_draws": take(B * 7).reshape(B, 7),
        "boot_exp_draws": take(B * 7).reshape(B, 7),
    }
    assert off == len(raw), f"Output byte length mismatch: {off} != {len(raw)}"
    return out


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: hospsfa_py.py <input.bin> <output.bin>", file=sys.stderr)
        return 1
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    data = read_input_bin(in_path)
    res = run_estimation(data)
    write_output_bin(out_path, res)
    sc = res["scalars"]
    kp_hn = 0.5 * stats.chi2.sf(sc[9], 1) if sc[9] > 0 else 1.0
    kp_exp = 0.5 * stats.chi2.sf(sc[26], 1) if sc[26] > 0 else 1.0
    print(
        f"hospsfa_py: N={res['N']} P={res['P']} B={res['B']} "
        f"elapsed={res['elapsed_ns']/1e6:.2f}ms "
        f"HN(it={res['hn_iters']}, ll={sc[3]:.4f}, LR={sc[9]:.2f}, p={kp_hn:.2e}, lam={sc[5]:.4f}, su={sc[6]:.4f}, BC={sc[11]:.4f}, gap={sc[12]-sc[13]:+.4f}±{sc[44]:.4f}) "
        f"EXP(it={res['exp_iters']}, ll={sc[22]:.4f}, LR={sc[26]:.2f}, p={kp_exp:.2e}, su={sc[23]:.4f}, BC={sc[28]:.4f}, gap={sc[29]-sc[30]:+.4f}±{sc[47]:.4f}) "
        f"boot_conv={res['boot_converged']}/{res['B']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
