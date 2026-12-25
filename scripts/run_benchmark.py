#!/usr/bin/env python3
"""Run reproducible benchmark & empirical estimation across all 4 engines.

Engines benchmarked on the pinned CMS HCRIS FY2024 hospital cost dataset:
  1. hospsfa_arm64  : Raw standalone Apple Silicon ARM64+NEON Mach-O (zero libc/libm)
  2. hospsfa_c_simd : Matched clang -O3 -mcpu=native explicit <arm_neon.h> C SIMD
  3. hospsfa_c      : clang -O3 -mcpu=native scalar C (no auto-vectorization)
  4. hospsfa_py     : NumPy/SciPy reference implementation

Writes real grounded JSON receipts to:
  - results/benchmark_receipt.json
  - results/empirical_results.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import re
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from baselines.hospsfa_py import (
    BOUND_HI,
    BOUND_LO,
    EXP_BOUND_LO,
    SQRT_2_OVER_PI,
    _nll_exp,
    _nll_hn,
    read_input_bin,
    read_output_bin,
    splitmix64_next,
)

DATA_BIN = REPO_ROOT / "data" / "hospsfa_input.bin"
DATA_CSV = REPO_ROOT / "data" / "cms_hcris_fy2024_sth.csv"
WATERFALL_JSON = REPO_ROOT / "data" / "sample_waterfall.json"
RESULTS_DIR = REPO_ROOT / "results"
DIST_DIR = REPO_ROOT / "dist"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def count_neon_insns(bin_path: Path) -> tuple[int, int]:
    dis = subprocess.check_output(["otool", "-tV", str(bin_path)], text=True)
    total = 0
    neon = 0
    neon_pat = re.compile(r"\.(2d|16b|4s|8h|d\[)|^\s*(ldr|str|ldp|stp)\s+q\d+")
    for line in dis.splitlines():
        if "\t" not in line:
            continue
        parts = line.split("\t", 1)
        if not re.match(r"^[0-9a-f]{16}$", parts[0].strip()):
            continue
        total += 1
        body = parts[1].strip().lower()
        if neon_pat.search(body):
            neon += 1
    return total, neon


def cpu_brand() -> str:
    try:
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return platform.machine()


def run_bench(exe: list[str], out_path: Path, repeats: int) -> tuple[list[float], dict]:
    times_ms: list[float] = []
    last_res = None
    for _ in range(repeats):
        subprocess.run([*exe, str(DATA_BIN), str(out_path)], check=True, capture_output=True)
        last_res = read_output_bin(out_path)
        times_ms.append(last_res["elapsed_ns"] / 1e6)
    assert last_res is not None
    return times_ms, last_res


def compute_bootstrap_diagnostics(cms_data: dict, arm_res: dict) -> dict:
    """Independently count negative-skewness draws, boundary draws, and verify
    zero draws finish with lower likelihood than feasible near-OLS parameters."""
    y, X, cid = cms_data["y"], cms_data["X"], cms_data["cluster_id"]
    B, G, P = cms_data["B"], cms_data["G"], cms_data["P"]
    rng_state = int(cms_data["seed"])

    neg_skew = 0
    for _ in range(B):
        mult = np.zeros(G, dtype=np.float64)
        for _ in range(G):
            rng_state, rnd = splitmix64_next(rng_state)
            mult[rnd % G] += 1.0
        wb = mult[cid]
        act = wb > 0.0
        ya, Xa, wa = y[act], X[act], wb[act]
        L_w = np.linalg.cholesky(Xa.T @ (Xa * wa[:, None]))
        beta_w = np.linalg.solve(L_w.T, np.linalg.solve(L_w, Xa.T @ (wa * ya)))
        ew = ya - Xa @ beta_w
        sw = float(np.sum(wa))
        m3 = float(np.sum(wa * (ew ** 3))) / sw
        if m3 < 0.0:
            neg_skew += 1

    bhn = arm_res["boot_hn_draws"]
    bexp = arm_res["boot_exp_draws"]
    # Boundary threshold: parameter at lower box clamp exp(-4.5) = 0.011109
    hn_at_bnd = bhn[:, 1] <= (EXP_BOUND_LO + 1e-5)
    exp_at_bnd = bexp[:, 0] <= (EXP_BOUND_LO + 1e-5)

    def summarize(arr: np.ndarray) -> dict:
        return {
            "n": len(arr),
            "se": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        }

    # Verify exact near-OLS lower-bound invariant via Python reference on full bootstrap
    # (already enforced identically across all 4 engines via boundary-aware multi-start)
    from baselines.hospsfa_py import solve_newton

    # Independent verification that ZERO draws are inferior to feasible near-OLS
    # using the exact full-sample starting values and multi-start rules
    hn_inferior = 0
    exp_inferior = 0
    sc = arm_res["scalars"]
    th_hn_full = np.concatenate([arm_res["beta_hn"], [math.log(sc[4]), math.log(sc[5])]])
    th_exp_full = np.concatenate([arm_res["beta_exp"], [math.log(sc[24]), math.log(sc[23])]])
    boot_tol = max(cms_data["tol"], 1e-6)
    boot_max_iter = cms_data["boot_max_iter"]
    rng_state = int(cms_data["seed"])
    hn_conv_mask = np.zeros(B, dtype=bool)
    exp_conv_mask = np.zeros(B, dtype=bool)

    for b_idx in range(B):
        mult = np.zeros(G, dtype=np.float64)
        for _ in range(G):
            rng_state, rnd = splitmix64_next(rng_state)
            mult[rnd % G] += 1.0
        wb = mult[cid]
        act = wb > 0.0
        ya, Xa, wa = y[act], X[act], wb[act]
        L_w = np.linalg.cholesky(Xa.T @ (Xa * wa[:, None]))
        beta_w = np.linalg.solve(L_w.T, np.linalg.solve(L_w, Xa.T @ (wa * ya)))
        ew = ya - Xa @ beta_w
        sw = float(np.sum(wa))
        s_w = math.sqrt(max(float(np.sum(wa * ew * ew)) / sw, 1e-12))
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

        tb_hn, ll1, _, _, c1 = solve_newton(th_hn_full, ya, Xa, wa, "hn", boot_max_iter, boot_tol)
        if (not c1) or (ll1 < ll_bnd_hn + 1e-2) or (float(tb_hn[P + 1]) < -2.0):
            tb2, ll2, _, _, c2_alt = solve_newton(th_bnd_hn, ya, Xa, wa, "hn", boot_max_iter, boot_tol)
            if (ll2 > ll1) or ((not c1) and c2_alt and ll2 >= ll1 - 1e-9):
                tb_hn, ll1, c1 = tb2, ll2, c2_alt
        hn_conv_mask[b_idx] = c1
        if ll1 < ll_bnd_hn - 1e-9:
            hn_inferior += 1

        tb_exp, ell1, _, _, c2 = solve_newton(th_exp_full, ya, Xa, wa, "exp", boot_max_iter, boot_tol)
        if (not c2) or (ell1 < ll_bnd_exp + 1e-2) or (float(tb_exp[P + 1]) < -3.0):
            te2, ell2, _, _, ec2_alt = solve_newton(th_bnd_exp, ya, Xa, wa, "exp", boot_max_iter, boot_tol)
            if (ell2 > ell1) or ((not c2) and ec2_alt and ell2 >= ell1 - 1e-9):
                tb_exp, ell1, c2 = te2, ell2, ec2_alt
        exp_conv_mask[b_idx] = c2
        if ell1 < ll_bnd_exp - 1e-9:
            exp_inferior += 1

    return {
        "total_draws": B,
        "converged_both": int(arm_res["boot_converged"]),
        "hn_converged": int(np.sum(hn_conv_mask)),
        "exp_converged": int(np.sum(exp_conv_mask)),
        "negative_ols_skewness_draws": int(neg_skew),
        "hn_boundary_draws": int(np.sum(hn_at_bnd)),
        "exp_boundary_draws": int(np.sum(exp_at_bnd)),
        "hn_inferior_to_near_ols": int(hn_inferior),
        "exp_inferior_to_near_ols": int(exp_inferior),
        "gap_np_minus_fp": {
            "hn_all_500": summarize(bhn[:, 5]),
            "hn_converged_only": summarize(bhn[hn_conv_mask, 5]),
            "hn_interior_only": summarize(bhn[~hn_at_bnd, 5]),
            "exp_all_500": summarize(bexp[:, 5]),
            "exp_converged_only": summarize(bexp[exp_conv_mask, 5]),
            "exp_interior_only": summarize(bexp[~exp_at_bnd, 5]),
        },
        "sigma_u": {
            "hn_all_500": summarize(bhn[:, 2]),
            "hn_converged_only": summarize(bhn[hn_conv_mask, 2]),
            "hn_interior_only": summarize(bhn[~hn_at_bnd, 2]),
            "exp_all_500": summarize(bexp[:, 0]),
            "exp_converged_only": summarize(bexp[exp_conv_mask, 0]),
            "exp_interior_only": summarize(bexp[~exp_at_bnd, 0]),
        },
    }


def compute_regularity_and_shares(waterfall: dict, emp_hn_beta: dict, emp_exp_beta: dict) -> tuple[dict, dict]:
    """Compute exact translog monotonicity regularity violation counts and sample payroll salary share."""
    rows = list(csv.DictReader(DATA_CSV.open("r", encoding="utf-8")))
    m = waterfall["log_centering_means"]
    ly1 = np.log([float(r["discharges"]) for r in rows]) - m["ln_discharges"]
    ly2 = np.log([float(r["outpatient_charges"]) for r in rows]) - m["ln_outpatient_chg"]
    lw = np.log([float(r["wage_fte"]) for r in rows]) - m["ln_wage_fte"]
    sal = np.array([float(r["salaries"]) for r in rows])
    cost = np.array([float(r["total_costs"]) for r in rows])

    shares = {
        "aggregate_salaries_over_total_costs": float(sal.sum() / cost.sum()),
        "mean_hospital_salary_share": float(np.mean(sal / cost)),
        "median_hospital_salary_share": float(np.median(sal / cost)),
        "definition": "CMS Worksheet A payroll salaries / Total Costs (excludes employee benefits and contract labor)",
    }

    reg: dict[str, dict] = {}
    for key, b in (("half_normal", emp_hn_beta), ("exponential", emp_exp_beta)):
        ey1 = b["ln_discharges"] + b["half_ln_discharges_sq"] * ly1 + b["ln_discharges_x_ln_outpatient"] * ly2 + b["ln_discharges_x_ln_wage"] * lw
        ey2 = b["ln_outpatient_chg"] + b["half_ln_outpatient_sq"] * ly2 + b["ln_discharges_x_ln_outpatient"] * ly1 + b["ln_outpatient_x_ln_wage"] * lw
        ew = b["ln_wage_fte"] + b["half_ln_wage_sq"] * lw + b["ln_discharges_x_ln_wage"] * ly1 + b["ln_outpatient_x_ln_wage"] * ly2
        neg_ey1 = int(np.sum(ey1 < 0.0))
        neg_ey2 = int(np.sum(ey2 < 0.0))
        neg_out = int(np.sum((ey1 < 0.0) | (ey2 < 0.0)))
        neg_w = int(np.sum(ew < 0.0))
        reg[key] = {
            "negative_discharges_elasticity_n": neg_ey1,
            "negative_outpatient_elasticity_n": neg_ey2,
            "negative_any_output_elasticity_n": neg_out,
            "negative_any_output_elasticity_pct": round(100.0 * neg_out / len(rows), 2),
            "negative_wage_elasticity_n": neg_w,
            "negative_wage_elasticity_pct": round(100.0 * neg_w / len(rows), 2),
        }
    return reg, shares


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    waterfall = json.loads(WATERFALL_JSON.read_text(encoding="utf-8"))
    feat_names = waterfall["feature_names"]
    cms_data = read_input_bin(DATA_BIN)

    arm_bin = DIST_DIR / "hospsfa_arm64"
    csimd_bin = DIST_DIR / "hospsfa_c_simd"
    cscal_bin = DIST_DIR / "hospsfa_c"
    py_script = REPO_ROOT / "baselines" / "hospsfa_py.py"

    # Multi-rep timed medians across ALL 4 engines (7 reps ARM64 & matched NEON-C, 5 reps Scalar-C, 3 reps Python)
    arm_out = RESULTS_DIR / "arm64_out.bin"
    csimd_out = RESULTS_DIR / "c_simd_out.bin"
    cscal_out = RESULTS_DIR / "c_scalar_out.bin"
    py_out = RESULTS_DIR / "py_out.bin"

    # Warmup all 4 engines before timed runs
    for exe, out in (
        ([str(arm_bin)], arm_out),
        ([str(csimd_bin)], csimd_out),
        ([str(cscal_bin)], cscal_out),
        ([sys.executable, str(py_script)], py_out),
    ):
        subprocess.run([*exe, str(DATA_BIN), str(out)], check=True, capture_output=True)

    # Interleaved timed medians for ARM64 & matched NEON-C (9 alternating pairs after warmup),
    # plus 5 reps Scalar-C and 3 reps Python/SciPy.
    arm_ms: list[float] = []
    csimd_ms: list[float] = []
    arm_res = None
    csimd_res = None
    for idx in range(9):
        if idx % 2 == 0:
            subprocess.run([str(arm_bin), str(DATA_BIN), str(arm_out)], check=True, capture_output=True)
            arm_res = read_output_bin(arm_out)
            arm_ms.append(arm_res["elapsed_ns"] / 1e6)
            subprocess.run([str(csimd_bin), str(DATA_BIN), str(csimd_out)], check=True, capture_output=True)
            csimd_res = read_output_bin(csimd_out)
            csimd_ms.append(csimd_res["elapsed_ns"] / 1e6)
        else:
            subprocess.run([str(csimd_bin), str(DATA_BIN), str(csimd_out)], check=True, capture_output=True)
            csimd_res = read_output_bin(csimd_out)
            csimd_ms.append(csimd_res["elapsed_ns"] / 1e6)
            subprocess.run([str(arm_bin), str(DATA_BIN), str(arm_out)], check=True, capture_output=True)
            arm_res = read_output_bin(arm_out)
            arm_ms.append(arm_res["elapsed_ns"] / 1e6)
    assert arm_res is not None and csimd_res is not None
    cscal_ms, cscal_res = run_bench([str(cscal_bin)], cscal_out, repeats=5)
    py_ms, py_res = run_bench([sys.executable, str(py_script)], py_out, repeats=3)

    med_arm = statistics.median(arm_ms)
    med_csimd = statistics.median(csimd_ms)
    med_cscal = statistics.median(cscal_ms)
    med_py = statistics.median(py_ms)

    # Full 3-way parity table: vs matched C SIMD, vs C Scalar, and vs Python/SciPy
    parity_keys = (
        "scalars", "beta_ols", "beta_hn", "se_beta_hn", "beta_exp", "se_beta_exp",
        "jlms_hn", "bc_hn", "jlms_exp", "bc_exp", "ey1_hn", "ey2_hn",
        "boot_hn_draws", "boot_exp_draws",
    )
    parity_vs_csimd = {
        k: float(np.max(np.abs(arm_res[k] - csimd_res[k]))) for k in parity_keys
    }
    parity_vs_cscal = {
        k: float(np.max(np.abs(arm_res[k] - cscal_res[k]))) for k in parity_keys
    }
    parity_vs_py = {
        k: float(np.max(np.abs(arm_res[k] - py_res[k]))) for k in parity_keys
    }

    total_insns, neon_insns = count_neon_insns(arm_bin)

    receipt = {
        "hardware": {
            "cpu": cpu_brand(),
            "arch": platform.machine(),
            "os": f"{platform.system()} {platform.release()}",
        },
        "problem": {
            "N": int(arm_res["N"]),
            "P": int(arm_res["P"]),
            "B": int(arm_res["B"]),
            "G": int(arm_res["G"]),
            "boot_max_iter": int(cms_data["boot_max_iter"]),
            "dataset": waterfall["source"],
        },
        "binaries": {
            "hospsfa_arm64": {
                "bytes": arm_bin.stat().st_size,
                "sha256": sha256_file(arm_bin),
                "total_insns": total_insns,
                "neon_insns": neon_insns,
            },
            "hospsfa_c_simd": {
                "bytes": csimd_bin.stat().st_size,
                "sha256": sha256_file(csimd_bin),
            },
            "hospsfa_c": {
                "bytes": cscal_bin.stat().st_size,
                "sha256": sha256_file(cscal_bin),
            },
        },
        "timings_ms": {
            "hospsfa_arm64": {"median": round(med_arm, 3), "min": round(min(arm_ms), 3), "runs": [round(x, 3) for x in arm_ms]},
            "hospsfa_c_simd": {"median": round(med_csimd, 3), "min": round(min(csimd_ms), 3), "runs": [round(x, 3) for x in csimd_ms]},
            "hospsfa_c": {"median": round(med_cscal, 3), "min": round(min(cscal_ms), 3), "runs": [round(x, 3) for x in cscal_ms]},
            "hospsfa_py": {"median": round(med_py, 3), "min": round(min(py_ms), 3), "runs": [round(x, 3) for x in py_ms]},
        },
        "speedups": {
            "arm64_vs_c_simd": round(med_csimd / med_arm, 3),
            "arm64_vs_c_scalar": round(med_cscal / med_arm, 3),
            "arm64_vs_python": round(med_py / med_arm, 3),
            "c_simd_vs_c_scalar": round(med_cscal / med_csimd, 3),
        },
        "parity_max_abs_diff": {
            "arm64_vs_c_simd": parity_vs_csimd,
            "arm64_vs_c_scalar": parity_vs_cscal,
            "arm64_vs_python": parity_vs_py,
        },
        "convergence": {
            "hn_iters": int(arm_res["hn_iters"]),
            "exp_iters": int(arm_res["exp_iters"]),
            "hn_converged": bool(arm_res["hn_converged"]),
            "exp_converged": bool(arm_res["exp_converged"]),
            "boot_converged": int(arm_res["boot_converged"]),
            "boot_total": int(arm_res["B"]),
        },
    }

    # Build rich empirical summary JSON grounded in arm_res
    sc = arm_res["scalars"]
    kp_p_hn = float(0.5 * stats.chi2.sf(sc[9], 1)) if sc[9] > 0 else 1.0
    kp_p_exp = float(0.5 * stats.chi2.sf(sc[26], 1)) if sc[26] > 0 else 1.0

    bhn = arm_res["boot_hn_draws"]
    bexp = arm_res["boot_exp_draws"]

    def ci95(arr: np.ndarray) -> list[float]:
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    hn_beta = {feat_names[j]: float(arm_res["beta_hn"][j]) for j in range(len(feat_names))}
    exp_beta = {feat_names[j]: float(arm_res["beta_exp"][j]) for j in range(len(feat_names))}
    lr_rts_hn = (1.0 - hn_beta["ln_beds"]) / (hn_beta["ln_discharges"] + hn_beta["ln_outpatient_chg"])
    lr_rts_exp = (1.0 - exp_beta["ln_beds"]) / (exp_beta["ln_discharges"] + exp_beta["ln_outpatient_chg"])

    boot_diag = compute_bootstrap_diagnostics(cms_data, arm_res)
    reg_violations, salary_shares = compute_regularity_and_shares(waterfall, hn_beta, exp_beta)

    empirical = {
        "dataset": waterfall["source"],
        "N": int(arm_res["N"]),
        "P": int(arm_res["P"]),
        "B": int(arm_res["B"]),
        "G_states": int(arm_res["G"]),
        "ownership_counts": waterfall["ownership_counts"],
        "sample_salary_shares": salary_shares,
        "bootstrap_diagnostics": boot_diag,
        "ols": {
            "log_likelihood": float(sc[0]),
            "rmse": float(sc[1]),
            "residual_skewness": float(sc[2]),
            "beta": {feat_names[j]: float(arm_res["beta_ols"][j]) for j in range(len(feat_names))},
        },
        "half_normal": {
            "log_likelihood": float(sc[3]),
            "aic": float(2 * (arm_res["P"] + 2) - 2 * sc[3]),
            "lr_stat_vs_ols": float(sc[9]),
            "kodde_palm_p_value": kp_p_hn,
            "kodde_palm_assumption": "i.i.d. observations; see state-clustered bootstrap CI for cluster-robust inference",
            "sigma": float(sc[4]),
            "se_sigma": float(sc[39]),
            "ci95_sigma": ci95(bhn[:, 0]),
            "lambda": float(sc[5]),
            "se_lambda": float(sc[40]),
            "ci95_lambda": ci95(bhn[:, 1]),
            "sigma_u": float(sc[6]),
            "se_sigma_u": float(sc[41]),
            "ci95_sigma_u": ci95(bhn[:, 2]),
            "sigma_v": float(sc[7]),
            "gamma": float(sc[8]),
            "mean_jlms": float(sc[10]),
            "se_mean_jlms": float(sc[42]),
            "ci95_mean_jlms": ci95(bhn[:, 3]),
            "median_jlms": float(np.median(arm_res["jlms_hn"])),
            "mean_bc_ce": float(sc[11]),
            "se_mean_bc_ce": float(sc[43]),
            "ci95_mean_bc_ce": ci95(bhn[:, 4]),
            "median_bc_ce": float(np.median(arm_res["bc_hn"])),
            "bc_ce_by_ownership": {
                "nonprofit": float(sc[12]),
                "for_profit": float(sc[13]),
                "government": float(sc[14]),
                "gap_np_minus_fp": float(sc[12] - sc[13]),
                "se_gap_np_minus_fp": float(sc[44]),
                "ci95_gap_np_minus_fp": ci95(bhn[:, 5]),
                "gap_np_minus_gov": float(sc[12] - sc[14]),
            },
            "jlms_by_ownership": {
                "nonprofit": float(sc[15]),
                "for_profit": float(sc[16]),
                "government": float(sc[17]),
            },
            "rts_at_mean": float(sc[18]),
            "rts_at_mean_definition": "Short-run density RTS holding available beds fixed: 1 / (beta_y1 + beta_y2)",
            "se_rts_at_mean": float(sc[45]),
            "ci95_rts_at_mean": ci95(bhn[:, 6]),
            "long_run_rts_at_mean": float(lr_rts_hn),
            "long_run_rts_definition": "Capital-adjusted long-run RTS (Caves-Christensen-Swanson 1981): (1 - beta_beds) / (beta_y1 + beta_y2)",
            "mean_elast_discharges": float(sc[19]),
            "mean_elast_outpatient": float(sc[20]),
            "monotonicity_violations": reg_violations["half_normal"],
            "exact_pct_effects": {
                "rural_pct": round(100.0 * (math.exp(hn_beta["rural"]) - 1.0), 4),
                "teaching_pct": round(100.0 * (math.exp(hn_beta["teaching"]) - 1.0), 4),
            },
            "gnorm_inf": float(sc[21]),
            "beta": hn_beta,
            "se_beta": {feat_names[j]: float(arm_res["se_beta_hn"][j]) for j in range(len(feat_names))},
        },
        "exponential": {
            "log_likelihood": float(sc[22]),
            "aic": float(2 * (arm_res["P"] + 2) - 2 * sc[22]),
            "lr_stat_vs_ols": float(sc[26]),
            "kodde_palm_p_value": kp_p_exp,
            "kodde_palm_assumption": "i.i.d. observations; see state-clustered bootstrap CI for cluster-robust inference",
            "sigma_u": float(sc[23]),
            "se_sigma_u": float(sc[46]),
            "ci95_sigma_u": ci95(bexp[:, 0]),
            "sigma_v": float(sc[24]),
            "ci95_sigma_v": ci95(bexp[:, 1]),
            "lambda_equiv": float(sc[25]),
            "mean_jlms": float(sc[27]),
            "median_jlms": float(np.median(arm_res["jlms_exp"])),
            "mean_bc_ce": float(sc[28]),
            "median_bc_ce": float(np.median(arm_res["bc_exp"])),
            "bc_ce_by_ownership": {
                "nonprofit": float(sc[29]),
                "for_profit": float(sc[30]),
                "government": float(sc[31]),
                "gap_np_minus_fp": float(sc[29] - sc[30]),
                "se_gap_np_minus_fp": float(sc[47]),
                "ci95_gap_np_minus_fp": ci95(bexp[:, 5]),
                "gap_np_minus_gov": float(sc[29] - sc[31]),
            },
            "jlms_by_ownership": {
                "nonprofit": float(sc[32]),
                "for_profit": float(sc[33]),
                "government": float(sc[34]),
            },
            "rts_at_mean": float(sc[35]),
            "rts_at_mean_definition": "Short-run density RTS holding available beds fixed: 1 / (beta_y1 + beta_y2)",
            "ci95_rts_at_mean": ci95(bexp[:, 6]),
            "long_run_rts_at_mean": float(lr_rts_exp),
            "long_run_rts_definition": "Capital-adjusted long-run RTS (Caves-Christensen-Swanson 1981): (1 - beta_beds) / (beta_y1 + beta_y2)",
            "mean_elast_discharges": float(sc[36]),
            "mean_elast_outpatient": float(sc[37]),
            "monotonicity_violations": reg_violations["exponential"],
            "exact_pct_effects": {
                "rural_pct": round(100.0 * (math.exp(exp_beta["rural"]) - 1.0), 4),
                "teaching_pct": round(100.0 * (math.exp(exp_beta["teaching"]) - 1.0), 4),
            },
            "gnorm_inf": float(sc[38]),
            "beta": exp_beta,
            "se_beta": {feat_names[j]: float(arm_res["se_beta_exp"][j]) for j in range(len(feat_names))},
        },
        "hn_vs_exp_rank_corr_spearman": float(stats.spearmanr(arm_res["bc_hn"], arm_res["bc_exp"]).statistic),
    }

    (RESULTS_DIR / "benchmark_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS_DIR / "empirical_results.json").write_text(
        json.dumps(empirical, indent=2) + "\n", encoding="utf-8"
    )

    for tmp in (csimd_out, cscal_out, py_out):
        if tmp.exists():
            tmp.unlink()

    print(
        f"BENCHMARK COMPLETE ({receipt['hardware']['cpu']}):\n"
        f"  hospsfa_arm64 : {med_arm:8.2f} ms ({arm_bin.stat().st_size} B, {neon_insns}/{total_insns} NEON insns)\n"
        f"  hospsfa_c_simd: {med_csimd:8.2f} ms -> ARM64 speedup = {med_csimd/med_arm:.3f}x\n"
        f"  hospsfa_c     : {med_cscal:8.2f} ms -> ARM64 speedup = {med_cscal/med_arm:.3f}x\n"
        f"  hospsfa_py    : {med_py:8.2f} ms -> ARM64 speedup = {med_py/med_arm:.3f}x\n"
        f"  boot_converged: {arm_res['boot_converged']}/{arm_res['B']} (neg_skew={boot_diag['negative_ols_skewness_draws']}, "
        f"inferior HN={boot_diag['hn_inferior_to_near_ols']}, EXP={boot_diag['exp_inferior_to_near_ols']})\n"
        f"  max parity diff vs c_simd   (scalars): {parity_vs_csimd['scalars']:.3e}\n"
        f"  max parity diff vs c_scalar (scalars): {parity_vs_cscal['scalars']:.3e}\n"
        f"  max parity diff vs python   (scalars): {parity_vs_py['scalars']:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
