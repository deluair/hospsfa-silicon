#!/usr/bin/env python3
"""Run reproducible benchmark & empirical estimation across all 4 engines.

Engines benchmarked on the pinned CMS HCRIS FY2024 hospital cost dataset:
  1. hospsfa_arm64  : Raw standalone Apple Silicon ARM64+NEON Mach-O (zero libc/libm)
  2. hospsfa_c_simd : Fair clang -O3 -mcpu=native explicit <arm_neon.h> C SIMD
  3. hospsfa_c      : Fair clang -O3 -mcpu=native scalar C (no auto-vectorization)
  4. hospsfa_py     : NumPy/SciPy reference implementation

Writes real grounded JSON receipts to:
  - results/benchmark_receipt.json
  - results/empirical_results.json
"""

from __future__ import annotations

import hashlib
import json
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
from baselines.hospsfa_py import read_output_bin

DATA_BIN = REPO_ROOT / "data" / "hospsfa_input.bin"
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


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    waterfall = json.loads(WATERFALL_JSON.read_text(encoding="utf-8"))
    feat_names = waterfall["feature_names"]

    arm_bin = DIST_DIR / "hospsfa_arm64"
    csimd_bin = DIST_DIR / "hospsfa_c_simd"
    cscal_bin = DIST_DIR / "hospsfa_c"
    py_script = REPO_ROOT / "baselines" / "hospsfa_py.py"

    # Warmup + 7 timed repeats for native binaries; 1 timed run for Python/SciPy (~55s)
    arm_out = RESULTS_DIR / "arm64_out.bin"
    csimd_out = RESULTS_DIR / "c_simd_out.bin"
    cscal_out = RESULTS_DIR / "c_scalar_out.bin"
    py_out = RESULTS_DIR / "py_out.bin"

    # Warmup native binaries
    for exe, out in ((arm_bin, arm_out), (csimd_bin, csimd_out), (cscal_bin, cscal_out)):
        subprocess.run([str(exe), str(DATA_BIN), str(out)], check=True, capture_output=True)

    arm_ms, arm_res = run_bench([str(arm_bin)], arm_out, repeats=7)
    csimd_ms, csimd_res = run_bench([str(csimd_bin)], csimd_out, repeats=7)
    cscal_ms, _cscal_res = run_bench([str(cscal_bin)], cscal_out, repeats=5)
    py_ms, py_res = run_bench([sys.executable, str(py_script)], py_out, repeats=1)

    med_arm = statistics.median(arm_ms)
    med_csimd = statistics.median(csimd_ms)
    med_cscal = statistics.median(cscal_ms)
    med_py = statistics.median(py_ms)

    # Parity table vs C SIMD and Python/SciPy
    parity_keys = (
        "scalars", "beta_ols", "beta_hn", "se_beta_hn", "beta_exp", "se_beta_exp",
        "jlms_hn", "bc_hn", "jlms_exp", "bc_exp", "ey1_hn", "ey2_hn",
        "boot_hn_draws", "boot_exp_draws",
    )
    parity_vs_csimd = {
        k: float(np.max(np.abs(arm_res[k] - csimd_res[k]))) for k in parity_keys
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

    empirical = {
        "dataset": waterfall["source"],
        "N": int(arm_res["N"]),
        "P": int(arm_res["P"]),
        "B": int(arm_res["B"]),
        "G_states": int(arm_res["G"]),
        "ownership_counts": waterfall["ownership_counts"],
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
            "se_rts_at_mean": float(sc[45]),
            "ci95_rts_at_mean": ci95(bhn[:, 6]),
            "mean_elast_discharges": float(sc[19]),
            "mean_elast_outpatient": float(sc[20]),
            "gnorm_inf": float(sc[21]),
            "beta": {feat_names[j]: float(arm_res["beta_hn"][j]) for j in range(len(feat_names))},
            "se_beta": {feat_names[j]: float(arm_res["se_beta_hn"][j]) for j in range(len(feat_names))},
        },
        "exponential": {
            "log_likelihood": float(sc[22]),
            "aic": float(2 * (arm_res["P"] + 2) - 2 * sc[22]),
            "lr_stat_vs_ols": float(sc[26]),
            "kodde_palm_p_value": kp_p_exp,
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
            "ci95_rts_at_mean": ci95(bexp[:, 6]),
            "mean_elast_discharges": float(sc[36]),
            "mean_elast_outpatient": float(sc[37]),
            "gnorm_inf": float(sc[38]),
            "beta": {feat_names[j]: float(arm_res["beta_exp"][j]) for j in range(len(feat_names))},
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

    # Clean up temporary binary dumps in results/ (keep only arm64_out.bin for figure plotting or remove after)
    for tmp in (csimd_out, cscal_out, py_out):
        if tmp.exists():
            tmp.unlink()

    print(
        f"BENCHMARK COMPLETE ({receipt['hardware']['cpu']}):\n"
        f"  hospsfa_arm64 : {med_arm:8.2f} ms ({arm_bin.stat().st_size} B, {neon_insns}/{total_insns} NEON insns)\n"
        f"  hospsfa_c_simd: {med_csimd:8.2f} ms -> ARM64 speedup = {med_csimd/med_arm:.2f}x\n"
        f"  hospsfa_c     : {med_cscal:8.2f} ms -> ARM64 speedup = {med_cscal/med_arm:.2f}x\n"
        f"  hospsfa_py    : {med_py:8.2f} ms -> ARM64 speedup = {med_py/med_arm:.2f}x\n"
        f"  max parity diff vs c_simd (scalars): {parity_vs_csimd['scalars']:.3e}\n"
        f"  max parity diff vs python (scalars): {parity_vs_py['scalars']:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
