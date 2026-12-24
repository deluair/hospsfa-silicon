#!/usr/bin/env python3
"""Generate publication-grade header banner and 4-panel empirical+benchmark figure.

Strictly grounded in real JSON receipts (results/benchmark_receipt.json,
results/empirical_results.json) and binary kernel output (results/arm64_out.bin).
Zero fabricated metrics, zero premature badges.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from baselines.hospsfa_py import read_output_bin

RESULTS_DIR = REPO_ROOT / "results"
ASSETS_DIR = REPO_ROOT / "assets"
DATA_CSV = REPO_ROOT / "data" / "cms_hcris_fy2024_sth.csv"


def make_header(receipt: dict, emp: dict, out_data: dict) -> None:
    fig = plt.figure(figsize=(12.8, 3.6), dpi=200, facecolor="#0B132B")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#0B132B")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    # Real hospital log-discharges & log-costs normalized into right panel canvas
    rows = list(csv.DictReader(DATA_CSV.open("r", encoding="utf-8")))
    ly = np.log([float(r["discharges"]) for r in rows])
    lc = np.log([float(r["total_costs"]) for r in rows])
    bc = out_data["bc_exp"]

    # Map real scatter into x in [5.75, 9.65], y in [0.55, 3.15]
    x_norm = 5.75 + 3.9 * (ly - np.percentile(ly, 1)) / (np.percentile(ly, 99) - np.percentile(ly, 1))
    y_norm = 0.55 + 2.55 * (lc - np.percentile(lc, 1)) / (np.percentile(lc, 99) - np.percentile(lc, 1))
    mask = (x_norm >= 5.7) & (x_norm <= 9.7) & (y_norm >= 0.45) & (y_norm <= 3.25)

    # Subtle subtle frame lines
    for yv in np.linspace(0.6, 3.1, 5):
        ax.plot([5.65, 9.72], [yv, yv], color="#1C2541", lw=0.7, zorder=1)
    for xv in np.linspace(5.75, 9.65, 6):
        ax.plot([xv, xv], [0.5, 3.2], color="#1C2541", lw=0.7, zorder=1)

    sc = ax.scatter(
        x_norm[mask], y_norm[mask],
        c=bc[mask], cmap="viridis", s=5.5, alpha=0.52, edgecolors="none",
        vmin=0.55, vmax=0.95, zorder=2,
    )
    # Lower cost frontier envelope curve fitted to 5th percentile across discharge bins
    bins = np.linspace(5.75, 9.65, 18)
    bx, by = [], []
    for k in range(len(bins) - 1):
        m = mask & (x_norm >= bins[k]) & (x_norm < bins[k + 1])
        if np.sum(m) >= 15:
            bx.append(0.5 * (bins[k] + bins[k + 1]))
            by.append(float(np.percentile(y_norm[m], 5)))
    coef = np.polyfit(bx, by, 2)
    fx = np.linspace(min(bx), max(bx), 180)
    fy = np.polyval(coef, fx)
    ax.plot(fx, fy, color="#5BC0BE", lw=2.4, zorder=4)
    ax.plot(fx, fy, color="#5BC0BE", lw=6.0, alpha=0.18, zorder=3)
    ax.text(
        9.62, 0.56,
        f"CMS HCRIS FY2024 (N = {emp['N']:,})\nColor: Battese-Coelli Efficiency (Exp MLE)\nCurve: 5th-pct empirical cost envelope (quadratic fit)",
        color="#A8B8D0", fontsize=7.0, ha="right", va="bottom", family="sans-serif",
    )

    # Accent vertical bar
    ax.plot([0.38, 0.38], [0.65, 2.95], color="#5BC0BE", lw=4.0, solid_capstyle="round")

    # Typography on left
    ax.text(
        0.62, 2.55, "hospsfa-silicon",
        color="#FFFFFF", fontsize=30, fontweight="bold", va="center", family="sans-serif",
    )
    ax.text(
        0.62, 1.92,
        "Hospital Cost Stochastic Frontier Analysis\non Raw Apple Silicon ARM64 + NEON",
        color="#D0DCF0", fontsize=12.5, va="center", linespacing=1.35, family="sans-serif",
    )
    arm_sz = receipt["binaries"]["hospsfa_arm64"]["bytes"]
    neon_n = receipt["binaries"]["hospsfa_arm64"]["neon_insns"]
    sp_simd = receipt["speedups"]["arm64_vs_c_simd"]
    ax.text(
        0.62, 1.05,
        f"Normal/Half-Normal & Normal/Exponential MLE  •  JLMS (1982) & Battese-Coelli (1988)\n"
        f"Standalone {arm_sz:,} B Mach-O  •  Zero libc/libm  •  {neon_n} NEON Insns  •  {sp_simd:.2f}× vs NEON-C",
        color="#7FA6C9", fontsize=8.8, va="center", linespacing=1.45, family="sans-serif",
    )

    _ = sc
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS_DIR / "header.jpg", dpi=200, pil_kwargs={"quality": 95})
    plt.close(fig)


def make_benchmark_figure(receipt: dict, emp: dict, out_data: dict) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=200, facecolor="#FFFFFF")
    fig.subplots_adjust(left=0.145, right=0.97, top=0.90, bottom=0.08, wspace=0.25, hspace=0.33)

    cpu = receipt["hardware"]["cpu"]
    fig.suptitle(
        f"Hospital Cost Stochastic Frontier Analysis — CMS HCRIS FY2024 (N={emp['N']:,}, P={emp['P']}, B={emp['B']}, G={emp['G_states']} States) on {cpu}",
        fontsize=12.5, fontweight="bold", color="#0F172A", y=0.96,
    )

    # ------------------------------------------------------------------
    # Panel A: 4-Engine Execution Time & Speedups (Real JSON Receipt)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    tm = receipt["timings_ms"]
    sp = receipt["speedups"]
    labels = [
        "Raw ARM64+NEON\n(Zero libc/libm)",
        "C + <arm_neon.h>\n(-O3 -mcpu=native)",
        "Scalar C\n(-O3 -fno-vectorize)",
        "Python / SciPy\n(NumPy + Accelerate)",
    ]
    vals = [
        tm["hospsfa_arm64"]["median"],
        tm["hospsfa_c_simd"]["median"],
        tm["hospsfa_c"]["median"],
        tm["hospsfa_py"]["median"],
    ]
    colors = ["#0EA5A4", "#2563EB", "#64748B", "#94A3B8"]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=colors, height=0.58, edgecolor="#1E293B", linewidth=0.6)
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Median Kernel Runtime (ms, log scale — lower is faster)")
    ax.set_title("A. Full MLE + 500-Rep Cluster Bootstrap Runtime", fontweight="bold", loc="left", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_xlim(100, max(vals) * 3.8)

    annots = [
        f"{vals[0]:.1f} ms (1.00×)",
        f"{vals[1]:.1f} ms ({sp['arm64_vs_c_simd']:.2f}× slower)",
        f"{vals[2]:.1f} ms ({sp['arm64_vs_c_scalar']:.2f}× slower)",
        f"{vals[3]:.1f} ms ({sp['arm64_vs_python']:.2f}× slower)",
    ]
    for bar, txt in zip(bars, annots):
        ax.text(
            bar.get_width() * 1.12, bar.get_y() + bar.get_height() / 2.0,
            txt, va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0F172A",
        )

    # ------------------------------------------------------------------
    # Panel B: Battese-Coelli Efficiency by Ownership (Normal/Exponential)
    # Full [0.0, 1.0] range so ZERO low-efficiency hospitals are dropped!
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    rows = list(csv.DictReader(DATA_CSV.open("r", encoding="utf-8")))
    own = np.array([int(r["ownership"]) for r in rows])
    bc_exp = out_data["bc_exp"]

    bins = np.linspace(0.0, 1.0, 41)
    own_specs = [
        (1, f"For-Profit (n={emp['ownership_counts']['for_profit']:,}, mean={emp['exponential']['bc_ce_by_ownership']['for_profit']:.3f})", "#0EA5A4"),
        (0, f"Nonprofit (n={emp['ownership_counts']['nonprofit']:,}, mean={emp['exponential']['bc_ce_by_ownership']['nonprofit']:.3f})", "#2563EB"),
        (2, f"Government (n={emp['ownership_counts']['government']:,}, mean={emp['exponential']['bc_ce_by_ownership']['government']:.3f})", "#D97706"),
    ]
    for code, lbl, col in own_specs:
        sub = bc_exp[own == code]
        ax.hist(sub, bins=bins, density=True, alpha=0.28, color=col, edgecolor=col, linewidth=1.0, label=lbl)
        ax.axvline(float(np.mean(sub)), color=col, linestyle="--", linewidth=1.8)

    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Battese-Coelli (1988) Cost Efficiency Index, E[exp(-u) | ε] (full [0, 1] range)")
    ax.set_ylabel("Density")
    ax.set_title("B. Hospital Cost Efficiency by Ownership (Normal/Exp MLE)", fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.text(
        0.025, ax.get_ylim()[1] * 0.56,
        f"All N={emp['N']:,} shown (min={float(np.min(bc_exp)):.3f})\n"
        f"HN vs Exp Spearman ρ = {emp['hn_vs_exp_rank_corr_spearman']:.4f}\n"
        f"Exp LR vs OLS = {emp['exponential']['lr_stat_vs_ols']:.1f} (i.i.d. p={emp['exponential']['kodde_palm_p_value']:.1e})",
        fontsize=7.6, color="#334155",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    # ------------------------------------------------------------------
    # Panel C: State-Clustered Bootstrap Distribution of NP - FP Gap
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    gap_hn = out_data["boot_hn_draws"][:, 5] * 100.0
    gap_exp = out_data["boot_exp_draws"][:, 5] * 100.0
    pt_hn = emp["half_normal"]["bc_ce_by_ownership"]["gap_np_minus_fp"] * 100.0
    pt_exp = emp["exponential"]["bc_ce_by_ownership"]["gap_np_minus_fp"] * 100.0
    se_hn = emp["half_normal"]["bc_ce_by_ownership"]["se_gap_np_minus_fp"] * 100.0
    se_exp = emp["exponential"]["bc_ce_by_ownership"]["se_gap_np_minus_fp"] * 100.0

    glo = min(float(np.min(gap_hn)), float(np.min(gap_exp)), -9.0) - 0.25
    ghi = max(float(np.max(gap_hn)), float(np.max(gap_exp)), 1.5) + 0.25
    gbins = np.linspace(glo, ghi, 38)
    ax.hist(gap_exp, bins=gbins, density=True, alpha=0.45, color="#0EA5A4", edgecolor="#0F766E",
            label=f"Normal/Exp: {pt_exp:+.2f} ± {se_exp:.2f} pp")
    ax.hist(gap_hn, bins=gbins, density=True, alpha=0.30, color="#2563EB", edgecolor="#1D4ED8",
            label=f"Normal/HN: {pt_hn:+.2f} ± {se_hn:.2f} pp")
    ax.axvline(0.0, color="#DC2626", linestyle=":", linewidth=1.6, label="Zero gap (H₀)")
    ax.axvline(pt_exp, color="#0F766E", linestyle="--", linewidth=1.8)
    ax.axvline(pt_hn, color="#1D4ED8", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Nonprofit − For-Profit Cost Efficiency Gap (percentage points)")
    ax.set_ylabel("Bootstrap Density")
    ax.set_title("C. State-Clustered Bootstrap (B=500, G=55 States)", fontweight="bold", loc="left", pad=8)
    ax.set_ylim(0.0, ax.get_ylim()[1] * 1.24)
    ax.legend(frameon=True, facecolor="#FFFFFF", framealpha=0.9, edgecolor="#E2E8F0", fontsize=7.9, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")

    # ------------------------------------------------------------------
    # Panel D: Short-Run Density RTS Across Discharge Deciles (Half-Normal MLE)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    discharges = np.array([float(r["discharges"]) for r in rows])
    sum_ey = out_data["ey1_hn"] + out_data["ey2_hn"]
    rts_i = 1.0 / sum_ey

    qs = np.percentile(discharges, np.linspace(0, 100, 11))
    dec_x, dec_med, dec_p25, dec_p75 = [], [], [], []
    for d in range(10):
        lo, hi = qs[d], qs[d + 1]
        m = (discharges >= lo) & (discharges <= hi if d == 9 else discharges < hi)
        dec_x.append(d + 1)
        dec_med.append(float(np.median(rts_i[m])))
        dec_p25.append(float(np.percentile(rts_i[m], 25)))
        dec_p75.append(float(np.percentile(rts_i[m], 75)))

    lr_rts_hn = emp["half_normal"]["long_run_rts_at_mean"]
    ax.fill_between(dec_x, dec_p25, dec_p75, color="#0EA5A4", alpha=0.22, label="Hospital IQR (25th–75th pct)")
    ax.plot(dec_x, dec_med, marker="o", color="#0F766E", lw=2.2, markersize=5.5, label="Median Short-Run Density RTS (HN)")
    ax.axhline(1.0, color="#DC2626", linestyle=":", linewidth=1.5, label="Constant Returns to Scale (RTS = 1)")
    ax.axhline(
        emp["half_normal"]["rts_at_mean"], color="#2563EB", linestyle="--", linewidth=1.4,
        label=f"Mean SR Density RTS = {emp['half_normal']['rts_at_mean']:.3f} (LR adj. = {lr_rts_hn:.3f})",
    )
    ax.set_xticks(dec_x)
    ax.set_xticklabels([f"D{d}" for d in dec_x])
    ax.set_xlabel("Inpatient Discharge Volume Decile (D1 = Smallest, D10 = Largest)")
    ax.set_ylabel("Short-Run Density RTS = 1 / (ε_IP + ε_OP) [Beds Fixed]")
    ax.set_title("D. Short-Run Density RTS by Size (Half-Normal MLE)", fontweight="bold", loc="left", pad=8)
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS_DIR / "hospsfa_benchmark.png", dpi=200)
    plt.close(fig)


def main() -> int:
    receipt = json.loads((RESULTS_DIR / "benchmark_receipt.json").read_text(encoding="utf-8"))
    emp = json.loads((RESULTS_DIR / "empirical_results.json").read_text(encoding="utf-8"))
    out_data = read_output_bin(RESULTS_DIR / "arm64_out.bin")
    make_header(receipt, emp, out_data)
    make_benchmark_figure(receipt, emp, out_data)
    print("Generated assets/header.jpg and assets/hospsfa_benchmark.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
