![hospsfa-silicon header](assets/header.jpg)

# hospsfa-silicon

**Hospital Cost Stochastic Frontier Analysis — Raw Apple Silicon ARM64 + NEON Mach-O Kernel**

A standalone, zero-dependency (`libc`-free, `libm`-free) Apple Silicon ARM64 + NEON implementation of **Translog Hospital Cost Stochastic Frontier Analysis (SFA)** applied to primary **FY2024 CMS Hospital Provider Cost Report (Form CMS-2552-10)** microdata covering **2,977 US short-term acute care hospitals** across **55 states and territories**.

The raw `33,168 B` Mach-O binary (`dist/hospsfa_arm64`) runs both **Normal/Half-Normal** (Aigner, Lovell & Schmidt 1977) and **Normal/Exponential** (Meeusen & van den Broeck 1977) maximum likelihood estimation via damped exact-Hessian Newton-Raphson, computes hospital-level **Jondrow–Lovell–Materov–Schmidt (JLMS 1982)** cost inefficiency and **Battese–Coelli (1988)** cost efficiency indices, evaluates translog output cost elasticities and returns to scale, and executes **500 state-clustered pairs bootstrap replications** (1,000 full MLE bootstrap solves) in **520.55 ms** on Apple M4 — **2.59× faster** than fair `-O3 -mcpu=native` explicit `<arm_neon.h>` C SIMD, **7.00× faster** than `-O3 -mcpu=native` scalar C, and **10.94× faster** than vectorized NumPy/SciPy (Apple Accelerate BLAS).

---

## Performance & Numerical Parity (Apple M4, Darwin 27.3.0)

Benchmark task: Full-sample OLS + COLS + Normal/Half-Normal MLE + Normal/Exponential MLE + JLMS/BC scores + translog elasticities + **500 state-clustered pairs bootstrap replications** (both HN and Exp re-estimated per draw) on CMS HCRIS FY2024 ($N = 2{,}977$, $P = 15$, $B = 500$, $G = 55$ states). All native binaries use identical pre-touched memory buffers, binary I/O contracts, and `CNTVCT_EL0`/`CNTFRQ_EL0` hardware cycle counters. Source receipt: [`results/benchmark_receipt.json`](results/benchmark_receipt.json).

| Engine | Implementation | Median Time | Min Time | Speedup vs Baseline | Binary Size | Max Abs Diff vs `arm64` (`beta_hn` / `scalars`) |
|---|---|---:|---:|---:|---:|---:|
| **`dist/hospsfa_arm64`** | Raw ARM64+NEON Mach-O (zero `libc`/`libm`, 626/3,156 NEON insns) | **520.55 ms** | **519.09 ms** | **1.00×** | **33,168 B** | reference |
| `dist/hospsfa_c_simd` | `clang -O3 -mcpu=native` + explicit `<arm_neon.h>` + `libm` | 1,348.41 ms | 1,344.00 ms | **2.59×** | 51,312 B | `3.05e-16` / `8.64e-12` |
| `dist/hospsfa_c` | `clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize` | 3,644.40 ms | 3,638.56 ms | **7.00×** | 51,288 B | `3.05e-16` / `8.64e-12` |
| `baselines/hospsfa_py.py` | NumPy (Apple Accelerate BLAS) + SciPy `special.log_ndtr` | 5,696.84 ms | 5,696.84 ms | **10.94×** | script | `1.03e-15` / `5.27e-11` |

![Hospital Cost SFA Benchmark and Empirical Findings](assets/hospsfa_benchmark.png)

### Why Raw ARM64 + NEON Beats Fair `<arm_neon.h>` C SIMD by 2.59×
1. **Vectorized, tail-safe NEON transcendentals with zero `libm` calls:** `hospsfa_c_simd` must drop to scalar `libm` (`erfc`, `exp`, `log`) per hospital inside the likelihood/gradient/Hessian sweep. `dist/hospsfa_arm64` runs pure `.2D` NEON `_ln_2d` (branchless $2^{54}$ subnormal scaling + 9-term Estrin `atanh` + Cody–Waite), split-$k$ `_exp_2d` (degree-12 Estrin, exact on $[-745.13, +709.78]$), and `_erfcx_2d` / `_log_Phi_mills_2d` (`[7/7]` interleaved Estrin rational on $[0, 4]$ + `[5/5]` Laplace continued-fraction rational on $[4, \infty)$), verified to $< 4 \times 10^{-15}$ relative error against 250-digit `mpmath` down to `5e-324` and $z = -30$.
2. **4-column register-blocked symmetric weighted Gram matrix:** Pre-computes L1-resident `wxj = X_j * w_abb` once per column $j$ (15 passes instead of 120) and accumulates 4 columns $k \dots k+3$ simultaneously across 8 independent FP64 NEON accumulators (`v16..v23`) with zero `FMUL` inside the inner loop.
3. **Fused 3-vector `X^T * [wd, wabs, wabl]` pass:** Computes gradient $\nabla_\beta \ell$ and both Hessian border columns $H_{\beta,\theta_\sigma}$ in a single pass over `X` using 6 independent FP64 NEON accumulators.
4. **Zero-spill `v16..v31` FGH hospital loops & active-row bootstrap compaction:** All loop invariants and 6 vector accumulators stay permanently resident in `v16..v31`; zero-weight clusters in each pairs-bootstrap draw (~36.5% of rows) are compacted branchlessly into L1/L2-hot contiguous columns once per replicate.

---

## Primary Data & Sample Selection Waterfall

Primary source: **Centers for Medicare & Medicaid Services (CMS), Hospital Provider Cost Report (Form CMS-2552-10, FY2024 Final public release, updated 2026-10-05)**.
Direct CSV URL pinned in [`data/manifest.json`](data/manifest.json) (exact SHA-256 verified read-only by `scripts/fetch_data.py --verify`). Full waterfall receipt: [`data/sample_waterfall.json`](data/sample_waterfall.json).

| Stage | Hospitals Remaining | Dropped | Selection Rule |
|---|---:|---:|---|
| 1. Raw FY2024 filings | 6,109 | 0 | All rows in `CostReport_2024_Final.csv` |
| 2. Short-Term Acute Care (`STH`) | 3,212 | 2,897 | `CCN Facility Type == 'STH'` (excludes CAH, psychiatric, rehab, LTCH, children's) |
| 3. Full fiscal year | 3,041 | 171 | Reporting period length in `[350, 380]` days |
| 4. Unique Provider CCN | 3,041 | 0 | One filing per `Provider CCN` (latest `rpt_rec_num`) |
| 5. Positive core variables | 2,999 | 42 | Positive Total Costs, Discharges, IP Days, OP Charges, Beds, FTE, Salaries; valid Rural/Urban, Control, State |
| 6. Plausibility screen (Final) | **2,977** | 22 | Annual wage/FTE in `[$15k, $350k]`, Discharges $\ge 10$, Beds $\ge 5$, FTE $\ge 5$ |

Final estimation sample composition ($N = 2{,}977$, $G = 55$ states/territories): **1,906 Voluntary Nonprofit** (CMS Type of Control 1–2), **640 Proprietary / For-Profit** (codes 3–6), **431 Governmental** (codes 7–13); 1,263 rural and 1,361 teaching hospitals (interns & residents FTE $> 0$).

---

## Empirical Hospital Cost Frontier Findings

We estimate a mean-centered 15-parameter translog hospital cost frontier:
$$\ln C_i = \beta_0 + \beta_1 \ln y_{1i} + \beta_2 \ln y_{2i} + \beta_w \ln w_i + \beta_k \ln K_i + \tfrac{1}{2}\beta_{11}(\ln y_{1i})^2 + \tfrac{1}{2}\beta_{22}(\ln y_{2i})^2 + \beta_{12}\ln y_{1i}\ln y_{2i} + \tfrac{1}{2}\beta_{ww}(\ln w_i)^2 + \tfrac{1}{2}\beta_{kk}(\ln K_i)^2 + \beta_{1w}\ln y_{1i}\ln w_i + \beta_{2w}\ln y_{2i}\ln w_i + \gamma_a \ln \text{ALOS}_i + \gamma_r \text{Rural}_i + \gamma_t \text{Teaching}_i + v_i + u_i$$
where $C_i$ is Total Costs, $y_{1i}$ is Total Discharges, $y_{2i}$ is Outpatient Total Charges, $w_i$ is average annual salary per FTE, $K_i$ is licensed Beds (quasi-fixed capital), and $\text{ALOS}_i = \text{Inpatient Days} / \text{Discharges}$ controls for inpatient acuity. All standard errors and 95% confidence intervals come from $B = 500$ state-clustered pairs bootstrap replications ($G = 55$ clusters). Full receipt: [`results/empirical_results.json`](results/empirical_results.json).

### 1. Frontier Model Comparison & Skewness Tests
| Metric | OLS Baseline | Normal / Half-Normal MLE | Normal / Exponential MLE |
|---|---:|---:|---:|
| Log-Likelihood ($\ell$) | −1,074.51 | **−1,053.94** | **−995.79** |
| AIC | 2,181.01 | 2,141.87 | **2,025.58** ($\Delta\text{AIC} = -116.29$) |
| LR Test vs OLS ($H_0: \sigma_u = 0$) | — | **41.14** | **157.43** |
| Kodde–Palm Mixed $\chi^2_1$ $p$-value | — | $7.09 \times 10^{-11}$ | $2.06 \times 10^{-36}$ |
| Inefficiency Scale $\hat\sigma_u$ (Cluster SE) | — | 0.3662 (0.1310) | 0.2218 (0.0405) |
| Noise Scale $\hat\sigma_v$ | 0.3471 (RMSE) | 0.2678 | 0.2630 |
| Signal-to-Noise $\hat\lambda = \hat\sigma_u / \hat\sigma_v$ | — | 1.3674 (0.5222) | 0.8435 |
| Mean JLMS $\mathbb{E}[u_i \mid \varepsilon_i]$ | — | 0.2895 (median 0.2591) | 0.2218 (median 0.1769) |
| Mean Battese–Coelli Cost Efficiency | — | **76.60%** (median 78.20%) | **82.01%** (median 84.58%) |
| Returns to Scale at Sample Mean (RTS) | — | **1.399** (95% CI `[1.238, 1.549]`) | **1.354** (95% CI `[1.217, 1.510]`) |

* **Heavy right-tail cost inefficiency:** OLS residuals exhibit positive skewness ($\hat\gamma_1 = +0.1200$). Both specifications decisively reject no-inefficiency ($p < 10^{-10}$), and Normal/Exponential outperforms Normal/Half-Normal by **+58.15 log-likelihood points** with identical parameter count ($K = 17$), indicating a heavier right tail of high-cost outliers than a Half-Normal density allows. Hospital efficiency rankings are virtually invariant across distributional assumptions (**Spearman $\rho = 0.9973$**).

### 2. Cost Efficiency Across Hospital Ownership Types
| Ownership Group | Hospitals ($n$) | Normal/HN BC Efficiency | Normal/HN JLMS | Normal/Exp BC Efficiency | Normal/Exp JLMS |
|---|---:|---:|---:|---:|---:|
| **Proprietary / For-Profit** | 640 | **81.44%** | 0.2235 | **85.79%** | 0.1692 |
| **Voluntary Nonprofit** | 1,906 | **76.15%** | 0.2921 | **82.16%** | 0.2134 |
| **Governmental** | 431 | **71.40%** | 0.3759 | **75.78%** | 0.3371 |
| **Nonprofit − For-Profit Gap** | — | **−5.29 pp** (± 2.05 pp, 95% CI `[-7.25, -0.001]`) | +0.0686 | **−3.64 pp** (± 0.97 pp, 95% CI `[-5.03, -0.47]`) | +0.0441 |
| **Nonprofit − Government Gap** | — | **+4.75 pp** | −0.0838 | **+6.38 pp** | −0.1237 |

### 3. Key Translog Frontier Parameters (Normal/Exponential MLE, State-Clustered SEs)
* **Inpatient Discharges elasticity** ($\ln y_1$): `0.4487 ± 0.0357` (HN: `0.4404 ± 0.0343`)
* **Outpatient Charges elasticity** ($\ln y_2$): `0.2897 ± 0.0368` (HN: `0.2742 ± 0.0401`)
* **Labor Wage elasticity** ($\ln w$): `0.6628 ± 0.0687` (consistent with the ~60–68% labor share of US acute-care hospital operating costs)
* **Capital / Beds elasticity** ($\ln K$): `0.1592 ± 0.0370`
* **Inpatient Acuity** ($\ln \text{ALOS}$): `+0.2626 ± 0.0677`
* **Teaching Hospital premium**: `+7.82% ± 2.08%` (`+9.29% ± 2.09%` in HN)
* **Rural Hospital cost shifter**: `+5.52% ± 1.38%` (`+4.97% ± 1.50%` in HN)

---

## Reproducibility & Verification

```bash
# 1. Verify pinned CMS HCRIS FY2024 data (strictly read-only, fail-closed)
python3 scripts/fetch_data.py --verify

# 2. Run full build, Mach-O/disassembly audit, binary SHA-256 check, and pytest suite
./scripts/verify.sh

# 3. Re-run 4-engine benchmark and regenerate figures from receipts
python3 scripts/run_benchmark.py
python3 scripts/generate_figures.py
```

---

## Scope, Limitations & Where We Lose

1. **Cross-sectional CMS HCRIS observables (no risk-adjusted clinical quality or DRG case-mix index):** Form 2552-10 cost reports do not include hospital-level Medicare Case Mix Index (CMI), readmission/mortality outcomes, or uncompensated safety-net mission mandates. Part of the measured cost gap between For-Profit (`85.8%`), Nonprofit (`82.2%`), and Government (`75.8%`) hospitals reflects unobserved patient acuity, standby trauma/burn capacity, and indigent-care obligations rather than pure managerial waste.
2. **Outpatient volume proxy:** Because HCRIS reports outpatient gross charges rather than standardized outpatient visits across all hospitals, we use gross `Outpatient Total Charges` (avoiding `Outpatient Charges × Cost-to-Charge Ratio`, which embeds `Total Costs` on the right-hand side and introduces mechanical endogeneity). Differential hospital markups across ownership types can still bias outpatient output measurement.
3. **Half-Normal boundary draws under cluster bootstrap:** Under state-clustered resampling ($B = 500$), 74 of 500 draws produce near-zero or negative sample skewness in the Normal/Half-Normal model (the well-known Waldman 1982 boundary singularity at $\lambda \to 0$). Both the ARM64 kernel and C/Python baselines clamp $\ln\sigma, \ln\lambda, \ln\sigma_v, \ln\sigma_u \in [-4.5, 4.0]$ and report the exact convergence count (`426/500`). Normal/Exponential has a well-behaved interior optimum on almost all draws (`ci95_sigma_u = [0.091, 0.255]`).
4. **Where raw ARM64 + NEON loses:**
   - **Portability:** `dist/hospsfa_arm64` targets Apple Silicon macOS ARM64 (`darwin/arm64`) strictly via BSD syscalls and Mach-O headers; it does not run on x86_64 or Linux without porting the syscall/ELF emitter.
   - **Very large $P$ ($P > 64$) or multi-core scaling:** Our kernel is single-threaded and register-blocked for econometric translog dimensions ($P \le 24$). For massive dense factor models ($P \gg 100$) or multi-million-row panels, multi-threaded Apple Accelerate AMX BLAS or GPU/Metal matrix engines will overtake single-core NEON.
   - **Maintenance surface:** Hand-emitting 3,156 ARM64+NEON instructions is dramatically harder to extend to arbitrary panel random-effects or heteroskedastic $u_i(z_i)$ frontiers than modifying 20 lines of `baselines/hospsfa_py.py` or `baselines/hospsfa_c.c`.

---

## Author & License

**Author:** Md Deluair Hossen (`deluair@users.noreply.github.com`)
Released under the MIT License.
