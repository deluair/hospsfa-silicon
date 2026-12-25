![hospsfa-silicon header](assets/header.jpg)

# hospsfa-silicon

**Hospital Cost Stochastic Frontier Analysis — Raw Apple Silicon ARM64 + NEON Mach-O Kernel**

A standalone, zero-dependency (`libc`-free, `libm`-free) Apple Silicon ARM64 + NEON implementation of **Translog Hospital Cost Stochastic Frontier Analysis (SFA)** applied to primary **FY2024 CMS Hospital Provider Cost Report (Form CMS-2552-10)** microdata covering **2,977 US short-term acute care hospitals** across **55 states and territories**.

The raw `33,168 B` Mach-O binary (`dist/hospsfa_arm64`) runs both **Normal/Half-Normal** (Aigner, Lovell & Schmidt 1977) and **Normal/Exponential** (Meeusen & van den Broeck 1977) maximum likelihood estimation via active-set Projected Newton-Raphson with analytic gradients and Hessians, computes hospital-level **Jondrow–Lovell–Materov–Schmidt (JLMS 1982)** cost inefficiency and **Battese–Coelli (1988)** cost efficiency indices, evaluates translog output cost elasticities and returns to scale, and executes **500 state-clustered pairs bootstrap replications** (boundary-aware multi-start MLE, **500/500 converged**, zero draws inferior to near-OLS) in **549.17 ms** on Apple M5 Max — **1.002×** (statistical tie) vs a 100% workload-matched strict-IEEE-754 `-O3 -mcpu=native` explicit `<arm_neon.h>` C SIMD binary at less than half the executable size (`33,168 B` vs `68,368 B`), **4.382× faster** than `-O3 -mcpu=native` scalar C, and **2.881× faster** than vectorized NumPy/SciPy (Apple Accelerate BLAS).

---

## Performance & Numerical Parity (Apple M5 Max, Darwin 27.3.0)

Benchmark task: Full-sample OLS + COLS + Normal/Half-Normal MLE + Normal/Exponential MLE + JLMS/BC scores + translog elasticities + **500 state-clustered pairs bootstrap replications** (weighted-OLS boundary-aware multi-start for both HN and Exp, `boot_max_iter = 60`, active-row compaction) on CMS HCRIS FY2024 ($N = 2{,}977$, $P = 15$, $B = 500$, $G = 55$ states). All native binaries execute the exact same statistical algorithm, pre-touched memory layout, binary I/O contract, strict IEEE-754 FP64 semantics (zero `-ffast-math`), and `CNTVCT_EL0`/`CNTFRQ_EL0` fixed-frequency architectural timer. Multi-rep medians: 9 interleaved alternating trials for ARM64 & matched NEON-C, 5 for Scalar-C, 3 for Python/SciPy (all after warmup). Source receipt: [`results/benchmark_receipt.json`](results/benchmark_receipt.json).

| Engine | Implementation | Median Time | Min Time | Controlled Speedup | Binary Size | Max Abs Diff vs `arm64` (`beta_hn` / `scalars`) |
|---|---|---:|---:|---:|---:|---:|
| **`dist/hospsfa_arm64`** | Raw ARM64+NEON Mach-O (zero `libc`/`libm`, 644/3,456 NEON insns) | **549.17 ms** | **548.42 ms** | **1.000×** | **33,168 B** | reference |
| `dist/hospsfa_c_simd` | Matched `clang -O3 -mcpu=native` + `<arm_neon.h>` (`restrict`, inlined NEON math, 4-col Gram, fused `X^T`, compaction) | 550.44 ms | 548.69 ms | **1.002×** | 68,368 B | `1.11e-16` / `5.57e-12` |
| `dist/hospsfa_c` | `clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -fno-vectorize` + `libm` | 2,406.38 ms | 2,338.92 ms | **4.382×** | 51,416 B | `4.44e-16` / `6.37e-12` |
| `baselines/hospsfa_py.py` | NumPy (Apple Accelerate BLAS) + SciPy `special.log_ndtr` (3-rep median) | 1,582.28 ms | 1,553.52 ms | **2.881×** | script | `2.44e-15` / `4.50e-12` |

![Hospital Cost SFA Benchmark and Empirical Findings](assets/hospsfa_benchmark.png)

### Matched-Workload Kernel Architecture (`hospsfa_arm64` vs Matched `hospsfa_c_simd`)
Both `dist/hospsfa_arm64` and `dist/hospsfa_c_simd` execute the identical four high-throughput optimizations:
1. **Pure `.2D` NEON transcendentals (`< 4 × 10⁻¹⁵` relative error):** Vectorized `_ln_2d` (branchless $2^{54}$ subnormal scaling + 9-term Estrin `atanh` + Cody–Waite), `_log1p_neg_2d` ($2\operatorname{atanh}(-q/(2-q))$ for $q < 0.25$, avoiding cancellation near $z \in [3.0, 4.5]$), split-$k$ `_exp_2d` (degree-12 Estrin on $[-745.13, +709.78]$ with IEEE-754 `+Inf` overflow above `709.7827` triggering deterministic `rc = 11`), and `[7/7]` + `[5/5]` Laplace CF `_erfcx_2d` / `_log_Phi_mills_2d`, verified to $< 4 \times 10^{-15}$ relative error against 250-digit `mpmath` down to `5e-324` and across $z \in [-30, +30]$.
2. **4-column register-blocked symmetric weighted Gram matrix:** Pre-computes L1-resident `wxj = X_j * w_abb` once per column $j$ (15 passes instead of 120) and accumulates 4 columns $k \dots k+3$ simultaneously across 8 independent FP64 NEON accumulators (`v16..v23`).
3. **Fused 3-vector `X^T * [wd, wabs, wabl]` pass:** Computes $\nabla_\beta \ell$ and both Hessian border columns in a single pass over `X` using 6 independent FP64 NEON accumulators.
4. **Two-pass active-row bootstrap compaction & zero-spill `v16..v31` calling convention:** Each pairs-bootstrap replicate scans active rows ($w_i > 0$, dropping ~36.5% zero-weight rows) once into an index table and performs a branchless indexed gather of `X` into contiguous L1/L2-hot columns. Under symmetrically audited matched workloads (zero-idiom `movi.2d #0` + 1-branch loops in ARM64; `restrict` + `always_inline` NEON helpers under strict IEEE-754 `clang -O3 -mcpu=native` in C-SIMD), `dist/hospsfa_arm64` ties `dist/hospsfa_c_simd` (`549.17 ms` vs `550.44 ms`, **1.002×**) at less than half the binary size (`33,168 B` vs `68,368 B`), avoiding both AAPCS64 vector spills and aggressive code-inlining bloat.

---

## Primary Data & Sample Selection Waterfall

Primary source: **Centers for Medicare & Medicaid Services (CMS), Hospital Provider Cost Report (Form CMS-2552-10, FY2024 Final public release, updated 2026-10-05)**.
Direct CSV URL pinned in [`data/manifest.json`](data/manifest.json) (exact 4,153,389-byte raw CRLF CSV committed under `.gitattributes` `binary` attribute; verified read-only and symlink-safe by `scripts/fetch_data.py --verify`). Full waterfall receipt: [`data/sample_waterfall.json`](data/sample_waterfall.json).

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
where $C_i$ is Total Costs, $y_{1i}$ is Total Discharges, $y_{2i}$ is Outpatient Total Charges, $w_i$ is average annual payroll salary per FTE, $K_i$ is CMS **available beds** (`Number of Beds`, Form 2552-10 Worksheet S-3 Part I, treated as quasi-fixed capital), and $\text{ALOS}_i = \text{Inpatient Days} / \text{Discharges}$ controls for inpatient acuity. All standard errors and 95% percentile confidence intervals come from $B = 500$ state-clustered pairs bootstrap replications ($G = 55$ clusters, **500/500 converged**, zero draws inferior to feasible near-OLS). Full receipt: [`results/empirical_results.json`](results/empirical_results.json).

### 1. Frontier Model Comparison, Skewness & Scale Economies
| Metric | OLS Baseline | Normal / Half-Normal MLE | Normal / Exponential MLE |
|---|---:|---:|---:|
| Log-Likelihood ($\ell$) | −1,074.51 | **−1,053.94** | **−995.79** |
| AIC | 2,181.01 | 2,141.87 | **2,025.58** ($\Delta\text{AIC} = -116.29$) |
| LR Test vs OLS ($H_0: \sigma_u = 0$) | — | **41.14** | **157.43** |
| Kodde–Palm Mixed $\chi^2_1$ $p$-value *(assumes i.i.d.)* | — | $7.09 \times 10^{-11}$ | $2.06 \times 10^{-36}$ |
| Inefficiency Scale $\hat\sigma_u$ (Cluster SE; All-500 95% CI) | — | 0.3662 (0.1363; `[0.0036, 0.4264]`) | 0.2218 (0.0417; `[0.0111, 0.2551]`) |
| Noise Scale $\hat\sigma_v$ | 0.3471 (RMSE) | 0.2678 | 0.2630 |
| Signal-to-Noise $\hat\lambda = \hat\sigma_u / \hat\sigma_v$ | — | 1.3674 (0.5400) | 0.8435 |
| Mean JLMS $\mathbb{E}[u_i \mid \varepsilon_i]$ | — | 0.2895 (median 0.2591) | 0.2218 (median 0.1769) |
| Mean Battese–Coelli Cost Efficiency | — | **76.60%** (median 78.20%) | **82.01%** (median 84.58%) |
| **Short-Run Density RTS** at Mean ($1/(\beta_{y_1}+\beta_{y_2})$, beds fixed) | — | **1.399** (95% CI `[1.238, 1.549]`) | **1.354** (95% CI `[1.217, 1.510]`) |
| **Capital-Adjusted Long-Run RTS** at Mean ($(1-\beta_k)/(\beta_{y_1}+\beta_{y_2})$) | — | **1.147** | **1.139** |
| Translog Monotonicity Violations (neg. output / neg. wage) | — | 44 (`1.48%`) / 16 (`0.54%`) | 42 (`1.41%`) / 19 (`0.64%`) |

* **Heavy right-tail inefficiency vs cluster-robust uncertainty:** OLS residuals exhibit positive skewness ($\hat\gamma_1 = +0.1200$). Under i.i.d. assumptions, the Kodde–Palm mixed $\chi^2_1$ LR test rejects $\sigma_u = 0$ ($p = 7.09 \times 10^{-11}$ HN; $p = 2.06 \times 10^{-36}$ Exp), and Normal/Exponential improves log-likelihood by **+58.15 points** at identical parameter count ($K = 17$), pointing to a heavier right tail than Half-Normal allows. Under **state-clustered** resampling, however, uncertainty around $\sigma_u$ is substantially wider (all-500 95% CIs reach the lower boundary `[0.0036, 0.4264]` in HN and `[0.0111, 0.2551]` in Exp), reflecting state-level correlation in hospital cost structures. Hospital rankings are virtually invariant across distributional choices (**Spearman $\rho = 0.9973$**).
* **Short-run vs long-run returns to scale & regularity:** Holding available beds fixed, short-run density RTS at the sample mean is **1.399** (HN) / **1.354** (Exp); adjusting for quasi-fixed bed capital via Caves–Christensen–Swanson (1981), $(1 - \beta_{\text{beds}}) / (\beta_{y_1} + \beta_{y_2})$, yields a more moderate capital-adjusted long-run RTS of **1.147** (HN) / **1.139** (Exp). As is standard in unconstrained translog cost functions evaluated far from the sample mean, monotonicity is violated for a small tail of extreme hospitals: **44** (`1.48%`: 4 discharges, 40 outpatient) under HN and **42** (`1.41%`: 8 discharges, 34 outpatient) under Exp have a negative output elasticity, and **16** (`0.54%`) / **19** (`0.64%`) have a negative wage elasticity.

### 2. Cost Efficiency Across Hospital Ownership Types & Bootstrap Sensitivity
| Ownership Group | Hospitals ($n$) | Normal/HN BC Efficiency | Normal/HN JLMS | Normal/Exp BC Efficiency | Normal/Exp JLMS |
|---|---:|---:|---:|---:|---:|
| **Proprietary / For-Profit** | 640 | **81.44%** | 0.2235 | **85.79%** | 0.1692 |
| **Voluntary Nonprofit** | 1,906 | **76.15%** | 0.2921 | **82.16%** | 0.2134 |
| **Governmental** | 431 | **71.40%** | 0.3759 | **75.78%** | 0.3371 |
| **Nonprofit − For-Profit Gap** *(all 500 converged)* | — | **−5.29 pp** (± 2.10 pp, 95% CI `[-7.25, -0.001]`) | +0.0686 | **−3.64 pp** (± 0.98 pp, 95% CI `[-5.03, -0.03]`) | +0.0441 |
| **Nonprofit − Government Gap** | — | **+4.75 pp** | −0.0838 | **+6.38 pp** | −0.1237 |

**Boundary-Aware Bootstrap Convergence & Sensitivity Disclosure ($B = 500$, $G = 55$ states):**
Across the 500 state-clustered bootstrap draws, **169 draws** exhibit negative weighted-OLS residual skewness ($m_3 < 0$; Waldman 1982). Using active-set Projected Newton with weighted-OLS boundary multi-start (`boot_max_iter = 60`), **500/500 draws converge** for both HN and Exp with **0/500 draws** finishing below near-OLS likelihood. Because **81 HN draws** and **14 Exp draws** legitimately achieve their optimum on the lower boundary ($\ln\lambda = -4.5$ or $\ln\sigma_u = -4.5$), we report both full-bootstrap (`500/500` converged) and interior-only sensitivity intervals:

| Bootstrap Subset | Draws ($n$) | HN NP − FP Gap SE / 95% CI (pp) | HN $\sigma_u$ SE / 95% CI | Exp NP − FP Gap SE / 95% CI (pp) | Exp $\sigma_u$ SE / 95% CI |
|---|---:|---:|---:|---:|---:|
| **All draws (converged: 500/500)** | 500 / 500 | `2.10 pp` / `[-7.25, -0.001]` | `0.1363` / `[0.0036, 0.4264]` | `0.98 pp` / `[-5.03, -0.03]` | `0.0417` / `[0.0111, 0.2551]` |
| **Interior-only (non-boundary)** | 419 HN / 486 Exp | `1.11 pp` / `[-7.26, -2.90]` | `0.0431` / `[0.2614, 0.4345]` | `0.83 pp` / `[-5.04, -1.82]` | `0.0257` / `[0.1421, 0.2556]` |

### 3. Key Translog Frontier Parameters (Normal/Exponential MLE, State-Clustered SEs)
* **Inpatient Discharges elasticity** ($\ln y_1$): `0.4487 ± 0.0357` (HN: `0.4404 ± 0.0343`)
* **Outpatient Charges elasticity** ($\ln y_2$): `0.2897 ± 0.0368` (HN: `0.2742 ± 0.0401`)
* **Labor Wage elasticity** ($\ln w$): `0.6628 ± 0.0687` (HN: `0.6758 ± 0.0681`). In our estimation sample, Worksheet A payroll salaries alone (excluding employee benefits and contract labor) equal **43.4%** of aggregate total costs (43.0% hospital mean, 41.0% median); total hospital workforce expenses including benefits and contract labor account for ~56–60% of hospital spending (American Hospital Association, *Costs of Caring*), and omitting explicit non-labor input price indices causes the wage coefficient to partially absorb correlated regional cost-of-living differences.
* **Capital / Available Beds elasticity** ($\ln K$): `0.1592 ± 0.0370` (HN: `0.1802 ± 0.0408`)
* **Inpatient Acuity** ($\ln \text{ALOS}$): `+0.2626 ± 0.0677` (HN: `+0.2001 ± 0.0719`)
* **Teaching Hospital premium** (`100·(exp(β)−1)`): **`+8.13%`** (`β = 0.0782 ± 0.0208` log points; HN: **`+9.73%`**, `β = 0.0929 ± 0.0209`)
* **Rural Hospital cost shifter** (`100·(exp(β)−1)`): **`+5.67%`** (`β = 0.0552 ± 0.0138` log points; HN: **`+5.09%`**, `β = 0.0497 ± 0.0150`)

---

## Reproducibility & Verification

```bash
# 1. Verify pinned CMS HCRIS FY2024 data (strictly read-only, fail-closed, symlink-rejecting)
python3 scripts/fetch_data.py --verify

# 2. Run full build, Mach-O/disassembly audit, live binary SHA-256 verification, and pytest suite
./scripts/verify.sh

# 3. Re-run 4-engine benchmark and regenerate figures from receipts
python3 scripts/run_benchmark.py
python3 scripts/generate_figures.py
```

---

## Scope, Limitations & Where We Lose

1. **Unobserved clinical quality, Medicare CMI, and unmodeled Worksheet S-10 uncompensated care:** Form CMS-2552-10 cost reports do not include hospital-level Medicare Case Mix Index (CMI) or clinical readmission/mortality outcomes. Although the raw CMS HCRIS CSV *does* contain Worksheet S-10 Charity Care, Bad Debt, and Uncompensated Care fields (columns 39–42), our parsimonious 15-parameter baseline cost function does not include them. Part of the measured cost gap between For-Profit (`85.8%`), Nonprofit (`82.2%`), and Government (`75.8%`) hospitals therefore reflects unobserved patient acuity, standby trauma/burn capacity, and indigent-care obligations rather than pure managerial waste.
2. **Parsimonious translog interactions:** The 15-parameter specification includes own-quadratic and output–wage cross terms (`ln y1 × ln y2`, `ln y1 × ln w`, `ln y2 × ln w`) plus quadratic capital (`½ (ln K)²`), but omits `ln(beds) × ln(output)` and `ln(beds) × ln(wage)` interactions; adding those 3 terms would allow capital-utilization elasticities to vary with hospital volume and local wages.
3. **Outpatient volume proxy:** Because HCRIS reports outpatient gross charges rather than standardized outpatient visits across all hospitals, we use gross `Outpatient Total Charges` (avoiding `Outpatient Charges × Cost-to-Charge Ratio`, which embeds `Total Costs` on the right-hand side and introduces mechanical endogeneity). Differential hospital markups across ownership types can still bias outpatient output measurement.
4. **Where raw ARM64 + NEON loses:**
   - **Portability:** `dist/hospsfa_arm64` targets Apple Silicon macOS ARM64 (`darwin/arm64`) strictly via BSD syscalls and Mach-O headers; it does not run on x86_64 or Linux without porting the syscall/ELF emitter.
   - **Very large $P$ ($P > 64$) or multi-core scaling:** Our kernel is single-threaded and register-blocked for econometric translog dimensions ($P \le 24$). For massive dense factor models ($P \gg 100$) or multi-million-row panels, multi-threaded Apple Accelerate AMX BLAS or GPU/Metal matrix engines will overtake single-core NEON.
   - **Maintenance surface vs matched `<arm_neon.h>` C:** Once C is given the exact same algorithmic optimizations, `restrict` pointers, and explicit inlined `<arm_neon.h>` vector math, `clang -O3 -mcpu=native` matches hand-emitted ARM64 within **0.2%** (`550.44 ms` vs `549.17 ms`), while being vastly easier to extend to panel random-effects or heteroskedastic $u_i(z_i)$ frontiers than modifying 3,456 emitted instructions.

---

## Author & License

**Author:** Md Deluair Hossen (`deluair@users.noreply.github.com`)
Released under the MIT License.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (hospsfa-silicon):** **No for general production (`1.002×`, statistical tie vs matched NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Statistical tie vs symmetrically audited strict-IEEE-754 matched NEON-C (`549.17 ms` vs `550.44 ms`, `+0.2%`) in less than half the binary size (`33.2 KB` vs `68.4 KB`); Rust/C + NEON gets 99.8% of the speed with full portability & easier maintenance. Virtually all of the speedup over scalar C (`4.38×`) and high-level runtimes (`2.88×`) comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `33,168 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`CMS HCRIS FY2024 Hospital SFA + B=500 Cluster Bootstrap`, Apple M5 Max) | **`549.17 ms`** (`1.000×`) | `550.44 ms` (**`1.002×`**) | `2,406.38 ms` (`4.382×`) | `1,582.28 ms` (`2.881×` vs Python NumPy/SciPy) |
| **Binary Footprint & Imports** | **`33,168 B`**, `644` NEON/Q ops, **`0` libc/libm imports** | `68,368 B` (`clang`/LLVM; same backend as `rustc`) | `51,416 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

### Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

| Field | Value |
| :--- | :--- |
| **`arm64_ms`** | `549.168 ms` (median of 9 interleaved `CNTVCT_EL0` trials; min `548.422 ms`; `33,168 B`, 0 `libc`/`libm`) |
| **`fair_c_ms`** | `550.442 ms` (median of 9 interleaved `CNTVCT_EL0` trials; min `548.686 ms`; `68,368 B`, `clang -O3 -mcpu=native -DUSE_NEON`) |
| **`live_ratio`** | **`1.002×`** (`550.442 / 549.168`; pairwise interleaved median `1.002×`) |
| **`prior_ratio`** | `1.024×` (prior Apple M4 receipt: `660.683 ms` vs `676.857 ms`) |
| **`handicap_fixed`** | Symmetric — ARM64: replaced 34 `eor.16b v,v,v` non-zeroing stalls with `movi.2d #0` and converted 3 inner 2-branch loops (`_mv1_i8`, `_ca_xi2`, `_ch_k`) to 1-branch; C-SIMD: added `restrict` across all kernel pointers & `EvalScratch` and `__attribute__((always_inline))` on `neon_log_phi_*` to eliminate AAPCS64 inner-loop vector spills |
| **`c_ffast_math_check`** | **PASS (strict IEEE-754)** — zero `-ffast-math`, `-Ofast`, or fast-math pragmas; FP64 parity `max |Δβ_hn| = 1.11e-16`, `max |Δscalars| = 5.57e-12` |
| **`verdict`** | **TIE (`1.002×`)** — statistical tie against symmetrically audited strict-IEEE-754 LLVM NEON-C at `<0.5×` executable size (`33,168 B` vs `68,368 B`) |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
