# depositbeta-rs

**Bank Deposit Beta, Deposit-Channel Pass-Through (DSS 2017/2021) & Uninsured-Deposit Run Solvency (JMPS 2023) in Pure Base Rust**

`depositbeta-rs` is a zero-dependency Rust library (`depositbeta-core`) and command-line tool (`depositbeta-cli`) for empirical banking econometrics and balance-sheet interest-rate stress testing. It implements two canonical frameworks on strict IEEE-754 `f64` arithmetic with no external crates, no BLAS/LAPACK linking, and `#![forbid(unsafe_code)]`:

1. **Drechsler, Savov & Schnabl (2017, QJE; 2021, JF) deposit-channel pass-through estimator**: unbalanced bank + quarter two-way fixed effects (TWFE) via alternating projections and Symmetric Kaczmarz Conjugate Gradient, iterative singleton pruning, exact bipartite connected-component degrees of freedom ($K_{\text{FE}} = N_I + N_T - C$), asymmetric rate-hike vs. rate-cut pass-through betas interacted with branch/county/state deposit HHI, Cameron–Gelbach–Miller (2011) / Thompson (2011) two-way cluster-robust covariance with exact `reghdfe` and `fixest` small-sample corrections, Jacobi PSD spectral projection, Wald symmetry tests, and parallel restricted Wild Cluster Bootstrap.
2. **Jiang, Matvos, Piskorski & Seru (2023, NBER WP 31048 / 2024, JF) mark-to-market loss and uninsured-deposit run solvency simulator**: multi-bucket HTM, AFS, and loan repricing across four pricing kernels (modified duration, duration + convexity with monotonicity guard, exact zero-coupon, and cancellation-free exact semiannual par-coupon), Category I/II vs. AOCI opt-out regulatory capital treatment, Insured Deposit Coverage Ratio (IDCR), fire-sale liquidation haircuts, optional DSS deposit franchise value offset, exact closed-form critical run fraction $s_i^*(\Delta r)$, and safeguarded Brent–Newton critical rate shocks $\Delta r_i^*(s)$ across rate-shock $\times$ run-fraction grids.

**Provenance & verification:** All benchmark timings and parity figures below were measured live on 2026-12-29 across Rust, Python (`3.12.3` / `3.12.13`, NumPy `2.6.0`), R (`4.6.2`, `fixest 0.14.2`, `data.table 1.18.6.1`), and StataNow (`19.5 SE`). Primary fleet figures come verbatim from [benchmarks/results.json](benchmarks/results.json) (`measured_at_utc: 2026-12-29T10:12:59Z`); complementary `b1` 4-workload Rust-vs-Python timings and the 4,861-check parity matrix come verbatim from [benchmarks/parity_summary.json](benchmarks/parity_summary.json).

---

## Why Pure Base Rust Matters for Empirical Researchers

Empirical banking pipelines typically stitch together Stata `reghdfe` licenses, R `fixest`, or Python NumPy/pandas stacks across large Call Report panels ($N = 180{,}000+$ bank–quarters) and nonlinear per-bank stress-test loops. That introduces three recurring research bottlenecks:

- **High-dimensional TWFE & exact two-way inference:** Naive dummy-variable matrices scale poorly in memory, while subtle mismatches in singleton pruning, connected-component rank, nested-FE degrees of freedom, and PSD spectral truncation routinely shift cluster-robust standard errors and $t$-statistics between packages.
- **Per-bank nonlinear root-finding:** Solving critical rate-shock thresholds $\Delta r_i^*(s)$ and run solvency grids across 4,500 commercial banks involves branching piecewise-linear liquidity constraints and safeguarded root-finding that vectorize awkwardly in interpreted runtimes.
- **Dependency drift & reproducibility:** `crates/depositbeta-core/Cargo.toml` has an **empty `[dependencies]` table** (Rust `std` only, including `std::thread::scope`), and `crates/depositbeta-cli/Cargo.toml` depends exclusively on `depositbeta-core` (zero `clap`, `serde`, `rand`, or BLAS/LAPACK crates). Both crates enforce `#![forbid(unsafe_code)]` with zero `unwrap()`/`expect()`/`panic!()` calls in library or CLI source (`Result<T, DepositbetaError>` throughout). It builds offline on Linux `x86_64` and macOS `arm64`, produces bit-identical results across fleet architectures (`max_abs_diff = 0.0` across `m5`, `mm4`, `m4`, and `ms5`), and removes license barriers for replication packages.

---

## Live Measured Benchmarks

All timed runs execute **1 cold pass + 3 warm passes** on identical CSV inputs, fixed convergence tolerance (`1e-13` for Rust/Python/Stata; `1e-11` for R `fixest 0.14.2`, which rejects tolerances $\le 2.2204 \times 10^{-12}$), and identical `reghdfe` two-way cluster VCOV specifications. Reported compute times are the **median of the 3 warm compute runs**; end-to-end (E2E) times are `cold_load_ms + median_compute_ms`.

### Table 1A — Fleet Multi-Engine & Cross-Architecture Benchmarks (`scale.csv`, `N = 180,000` DSS `asym-twfe`)

Source: [benchmarks/results.json](benchmarks/results.json) (`measured_at_utc: 2026-12-29T10:12:59Z`, `4,737` banks $\times$ `40` quarters, `reghdfe` two-way cluster VCOV).  
*Note on missing fields in `results.json`:* `engines.rust_b1` and `engines.rust_parity` are `null` in `benchmarks/results.json` (not populated by the fleet aggregator on `b1`); all 8 other engine records completed with exit code `0`. Same-host `b1` Rust timings are reported separately in Table 2 from [benchmarks/parity_summary.json](benchmarks/parity_summary.json).

| Engine Record | Host / Runtime | Threads | Load (ms) | Median Compute (ms) | Warm Runs (ms) | E2E (ms) | Throughput (rows/s) | Same-Host Compute Speedup |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `rust_ms5` | `ms5` / Rust release | 18 | 44.314 | **24.495** | `[24.666, 24.495, 24.344]` | 68.808 | 7,348,501 | — |
| `rust_m5` | `m5` (Apple M5) / Rust release | 10 | 63.618 | **32.686** | `[32.686, 32.722, 32.339]` | 96.304 | 5,506,931 | **1.90x** vs `r_m5` (`0.76x` E2E) |
| `r_m5` | `m5` / R `4.6.2`, `fixest 0.14.2`, `data.table 1.18.6.1` | auto | 11.000 | 62.000 | `[62.000, 61.000, 63.000]` | 73.000 | — | 1.00x (R baseline) |
| `rust_mm4` | `mm4` (Mac Mini M4) / Rust release | 10 | 54.713 | **35.523** | `[35.523, 31.742, 36.908]` | 90.236 | 5,067,157 | **12.89x** vs `stata_mm4` (**11.36x** E2E) |
| `stata_mm4` | `mm4` / StataNow `19.5 SE` (Mata TWFE/CGM) | SE | 567.000 | 458.000 | `[457.000, 459.000, 458.000]` | 1,025.000 | — | 1.00x (Stata baseline) |
| `rust_m4` | `m4` (MacBook Air M4) / Rust release | 10 | 62.739 | **44.107** | `[37.217, 44.107, 44.842]` | 106.845 | 4,081,023 | **1.26x** vs `python_m4` (`0.69x` E2E) |
| `python_m4` | `m4` / Python `3.12.13`, NumPy `2.6.0`, pandas `3.1.2`, statsmodels `0.15.0` (RSS `278.09 MB`) | auto | 17.734 | 55.723 | `[56.053, 55.723, 55.597]` | 73.457 | — | 1.00x (Python baseline) |
| `python_b1` | `b1` (Ryzen 7 6800H) / Python `3.12.3`, NumPy `2.6.0`, pandas `3.1.2`, statsmodels `0.15.0` (RSS `285.98 MB`) | 16 | 24.524 | 129.687 | `[115.749, 129.687, 130.715]` | 154.211 | — | See Table 2 (`rust_b1` is `null` here) |

### Table 1B — Additional Workloads Recorded in [benchmarks/results.json](benchmarks/results.json)

Median warm compute ms / end-to-end ms (`cold_load_ms + median_compute_ms`) across the remaining three benchmark datasets (`parity_dss`: `5,000` rows; `parity_jmps`: `500` banks; `scale_jmps`: `4,500` banks $\times$ `50` grid cells + `4,500 × 3` critical shock roots):

| Engine Record | `parity_dss` (5,000 rows) | `parity_jmps` (500 banks) | `scale_jmps` (4,500 banks) |
|---|---:|---:|---:|
| `python_b1` | `3.477 ms` / `6.380 ms` | `7.806 ms` / `9.624 ms` | `11.998 ms` / `19.878 ms` |
| `python_m4` | `2.105 ms` / `3.094 ms` | `2.682 ms` / `3.299 ms` | `7.289 ms` / `9.773 ms` |
| `r_m5` | `11.000 ms` / `21.000 ms` | `7.000 ms` / `16.000 ms` | `30.000 ms` / `41.000 ms` |
| `stata_mm4` | `13.000 ms` / `246.000 ms` | `6.000 ms` / `30.000 ms` | `51.000 ms` / `104.000 ms` |

*(No Rust records for `parity_dss`, `parity_jmps`, or `scale_jmps` are stored inside `benchmarks/results.json`; those are recorded on `b1` in Table 2.)*

### Table 2 — Primary-Host (`b1`, AMD Ryzen 7 6800H, 16 threads) All-4-Workload Rust vs. Python Comparison

Source: [benchmarks/parity_summary.json](benchmarks/parity_summary.json) (generated by `benchmarks/compare_parity.py` on `2026-12-29`).

| Workload | Rust Load / Compute / E2E (ms) | Python Load / Compute / E2E (ms) | Compute Speedup | E2E Speedup |
|---|---:|---:|---:|---:|
| `parity_dss_5000` (5,000 rows) | `2.884` / **`1.009`** / `3.893` | `2.904` / `3.477` / `6.380` | **3.45x** | **1.64x** |
| `scale_dss_180000` (180,000 rows) | `89.053` / **`36.427`** / `125.480` | `24.524` / `129.687` / `154.211` | **3.56x** | **1.23x** |
| `parity_jmps_500` (500 banks) | `0.928` / **`0.722`** / `1.650` | `1.818` / `7.806` / `9.624` | **10.81x** | **5.83x** |
| `scale_jmps_4500` (4,500 banks) | `5.206` / **`1.610`** / `6.816` | `7.880` / `11.998` / `19.878` | **7.45x** | **2.92x** |

### Real Empirical FDIC Validation (`2022Q2–2026Q1`)

Joined at runtime from three public agency CSV extracts documented in [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md): `fdic_call_reports_real.csv` (`20,000` rows, FFIEC 031/041), `fdic_sod_hhi_real.csv` (`20,000` rows, FDIC Summary of Deposits, lagged 1 year on `[0, 1]` scale), and `ust_yield_curve_real.csv` (`15,000` rows, U.S. Treasury `2Y` tenor). Overlapping panel: `2,807` raw rows, `3` singletons pruned $\rightarrow$ **`2,804` bank–quarters (`210` banks $\times$ `15` quarters, `1` connected component)**. All coefficients, SEs, $t$-statistics, and $p$-values below agree across Rust, Python (`python_b1`/`python_m4`), and StataNow (`stata_mm4`) to $\le 2.65 \times 10^{-12}$ (abs) / $\le 1.10 \times 10^{-12}$ (rel):

| Specification | $R^2_{\text{full}}$ | $R^2_{\text{within}}$ | Regressor | Estimate | Two-Way Cluster SE (`reghdfe`) | $t$-stat | $p$-value |
|---|---:|---:|---|---:|---:|---:|---:|
| `asym-bank` | `0.082796` | `0.045654` | `delta_r_hike_lag0` | `0.358400` | `0.185651` | `1.9305` | `0.0741` |
| `asym-bank` | `0.082796` | `0.045654` | `delta_r_cut_lag0` | `0.002063` | `0.213931` | `0.0096` | `0.9924` |
| `asym-bank` | `0.082796` | `0.045654` | `delta_r_hike_x_hhi_lag0` | `0.049373` | `0.143898` | `0.3431` | `0.7366` |
| `asym-bank` | `0.082796` | `0.045654` | `delta_r_cut_x_hhi_lag0` | `-0.200614` | `0.048815` | `-4.1097` | `0.0011` |
| `asym-bank` | `0.082796` | `0.045654` | `bank_hhi` | `-0.000468` | `0.006762` | `-0.0692` | `0.9458` |
| `asym-twfe` | `0.314240` | `0.001520` | `delta_r_hike_x_hhi_lag0` | `0.166136` | `0.158327` | `1.0493` | `0.3118` |
| `asym-twfe` | `0.314240` | `0.001520` | `delta_r_cut_x_hhi_lag0` | `-0.163766` | `0.082184` | `-1.9927` | `0.0662` |
| `asym-twfe` | `0.314240` | `0.001520` | `bank_hhi` | `-0.007844` | `0.003048` | `-2.5732` | `0.0221` |

Real-data join + estimation compute time recorded in `results.json`: `python_b1` `5.624 ms` (load `509.691 ms`), `python_m4` `3.503 ms` (load `200.401 ms`), `stata_mm4` `22.000 ms` (load `1,183.000 ms`).

---

## Mathematical Formulation & Implemented Estimators

The full specification, edge-case table, and complexity analysis live in [docs/MATH_SPEC.md](docs/MATH_SPEC.md).

### 1. FDIC Call Report Flow De-Accumulation & Deposit HHI

Because FFIEC 031/041 income items (`interest_expense`) are cumulative calendar year-to-date (YTD), quarterly flows are recovered as $IE_{i,t}^{(q)} = IE_{i,t}^{\text{YTD}}$ for Q1 and $IE_{i,t}^{\text{YTD}} - IE_{i,t-1}^{\text{YTD}}$ for Q2–Q4 (missing prior quarters are excluded rather than mis-assigned). Annualized deposit rates use average deposits $\bar{D}_{i,t} = \frac{1}{2}(D_{i,t} + D_{i,t-1})$:

$$r_{i,t}^{\text{dep}} = 4 \cdot \frac{IE_{i,t}^{(q)}}{\bar{D}_{i,t}}, \qquad \Delta r_{i,t}^{\text{dep}} = r_{i,t}^{\text{dep}} - r_{i,t-1}^{\text{dep}}.$$

Local deposit market concentration follows Drechsler, Savov & Schnabl (2017):

$$\text{CountyHHI}_{c,\tau} = \sum_{b \in \mathcal{B}_{c,\tau}} \left(\frac{D_{b,c,\tau}}{D_{c,\tau}}\right)^2 = \frac{\text{CountyHHI}_{c,\tau}^{\text{DOJ}}}{10{,}000}, \qquad \text{BankHHI}_{i,\tau} = \sum_{c \in \mathcal{C}_{i,\tau}} \frac{D_{i,c,\tau}}{D_{i,\tau}^{\text{SOD}}} \cdot \text{CountyHHI}_{c,\tau}.$$

When branch-to-bank linkages are absent, `compute_state_hhi_from_sod` constructs the deposit-weighted state proxy $\text{StateHHI}_{s,\tau} = \frac{\sum_{c \in s} D_{c,\tau} \cdot \text{CountyHHI}_{c,\tau}}{\sum_{c \in s} D_{c,\tau}}$, lagged one year in `build_panel_from_fdic`.

### 2. DSS (2017/2021) Deposit-Channel Pass-Through Estimator

Decompose quarterly policy rate changes into hiking and cutting regimes:

$$\Delta r_t^+ = \max(\Delta r_t, 0) \ge 0, \qquad \Delta r_t^- = \min(\Delta r_t, 0) \le 0, \qquad \Delta r_t = \Delta r_t^+ + \Delta r_t^-.$$

Because $\Delta r_t^- \le 0$, both $\beta^+$ and $\beta^-$ share the same $[0, 1]$ pass-through sign convention ($\beta^+ < \beta^-$ indicates upward-sticky / downward-flexible pricing; $\gamma^+ < 0$ means market power dampens pass-through during rate hikes).

- **Asymmetric Bank FE (`asym-bank`):**
  $$\Delta y_{i,t} = \alpha_i + \sum_{\ell=0}^{L} \beta_\ell^+ \Delta r_{t-\ell}^+ + \sum_{\ell=0}^{L} \beta_\ell^- \Delta r_{t-\ell}^- + \sum_{\ell=0}^{L} \gamma_\ell^+ (\Delta r_{t-\ell}^+ H_{i,t}) + \sum_{\ell=0}^{L} \gamma_\ell^- (\Delta r_{t-\ell}^- H_{i,t}) + \theta H_{i,t} + \mathbf{z}_{i,t}^\top \boldsymbol{\delta} + \varepsilon_{i,t}.$$
- **Asymmetric Bank + Quarter TWFE (`asym-twfe`):**
  $$\Delta y_{i,t} = \alpha_i + \lambda_t + \sum_{\ell=0}^{L} \gamma_\ell^+ (\Delta r_{t-\ell}^+ H_{i,t}) + \sum_{\ell=0}^{L} \gamma_\ell^- (\Delta r_{t-\ell}^- H_{i,t}) + \theta H_{i,t} + \mathbf{z}_{i,t}^\top \boldsymbol{\delta} + \varepsilon_{i,t}.$$
  Purely aggregate shocks $\Delta r_{t-\ell}^\pm$ lie in $\operatorname{col}(\mathbf{D}_T)$ and are absorbed by $\lambda_t$; `asym-twfe-bank` retains both baseline and interaction slopes when shocks vary at the bank level ($\Delta r_{i,t}$). Symmetric special cases (`sym-bank`, `sym-twfe`) enforce $\beta_\ell^+ = \beta_\ell^-$ and $\gamma_\ell^+ = \gamma_\ell^-$.
- **Bank-Specific Expense Beta & Deposit Franchise Value (`dss.rs`):** Per-bank OLS estimates $\hat{\beta}_i^{\text{exp}} = \sum_{\ell=0}^{L} \hat{\beta}_{i,\ell}$ and computes $v_i^{\text{DF}}(r) = ((1 - \beta_i^{\text{exp}})r - c_i) \cdot \frac{1 - (1+r)^{-H}}{r}$.

### 3. TWFE Projection & Two-Way Cluster-Robust Inference

After iterative singleton pruning (Correia 2015) and bipartite connected-component counting $C$ via Union-Find (Abowd, Creecy & Kramarz 2002; $K_{\text{FE}} = N_I + N_T - C$), columns are demeaned in parallel via `std::thread::scope` using either Gauss–Seidel alternating projections or the default $\mathbf{W}$-self-adjoint Symmetric Kaczmarz Conjugate Gradient operator:

$$\mathbf{L} = \mathbf{I}_N - \mathbf{M}_I \mathbf{M}_T \mathbf{M}_I, \qquad \max\!\left(\|\mathbf{P}_I \tilde{\mathbf{v}}\|_\infty,\; \|\mathbf{P}_T \tilde{\mathbf{v}}\|_\infty\right) \le \varepsilon_{\text{tol}} \|\mathbf{v}\|_\infty.$$

The demeaned system is solved via overflow-safe column-equilibrated Householder QR with column pivoting, yielding $\hat{\boldsymbol{\beta}}$ and SPD bread $\mathbf{B} = (\tilde{\mathbf{X}}^\top \mathbf{W} \tilde{\mathbf{X}})^{-1}$. Two-way cluster covariance follows Cameron, Gelbach & Miller (2011) / Thompson (2011):

$$\widehat{\mathbf{V}}_{\text{TW}} = q_{\text{dof}} \cdot \mathbf{B}\!\left(c_I \boldsymbol{\Omega}_I + c_T \boldsymbol{\Omega}_T - c_{I\cap T} \boldsymbol{\Omega}_{I\cap T}\right)\mathbf{B},$$

supporting exact `reghdfe` (`Nested` + `Conventional` $G_d/(G_d-1)$) and `fixest` (`Nested`/`Full` + `MinCluster` $G_{\min}/(G_{\min}-1)$) small-sample corrections, Jacobi PSD spectral truncation ($\lambda_j \leftarrow \max(\lambda_j, 0)$), exact regularized-incomplete-beta Student-$t$ and $F$ $p$-values, linear Wald symmetry tests, and parallel restricted Wild Cluster Bootstrap (Rademacher and Webb 6-point weights with $\mathbf{M}_{\mathbf{D}}$ re-projection).

### 4. JMPS (2023) Mark-to-Market Loss & Uninsured-Deposit Run Solvency

For each bank $i$ with cash $C_i$, asset buckets $A_{i,k}$ (HTM, AFS, Loans, Other), insured deposits $D_i^I$, uninsured deposits $D_i^U$, secured wholesale funding $W_i^{\text{sec}}$, and equity $E_i$, four repricing kernels evaluate bucket losses $L_{i,k}(\Delta r_k)$:

1. **Modified Duration:** $L_{i,k}^{(1)} = A_{i,k}\min(1, D_k \Delta r_k)$.
2. **Duration + Convexity:** $L_{i,k}^{(2)} = A_{i,k}\min\!\left(1, D_k \Delta r_k - \frac{1}{2}C_k \Delta r_k^2\right)$ (clamped at $\Delta r_k = D_k/C_k$ when `enforce_monotone_convexity = true`).
3. **Exact Zero-Coupon:** $L_{i,k}^{\text{ZC}} = A_{i,k}\!\left[1 - \left(\frac{1 + y_{0,k}}{1 + y_{0,k} + \Delta r_k}\right)^{T_k}\right]$.
4. **Exact Semiannual Par-Coupon (cancellation-free):** with $y = y_{0,k} + \Delta r_k$ and $n = 2T_k$, $L_{i,k}^{\text{par}} = A_{i,k} \frac{\Delta r_k}{y}\!\left(-\operatorname{expm1}(-n \ln(1 + y/2))\right)$, avoiding $1 - P_k(y)$ catastrophic cancellation as $\Delta r_k \to 0$.

Under uninsured withdrawal fraction $s \in [0, 1]$, fire-sale haircut $\phi \in [0, 1)$, optional FHLB/repo seniority $\psi \in \{0, 1\}$, and optional DSS deposit franchise offset $V_i^{\text{DF}}(\Delta r, s)$:

$$R_i(\Delta r, s) = \max(0, A_i - L_i^{\text{total}}(\Delta r)) + V_i^{\text{DF}}(\Delta r, s) - \psi W_i^{\text{sec}} - s D_i^U - \underbrace{\frac{\phi}{1 - \phi}\max(s D_i^U - C_i, 0)}_{\text{FS}_i(s;\phi)}.$$

Bank $i$ is MTM-insolvent if $\tilde{E}_i(\Delta r) + V_i^{\text{DF}}(\Delta r, 0) < 0$, and run-insolvent (insured-deposit impaired) if $\text{IDCR}_i(\Delta r, s) = R_i(\Delta r, s)/D_i^I < 1$. The simulator computes exact closed-form critical run fractions $s_i^*(\Delta r)$ (piecewise continuous across $s_{\text{cash}} = C_i / D_i^U$) and safeguarded Brent–Newton critical rate shocks $\Delta r_i^*(s) \in [0, \Delta r_{\max}]$ in parallel across banks.

### Academic Citations

- Drechsler, I., Savov, A., & Schnabl, P. (2017). "The Deposits Channel of Monetary Policy." *The Quarterly Journal of Economics*, 132(4), 1819–1876.
- Drechsler, I., Savov, A., & Schnabl, P. (2021). "Banking on Deposits: Maturity Transformation without Interest Rate Risk." *The Journal of Finance*, 76(3), 1091–1143.
- Drechsler, I., Savov, A., Schnabl, P., & Wang, O. (2023). "Banking on Uninsured Deposits." *NBER Working Paper No. 31138*.
- Jiang, E. X., Matvos, G., Piskorski, T., & Seru, A. (2023). "Monetary Tightening and U.S. Bank Fragility in 2023: Mark-to-Market Losses and Uninsured Depositor Runs?" *NBER Working Paper No. 31048* (*The Journal of Finance*, 2024).
- Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011). "Robust Inference With Multiway Clustering." *Journal of Business & Economic Statistics*, 29(2), 238–249.
- Thompson, S. B. (2011). "Simple Formulas for Standard Errors That Cluster by Both Firm and Time." *Journal of Financial Economics*, 99(1), 1–10.
- Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). "Bootstrap-Based Improvements for Inference with Clustered Errors." *The Review of Economics and Statistics*, 90(3), 414–427.
- MacKinnon, J. G., Nielsen, M. Ø., & Webb, M. D. (2023). "Cluster-Robust Inference: A Guide to Empirical Practice." *Journal of Econometrics*, 232(2), 272–299.
- Gaure, S. (2013). "OLS with Multiple High Dimensional Category Variables." *Computational Statistics & Data Analysis*, 66, 8–18.
- Correia, S. (2016). "A Feasible Estimator for Linear Models with Multi-Way Fixed Effects." Working Paper (`reghdfe`).
- Abowd, J. M., Creecy, R. H., & Kramarz, F. (2002). "Computing Person and Firm Effects Using Linked Longitudinal Employer-Employee Data." *LEHD Technical Paper TP-2002-06*.

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

The release binary is placed at `target/release/depositbeta` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`). No network access, C compiler BLAS stack, or package-manager downloads are required.

### CLI Commands

```bash
# Self-contained synthetic DSS (200 banks x 40 quarters) + JMPS (1,000 banks) showcase
./target/release/depositbeta demo

# Estimate DSS pass-through on a panel CSV (outputs JSON + load_ms / compute_ms / elapsed_ms)
./target/release/depositbeta estimate \
  --input benchmarks/data/parity.csv \
  --spec asym-twfe \
  --vcov reghdfe

# Estimate directly from raw FDIC Call Reports + SOD HHI + U.S. Treasury yield curve CSVs
./target/release/depositbeta estimate \
  --input /path/to/fdic_call_reports_real.csv \
  --sod /path/to/fdic_sod_hhi_real.csv \
  --ust /path/to/ust_yield_curve_real.csv \
  --tenor 2Y

# Evaluate JMPS (2023) MTM losses & run solvency grid on a bank balance-sheet CSV
./target/release/depositbeta estimate \
  --input benchmarks/data/parity_jmps.csv \
  --pricing convexity \
  --haircut 0.05

# Run full cross-language parity payload (all DSS specs + 5 JMPS grids + thresholds)
./target/release/depositbeta parity \
  --input benchmarks/data/parity.csv \
  --jmps-input benchmarks/data/parity_jmps.csv \
  --output parity_out.json

# Run cold + 3 warm timing benchmarks on the 180,000-row scale panel
./target/release/depositbeta bench \
  --input benchmarks/data/scale.csv \
  --runs 3
```

Additional utility subcommands: `dss` (synthetic DSS panel), `jmps` (synthetic JMPS stress test), `hhi` (state HHI aggregation from an FDIC SOD CSV), and `info` (default configuration and build metadata as JSON).

### Rust Library API Example

```rust
use depositbeta_core::dss::estimate_dss;
use depositbeta_core::jmps::simulate_solvency_grid;
use depositbeta_core::synth::{generate_dss_panel, generate_jmps_banks};
use depositbeta_core::{
    compute_system_solvency_thresholds, ClusterVcovConfig, DssConfig, DssModelSpec,
    JmpsConfig, Result, SyntheticDssDgp, SyntheticJmpsConfig,
};

fn main() -> Result<()> {
    // 1. DSS (2017/2021) asymmetric TWFE pass-through with reghdfe two-way cluster SEs
    let panel = generate_dss_panel(&SyntheticDssDgp::default())?;
    let dss_res = estimate_dss(
        &panel,
        &DssConfig {
            spec: DssModelSpec::AsymmetricTwoWayFe,
            vcov: ClusterVcovConfig::stata_reghdfe(),
            ..DssConfig::default()
        },
    )?;
    for c in &dss_res.coefficients {
        println!("{}: {:.5} (SE {:.5}, p={:.3e})", c.name, c.estimate, c.std_error, c.p_value);
    }

    // 2. JMPS (2023) MTM loss & uninsured-deposit run solvency grid + critical rate shocks
    let banks = generate_jmps_banks(&SyntheticJmpsConfig {
        n_banks: 1_000,
        seed: 2026_0311,
    })?;
    let jmps_cfg = JmpsConfig {
        fire_sale_haircut: 0.05,
        ..JmpsConfig::default()
    };
    let grid = simulate_solvency_grid(&banks, &[0.01, 0.02, 0.03, 0.04], &[0.0, 0.5, 1.0], &jmps_cfg)?;
    let thresholds = compute_system_solvency_thresholds(&banks, &jmps_cfg)?;
    println!("Simulated {} grid cells across {} banks", grid.cells.len(), thresholds.len());
    Ok(())
}
```

---

## Foreign Language Wrappers (Python, R & Stata)

Thin, zero-extra-crate wrappers invoke the compiled `depositbeta` release binary (`depositbeta-cli`) over temporary RFC-4180 CSV and IEEE-754 JSON files. All three auto-discover `depositbeta` via `DEPOSITBETA_BIN`, `CARGO_TARGET_DIR`, `target/{release,debug}/`, or `PATH` (build once with `cargo build --release`).

### Python ([wrappers/python/depositbeta_py.py](wrappers/python/depositbeta_py.py))

Uses Python stdlib + `numpy` only (also accepts `pandas.DataFrame` via duck typing) and returns NumPy-native `DssResult` / `JmpsResult` dataclasses with full `vcov` covariance matrices (`--vcov-matrix`):

```python
import sys
sys.path.insert(0, "wrappers/python")
from depositbeta_py import estimate_dss, estimate_jmps

# DSS pass-through from a CSV path, DataFrame, dict of arrays, or keyword NumPy arrays
res = estimate_dss("benchmarks/data/parity.csv", spec="asym-twfe", vcov="reghdfe", lags=1)
print(res.summary())
beta, se, V = res.coef, res.se, res.vcov  # NumPy float64 arrays

# JMPS (2023) MTM loss & run solvency grid
stress = estimate_jmps("benchmarks/data/parity_jmps.csv", pricing="convexity", haircut=0.05)
print(stress.summary())
```

Run the self-contained doctests and demo:

```bash
python3 -m doctest -v wrappers/python/depositbeta_py.py
python3 wrappers/python/depositbeta_py.py
```

### R ([wrappers/r/depositbeta.R](wrappers/r/depositbeta.R))

Marshals `data.frame` / `data.table` inputs via `data.table::fwrite()` (zero `jsonlite` required; includes a built-in pure base-R RFC-8259 JSON parser) and returns tidy S3 objects with `coef()`, `vcov()`, `tidy()`, and `print()` methods:

```r
source("wrappers/r/depositbeta.R")

fit <- depositbeta_estimate(panel_dt, spec = "asym-twfe", vcov = "reghdfe")
fit$coefficients      # tidy data.frame (term, estimate, std.error, statistic, p.value, conf.low, conf.high)
vcov(fit)             # named k x k two-way cluster covariance matrix
fit$wald_tests        # tidy Wald symmetry tests

stress <- depositbeta_jmps(banks_dt, pricing = "convexity", haircut = 0.05)
stress$grid           # tidy rate-shock x run-fraction solvency grid
```

### Stata ([wrappers/stata/depositbeta.ado](wrappers/stata/depositbeta.ado))

Self-contained `.ado` command with a built-in Mata JSON parser (zero external SSC packages). Exports the active sample to a temporary CSV, invokes `depositbeta` via `shell`, and posts results natively into `e()` (DSS, `eclass` with full `e(b)`, `e(V)`, `e(sample)`, and `ereturn display`) or `r()` (JMPS, `rclass` with scalars and `r(grid)`):

```stata
adopath ++ "wrappers/stata"

* DSS (2017/2021) asymmetric TWFE with reghdfe two-way cluster SEs (posts e(b), e(V), e() scalars)
depositbeta outcome delta_rate bank_hhi, bank(bank_id) quarter(quarter_id) ///
    spec(asym-twfe) vcov(reghdfe)
ereturn list
test delta_r_hike_x_hhi_lag0 = delta_r_cut_x_hhi_lag0

* JMPS (2023) MTM loss & run solvency grid (posts r() scalars and r(grid))
depositbeta jmps, using("benchmarks/data/parity_jmps.csv") ///
    pricing(convexity) haircut(0.05) shocks(100 200 300 400) runs(0 0.5 1)
return list
```

---

## Numerical Parity & Verification

Target tolerance across every coefficient, standard error, $t$-stat, $p$-value, CI, VCOV entry, Wald test, MTM loss, insolvent bank count, FDIC shortfall, and critical threshold: **`1e-9`**. All 4 engines pass with **0 failures**.

### Table 3A — `scale.csv` (`N = 180,000`) Cross-Engine Agreement ([benchmarks/results.json](benchmarks/results.json))

Maximum absolute difference across `r2_within`, point estimates, and two-way cluster SEs compared directly against `rust_m5` (`delta_r_hike_x_hhi_lag0 = -0.243675385384`, `SE = 0.019667093119`):

| Engine Record | Compared Against | `max_abs_diff` |
|---|---|---:|
| `rust_mm4`, `rust_m4`, `rust_ms5` | `rust_m5` (Apple Silicon M4 / M5 / ms5) | **`0.000e+00`** (bit-identical) |
| `stata_mm4` (StataNow `19.5 SE`) | `rust_m5` | `1.110e-16` |
| `python_b1` (Python `3.12.3` / NumPy `2.6.0`) | `rust_m5` | `3.608e-16` |
| `python_m4` (Python `3.12.13` / NumPy `2.6.0`) | `rust_m5` | `9.298e-16` |
| `r_m5` (R `4.6.2` / `fixest 0.14.2`, `fixef.tol = 1e-11`) | `rust_m5` | `8.549e-15` |

### Table 3B — Full 4-Engine Parity Matrix ([benchmarks/parity_summary.json](benchmarks/parity_summary.json))

Overall verdict: **`passed: true`** (`tolerance: 1e-9`, **`4,861 / 4,861` checks passed, `0` failures**). Large dollar aggregates (~$1T) are compared on relative difference; rates, shares, ratios, and coefficients on absolute difference.

| Suite | Checked | Failed | `max_abs_diff` | `max_rel_diff` | Worst Metric & Key |
|---|---:|---:|---:|---:|---|
| `dss_5000` (Rust vs. Python, 6 specs + CG vs. AP) | 410 | 0 | `2.181e-11` | `2.181e-11` | `2.181e-11` (`parity.dss.asym_bank_fixest.coef.bank_hhi.t_stat`) |
| `jmps_500` (Rust vs. Python, 5 grids + 20 bank roots) | 1,112 | 0 | `1.639e-07` | `1.056e-13` | `1.056e-13` (`parity.jmps.exact_zero_coupon[8].total_insured_shortfall`) |
| `scale_check` (`180k` DSS + `4.5k` JMPS vs. Python) | 15 | 0 | `3.608e-16` | `3.608e-16` | `3.608e-16` (`scale.dss.coef.delta_r_hike_x_hhi_lag0.estimate`) |
| `real_fdic` (`2,804` real FDIC bank–quarters vs. Python) | 127 | 0 | `2.653e-12` | `6.861e-13` | `6.861e-13` (`real.dss_asymmetric_bank_fe.wald.hhi_symmetry.wald_chi2`) |
| `r_oracle` (Rust vs. R `4.6.2` `fixest` + JMPS) | 1,535 | 0 | `9.537e-07` | `1.902e-12` | `1.902e-12` (`r.dss.sym_bank_reghdfe.coef.delta_r_x_hhi_lag0.t_stat`) |
| `stata_oracle` (Rust vs. StataNow `19.5 SE` Mata + real FDIC) | 1,662 | 0 | `1.639e-07` | `1.102e-12` | `1.102e-12` (`stata.real.bank_fe.coef.delta_r_cut_x_hhi_lag0.t_stat`) |

### Local CI & Reproduction Commands

Zero `.github/workflows/` files exist in this repository; CI runs strictly locally:

```bash
# Local CI gate: workflow-absence check, cargo fmt, clippy (-D warnings), release tests (65/65)
bash scripts/verify.sh

# Regenerate deterministic benchmark CSVs (seed = 42, gitignored) & rerun Python parity check
python3 benchmarks/generate_data.py && python3 benchmarks/compare_parity.py --rerun-python
```

Full line-by-line audit findings (5 numerical/safety bugs diagnosed, fixed, and regression-tested) are documented in [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md).

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most vs. where C CSV parsers win:** On pure compute, Rust delivers its largest speedups on nonlinear per-bank JMPS stress grids and root-finding (**`7.45x–10.81x`** vs. vectorized Python on `b1`) and against StataNow (**`12.89x`** compute / **`11.36x`** E2E on `mm4` for `180,000`-row DSS). For a single-shot CLI call from a 28 MB CSV (`scale.csv`), the zero-dependency `std` CSV parser (`44.3–89.1 ms`) is slower than C-backed `data.table::fread` (`11.0 ms` on `m5`) and `pandas.read_csv` (`17.7–24.5 ms`), making R `fixest` (`73.0 ms` vs. `96.3 ms` on `m5`) and Python (`73.5 ms` vs. `106.8 ms` on `m4`) faster end-to-end on one-off CSV reads. Rust pulls ahead decisively once data is loaded in memory (library use, repeated specifications, Wild Cluster Bootstrap, or JMPS grids).
- **Thread-scaling mechanics:** CG-MAP TWFE parallelizes across the $K + 1$ columns via `std::thread::scope`. On a 3-regressor `asym-twfe` specification ($K + 1 = 4$), at most 4 worker threads are active during projection regardless of core count. Wider distributed-lag specs ($L = 3$, $K + 1 \ge 10$), Wild Cluster Bootstrap draws, and JMPS bank shards utilize all available cores up to memory bandwidth.
- **Unpopulated `results.json` keys:** As noted in Table 1A, `engines.rust_b1` and `engines.rust_parity` were `null` in `benchmarks/results.json`; primary-host `b1` Rust numbers are reported separately from `benchmarks/parity_summary.json`.
- **R `fixest` tolerance floor:** `fixest 0.14.2` rejects `fixef.tol <= 2.2204e-12`, so the R benchmark runs at `1e-11` while Rust, Python, and Stata run at `1e-13`. Cross-engine agreement on `scale.csv` still holds at `8.549e-15`.
- **PSD eigenvector rounding:** The worst `t_stat` discrepancy across all DSS specs (`2.181e-11` on `asym_bank_fixest.coef.bank_hhi.t_stat`) stems from Jacobi vs. LAPACK eigenvector rounding after projecting a slightly negative raw eigenvalue (`min_eigenvalue_raw = -0.00154`) of the two-way cluster VCOV—about 45x tighter than the `1e-9` target.
- **Real FDIC HHI proxy:** The public county-level SOD summary extract lacks branch-to-bank linkages, so the empirical validation run joins a deposit-weighted state HHI proxy (lagged one year) to Call Reports. Full branch-level `compute_bank_hhi` is implemented in `depositbeta_core::hhi` whenever branch deposit records are available.
- **JMPS modeling scope:** The JMPS (2023) module is a static balance-sheet mark-to-market and run-solvency stress test. It does not endogenize central-bank emergency liquidity facilities (e.g., discount window or BTFP), dynamic deposit migration, or endogenous asset–liability rebalancing.

---

## License

MIT — see [LICENSE](LICENSE).
