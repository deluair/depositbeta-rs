# Adversarial PhD Reviewer 2 Numerical, Econometric & Fairness Audit — `depositbeta-rs`

**Date:** 2026-12-29  
**Scope:** Full line-by-line audit of `docs/MATH_SPEC.md`, `crates/depositbeta-core/src/*.rs`, `crates/depositbeta-cli/src/main.rs`, `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`, `benchmarks/compare_parity.py`, and `scripts/verify.sh`.  
**Verdict:** **PASS** — All 5 newly discovered numerical/safety bugs fixed, regression-tested, and verified against `scripts/verify.sh` (65/65 tests) and `benchmarks/compare_parity.py` (1,664/1,664 scalars within `1e-9`).

---

## 1. Zero-Dependency, Safety & Local-CI Compliance Audit

| Requirement | Status | Evidence |
|---|---|---|
| `crates/depositbeta-core/Cargo.toml` zero external crates | **PASS** | `[dependencies]` is completely empty (`std` only, including `std::thread::scope`). |
| `crates/depositbeta-cli/Cargo.toml` depends only on `depositbeta-core` | **PASS** | Single path dependency `depositbeta-core = { path = "../depositbeta-core" }`. |
| Zero `unwrap()` / `expect()` / `panic!()` in library & CLI source | **PASS** | Verified via `grep -rnE "unwrap\(|expect\(|panic!\(|todo!\(|unimplemented!\(" crates/depositbeta-core/src/ crates/depositbeta-cli/src/` (only a doc comment hit in `error.rs:4`). |
| `#![forbid(unsafe_code)]` | **PASS** | Enforced at crate root in both `crates/depositbeta-core/src/lib.rs` and `crates/depositbeta-cli/src/main.rs`. |
| Zero `.github/workflows/` YAML files | **PASS** | Verified by `scripts/verify.sh` step 1/4; local CI only. |

---

## 2. Mathematical & Econometric Rigor Verification

Every equation in `docs/MATH_SPEC.md` was verified line by line against `depositbeta-core`:

1. **FDIC Call Report YTD Flow De-Accumulation (`dss.rs::build_panel_from_fdic`):** Confirmed exact Q1 assignment (`ie_q = ie_ytd`) and Q2–Q4 same-year differencing (`ie_ytd - prev_ie`) with missing prior quarters dropped rather than mis-assigned; denominator uses average deposits `0.5 * (D_t + D_{t-1})` with single-quarter fallback when `D_t > 0`, matching `benchmarks/bench_python.py` and `benchmarks/bench_stata.do` identically (`2,804` post-pruning obs on real FDIC + SOD + UST 2Y data).
2. **Branch/County/State HHI (`hhi.rs`):** Confirmed multiple branches of the same `(bank_id, market_id, year)` are aggregated prior to squaring shares (`compute_market_hhi`), deposit-weighted bank HHI exposure follows DSS (2017) Eq. 2 (`compute_bank_hhi`), and state HHI proxies skip `0/0` zero-deposit rows and lag by one year (`tau - 1`) in `build_panel_from_fdic`.
3. **TWFE Projection & Exact Absorbed DOF (`twfe.rs`):** Confirmed iterative singleton pruning (Correia 2015), Union-Find bipartite connected components $C$, exact $K_{\text{FE}} = N_I + N_T - C$, and exact $W$-self-adjointness of the Symmetric Kaczmarz operator $L p = p - M_I M_T M_I p = (P_I p - P_I P_T(p - P_I p)) + P_T(p - P_I p)$. Confirmed column-pivoted Householder QR with overflow-safe unit-norm column equilibration (`linalg.rs::qr_ols_solve_prepared`) yields exact coefficients and exact symmetric bread $B = D_s \Pi R^{-1} (R^{-1})^\top \Pi^\top D_s$.
4. **Two-Way Cluster-Robust Inference & Wild Cluster Bootstrap (`cluster.rs`):** Confirmed CGM (2011) / Thompson (2011) three-term meat $\Omega_I, \Omega_T, \Omega_{I\cap T}$, exact `Nested` vs `Full` vs `None` DOF factors (`K_unnested = 0` for Bank/TWFE under two-way clustering, `K_unnested = 1` for pooled intercept, `N_T - C` / `N_I - C` for one-way clustering on TWFE), exact `reghdfe` (`Conventional`) vs `fixest` (`MinCluster`) multipliers, Jacobi PSD spectral projection, exact Loader (2000) saddle-point incomplete beta/gamma special functions, and restricted Wild Cluster Bootstrap (Rademacher & Webb 6-point with $M_D u^*$ re-projection).
5. **JMPS (2023) MTM Valuation & Uninsured Run Solvency (`jmps.rs`):** Confirmed all four pricing kernels (`ModifiedDuration`, `DurationConvexity` with positive-convexity monotonicity guard, `ExactZeroCoupon`, `ExactParCoupon` including exact first/second Taylor derivatives at $y \to 0$), AOCI opt-out vs Category I/II unrecognized CET1 losses, fire-sale deadweight loss $\frac{\phi}{1-\phi}\max(s D_i^U - C_i, 0)$, closed-form critical run fraction $s_i^*(\Delta r)$ (continuous at $s_{\text{cash}} = C_i / D_i^U$), and safeguarded Newton–Brent critical rate shocks $\Delta r_i^*(s)$.

---

## 3. Defects Found & Fixed in This Audit

| # | File & Routine | Severity | Defect Diagnosed | Fix Applied |
|---|---|---|---|---|
| 1 | `crates/depositbeta-core/src/twfe.rs` (`ProjectionWorkspace::project_into`) | **High (Panic / Safety)** | Public method skipped `validate_twfe_config`, `validate_weights`, and slice-length validation (`v`, `v_tilde`, `index`). Mismatched `v_tilde` panicked at `copy_from_slice`; invalid weights/config silently corrupted output. | Added strict `validate_twfe_config`, `validate_weights`, and `DimensionMismatch` checks for `index`, `v`, and `v_tilde` returning `DepositbetaError`. |
| 2 | `crates/depositbeta-core/src/linalg.rs` (`brent_root`, `newton_raphson_1d`) | **High (Silent NaN / Premature Stop)** | Neither root-finder checked finiteness of callback outputs (`fa`, `fb`, `fx`, `next_f`), allowing `NaN` to silently corrupt brackets (`fx < 0.0` evaluates `false`). In `newton_raphson_1d`, `dx.abs() <= 0.5 * x_tol` returned before evaluating `f(x)` at the updated iterate. | Added explicit `!val.is_finite()` guards returning `DepositbetaError::NonFiniteValue` on every evaluation, and moved `newton_raphson_1d`'s `dx` convergence check after evaluating and validating `(next_f, next_df)`. |
| 3 | `crates/depositbeta-core/src/jmps.rs` (`bucket_loss_and_deriv`, `FlatBankBuckets::eval_parallel_losses`, `solve_critical_shock`) | **Medium (Catastrophic Cancellation & NaN Guard)** | `ExactParCoupon` computed `p = (c/y)*(1 - z^{-n}) + z^{-n}` then `a * (1.0 - p)`, losing up to 10 significant digits when $\Delta r \to 0$ ($p \approx 1$). `solve_critical_shock` also lacked finiteness checks on margin evaluations `g(dr)`. | Replaced `1.0 - p` with the algebraically identical cancellation-free form $1 - P_k(y_0 + \Delta r) = \frac{\Delta r}{y} (-\operatorname{expm1}(-n \ln_1p(y/2)))$ in both scalar and SoA grid paths (exact `0.0` at $\Delta r = 0$, `< 1e-9` rel error at $\Delta r = 10^{-10}$), and added `!g.is_finite()` guards in `solve_critical_shock`. |
| 4 | `crates/depositbeta-core/src/linalg.rs` (`solve_linear_system`, `cholesky_solve`, `invert_spd`) | **Medium (Silent Inf/NaN Overflow)** | Back-substitution and Cholesky inversion $(L^{-1})^\top L^{-1}$ could overflow to `Inf`/`NaN` on extreme-scale RHS or near-subnormal SPD diagonals (`~1e-315`) and return `Ok(...)`. | Added explicit finiteness checks on solved vectors and inverse entries, returning `DepositbetaError::NumericalInstability`. |
| 5 | `crates/depositbeta-core/src/rng.rs` (`Rng::student_t`) | **Low (Underflow Div-by-Zero)** | For very small `df` (e.g. `1e-4`), `gamma(0.5 * df, 2.0)` can underflow to `0.0` in `f64`, causing `z / (chi2 / df).sqrt()` to produce `±Inf` or `NaN`. | Floored `(chi2 / df).max(f64::MIN_POSITIVE).sqrt()` so all draws remain finite. |

All 5 fixes are covered by new regression test `audit_stage7_workspace_guards_par_coupon_cancellation_and_nan_root_rejection` in `crates/depositbeta-core/tests/integration_tests.rs`.

---

## 4. Benchmark Fairness Audit (Rust vs Python vs R vs StataNow)

| Check | Rust (`depositbeta`) | Python (`bench_python.py`) | R (`bench_r.R`) | StataNow (`bench_stata.do`) | Verdict |
|---|---|---|---|---|---|
| Datasets | `parity.csv` (5k), `scale.csv` (180k), `parity_jmps.csv` (500), `scale_jmps.csv` (4.5k), real FDIC | Exact same CSVs | Exact same synthetic CSVs | Exact same CSVs + real FDIC | **FAIR** |
| TWFE convergence tol | `1e-13` (CG-MAP, AP verified) | `1e-13` (exact Schur + polish / AP) | `1e-13` (`fixest::feols` `fixef.tol = 1e-13`) | `1e-13` (Mata Schur + polish / AP; `areg`/`xtreg` cross-checked) | **FAIR** |
| Cluster SE & PSD | Two-way CGM (`reghdfe` & `fixest` SSC) + Jacobi PSD | Exact match (`np.linalg.eigh` PSD) | Exact match (`fixest` SSC + `eigen` PSD) | Exact match (`symeigensystem` PSD) | **FAIR** |
| Timed protocol | 1 cold + 3 warm runs, `median_compute_ms` | 1 cold + 3 warm runs, `median_compute_ms` | 1 cold + 3 warm runs (with 15s single-run cap guard) | 1 cold + 3 warm runs (with 15s single-run cap guard) | **FAIR** |
| JMPS benchmark grid & root tol | 10 shocks × 5 runs (`DurationConvexity`), thresholds `dr_max=0.25`, `x_tol=1e-12` | Identical grid, active-set Newton-Bisection, `x_tol=1e-12` | Identical grid, active-set Newton-Bisection, `x_tol=1e-12` | Identical grid, active-set Newton-Bisection, `x_tol=1e-12` | **FAIR** |

*Environment note:* On this Linux host, Rust and the fleet Python benchmark environment (`/tmp/rust-econ-fleet/venv/bench/bin/python`) were executed directly; `Rscript` and `stata-mp`/`stata-se` are not installed on this host, so `bench_r.R` and `bench_stata.do` were audited statically line-by-line for mathematical and timing equivalence.

---

## 5. Final Verification Results

### 5.1 Local CI (`bash scripts/verify.sh`)
- Zero `.github/workflows` check: **PASS**
- `cargo fmt --all -- --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**
- `cargo test --workspace --release`: **PASS** (`6` CLI tests + `15` core tests + `44` integration/audit tests = **65/65 passed**, 0 failed)

### 5.2 Cross-Language Parity & Performance (`benchmarks/compare_parity.py --rerun-python`)
- **Overall Parity Verdict:** `passed: true` (`tolerance: 1e-9`, **0 failures across 1,664 checked scalars**)
  - `dss_5000` (6 specs + Rust CG vs AP): `410/410` passed, worst metric = `2.18e-11` (`parity.dss.asym_bank_fixest.coef.bank_hhi.t_stat`, arising from Jacobi vs LAPACK eigenvector rounding on a PSD-projected tiny variance diagonal)
  - `jmps_500` (5 grids + 20 bank threshold samples + medians): `1,112/1,112` passed, worst metric = `1.06e-13` (`parity.jmps.exact_zero_coupon[8].total_insured_shortfall`)
  - `scale_check` (180,000-row DSS + 4,500-bank JMPS): `15/15` passed, worst metric = `3.61e-16`
  - `real_fdic` (`fdic_call_reports_real.csv` + `fdic_sod_hhi_real.csv` + `ust_yield_curve_real.csv` 2Y): `127/127` passed, worst metric = `6.86e-13`
- **Measured Timings (16 threads, release build vs vectorized NumPy/SciPy/statsmodels):**
  - `parity_dss_5000`: Rust `1.047 ms` vs Python `3.505 ms` (**3.35x** compute speedup)
  - `scale_dss_180000`: Rust `37.504 ms` vs Python `119.646 ms` (**3.19x** compute speedup)
  - `parity_jmps_500`: Rust `0.764 ms` vs Python `7.547 ms` (**9.88x** compute speedup)
  - `scale_jmps_4500`: Rust `1.630 ms` vs Python `11.684 ms` (**7.17x** compute speedup)
