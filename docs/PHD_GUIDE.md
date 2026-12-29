# PhD Empirical Guide — `depositbeta-rs`

**A Practitioner's Guide to Deposit-Channel Pass-Through (DSS 2017/2021), Two-Way Cluster Inference, and Bank Run Solvency (JMPS 2023)**

This guide pairs exact econometric equations and identification assumptions with the pure-Rust API (`depositbeta-core`), the worked replication script ([examples/phd_replication.rs](../examples/phd_replication.rs)), and side-by-side migrations from Stata, R, and Python. Full derivations and complexity bounds live in [docs/MATH_SPEC.md](MATH_SPEC.md); data lineage lives in [docs/DATA_PROVENANCE.md](DATA_PROVENANCE.md); audit results live in [docs/AUDIT_REPORT.md](AUDIT_REPORT.md).

---

## 1. Overview & Quickstart

`depositbeta-rs` combines two canonical empirical banking frameworks in a single zero-dependency Rust engine (`#![forbid(unsafe_code)]`, `std` only, strict IEEE-754 `f64`):

1. **Drechsler, Savov & Schnabl (2017, *QJE*; 2021, *JF*) — Deposit-Channel Pass-Through:** Converts raw FDIC Call Reports and Summary of Deposits (SOD) tables into unbalanced bank–quarter panels, estimates asymmetric rate-hike vs. rate-cut deposit pass-through with bank + quarter two-way fixed effects (TWFE), computes exact two-way cluster-robust covariance (Cameron–Gelbach–Miller 2011; Thompson 2011), runs Wald symmetry tests, and provides parallel restricted Wild Cluster Bootstrap inference.
2. **Jiang, Matvos, Piskorski & Seru (2023, NBER WP 31048 / 2024, *JF*) — Mark-to-Market Losses & Uninsured-Deposit Run Solvency:** Reprices HTM, AFS, and loan portfolios across four bond-pricing kernels, applies regulatory AOCI opt-out vs. Category I/II capital rules, evaluates Insured Deposit Coverage Ratios (IDCR) and FDIC Deposit Insurance Fund (DIF) shortfalls under fire-sale haircuts and optional FHLB super-lien seniority, and links directly back to DSS via bank-specific deposit betas $\hat{\beta}_i^{\text{exp}}$ for deposit franchise valuation offsets.

Run the complete Monte Carlo size/power study and worked empirical/policy exercise from the workspace root:

```bash
cargo run --release --example phd_replication
```

On a 16-thread Linux host, the entire run (7,200 full TWFE + two-way CGM + one-way bank-only estimations, 399 Webb-6 Wild Cluster Bootstrap draws, 3 × 1,500-bank JMPS stress grids, 2 × 1,500 Brent–Newton critical-shock root-finds, and real FDIC validation when CSVs are present) completes in **~2.81 seconds** and prints publication-ready LaTeX `booktabs` tables (`\label{tab:mc_finite_sample}` through `\label{tab:real_fdic}`).

---

## 2. Exact Equations & Module Mapping

### 2.1 FDIC Call Report Flow De-Accumulation (`dss::build_panel_from_fdic`)

FFIEC 031/041 income items (`interest_expense`, RIAD4073/RIAD4170) are cumulative **calendar year-to-date (YTD)**. Quarterly expense flows are recovered as:

$$IE_{i,t}^{(q)} = \begin{cases} IE_{i,t}^{\text{YTD}}, & q(t) = 1, \\ IE_{i,t}^{\text{YTD}} - IE_{i,t-1}^{\text{YTD}}, & q(t) \in \{2, 3, 4\} \text{ and } (i, t-1) \text{ observed in same year.} \end{cases}$$

Observations in Q2–Q4 lacking the prior quarter are **dropped**, never mis-assigned as multi-quarter sums. Annualized deposit expense rates use average deposits $\bar{D}_{i,t} = \frac{1}{2}(D_{i,t} + D_{i,t-1})$ (falling back to $D_{i,t}$ if $t-1$ is absent):

$$r_{i,t}^{\text{dep}} = 4 \cdot \frac{IE_{i,t}^{(q)}}{\bar{D}_{i,t}}, \qquad \Delta r_{i,t}^{\text{dep}} = r_{i,t}^{\text{dep}} - r_{i,t-1}^{\text{dep}}.$$

### 2.2 Deposit Market Concentration (`hhi.rs`)

From FDIC SOD deposits $D_{b,c,\tau}$ for institution $b$ in county $c$, year $\tau$ (summing across multiple branches of the same bank within county $c$ *before* squaring):

$$\text{CountyHHI}_{c,\tau} = \sum_{b \in \mathcal{B}_{c,\tau}} \left(\frac{D_{b,c,\tau}}{D_{c,\tau}}\right)^2 = \frac{\text{CountyHHI}_{c,\tau}^{\text{DOJ}}}{10{,}000} \in (0, 1], \qquad \text{BankHHI}_{i,\tau} = \sum_{c \in \mathcal{C}_{i,\tau}} \frac{D_{i,c,\tau}}{D_{i,\tau}^{\text{SOD}}} \cdot \text{CountyHHI}_{c,\tau}.$$

When branch-to-bank linkages are absent, `compute_state_hhi_from_sod` constructs the deposit-weighted state proxy $\text{StateHHI}_{s,\tau} = \frac{\sum_{c \in s} D_{c,\tau} \cdot \text{CountyHHI}_{c,\tau}}{\sum_{c \in s} D_{c,\tau}}$, skipping zero-deposit `0/0` counties and lagging by one year ($\tau - 1$) inside `build_panel_from_fdic`.

### 2.3 DSS Deposit-Channel Pass-Through Specifications (`dss.rs`)

Decompose quarterly policy rate changes into non-negative hike and non-positive cut regimes:

$$\Delta r_t^+ = \max(\Delta r_t, 0) \ge 0, \qquad \Delta r_t^- = \min(\Delta r_t, 0) \le 0, \qquad \Delta r_t = \Delta r_t^+ + \Delta r_t^-.$$

Because $\Delta r_t^- \le 0$, **both** $\beta^+$ and $\beta^-$ share the same $[0, 1]$ pass-through sign convention: $\beta^+ < \beta^-$ means deposits adjust upward more slowly during hikes than downward during cuts; $\gamma^+ < 0$ means market power dampens upward pass-through during tightening cycles.

| `DssModelSpec` | CLI Flag | Estimating Equation | Identified Slopes |
|---|---|---|---|
| `SymmetricBankFe` | `sym-bank` | $\Delta y_{it} = \alpha_i + \sum_{\ell=0}^L \beta_\ell \Delta r_{t-\ell} + \sum_{\ell=0}^L \gamma_\ell (\Delta r_{t-\ell} H_{it}) + \theta H_{it} + \mathbf{z}_{it}^\top \boldsymbol{\delta} + \varepsilon_{it}$ | $\beta_\ell, \gamma_\ell, \theta, \boldsymbol{\delta}$ |
| `AsymmetricBankFe` | `asym-bank` | $\Delta y_{it} = \alpha_i + \sum_{\ell=0}^L (\beta_\ell^+ \Delta r_{t-\ell}^+ + \beta_\ell^- \Delta r_{t-\ell}^-) + \sum_{\ell=0}^L (\gamma_\ell^+ \Delta r_{t-\ell}^+ H_{it} + \gamma_\ell^- \Delta r_{t-\ell}^- H_{it}) + \theta H_{it} + \mathbf{z}_{it}^\top \boldsymbol{\delta} + \varepsilon_{it}$ | $\beta_\ell^\pm, \gamma_\ell^\pm, \theta, \boldsymbol{\delta}$ |
| `SymmetricTwoWayFe` | `sym-twfe` | $\Delta y_{it} = \alpha_i + \lambda_t + \sum_{\ell=0}^L \gamma_\ell (\Delta r_{t-\ell} H_{it}) + \theta H_{it} + \mathbf{z}_{it}^\top \boldsymbol{\delta} + \varepsilon_{it}$ | $\gamma_\ell, \theta, \boldsymbol{\delta}$ |
| `AsymmetricTwoWayFe` | `asym-twfe` | $\Delta y_{it} = \alpha_i + \lambda_t + \sum_{\ell=0}^L (\gamma_\ell^+ \Delta r_{t-\ell}^+ H_{it} + \gamma_\ell^- \Delta r_{t-\ell}^- H_{it}) + \theta H_{it} + \mathbf{z}_{it}^\top \boldsymbol{\delta} + \varepsilon_{it}$ | $\gamma_\ell^\pm, \theta, \boldsymbol{\delta}$ |
| `AsymmetricTwoWayFeBankShock` | `asym-twfe-bank` | Same as `AsymmetricBankFe` plus $\lambda_t$ (requires bank-varying $\Delta r_{it}$) | $\beta_\ell^\pm, \gamma_\ell^\pm, \theta, \boldsymbol{\delta}$ |

Cumulative pass-through and the asymmetry wedge evaluated at concentration $h \in [0, 1]$ (`PassThroughAtHhi`):

$$B^+(h) = \sum_{\ell=0}^L (\beta_\ell^+ + \gamma_\ell^+ h), \qquad B^-(h) = \sum_{\ell=0}^L (\beta_\ell^- + \gamma_\ell^- h), \qquad \Delta B(h) = B^+(h) - B^-(h).$$

Bank-specific expense betas (`estimate_bank_specific_betas`, DSS 2021) run per-bank OLS $\Delta r_{it}^{\text{dep}} = \alpha_i + \sum_{\ell=0}^L \beta_{i,\ell} \Delta r_{t-\ell} + u_{it}$ for banks with $T_i \ge T_{\min}$ quarters (typically $T_{\min} = 20$), reporting $\hat{\beta}_i^{\text{exp}} = \sum_{\ell=0}^L \hat{\beta}_{i,\ell}$ and deposit franchise duration:

$$D_i^{\text{DF}}(r_0, H) = (1 - \hat{\beta}_i^{\text{exp}}) \cdot T_{\text{eff}}(r_0, H), \qquad T_{\text{eff}}(r_0, H) = \begin{cases} \frac{1 - (1 + r_0)^{-H}}{r_0}, & r_0 > 0, \\ H, & r_0 = 0. \end{cases}$$

### 2.4 TWFE Projection, Singleton Pruning & Exact DOF (`twfe.rs`)

Before demeaning, `build_panel_index` iteratively removes singleton bank ($n_i = 1$) and quarter ($n_t = 1$) observations until $\min_i n_i \ge 2$ and $\min_t n_t \ge 2$ (Correia 2016). It then counts connected components $C$ of the bipartite bank–quarter graph via Union-Find (Abowd, Creecy & Kramarz 2002), yielding exact fixed-effect rank:

$$K_{\text{FE}} = \begin{cases} N_I + N_T - C, & \text{BankAndTime}, \\ N_I, & \text{BankOnly}, \\ N_T, & \text{TimeOnly}, \\ 1, & \text{PooledIntercept}. \end{cases}$$

Columns are demeaned via Frisch–Waugh–Lovell ($\tilde{\mathbf{v}} = \mathbf{M}_{\mathbf{D}}\mathbf{v}$) using either Gauss–Seidel alternating projections or the default $\mathbf{W}$-self-adjoint Symmetric Kaczmarz Conjugate Gradient operator:

$$\mathbf{L} = \mathbf{I}_N - \mathbf{M}_I \mathbf{M}_T \mathbf{M}_I, \qquad \max\!\left(\|\mathbf{P}_I \tilde{\mathbf{v}}\|_\infty,\; \|\mathbf{P}_T \tilde{\mathbf{v}}\|_\infty\right) \le \varepsilon_{\text{tol}} \|\mathbf{v}\|_\infty \quad (\varepsilon_{\text{tol}} = 10^{-12}).$$

The demeaned system is solved with column-equilibrated, column-pivoted Householder QR, returning $\hat{\boldsymbol{\beta}}$ and SPD bread $\mathbf{B} = (\tilde{\mathbf{X}}^\top \mathbf{W} \tilde{\mathbf{X}})^{-1}$.

### 2.5 Two-Way Cluster-Robust Covariance, Wald Tests & WCB (`cluster.rs`)

With weighted score vectors $\mathbf{s}_n = w_n \tilde{\mathbf{x}}_n \hat{e}_n$ aggregated into bank ($G_I$), quarter ($G_T$), and intersection ($G_{I\cap T}$) meat matrices:

$$\widehat{\mathbf{V}}_{\text{TW}} = q_{\text{dof}} \cdot \mathbf{B}\!\left(c_I \boldsymbol{\Omega}_I + c_T \boldsymbol{\Omega}_T - c_{I\cap T} \boldsymbol{\Omega}_{I\cap T}\right)\mathbf{B}.$$

Exact small-sample correction (SSC) matrix:

| Preset | `DofAdjustment` ($q_{\text{dof}}$) | `ClusterAdjustment` ($c_I, c_T, c_{I\cap T}$) | Software Match |
|---|---|---|---|
| `ClusterVcovConfig::stata_reghdfe()` | `Nested`: $\frac{N - 1}{N - K - K_{\text{unnested}}}$ | `Conventional`: $\frac{G_d}{G_d - 1}$ per term | Stata `reghdfe ..., vce(cluster i t)` |
| `ClusterVcovConfig::fixest_default()` | `Nested`: $\frac{N - 1}{N - K - K_{\text{unnested}}}$ | `MinCluster`: $\frac{G_{\min}}{G_{\min} - 1}$ shared | R `fixest::feols(..., vcov = ~i + t)` |
| `ClusterVcovConfig::asymptotic_twoway()` | `None`: $1$ | `None`: $1$ | Asymptotic CGM (2011) |

For two-way clustering on Bank + Quarter FE, all fixed effects are nested inside a clustering dimension so $K_{\text{unnested}} = 0$ (`dof_multiplier = (N - 1) / (N - K)`). If subtraction of $\boldsymbol{\Omega}_{I\cap T}$ produces negative eigenvalues, Jacobi eigendecomposition projects $\widehat{\mathbf{V}}_{\text{TW}}^{+} = \mathbf{Q}\operatorname{diag}(\max(\lambda_j, 0))\mathbf{Q}^\top$. Hypothesis tests $H_0: \mathbf{R}\boldsymbol{\beta} = \mathbf{q}$ use $\nu = \min(G_I, G_T) - 1$ for Student-$t$ and $F_{m, \nu}$ $p$-values. When $G_T$ is small, `wild_cluster_bootstrap` executes a restricted Wild Cluster Bootstrap with Rademacher or Webb (2023) 6-point weights along the smaller cluster dimension, re-projecting $\tilde{\mathbf{y}}^{*(b)} \leftarrow \mathbf{M}_{\mathbf{D}}\tilde{\mathbf{y}}^{*(b)}$ on every draw:

$$p_{\text{WCB}} = \frac{1 + \sum_{b=1}^{B_{\text{boot}}} \mathbf{1}\!\left(S^{*(b)} \ge S_{\text{obs}}\right)}{B_{\text{boot}} + 1}.$$

### 2.6 JMPS (2023) MTM Loss & Uninsured-Deposit Run Solvency (`jmps.rs`)

For bank $i$ with cash $C_i$, asset buckets $A_{i,k}$, insured deposits $D_i^I$, uninsured deposits $D_i^U$, secured wholesale funding $W_i^{\text{sec}}$, and equity $E_i$, four pricing kernels compute $L_{i,k}(\Delta r_k)$:

1. **Modified Duration (`ModifiedDuration`):** $L_{i,k}^{(1)} = A_{i,k}\min(1, D_k \Delta r_k)$.
2. **Duration + Convexity (`DurationConvexity`):** $L_{i,k}^{(2)} = A_{i,k}\min\!\left(1, D_k \Delta r_k - \frac{1}{2} C_k \Delta r_k^2\right)$ (clamped at $\Delta r_k = D_k / C_k$ when `enforce_monotone_convexity = true`).
3. **Exact Zero-Coupon (`ExactZeroCoupon`):** $L_{i,k}^{\text{ZC}} = A_{i,k}\left[1 - \left(\frac{1 + y_{0,k}}{1 + y_{0,k} + \Delta r_k}\right)^{T_k}\right]$.
4. **Exact Semiannual Par-Coupon (`ExactParCoupon`, cancellation-free):** with $y = y_{0,k} + \Delta r_k$, $n = 2T_k$:
   $$L_{i,k}^{\text{par}} = A_{i,k} \frac{\Delta r_k}{y}\!\left(-\operatorname{expm1}\!\left(-n \ln(1 + y/2)\right)\right).$$

Under uninsured withdrawal fraction $s \in [0, 1]$, fire-sale haircut $\phi \in [0, 1)$, FHLB/repo seniority $\psi \in \{0, 1\}$, and optional DSS franchise offset weight $\omega_{\text{DF}} \in [0, 1]$:

$$R_i(\Delta r, s) = \max(0, A_i - L_i^{\text{total}}(\Delta r)) + V_i^{\text{DF}}(\Delta r, s) - \psi W_i^{\text{sec}} - s D_i^U - \frac{\phi}{1 - \phi}\max(s D_i^U - C_i, 0),$$

$$\text{IDCR}_i(\Delta r, s) = \frac{R_i(\Delta r, s)}{D_i^I}, \qquad \text{Shortfall}_i^I(\Delta r, s) = \max(0, D_i^I - R_i(\Delta r, s)).$$

A bank is **MTM-insolvent** when $\tilde{E}_i(\Delta r) + V_i^{\text{DF}}(\Delta r, 0) < 0$, and **run-insolvent** when $\text{IDCR}_i(\Delta r, s) < 1$. Regulatory capital follows `AociRegime::OptOut` (zero unrealized losses in CET1) vs. `AociRegime::IncludedInCapital` (AFS losses hit CET1 immediately; HTM and loans stay unrecognized). `evaluate_bank_run_solvency` solves $s_i^*(\Delta r)$ in exact closed form (piecewise linear across $s_{\text{cash}} = C_i / D_i^U$), and `compute_system_solvency_thresholds` solves $\Delta r_i^{\text{MTM}}$, $\Delta r_i^*(0.50)$, and $\Delta r_i^*(1.00)$ via safeguarded Brent–Newton root-finding.

---

## 3. Identification Assumptions & Threats to Causal Inference

1. **Macro Confounding in Bank-FE Specifications (`asym-bank` / `sym-bank`):** Because aggregate rate changes $\Delta r_t^\pm$ are identical for all banks in quarter $t$, $\hat{\beta}^\pm$ in a Bank-FE regression is identified solely from time-series variation. Concurrent macro shocks (QE, term premia, credit spreads, fiscal transfers, liquidity floods like 2020–2021) bias $\hat{\beta}^\pm$ if correlated with $\Delta r_t$. Moving to `asym-twfe` / `sym-twfe` absorbs all aggregate confounders via $\lambda_t$ and isolates the cross-sectional deposit-channel mechanism ($\gamma^\pm$) strictly within quarter.
2. **Predetermined vs. Endogenous Market Structure ($H_{i,t}$):** Contemporaneous deposit shares respond to monetary tightening as depositors flee high-spread banks toward money market funds. Always use **lagged** ($\tau - 1$, as in `build_panel_from_fdic`) or pre-cycle fixed HHI. Also check whether $\text{StateHHI}$ (proxy used when branch-to-bank linkages are unavailable) introduces classical attenuation relative to branch-weighted $\text{BankHHI}$.
3. **Parallel Trends & Time-Varying Bank Heterogeneity:** TWFE identifies $\gamma^\pm$ causally if, absent monetary rate changes, high- and low-HHI banks would have followed parallel deposit-rate trends. Because large national banks differ systematically from local community banks in asset duration, wholesale funding, and depositor sophistication, include time-varying controls $\mathbf{z}_{it}$ (log assets, equity ratio, uninsured deposit share) and inspect robustness between unweighted OLS and deposit-weighted WLS (`weighted = true`, Column (4) of Table 3).
4. **Two-Way Error Dependence & Small-$G_T$ Inference:** Even when $\lambda_t$ absorbs quarter-level intercepts, aggregate shocks interacted with bank characteristics ($\nu_t (H_{it} - \bar{H})$) generate within-quarter score correlation across banks. In the live Monte Carlo study below (Section 7), naive bank-only clustering loses coverage as $N_I$ grows relative to $N_T$ (dropping from **94.2%** at $(40,16)$ to **88.8%** at $(250,40)$, with null rejection rate jumping to **0.140** at nominal 5%), whereas two-way CGM recovers **95.5% / 96.0%** coverage at $(250,40)$. Conversely, when $G_T$ is small ($G_T = 16$), the two-way sandwich estimator itself over-rejects (**0.138** size at $\Delta\gamma = 0$), which is why papers with short monetary cycles ($T < 25$ quarters) should supplement analytical $F$-tests with the restricted Webb-6 Wild Cluster Bootstrap (`wild_cluster_bootstrap`).
5. **JMPS Static Balance-Sheet Boundary:** The JMPS (2023) module is a static mark-to-market accounting and run stress test. It omits interest-rate swaps/hedges, emergency liquidity facilities (discount window, BTFP), endogenous asset rebalancing, and dynamic depositor migration. Bound these omissions explicitly via the three counterfactual levers demonstrated in Table 4: fire-sale haircuts $\phi$, FHLB/repo super-lien seniority $\psi$, and DSS deposit franchise value offset $\omega_{\text{DF}}$.

---

## 4. Eight Common Empirical Replication Pitfalls

| # | Pitfall | Symptom | Fix in `depositbeta-rs` |
|---|---|---|---|
| 1 | **Using raw YTD Call Report `interest_expense`** | Deposit rates spike 4× from Q1 to Q4 with sawtooth drops each Q1. | Use `build_panel_from_fdic`, which differences Q2–Q4 against prior same-year quarter and drops missing priors. |
| 2 | **Mixing DOJ `[0, 10000]` and unit `[0, 1]` HHI** | $\hat{\gamma}^\pm$ is shrunk by $10{,}000\times$; $\Delta r \times H$ dominates QR conditioning. | Always normalize with `doj_to_unit` (`HhiScale::Unit`); `load_sod_hhi_csv` + `compute_state_hhi_from_sod` handle this automatically. |
| 3 | **Flipping the sign of $\Delta r_t^-$ (using $|\Delta r_t^-|$)** | $\hat{\beta}^-$ and $\hat{\beta}^+$ have opposite signs; Wald symmetry test $H_0: \beta^+ = \beta^-$ tests nonsense. | `split_rate_change` returns $(\max(\Delta r, 0), \min(\Delta r, 0))$ so both slopes live on the same $[0, 1]$ pass-through scale. |
| 4 | **Failing to prune singleton bank/quarter rows** | Inflated $N$, zero-residual singletons biasing $q_{\text{dof}}$, subtle SE mismatch vs. `reghdfe`/`fixest`. | Keep `twfe.drop_singletons = true` (default) and report `dropped_singletons` in table footnotes. |
| 5 | **Ignoring disconnected bipartite components ($C > 1$)** | Wrong $K_{\text{FE}}$ when merged/failed banks form separate calendar islands; biased $\bar{R}^2_{\text{within}}$ and `Full` DOF. | `build_panel_index` computes exact Union-Find component count $C$ and sets $K_{\text{FE}} = N_I + N_T - C$. |
| 6 | **Comparing `reghdfe` and `fixest` SEs blindly** | Minor SE differences at the 3rd–4th decimal place when $G_{\min}$ is small. | `reghdfe` uses `ClusterAdjustment::Conventional` ($G_d/(G_d-1)$); `fixest` uses `MinCluster` ($G_{\min}/(G_{\min}-1)$). Select the matching preset explicitly. |
| 7 | **One-way bank clustering in macro-interacted panels** | Severely over-stated $t$-stats and false rejections on $\gamma^\pm$ as $N_I$ grows (e.g., 0.140 size at $N_I=250, N_T=40$). | Use `VcovType::TwoWayBankAndTime` and verify `psd_projected` / `min_eigenvalue_raw`; add Webb-6 WCB when $G_T < 25$. |
| 8 | **Unclamped convexity & $1 - P(y)$ cancellation** | Long-duration positive-convexity bonds show *declining* MTM losses past $\Delta r > D/C$; par-coupon pricing loses precision near $\Delta r \to 0$. | Default `enforce_monotone_convexity: true` clamps at $D_k/C_k$; `ExactParCoupon` uses the cancellation-free `expm1` formula (exact `0.0` at $\Delta r = 0$). |

---

## 5. Diagnostic Interpretation Guide

| Struct & Field | Healthy Range / Meaning | Red Flag | Recommended Action |
|---|---|---|---|
| `DssEstimationResult.dropped_singletons` | Small share (<1–3%) of raw sample | Large share (>10%) dropped | Check panel gaps, missing Q2–Q4 Call Report priors, or overly short estimation windows. |
| `DssEstimationResult.connected_components` | `1` | `> 1` | Confirm disjoint sub-panels are expected (e.g., de novo banks after a break); note $K_{\text{FE}} = N_I + N_T - C$. |
| `DssEstimationResult.r2_within` | `0.001–0.05` (TWFE), `0.05–0.35` (Bank FE) | `> 0.90` or `< 0` | Check for mechanical tautologies (e.g., unlagged spreads on both sides) or mis-scaled weights. |
| `ProjectionDiagnostics.max_orthogonality_residual` | $\le 10^{-12} \|\mathbf{v}\|_\infty$ | Approaching `tolerance` or `ConvergenceFailure` | Switch to default `SymmetricKaczmarzCg` and increase `max_iterations` if graph is weakly connected. |
| `ProjectionDiagnostics.collinear_columns` | Empty (except `bank_hhi` when HHI is time-invariant) | Key interaction column dropped | Under `asym-twfe`, aggregate $\Delta r_t^\pm$ is collinear by construction; use `asym-bank` or bank-specific shocks. |
| `ClusterVcovResult.min_eigenvalue_raw` & `psd_projected` | $\ge 0$ (`psd_projected = false`) | Large negative value relative to $\operatorname{tr}(\widehat{\mathbf{V}})$ | Finite-sample CGM artifact (usually mild); inspect `psd_projected` share and corroborate Wald tests with WCB. |
| `ClusterVcovResult.inference_df` | $\min(G_I, G_T) - 1 \ge 30$ | `< 20` | Analytical $t$/$F$ tests may over-reject (see Table 2: size `0.138` at $G_T=16$); run `wild_cluster_bootstrap` (`Webb6`). |
| `WaldTestResult.p_value_f` vs. `p_value_chi2` | Agree closely when $G_T$ is large | Diverge sharply | Always report `p_value_f` (finite-sample $F_{m, \nu}$) in papers; $\chi^2_m$ ignores finite cluster count. |
| `WildBootstrapResult.p_value` | Close to `p_value_f` when $G_T \ge 30$ | Diverges from `p_value_f` | Trust WCB $p$-value (restricted null imposition with Webb-6 weights) and report both in table notes. |
| `BankRunSolvencyResult.critical_run_fraction` | `None` (safe at $s = 1$) or high (>0.7) | `Some(0.0)` or `< 0.3` | Bank is impaired before or early in a run; check cash buffer $C_i/D_i^U$ and `fire_sale_loss`. |
| `BankSolvencyThresholds` | High median $\Delta r^*(100\%)$ | `Some(0.0)` or low p10 | Flag fragile high-duration / high-uninsured tail banks (comparable to SVB/Signature profile). |

---

## 6. Migrating Existing Stata, R, and Python Code

### 6.1 Option & Convention Equivalence Table

| Concept | Stata (`reghdfe`) | R (`fixest`) | Python (`depositbeta_py.py`) | Rust (`depositbeta-core`) |
|---|---|---|---|---|
| Asymmetric TWFE | `spec(asym-twfe)` | `spec = "asym-twfe"` | `spec="asym-twfe"` | `DssModelSpec::AsymmetricTwoWayFe` |
| Asymmetric Bank FE | `spec(asym-bank)` | `spec = "asym-bank"` | `spec="asym-bank"` | `DssModelSpec::AsymmetricBankFe` |
| Two-way SSC (`reghdfe`) | `vcov(reghdfe)` | `vcov = "reghdfe"` | `vcov="reghdfe"` | `ClusterVcovConfig::stata_reghdfe()` |
| Two-way SSC (`fixest`) | `vcov(fixest)` | `vcov = "fixest"` | `vcov="fixest"` | `ClusterVcovConfig::fixest_default()` |
| Distributed lags $L$ | `lags(dr_l1 dr_l2)` | `lags = 2L` | `lags=2` | `num_lags: 2` |
| Deposit WLS weights | `[aw=lag_dep]` | `weighted = TRUE` | `weighted=True` | `weighted: true` |
| Drop HHI main effect | `nohhi` | `include_hhi_main = FALSE` | `include_hhi_main=False` | `include_hhi_main: false` |
| Plain AP instead of CG | `ap` | `use_ap = TRUE` | `use_ap=True` | `ProjectionAlgorithm::AlternatingProjections` |
| JMPS pricing kernel | `pricing(convexity)` | `pricing = "convexity"` | `pricing="convexity"` | `PricingModel::DurationConvexity { .. }` |
| Fire-sale haircut $\phi$ | `haircut(0.05)` | `haircut = 0.05` | `haircut=0.05` | `fire_sale_haircut: 0.05` |
| FHLB seniority $\psi = 1$ | `senior` | `senior_wholesale = TRUE` | `senior_wholesale=True` | `senior_secured_wholesale: true` |

> **R `fixest` tolerance note:** `fixest 0.14.2` rejects `fixef.tol <= 2.2204e-12`, so cross-engine benchmarks run `fixest` at `1e-11` while Rust, Python, and Stata run at `1e-13`. Parity across all 4 engines on `scale.csv` (`N = 180,000`) holds at `8.549e-15` (see [README.md](../README.md)).

### 6.2 Stata Migration (`reghdfe` $\rightarrow$ `wrappers/stata/depositbeta.ado`)

**Before (Stata `reghdfe`):**
```stata
gen double dr_pos = max(delta_rate, 0)
gen double dr_neg = min(delta_rate, 0)
gen double dr_pos_hhi = dr_pos * bank_hhi
gen double dr_neg_hhi = dr_neg * bank_hhi
reghdfe outcome dr_pos_hhi dr_neg_hhi bank_hhi, absorb(bank_id quarter_id) vce(cluster bank_id quarter_id)
test dr_pos_hhi = dr_neg_hhi
```

**After (`depositbeta.ado`, posts native `e(b)`, `e(V)`, `e(sample)`, and `r()`):**
```stata
adopath ++ "wrappers/stata"

* DSS (2017/2021) asymmetric TWFE with exact reghdfe two-way cluster SEs
depositbeta outcome delta_rate bank_hhi, bank(bank_id) quarter(quarter_id) ///
    spec(asym-twfe) vcov(reghdfe)
test delta_r_hike_x_hhi_lag0 = delta_r_cut_x_hhi_lag0

* JMPS (2023) MTM loss & run solvency grid
depositbeta jmps, using("benchmarks/data/parity_jmps.csv") ///
    pricing(convexity) haircut(0.05) shocks(100 200 300 400) runs(0 0.5 1) senior
return list
```

### 6.3 R Migration (`fixest` $\rightarrow$ `wrappers/r/depositbeta.R`)

**Before (R `fixest`):**
```r
library(fixest)
dt[, `:=`(dr_pos_hhi = pmax(delta_rate, 0) * bank_hhi,
          dr_neg_hhi = pmin(delta_rate, 0) * bank_hhi)]
fit <- feols(outcome ~ dr_pos_hhi + dr_neg_hhi + bank_hhi | bank_id + quarter_id,
             data = dt, vcov = ~bank_id + quarter_id)
```

**After (`depositbeta.R`, tidy `data.frame`, `vcov()`, and `fit$wald_tests`):**
```r
source("wrappers/r/depositbeta.R")

fit <- depositbeta_estimate(dt, spec = "asym-twfe", vcov = "fixest")
fit$coefficients
vcov(fit)
fit$wald_tests

stress <- depositbeta_jmps(banks_dt, pricing = "convexity", haircut = 0.05,
                           shocks_bps = c(100, 200, 300, 400),
                           run_fractions = c(0.0, 0.5, 1.0),
                           senior_wholesale = TRUE)
stress$grid
```

### 6.4 Python Migration (`pandas`/`statsmodels`/`pyfixest` $\rightarrow$ `wrappers/python/depositbeta_py.py`)

```python
import sys
sys.path.insert(0, "wrappers/python")
from depositbeta_py import estimate_dss, estimate_fdic, estimate_jmps

# 1. DSS pass-through from DataFrame, CSV path, or NumPy arrays
res = estimate_dss("benchmarks/data/parity.csv", spec="asym-twfe", vcov="reghdfe", lags=0)
print(res.summary())
beta, se, V = res.coef, res.se, res.vcov

# 2. Direct raw FDIC Call Reports + SOD HHI + UST yield curve pipeline
real = estimate_fdic(
    call_reports="/tmp/rust-econ-fleet/real_data/fdic_call_reports_real.csv",
    sod="/tmp/rust-econ-fleet/real_data/fdic_sod_hhi_real.csv",
    ust="/tmp/rust-econ-fleet/real_data/ust_yield_curve_real.csv",
    tenor="2Y",
    spec="asym-twfe",
    vcov="reghdfe",
)

# 3. JMPS (2023) MTM loss & uninsured-deposit run solvency grid
stress = estimate_jmps(
    "benchmarks/data/parity_jmps.csv",
    pricing="convexity",
    haircut=0.05,
    shocks_bps=[100.0, 200.0, 300.0, 400.0],
    run_fractions=[0.0, 0.5, 1.0],
    senior_wholesale=True,
)
print(stress.summary())
```

For large Monte Carlo simulations, custom bootstrap designs, or per-bank threshold sweeps over thousands of counterfactuals, call `depositbeta-core` directly in Rust (as in [examples/phd_replication.rs](../examples/phd_replication.rs)) to avoid repeated CSV serialization overhead.

---

## 7. Verified Monte Carlo & Replication Results

All figures below were reproduced verbatim by running `cargo run --release --example phd_replication` on `2026-12-29` (total wall-clock runtime: **2.81 s**, `R = 400` replications per cell, 5% unbalanced attrition, $\rho_I = 0.45$, $\sigma_{\text{AR}} = 0.0009$, $\sigma_\nu = 0.0005$, $\sigma_\varepsilon = 0.0012$).

### 7.1 Finite-Sample Bias, RMSE & 95% CI Coverage (`tab:mc_finite_sample`)

| Panel $(N_I, N_T)$ | $\bar{N}$ | Param | Truth | Bias | RMSE | Emp. SD | Mean SE | Cov. TW | Cov. Bank | PSD Share |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small `(40, 16)` | 608 | $\gamma^+$ | -0.25 | -0.0061 | 0.2307 | 0.2309 | 0.2160 | 91.0% | 94.2% | 2.8% |
| Small `(40, 16)` | 608 | $\gamma^-$ | -0.10 | +0.0128 | 0.2842 | 0.2843 | 0.2361 | 91.0% | 92.0% | 2.8% |
| Medium `(100, 28)` | 2,661 | $\gamma^+$ | -0.25 | -0.0020 | 0.1228 | 0.1230 | 0.1109 | 90.5% | 92.2% | 0.0% |
| Medium `(100, 28)` | 2,661 | $\gamma^-$ | -0.10 | -0.0035 | 0.1430 | 0.1432 | 0.1190 | 88.2% | 89.0% | 0.0% |
| Large `(250, 40)` | 9,502 | $\gamma^+$ | -0.25 | -0.0038 | 0.0710 | 0.0709 | 0.0670 | **95.5%** | 88.8% | 0.0% |
| Large `(250, 40)` | 9,502 | $\gamma^-$ | -0.10 | +0.0021 | 0.0712 | 0.0712 | 0.0698 | **96.0%** | 91.2% | 0.0% |

*Key takeaway:* Estimators are virtually unbiased at all three panel sizes, RMSE shrinks by ~3.2–4.0× from Small to Large, and PSD projection triggers only occasionally in small panels (2.8% at `G_T = 16`, 0.0% at `G_T >= 28`). At `(250, 40)`, where within-quarter slope correlation dominates bank-level idiosyncratic variance, two-way CGM achieves nominal coverage (95.5% / 96.0%) while naive bank-only clustering under-covers (88.8% / 91.2%).

### 7.2 Empirical Size & Power of $H_0: \gamma^+ = \gamma^-$ (`tab:mc_size_power`, nominal $\alpha = 0.05$)

| Panel $(N_I, N_T)$ / Estimator | Size (`0.00`) | $\Delta\gamma = -0.05$ | $\Delta\gamma = -0.10$ | $\Delta\gamma = -0.15$ | $\Delta\gamma = -0.25$ |
|---|---:|---:|---:|---:|---:|
| Small `(40, 16)` — TWFE CGM | 0.138 | 0.092 | 0.113 | 0.150 | 0.172 |
| Small `(40, 16)` — Bank-Only SE | 0.062 | 0.048 | 0.070 | 0.090 | 0.128 |
| Medium `(100, 28)` — TWFE CGM | 0.075 | 0.102 | 0.098 | 0.130 | 0.237 |
| Medium `(100, 28)` — Bank-Only SE | 0.068 | 0.100 | 0.105 | 0.135 | 0.263 |
| Large `(250, 40)` — TWFE CGM | **0.072** | 0.070 | 0.172 | 0.235 | **0.492** |
| Large `(250, 40)` — Bank-Only SE | 0.140 | 0.125 | 0.242 | 0.338 | 0.610 |

*Key takeaway:* Notice the finite-sample tradeoff identified in Cameron, Gelbach & Miller (2011) and MacKinnon, Nielsen & Webb (2023): at `(40, 16)`, the two-way sandwich over-rejects (size `0.138`) because `V_T` is estimated from only 16 quarters. By `(250, 40)`, two-way CGM approaches nominal size (`0.072`) with clean power up to `0.492`, whereas naive bank-only clustering blows up to **0.140** size (nearly 3× the nominal 5% level).

### 7.3 Worked Policy Exercise Highlights (`tab:dss_empirical` & `tab:jmps_counterfactual`)

- **DSS Pass-Through & WCB (200 banks × 40 quarters, `N = 7,700`):** Column (3) restricted Webb-6 Wild Cluster Bootstrap (`399` draws, `time` dimension) for $H_0: \gamma^+ - \gamma^- = 0$ yields $|t_{\text{obs}}| = 0.159$, analytical $F$ $p = 0.8743$, and WCB $p = 0.8875$. Per-bank expense betas (`N = 200`, $T_{\min} = 20$) span `p25 = 0.3952`, `median = 0.4547`, `p75 = 0.5166` (8-year franchise duration `p25 = 3.2546`, `median = 3.6716`, `p75 = 4.0722`).
- **JMPS Policy Counterfactual (1,500 banks, `+400 bps`, $s = 100\%$ run):**
  - *Baseline JMPS ($\phi = 0, \psi = 0, \omega_{\text{DF}} = 0$):* MTM loss `$304.5B`, `1,383` MTM-insolvent, **`33` run-insolvent** (`3.2%` of system assets), `$1.5B` DIF shortfall.
  - *Fire-Sale + FHLB Seniority ($\phi = 0.05, \psi = 1$):* jumps to **`698` run-insolvent** (`49.8%` of assets), **`$29.2B` DIF shortfall**; median critical shock $\Delta r^*(100\%)$ drops from `652 bps` to `409 bps`.
  - *DSS Franchise Offset ($\omega_{\text{DF}} = 0.50, T_{\text{eff}} = 8.0$):* cuts MTM-insolvent banks from `1,383` to **`68`** and run-insolvent banks from `698` to **`105`** (`9.3%` of assets, `$7.5B` DIF shortfall).
- **Real FDIC Validation (`2022Q2–2026Q1`, UST 2Y, `2,804` obs, `3` singletons dropped, `210` banks × `15` quarters, `1` component):** Set `DEPOSITBETA_REAL_DATA_DIR` to point to local extracts (`fdic_call_reports_real.csv`, `fdic_sod_hhi_real.csv`, `ust_yield_curve_real.csv`) to reproduce Table 5 automatically; otherwise `phd_replication` skips Table 5 cleanly and remains 100% self-contained.

### 7.4 Extending to Custom Call Report Datasets

```bash
# Direct CLI estimation on your own FDIC-formatted CSV extracts
./target/release/depositbeta estimate \
  --input /path/to/call_reports.csv \
  --sod /path/to/sod_hhi.csv \
  --ust /path/to/ust_yields.csv \
  --tenor 2Y \
  --spec asym-twfe \
  --vcov reghdfe

# Local CI gate (no GitHub Actions, fmt, clippy -D warnings, release tests)
bash scripts/verify.sh
```
