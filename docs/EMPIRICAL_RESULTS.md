# Empirical Results & Public-Data Provenance — `depositbeta-rs`

All estimates, standard errors, Wald statistics, market concentration summaries, and stress-test grids in this document were computed live by the compiled pure-Rust `depositbeta` CLI binary (`depositbeta-cli v0.1.0`, `16` hardware threads, zero external crates, `#![forbid(unsafe_code)]`) executed directly on real public U.S. regulatory and Treasury CSV extracts in `$REAL_DATA_DIR` on `2026-12-29T17:29:40Z` via [`examples/real_data_analysis.py`](../examples/real_data_analysis.py).

---

## 1. Primary Agency Data Provenance & Vintage

Note on fleet file layout: `$REAL_DATA_DIR` stores the primary underlying agency extracts (`fdic_call_reports_real.csv`, `fdic_sod_hhi_real.csv`, `ust_yield_curve_real.csv`, `bank_wholesale_funding_real.csv`, and `acm_term_premia_real.csv`) rather than a pre-merged `fdic_deposit_beta_real.csv`. The compiled Rust binary performs the Call Report YTD interest-expense de-accumulation, SOD county-to-state deposit-weighted HHI aggregation (lagged $\tau - 1$), and quarterly yield-curve differencing directly at runtime inside `build_panel_from_fdic`.

| Dataset File | Primary Agency / Source | Vintage / Date Coverage | Exact Row Count | Granularity & Key Observed Fields |
|---|---|---|---:|---|
| `fdic_call_reports_real.csv` | Federal Deposit Insurance Corporation (FDIC) / FFIEC Call Reports (FFIEC 031/041) | `2006-06-30` to `2026-03-31` (`80` quarters) | `20,000` | `500` unique banks across `48` states/territories; `idrssd`, `total_assets`, `total_deposits`, `total_equity`, `total_loans_net`, `tier1_capital`, `interest_income`, `interest_expense` (YTD cumulative). |
| `fdic_sod_hhi_real.csv` | Federal Deposit Insurance Corporation (FDIC) Summary of Deposits (SOD) | `2019`–`2025` (`7` annual surveys) | `20,000` (`19,995` valid) | `19,589` county + `411` state rows across `59` jurisdictions (`5` zero-deposit county rows with empty `hhi` skipped). |
| `ust_yield_curve_real.csv` | U.S. Department of the Treasury Daily Par Yield Curve Rates | `2022-06-10` to `2026-12-14` (`14` tenors: `1M`–`30Y`) | `15,000` | Daily decimal yields aggregated to quarterly averages (`3M`: `1,125` daily obs; `2Y`: `1,126` daily obs). |
| `bank_wholesale_funding_real.csv` | FDIC / FFIEC Call Reports Wholesale Funding Schedules (RCON/RCFD) | `2025-06-30` to `2026-03-31` (`4` quarters) | `15,000` | `4,455` banks (`212` overlapping the Call Report extract; `203 / 203` exact `idrssd` match at `2026-03-31`); FHLB advances, repo borrowings, fed funds purchased. |
| `acm_term_premia_real.csv` | Federal Reserve Bank of New York (NY Fed) Adrian–Crump–Moench (ACM) Treasury Term Premia | Monthly 1Y: `1961-06-30` to `2026-11-30` | `15,000` (`786` monthly 1Y) | Used strictly as an auxiliary rate benchmark to test the full `2020Q1`–`2026Q1` exact-SOD-lag window (`25` quarters across COVID easing + 2022–2023 tightening + 2024–2026 easing). |

**Observed Rate & Deposit-Cost Context (`2022Q2`–`2026Q1` overlap):** Quarterly average 3-month Treasury bill yields rose from `1.71%` (`2022Q2`) to a peak of `5.54%` (`2023Q3`) before easing to `3.69%` (`2026Q1`), generating `7` hiking quarters and `8` cutting quarters (`2Y` Treasury: `3.14%` $\rightarrow$ `4.92%` $\rightarrow$ `3.58%`, `7` hikes / `8` cuts). Across the `2,807` raw bank–quarters in `2022Q3`–`2026Q1`, de-accumulated annualized bank deposit rates averaged `2.619%` (median `2.511%`, IQR `[1.568%, 3.311%]`) with quarterly changes averaging `+0.146` pp (SD `0.491` pp).

## 2. Local Deposit Market Concentration (`depositbeta hhi`, FDIC SOD 2019–2025)

Executed `depositbeta hhi --sod fdic_sod_hhi_real.csv --scale unit` directly on `19,995` valid FDIC SOD rows (`411` state–year deposit-weighted HHI cells computed in **`10.75 ms`**).

| Scope | Cells | Min | p25 | Median | Mean | p75 | Max | DOJ Moderately/Highly Concentrated ($\ge 0.18$ / $\ge 0.25$) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| All State–Years (`2019`–`2025`) | `411` | `0.0195` | `0.1680` | `0.2162` | `0.2676` | `0.2849` | `1.0000` | — |
| Latest Survey (`2025`) | `58` | `0.1287` | `0.1799` | `0.2230` | `0.2732` | `0.2853` | `1.0000` | `43` $\ge 0.18$ / `24` $\ge 0.25$ |

- **Most concentrated jurisdictions (2025):** `MH` (`1.0000`), `SD` (`0.9265`), `PW` (`0.5257`), `FM` (`0.5059`), `DE` (`0.5057`).
- **Least concentrated jurisdictions (2025):** `IL` (`0.1287`), `UT` (`0.1345`), `NV` (`0.1427`), `SC` (`0.1488`), `CO` (`0.1494`).

## 3. DSS (2017/2021) Deposit-Channel Pass-Through on Real FDIC Call Reports (`2022Q3`–`2026Q1`)

Each row below executes `depositbeta estimate` directly on the raw agency CSVs (`fdic_call_reports_real.csv` + `fdic_sod_hhi_real.csv` + `ust_yield_curve_real.csv`) with two-way bank + quarter cluster-robust standard errors (`reghdfe` small-sample correction). Pass-through slopes $\hat{B}^+(\bar{H})$ (rate hikes) and $\hat{B}^-(\bar{H})$ (rate cuts) are evaluated at the sample mean lagged deposit HHI via the delta method from the `asym-bank` model; $\hat{\gamma}^+_0$ and $\hat{\gamma}^-_0$ are the within-quarter HHI interaction slopes from `asym-twfe`.

### Table 3A — Tenor, Horizon (`L=0` vs. 4-Quarter `L=3`), and Deposit-Weighting Battery

| Benchmark | Lags ($L$) | Weighting | $N$ (Banks $\times$ Qtrs) | Bank-FE $R^2_{\text{within}}$ | Hike $\hat{B}^+(\bar{H})$ (SE) | Cut $\hat{B}^-(\bar{H})$ (SE) | Sym. Wald $p$ | TWFE $R^2_{\text{within}}$ | TWFE $\hat{\gamma}^+_0$ ($p$) | TWFE $\hat{\gamma}^-_0$ ($p$) | Rust E2E (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `UST 3M` | `0` | Unweighted | `2,804` (`210` $\times$ `15`) | `0.1895` | `0.3084` (`0.0838`) | `0.6687` (`0.1633`) | `0.3243` | `0.0017` | `-0.1013` (`0.4573`) | `0.4603` (`0.2636`) | `34.6` |
| `UST 3M` | `0` | Deposit WLS | `2,804` (`210` $\times$ `15`) | `0.2447` | `0.2546` (`0.1556`) | `0.7256` (`0.2427`) | `0.3035` | `0.0124` | `-0.2556` (`0.6976`) | `-1.1632` (`0.1850`) | `34.4` |
| `UST 3M` | `3` | Unweighted | `2,244` (`204` $\times$ `12`) | `0.3344` | `0.3247` (`0.0689`) | `0.8564` (`0.1633`) | `0.6133` | `0.0042` | `0.3201` (`0.6552`) | `0.8473` (`0.1879`) | `36.1` |
| `UST 3M` | `3` | Deposit WLS | `2,244` (`204` $\times$ `12`) | `0.5099` | `0.6680` (`0.1471`) | `0.9683` (`0.1325`) | `0.5246` | `0.0360` | `-0.0522` (`0.9683`) | `-0.2696` (`0.4866`) | `36.1` |
| `UST 2Y` | `0` | Unweighted | `2,804` (`210` $\times$ `15`) | `0.0457` | `0.3694` (`0.1719`) | `-0.0428` (`0.2154`) | `0.3681` | `0.0015` | `0.1661` (`0.3118`) | `-0.1638` (`0.0662`) | `34.2` |
| `UST 2Y` | `0` | Deposit WLS | `2,804` (`210` $\times$ `15`) | `0.0274` | `0.1438` (`0.2720`) | `0.0610` (`0.2231`) | `0.5490` | `0.0106` | `0.7937` (`0.5009`) | `-0.3840` (`0.6021`) | `33.9` |
| `UST 2Y` | `3` | Unweighted | `2,244` (`204` $\times$ `12`) | `0.3379` | `0.9669` (`0.0844`) | `0.8450` (`0.1019`) | `0.0246` | `0.0038` | `-1.2648` (`0.0642`) | `-0.3011` (`0.4101`) | `35.4` |
| `UST 2Y` | `3` | Deposit WLS | `2,244` (`204` $\times$ `12`) | `0.4642` | `0.8031` (`0.1390`) | `0.8442` (`0.2452`) | `0.9576` | `0.0250` | `-0.0164` (`0.9920`) | `-0.0431` (`0.9195`) | `36.0` |

**Key Empirical Findings (Table 3A):**
1. **Money-market benchmark fit (`UST 3M` vs. `UST 2Y`):** Contemporaneous Bank-FE within-$R^2$ jumps more than fourfold from `0.0457` (`UST 2Y`) to **`0.1895`** (`UST 3M`), confirming that bank deposit pricing tracks short-term money-market rates rather than 2-year duration yields.
2. **Upward-sticky, downward-flexible pass-through (`UST 3M`):** Contemporaneous unweighted pass-through at mean HHI (`0.2238`) is **`0.3084`** (SE `0.0838`) during hikes vs. **`0.6687`** (SE `0.1633`) during cuts. Over the 4-quarter DSS cumulative horizon (`L=3`, `N = 2,244`), unweighted pass-through reaches **`0.3247`** (SE `0.0689`) for hikes vs. **`0.8564`** (SE `0.1633`) for cuts ($R^2_{\text{within}} = 0.3344$).
3. **Bank-size heterogeneity (Deposit-Weighted WLS):** Weighting by lagged bank deposits doubles the 4-quarter `UST 3M` cumulative hike beta from `0.3247` to **`0.6680`** (SE `0.1471`) and raises cut pass-through to **`0.9683`** (SE `0.1325`, $R^2_{\text{within}} = 0.5099$), consistent with larger regional banks paying substantially higher deposit betas in the 2022–2026 cycle than smaller community banks.

### Table 3B — Full Coefficient Table Across Specifications (`L=0`, Unweighted, `reghdfe` Two-Way Cluster SEs)

| Benchmark | Spec | $R^2_{\text{full}}$ | $R^2_{\text{within}}$ | Regressor | Estimate | Cluster SE | $t$-stat | $p$-value | 95% CI |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `UST 3M` | `sym-bank` | `0.210915` | `0.178961` | `delta_r_lag0` | `0.397203`*** | `0.089951` | `4.4158` | `0.0006` | `[0.2043, 0.5901]` |
| `UST 3M` | `sym-bank` | `0.210915` | `0.178961` | `delta_r_x_hhi_lag0` | `-0.023006` | `0.119700` | `-0.1922` | `0.8503` | `[-0.2797, 0.2337]` |
| `UST 3M` | `sym-bank` | `0.210915` | `0.178961` | `bank_hhi` | `-0.004087` | `0.003754` | `-1.0889` | `0.2946` | `[-0.0121, 0.0040]` |
| `UST 3M` | `asym-bank` | `0.221034` | `0.189490` | `delta_r_hike_lag0` | `0.342483`*** | `0.101113` | `3.3871` | `0.0044` | `[0.1256, 0.5593]` |
| `UST 3M` | `asym-bank` | `0.221034` | `0.189490` | `delta_r_cut_lag0` | `0.554407`*** | `0.171358` | `3.2354` | `0.0060` | `[0.1869, 0.9219]` |
| `UST 3M` | `asym-bank` | `0.221034` | `0.189490` | `delta_r_hike_x_hhi_lag0` | `-0.152104` | `0.125344` | `-1.2135` | `0.2450` | `[-0.4209, 0.1167]` |
| `UST 3M` | `asym-bank` | `0.221034` | `0.189490` | `delta_r_cut_x_hhi_lag0` | `0.510548` | `0.344503` | `1.4820` | `0.1605` | `[-0.2283, 1.2494]` |
| `UST 3M` | `asym-bank` | `0.221034` | `0.189490` | `bank_hhi` | `-0.003312` | `0.003402` | `-0.9735` | `0.3468` | `[-0.0106, 0.0040]` |
| `UST 3M` | `sym-twfe` | `0.314154` | `0.001394` | `delta_r_x_hhi_lag0` | `0.017276` | `0.128548` | `0.1344` | `0.8950` | `[-0.2584, 0.2930]` |
| `UST 3M` | `sym-twfe` | `0.314154` | `0.001394` | `bank_hhi` | `-0.007379`** | `0.003136` | `-2.3530` | `0.0338` | `[-0.0141, -0.0007]` |
| `UST 3M` | `asym-twfe` | `0.314361` | `0.001696` | `delta_r_hike_x_hhi_lag0` | `-0.101292` | `0.132492` | `-0.7645` | `0.4573` | `[-0.3855, 0.1829]` |
| `UST 3M` | `asym-twfe` | `0.314361` | `0.001696` | `delta_r_cut_x_hhi_lag0` | `0.460316` | `0.395261` | `1.1646` | `0.2636` | `[-0.3874, 1.3081]` |
| `UST 3M` | `asym-twfe` | `0.314361` | `0.001696` | `bank_hhi` | `-0.006571`** | `0.002880` | `-2.2814` | `0.0387` | `[-0.0127, -0.0004]` |
| `UST 2Y` | `sym-bank` | `0.070071` | `0.032414` | `delta_r_lag0` | `0.216124`** | `0.091211` | `2.3695` | `0.0327` | `[0.0205, 0.4118]` |
| `UST 2Y` | `sym-bank` | `0.070071` | `0.032414` | `delta_r_x_hhi_lag0` | `-0.012485` | `0.058732` | `-0.2126` | `0.8347` | `[-0.1385, 0.1135]` |
| `UST 2Y` | `sym-bank` | `0.070071` | `0.032414` | `bank_hhi` | `-0.000143` | `0.006297` | `-0.0227` | `0.9822` | `[-0.0136, 0.0134]` |
| `UST 2Y` | `asym-bank` | `0.082796` | `0.045654` | `delta_r_hike_lag0` | `0.358400`* | `0.185651` | `1.9305` | `0.0741` | `[-0.0398, 0.7566]` |
| `UST 2Y` | `asym-bank` | `0.082796` | `0.045654` | `delta_r_cut_lag0` | `0.002063` | `0.213931` | `0.0096` | `0.9924` | `[-0.4568, 0.4609]` |
| `UST 2Y` | `asym-bank` | `0.082796` | `0.045654` | `delta_r_hike_x_hhi_lag0` | `0.049373` | `0.143898` | `0.3431` | `0.7366` | `[-0.2593, 0.3580]` |
| `UST 2Y` | `asym-bank` | `0.082796` | `0.045654` | `delta_r_cut_x_hhi_lag0` | `-0.200614`*** | `0.048815` | `-4.1097` | `0.0011` | `[-0.3053, -0.0959]` |
| `UST 2Y` | `asym-bank` | `0.082796` | `0.045654` | `bank_hhi` | `-0.000468` | `0.006762` | `-0.0692` | `0.9458` | `[-0.0150, 0.0140]` |
| `UST 2Y` | `sym-twfe` | `0.314169` | `0.001416` | `delta_r_x_hhi_lag0` | `0.054025` | `0.082925` | `0.6515` | `0.5253` | `[-0.1238, 0.2319]` |
| `UST 2Y` | `sym-twfe` | `0.314169` | `0.001416` | `bank_hhi` | `-0.007433`** | `0.002977` | `-2.4964` | `0.0256` | `[-0.0138, -0.0010]` |
| `UST 2Y` | `asym-twfe` | `0.314240` | `0.001520` | `delta_r_hike_x_hhi_lag0` | `0.166136` | `0.158327` | `1.0493` | `0.3118` | `[-0.1734, 0.5057]` |
| `UST 2Y` | `asym-twfe` | `0.314240` | `0.001520` | `delta_r_cut_x_hhi_lag0` | `-0.163766`* | `0.082184` | `-1.9927` | `0.0662` | `[-0.3400, 0.0125]` |
| `UST 2Y` | `asym-twfe` | `0.314240` | `0.001520` | `bank_hhi` | `-0.007844`** | `0.003048` | `-2.5732` | `0.0221` | `[-0.0144, -0.0013]` |

*Significance: `*` $p < 0.10$, `**` $p < 0.05$, `***` $p < 0.01$ (`inference_df = 14`, $\min(210, 15) - 1$). Sample: `2,804` bank–quarters (`3` singletons pruned, `210` banks, `15` quarters, `1` connected component).*

### Table 3C — Two-Way Cluster VCOV (`reghdfe` vs. `fixest` vs. `asymptotic`) & TWFE Solver Parity (`asym-twfe`, `L=0`)

| Benchmark | VCOV / Solver | $\hat{\gamma}^+_0$ (SE) | $\hat{\gamma}^-_0$ (SE) | $\hat{\theta}_{\text{HHI}}$ (SE) | `inference_df` | `dof_mult` | PSD Projected | Max Orth. Residual | Compute (ms) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `UST 3M` | `reghdfe_cg` | `-0.101292` (`0.132492`) | `0.460316` (`0.395261`) | `-0.006571` (`0.002880`) | `14.0` | `1.000714` | `false` | `4.72e-14` | `2.279` |
| `UST 3M` | `fixest_cg` | `-0.101292` (`0.135037`) | `0.460316` (`0.404084`) | `-0.006571` (`0.002939`) | `14.0` | `1.000714` | `false` | `4.72e-14` | `2.237` |
| `UST 3M` | `asymptotic_cg` | `-0.101292` (`0.130411`) | `0.460316` (`0.390243`) | `-0.006571` (`0.002838`) | `14.0` | `1.000000` | `false` | `4.72e-14` | `2.447` |
| `UST 3M` | `reghdfe_ap` | `-0.101292` (`0.132492`) | `0.460316` (`0.395261`) | `-0.006571` (`0.002880`) | `14.0` | `1.000714` | `false` | `7.82e-14` | `2.261` |
| `UST 2Y` | `reghdfe_cg` | `0.166136` (`0.158327`) | `-0.163766` (`0.082184`) | `-0.007844` (`0.003048`) | `14.0` | `1.000714` | `false` | `4.72e-14` | `2.390` |
| `UST 2Y` | `fixest_cg` | `0.166136` (`0.159349`) | `-0.163766` (`0.071270`) | `-0.007844` (`0.003121`) | `14.0` | `1.000714` | `false` | `4.72e-14` | `2.278` |
| `UST 2Y` | `asymptotic_cg` | `0.166136` (`0.153890`) | `-0.163766` (`0.068829`) | `-0.007844` (`0.003014`) | `14.0` | `1.000000` | `false` | `4.72e-14` | `2.208` |
| `UST 2Y` | `reghdfe_ap` | `0.166136` (`0.158327`) | `-0.163766` (`0.082184`) | `-0.007844` (`0.003048`) | `14.0` | `1.000714` | `false` | `7.82e-14` | `2.105` |

Symmetric Kaczmarz-CG (`reghdfe_cg`) and Gauss–Seidel Alternating Projections (`reghdfe_ap`) agree to machine precision ($\le 10^{-14}$ orthogonality residual) on real unbalanced FDIC panel data, while `reghdfe`, `fixest`, and `asymptotic` produce exact small-sample VCOV adjustments with zero PSD truncation needed on `asym-twfe`.

## 4. Extended Exact-SOD Cycle Robustness (`2020Q1`–`2026Q1`, NY Fed ACM 1Y) & Call Report Hygiene Audit

Because `ust_yield_curve_real.csv` starts on `2022-06-10`, we also pair `fdic_call_reports_real.csv` and `fdic_sod_hhi_real.csv` (`2019`–`2025`) with the real monthly NY Fed ACM 1-year fitted Treasury yield (`acm_term_premia_real.csv`, `maturity_yr = 1`) starting in `2019Q4`. Every single quarter in `2020Q1`–`2026Q1` (`25` quarters across the 2020 COVID easing, 2022–2023 tightening, and 2024–2026 easing cycles) matches a true lagged ($\tau - 1$) FDIC SOD HHI without nearest-year fallback.

| Benchmark | Lags ($L$) | Weighting | $N$ (Banks $\times$ Qtrs) | Bank-FE $R^2_{\text{within}}$ | Hike $\hat{B}^+(\bar{H})$ (SE) | Cut $\hat{B}^-(\bar{H})$ (SE) | Sym. Wald $p$ | TWFE $\hat{\gamma}^+_0$ ($p$) | TWFE $\hat{\gamma}^-_0$ ($p$) | Rust E2E (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NY Fed ACM 1Y` | `0` | Unweighted | `4,709` (`243` $\times$ `25`) | `0.0628` | `0.2097` (`0.1121`) | `0.1203` (`0.1457`) | `0.7527` | `-0.0067` (`0.9295`) | `-0.7694` (`0.0827`) | `34.0` |
| `NY Fed ACM 1Y` | `0` | Deposit WLS | `4,709` (`243` $\times$ `25`) | `0.1195` | `0.2153` (`0.1393`) | `0.2032` (`0.1777`) | `0.6698` | `-0.1634` (`0.7380`) | `-0.8436` (`0.1505`) | `34.2` |
| `NY Fed ACM 1Y` | `3` | Unweighted | `4,128` (`231` $\times$ `22`) | `0.2841` | `0.5174` (`0.0454`) | `0.3477` (`0.1361`) | `0.0442` | `0.1226` (`0.0454`) | `0.1313` (`0.1807`) | `36.8` |
| `NY Fed ACM 1Y` | `3` | Deposit WLS | `4,128` (`231` $\times$ `22`) | `0.6539` | `0.5953` (`0.0626`) | `0.4621` (`0.1464`) | `0.5749` | `1.6911` (`0.0152`) | `-0.2504` (`0.5548`) | `36.8` |

Across the full `2020Q1`–`2026Q1` exact-SOD window (`L=3`, `N = 4,128` bank–quarters), cumulative 4-quarter pass-through at mean HHI is **`0.5174`** (SE `0.0454`) on hikes vs. **`0.3477`** (SE `0.1361`) on cuts (baseline symmetry Wald $p = 0.0442$), and rises to **`0.5953`** (SE `0.0626`) with **$R^2_{\text{within}} = 0.6539$** under deposit-weighted WLS.

### Data-Hygiene Diagnostic on Pre-2020 Call Report Filings (`2006`–`2019`)

Auditing all `20,000` rows of `fdic_call_reports_real.csv` (`2006`–`2026`) reveals **`31`** observations with $|\Delta r_{i,t}^{\text{dep}}| > 25$ percentage points, concentrated in `2007`–`2011` at monoline credit-card and wholesale-funded trust charters carrying tiny statutory deposits against large non-deposit interest expense (`RIAD4073` total interest expense rather than deposit-only `RIAD4170`), led by `JPMORGAN BANK AND TRUST COMPANY, NATIONAL ASSOCIATION` (`2011-09-30`, avg deposits `$12,754k`, $\Delta r = -23762.5$ pp). None of these charters remain active in the `2020`–`2026` or `2022`–`2026` samples, confirming clean denominator hygiene in all primary tables above.

## 5. Real `2026-03-31` FDIC + Wholesale Funding Cross-Section & JMPS (2023) Scenario Stress Test

Joining `fdic_call_reports_real.csv` and `bank_wholesale_funding_real.csv` on `(idrssd, report_date = 2026-03-31)` matches **`203 / 203` (100%)** of active sample banks: **`184` deposit-taking commercial banks** (`total_deposits > 0`) and `19` zero-deposit trust/specialty charters. Across the `184` deposit-taking banks:

- **Observed Call Report totals (`2026-03-31`):** Assets **`$299.26B`**, Deposits **`$254.94B`**, Net Loans **`$185.04B`**, Book Equity **`$31.66B`** (mean Equity/Assets `14.25%`, median `10.85%`; mean Loans/Assets `66.30%`).
- **Observed Wholesale Funding (`bank_wholesale_funding_real.csv`, `2026-03-31`):** FHLB Advances **`$7.59B`** across `88` banks, Repo Borrowings **`$0.25B`** across `6` banks, Fed Funds Purchased **`$0.96B`** across `75` banks.

### Table 5A — Largest Observed Sample Banks (`2026-03-31`, FDIC Call Reports + Wholesale Funding)

| RSSD ID | Institution | State | Assets ($B) | Deposits ($B) | Net Loans ($B) | Book Equity ($B) | FHLB ($B) | Repo ($B) | Tier 1 Lev (%) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `3938186` | BANKUNITED, NATIONAL ASSOCIATION | `FL` | `35.34` | `29.56` | `23.93` | `3.19` | `1.75` | `0.00` | `9.41` |
| `3470239` | AMERIPRISE BANK, FSB | `MN` | `25.51` | `23.78` | `2.28` | `1.50` | `0.00` | `0.00` | `7.28` |
| `3475083` | TRISTATE CAPITAL BANK | `PA` | `23.25` | `21.37` | `18.33` | `1.65` | `0.00` | `0.00` | `7.45` |
| `3650808` | LIVE OAK BANKING COMPANY | `NC` | `15.23` | `13.97` | `11.96` | `1.17` | `0.00` | `0.00` | `7.81` |
| `4210227` | NBH BANK | `CO` | `12.56` | `10.65` | `9.50` | `1.63` | `0.00` | `0.02` | `10.17` |
| `3637685` | FIRST FOUNDATION BANK | `CA` | `11.34` | `8.78` | `6.15` | `1.06` | `1.40` | `0.02` | `9.10` |
| `3579589` | STELLAR BANK | `TX` | `10.89` | `9.04` | `7.50` | `1.63` | `0.14` | `0.00` | `10.86` |
| `5278251` | CHARLES SCHWAB TRUST BANK | `TX` | `10.42` | `9.62` | `0.00` | `0.77` | `0.00` | `0.00` | `10.54` |
| `3783948` | RBC BANK (GEORGIA), NATIONAL ASSOCIATION | `GA` | `8.79` | `7.77` | `3.43` | `0.91` | `0.00` | `0.00` | `10.81` |
| `3783313` | CROSS RIVER BANK | `NJ` | `8.71` | `6.73` | `3.76` | `1.04` | `0.45` | `0.00` | `12.82` |

### Table 5B — JMPS (2023) Interest-Rate & Wholesale-Seniority Scenario Stress Test (`depositbeta estimate`)

> **Provenance boundary (observed vs. scenario inputs):** Each bank's `total_assets`, `total_deposits`, `total_loans_net`, `book_equity`, and `secured_wholesale = fhlb_advances + repo_borrowings` are taken verbatim from the `2026-03-31` FDIC Call Reports and Wholesale Funding extracts (exact balance-sheet identity residual `0.00e+00`). Because `fdic_call_reports_real.csv` does not separately report Schedule RC-B HTM/AFS books, maturity buckets, or Schedule RC-O uninsured deposits, those sub-splits use explicit JMPS (2023) Table 1 stylized scenario parameters: non-loan assets allocated `25%` cash / `25%` HTM (`D=6.0y, C=40`) / `40%` AFS (`D=4.5y, C=22`) / `10%` other; loans `D=4.0y, C=16`; uninsured deposit share `45%` ($\ge \$10\text{B}$), `35%` ($\$1\text{B}$–$\$10\text{B}$), `25%` ($< \$1\text{B}$); all banks AOCI opt-out (`largest bank = $35.34B < $250B` Category I/II cutoff).

| Scenario (`depositbeta estimate`) | Pricing | Haircut | Senior Wholesale | +200bp MTM Loss ($B) | +300bp MTM Loss ($B) | +300bp MTM Insolvent (Banks / Asset %) | +300bp 50% Run Insolvent (Banks / Asset %) | +300bp 100% Run Insolvent (Banks / Asset %) | Median $\Delta r^*$ MTM / 50% / 100% Run (bps) | Rust E2E (ms) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Duration (0% haircut) | `duration` | `0%` | No | `$22.34B` | `$33.51B` | `107` (`72.3%`) | `0` (`0.0%`) | `36` (`32.3%`) | `283.5` / `733.0` / `398.9` | `2.35` |
| Convexity (0% haircut) | `convexity` | `0%` | No | `$21.32B` | `$31.21B` | `88` (`62.3%`) | `0` (`0.0%`) | `31` (`30.0%`) | `300.4` / `902.0` / `435.5` | `1.51` |
| Exact Par-Coupon (0% haircut) | `par-coupon` | `0%` | No | `$22.96B` | `$33.54B` | `107` (`72.3%`) | `0` (`0.0%`) | `38` (`33.0%`) | `279.3` / `826.1` / `408.4` | `1.45` |
| Convexity + 5% Fire-Sale | `convexity` | `5%` | No | `$21.32B` | `$31.21B` | `88` (`62.3%`) | `0` (`0.0%`) | `42` (`37.3%`) | `300.4` / `888.0` / `419.9` | `1.81` |
| Convexity + 5% + Senior FHLB/Repo | `convexity` | `5%` | Yes | `$21.32B` | `$31.21B` | `88` (`62.3%`) | `0` (`0.0%`) | `80` (`62.5%`) | `300.4` / `760.2` / `310.9` | `1.58` |

Under a `+300 bps` parallel shock and `5%` fire-sale liquidation haircut (`convexity` kernel), all `184` banks remain insured-deposit-covered at a `50%` uninsured run (`0` run-insolvent banks), but under a full (`100%`) uninsured run, enforcing statutory FHLB/repo super-priority (`--senior-wholesale`) on observed `2026-03-31` secured wholesale funding (`$7.84B`) nearly doubles insured-deposit impairment from `42` banks (`37.3%` of sample assets, insured shortfall `$3.24B`) to **`80` banks (`62.5%` of sample assets, insured shortfall `$4.36B`)**, while compressing the median critical 100%-run rate shock from `419.9 bps` to **`310.9 bps`**—demonstrating the concrete impact of FHLB collateralized borrowing on FDIC Deposit Insurance Fund exposure.

## 6. Exact Reproducibility Commands

```bash
# 1. Build zero-dependency pure-Rust release binary
cargo build --release

# 2. Reproduce all tables and regenerate docs/EMPIRICAL_RESULTS.md
python3 examples/real_data_analysis.py

# 3. Direct CLI invocation on primary real FDIC + SOD + UST 3M data (4-quarter cumulative)
./target/release/depositbeta estimate \
  --input "$REAL_DATA_DIR/fdic_call_reports_real.csv" \
  --sod "$REAL_DATA_DIR/fdic_sod_hhi_real.csv" \
  --ust "$REAL_DATA_DIR/ust_yield_curve_real.csv" \
  --tenor 3M --lags 3 --vcov reghdfe

# 4. Direct CLI state HHI aggregation on FDIC Summary of Deposits
./target/release/depositbeta hhi --sod "$REAL_DATA_DIR/fdic_sod_hhi_real.csv" --scale unit
```

*Generated automatically by `examples/real_data_analysis.py` using binary `depositbeta` and `$REAL_DATA_DIR` (`/tmp/rust-econ-fleet/real_data`) on `2026-12-29T17:29:40Z`.*
