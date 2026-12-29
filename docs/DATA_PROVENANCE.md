# Data Provenance — `depositbeta-rs`

All benchmark and empirical validation datasets used in `depositbeta-rs` are either:
1. Real public US regulatory / Treasury CSV extracts present in `$REAL_DATA_DIR` (`/tmp/rust-econ-fleet/real_data`), or
2. Deterministic synthetic datasets generated with fixed seed `42` by `benchmarks/generate_data.py` into gitignored `benchmarks/data/*.csv`.

No files larger than 2 MB are committed to git.

## 1. Real Empirical Fleet Data (`$REAL_DATA_DIR`)

Note: The prompt listed `real_data/fdic_deposit_beta_real.csv`; that pre-merged file is not present in `$REAL_DATA_DIR`. Instead, the underlying primary source extracts are present and are joined directly at runtime by both `depositbeta estimate` (`build_panel_from_fdic`) and `benchmarks/bench_python.py` (`build_real_fdic_panel`):

| File | Agency / Source | Rows | Coverage | Key Columns | Null / Hygiene Notes |
|---|---|---|---|---|---|
| `fdic_call_reports_real.csv` | FDIC Call Reports (FFIEC 031/041) | 20,000 | 500 banks, 80 quarters (`2006-06-30` to `2026-03-31`), 48 states/territories | `idrssd`, `report_date`, `state`, `total_assets`, `total_deposits`, `total_equity`, `interest_expense`, `interest_income`, `net_income` | Zero nulls in core estimation columns; YTD cumulative `interest_expense` is de-accumulated to quarterly flow before computing annualized deposit rates. |
| `fdic_sod_hhi_real.csv` | FDIC Summary of Deposits (SOD) | 20,000 | 19,589 county rows + 411 state rows, years `2019`–`2025`, 59 states/territories | `geo_level`, `year`, `state`, `county_fips`, `branches`, `total_deposits_thousands_usd`, `n_institutions`, `hhi` | Exactly 5 county rows have `total_deposits_thousands_usd == 0` and empty `hhi`; both Rust and Python skip those undefined `0/0` cells. State HHI is deposit-weighted from county rows on the normalized `[0, 1]` scale (`hhi / 10000`), lagged by one year where available per DSS (2017). |
| `ust_yield_curve_real.csv` | U.S. Department of the Treasury Daily Yield Curve | 15,000 | 14 tenors (`1M`–`30Y`), `2022-06-10` to `2026-12-14` (`2Y`: 1,126 obs; `3M`: 1,125 obs) | `date`, `tenor`, `yield_pct` | Aggregated to quarterly average decimal yields (`yield_pct / 100`); first differences define monetary policy shock `delta_rate`. |
| `bank_wholesale_funding_real.csv` | FDIC Call Reports wholesale funding extract | 15,000 | 4,455 banks, 4 quarters (`2025-06-30` to `2026-03-31`) | `idrssd`, `report_date`, `fed_funds_purchased_thousands`, `repo_borrowings_thousands`, `fhlb_advances_thousands` | Available for FHLB / repo seniority sensitivity (`senior_secured_wholesale = true`). Overlaps 212 banks in the Call Report extract. |

Empirical overlap across `fdic_call_reports_real.csv`, `fdic_sod_hhi_real.csv`, and `ust_yield_curve_real.csv` (`2Y` tenor) covers `2022Q2`–`2026Q1`, yielding `2,807` raw bank–quarter observations (`2,804` retained after iterative singleton pruning: `210` banks × `15` quarters, `1` connected component).

## 2. Deterministic Benchmark Datasets (`benchmarks/generate_data.py`, seed = `42`)

All files are written to `benchmarks/data/` (gitignored via `.gitignore`: `benchmarks/data/*.csv`) using full IEEE-754 round-trip precision (`repr`).

| File | Method | Dimensions | Structure |
|---|---|---|---|
| `parity.csv` | DSS (2017/2021) | `5,000` rows | Unbalanced panel drawn without replacement from `130` banks × `40` quarters (`2015Q1`–`2024Q4`), monetary hike/cut cycle with lags `L=1..3`, time-varying `bank_hhi`, log-normal `weight`. True DGP: `beta_hike=0.42`, `beta_cut=0.58`, `gamma_hike_hhi=-0.25`, `gamma_cut_hhi=-0.10`, `theta_hhi=-0.002`. |
| `scale.csv` | DSS (2017/2021) | `180,000` rows | Unbalanced panel drawn without replacement from `4,737` banks × `40` quarters (~5% attrition; avg `4,500` active banks/quarter × `40` quarters = `180,000` bank–quarters). Same DGP. |
| `parity_jmps.csv` | JMPS (2023) | `500` banks | Exact balance-sheet identity `A = D_I + D_U + W_sec + W_unsec + E`, calibrated to Q1 2022 FDIC stylized facts (~3% high-duration/high-uninsured fragile tail, negative RMBS convexity, Category I/II `aoci_opt_out = 0`). |
| `scale_jmps.csv` | JMPS (2023) | `4,500` banks | Same calibration and exact balance-sheet identity at US commercial banking system scale. |
