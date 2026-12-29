#!/usr/bin/env python3
"""Deterministic data generator for depositbeta-rs parity and scale benchmarks.

Generates reproducible datasets (fixed seed = 42) into benchmarks/data/:
  - parity.csv       : 5,000-row unbalanced DSS bank-quarter panel (130 banks x 40 quarters,
                       exact 5,000 retained observations with monetary hike/cut cycles,
                       distributed lags L=1..3, time-varying bank HHI, and deposit weights).
  - scale.csv        : 180,000-row unbalanced DSS bank-quarter panel (4,737 banks x 40 quarters
                       with ~5% attrition -> avg ~4,500 active banks/quarter, exact 180,000 rows).
  - parity_jmps.csv  : 500-bank balance-sheet cross-section calibrated to Q1 2022 FDIC stylized
                       facts (including ~3% fragile SVB-like tail, negative RMBS convexity, and
                       Category I/II AOCI opt-in banks).
  - scale_jmps.csv   : 4,500-bank balance-sheet cross-section (same schema and calibration).

All floating-point fields are serialized with full IEEE-754 round-trip precision (repr)
to eliminate CSV truncation error during 1e-9 parity checks.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

DEFAULT_SEED = 42
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "data"


def _generate_dss_panel(
    rng: np.random.Generator,
    n_banks_pool: int,
    n_quarters: int,
    target_rows: int,
    beta_hike: float = 0.42,
    beta_cut: float = 0.58,
    gamma_hike_hhi: float = -0.25,
    gamma_cut_hhi: float = -0.10,
    theta_hhi: float = -0.002,
    sigma_bank_fe: float = 0.005,
    sigma_time_fe: float = 0.003,
    sigma_eps: float = 0.0025,
    base_quarter_id: int = 2015 * 4,
) -> tuple[list[str], np.ndarray]:
    """Generates an unbalanced bank-quarter DSS panel matching depositbeta-cli CSV schema."""
    total_cells = n_banks_pool * n_quarters
    if target_rows > total_cells:
        raise ValueError(f"target_rows ({target_rows}) exceeds grid size ({total_cells})")

    # Monetary policy rate cycle with 3 pre-sample quarters for L=1..3 lags.
    pre_lags = 3
    total_t = n_quarters + pre_lags
    t_grid = np.arange(total_t, dtype=np.float64)
    phase = t_grid * (2.0 * math.pi / 16.0)
    delta_rates = np.clip(
        0.0055 * np.sin(phase) + 0.0012 * rng.standard_normal(total_t),
        -0.015,
        0.015,
    )

    time_fe = sigma_time_fe * rng.standard_normal(n_quarters)
    bank_fe = sigma_bank_fe * rng.standard_normal(n_banks_pool)
    bank_hhi_base = rng.uniform(0.08, 0.55, size=n_banks_pool)
    bank_weight = np.exp(12.0 + 1.4 * rng.standard_normal(n_banks_pool))

    # Draw exact target_rows cells without replacement to create realistic unbalanced attrition.
    if target_rows == total_cells:
        cell_idx = np.arange(total_cells, dtype=np.int64)
    else:
        cell_idx = np.sort(rng.choice(total_cells, size=target_rows, replace=False))

    b_idx = cell_idx // n_quarters
    t_idx = cell_idx % n_quarters

    bank_id = 100_000 + b_idx
    quarter_id = base_quarter_id + t_idx

    rt_idx = t_idx + pre_lags
    dr = delta_rates[rt_idx]
    dr_lag1 = delta_rates[rt_idx - 1]
    dr_lag2 = delta_rates[rt_idx - 2]
    dr_lag3 = delta_rates[rt_idx - 3]

    bank_hhi = np.clip(
        bank_hhi_base[b_idx] + 0.025 * rng.standard_normal(target_rows),
        0.04,
        0.95,
    )
    dr_pos = np.maximum(dr, 0.0)
    dr_neg = np.minimum(dr, 0.0)
    eps = sigma_eps * rng.standard_normal(target_rows)

    outcome = (
        bank_fe[b_idx]
        + time_fe[t_idx]
        + beta_hike * dr_pos
        + beta_cut * dr_neg
        + gamma_hike_hhi * (dr_pos * bank_hhi)
        + gamma_cut_hhi * (dr_neg * bank_hhi)
        + theta_hhi * bank_hhi
        + eps
    )
    weight = bank_weight[b_idx]

    headers = [
        "bank_id",
        "quarter_id",
        "outcome",
        "delta_rate",
        "bank_hhi",
        "weight",
        "delta_rate_lag1",
        "delta_rate_lag2",
        "delta_rate_lag3",
    ]
    data = (bank_id, quarter_id, outcome, dr, bank_hhi, weight, dr_lag1, dr_lag2, dr_lag3)
    return headers, data


def _write_dss_csv(path: Path, headers: list[str], data: tuple[np.ndarray, ...]) -> None:
    bank_id, quarter_id, outcome, dr, bank_hhi, weight, lag1, lag2, lag3 = data
    n = len(bank_id)
    with path.open("w", newline="", encoding="utf-8") as f:
        f.write(",".join(headers) + "\n")
        chunk = 10_000
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            lines = [
                f"{int(bank_id[i])},{int(quarter_id[i])},{float(outcome[i]):.17g},{float(dr[i]):.17g},"
                f"{float(bank_hhi[i]):.17g},{float(weight[i]):.17g},{float(lag1[i]):.17g},"
                f"{float(lag2[i]):.17g},{float(lag3[i]):.17g}\n"
                for i in range(s, e)
            ]
            f.writelines(lines)


def _generate_jmps_csv(path: Path, rng: np.random.Generator, n_banks: int) -> None:
    """Generates a flat JMPS bank balance-sheet CSV matching load_jmps_banks_csv exactly."""
    log_assets = 12.9 + 1.65 * rng.standard_normal(n_banks)
    total_assets = np.clip(np.exp(log_assets), 50_000.0, 2_500_000_000.0)
    high_frag = rng.random(n_banks) < 0.03

    cash_share = np.where(high_frag, rng.uniform(0.03, 0.07, n_banks), rng.uniform(0.05, 0.16, n_banks))
    htm_share = np.where(high_frag, rng.uniform(0.28, 0.44, n_banks), rng.uniform(0.05, 0.22, n_banks))
    afs_share = rng.uniform(0.08, 0.24, n_banks)
    loan_share = np.where(high_frag, rng.uniform(0.25, 0.42, n_banks), rng.uniform(0.38, 0.62, n_banks))

    sum_active = cash_share + htm_share + afs_share + loan_share
    norm = np.where(sum_active > 0.96, 0.96 / sum_active, 1.0)
    cash_share *= norm
    htm_share *= norm
    afs_share *= norm
    loan_share *= norm
    other_share = np.maximum(0.0, 1.0 - (cash_share + htm_share + afs_share + loan_share))

    cash_and_reserves = total_assets * cash_share
    htm_book = total_assets * htm_share
    afs_book = total_assets * afs_share
    loan_book = total_assets * loan_share
    other_book = total_assets * other_share

    # Blend positive-convexity Treasuries and negative-convexity agency RMBS exposures.
    htm_rmbs_w = rng.uniform(0.35, 0.70, n_banks)
    htm_dur = htm_rmbs_w * rng.uniform(5.5, 8.2, n_banks) + (1.0 - htm_rmbs_w) * rng.uniform(4.8, 7.5, n_banks)
    htm_conv = htm_rmbs_w * rng.uniform(-35.0, -8.0, n_banks) + (1.0 - htm_rmbs_w) * rng.uniform(28.0, 62.0, n_banks)

    afs_rmbs_w = rng.uniform(0.35, 0.65, n_banks)
    afs_dur = afs_rmbs_w * rng.uniform(4.0, 6.5, n_banks) + (1.0 - afs_rmbs_w) * rng.uniform(2.8, 5.2, n_banks)
    afs_conv = afs_rmbs_w * rng.uniform(-25.0, -5.0, n_banks) + (1.0 - afs_rmbs_w) * rng.uniform(10.0, 32.0, n_banks)

    re_w = rng.uniform(0.55, 0.80, n_banks)
    loan_dur = re_w * rng.uniform(3.8, 6.2, n_banks) + (1.0 - re_w) * rng.uniform(0.8, 2.2, n_banks)
    loan_conv = re_w * rng.uniform(12.0, 35.0, n_banks) + (1.0 - re_w) * rng.uniform(1.0, 6.0, n_banks)

    equity_share = np.where(high_frag, rng.uniform(0.065, 0.085, n_banks), rng.uniform(0.080, 0.125, n_banks))
    book_equity = total_assets * equity_share
    total_liab = total_assets - book_equity

    total_deposits = total_liab * rng.uniform(0.82, 0.94, n_banks)
    non_dep_liab = total_liab - total_deposits

    unins_share = np.where(high_frag, rng.uniform(0.72, 0.90, n_banks), rng.uniform(0.18, 0.58, n_banks))
    uninsured_deposits = total_deposits * unins_share
    insured_deposits = total_deposits - uninsured_deposits

    secured_wholesale = non_dep_liab * rng.uniform(0.40, 0.75, n_banks)
    unsecured_other = non_dep_liab - secured_wholesale

    aoci_opt_out = np.where(total_assets >= 700_000_000.0, 0, 1)
    deposit_beta = rng.uniform(0.20, 0.55, n_banks)

    headers = [
        "bank_id",
        "bank_name",
        "cash_and_reserves",
        "insured_deposits",
        "uninsured_deposits",
        "secured_wholesale",
        "unsecured_other_liabilities",
        "book_equity",
        "aoci_opt_out",
        "deposit_beta",
        "htm_book",
        "htm_dur",
        "htm_conv",
        "afs_book",
        "afs_dur",
        "afs_conv",
        "loan_book",
        "loan_dur",
        "loan_conv",
        "other_book",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for i in range(n_banks):
            writer.writerow([
                200_000 + i,
                f"BENCH_BANK_{i + 1:05d}",
                repr(float(cash_and_reserves[i])),
                repr(float(insured_deposits[i])),
                repr(float(uninsured_deposits[i])),
                repr(float(secured_wholesale[i])),
                repr(float(unsecured_other[i])),
                repr(float(book_equity[i])),
                int(aoci_opt_out[i]),
                repr(float(deposit_beta[i])),
                repr(float(htm_book[i])),
                repr(float(htm_dur[i])),
                repr(float(htm_conv[i])),
                repr(float(afs_book[i])),
                repr(float(afs_dur[i])),
                repr(float(afs_conv[i])),
                repr(float(loan_book[i])),
                repr(float(loan_dur[i])),
                repr(float(loan_conv[i])),
                repr(float(other_book[i])),
            ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic DSS and JMPS benchmark CSVs.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # 1. Parity DSS panel: 130 banks x 40 quarters pool, exact 5,000 unbalanced observations.
    parity_headers, parity_data = _generate_dss_panel(
        rng, n_banks_pool=130, n_quarters=40, target_rows=5_000
    )
    parity_path = out_dir / "parity.csv"
    _write_dss_csv(parity_path, parity_headers, parity_data)

    # 2. Scale DSS panel: 4,737 banks x 40 quarters pool (~5% attrition -> avg ~4,500 banks/qtr), exact 180,000 rows.
    scale_headers, scale_data = _generate_dss_panel(
        rng, n_banks_pool=4_737, n_quarters=40, target_rows=180_000
    )
    scale_path = out_dir / "scale.csv"
    _write_dss_csv(scale_path, scale_headers, scale_data)

    # 3. Parity JMPS cross-section: 500 banks.
    parity_jmps_path = out_dir / "parity_jmps.csv"
    _generate_jmps_csv(parity_jmps_path, rng, n_banks=500)

    # 4. Scale JMPS cross-section: 4,500 banks (matches FDIC Call Report bank universe).
    scale_jmps_path = out_dir / "scale_jmps.csv"
    _generate_jmps_csv(scale_jmps_path, rng, n_banks=4_500)

    for p in (parity_path, scale_path, parity_jmps_path, scale_jmps_path):
        mb = p.stat().st_size / (1024.0 * 1024.0)
        print(f"Generated {p} ({mb:.2f} MiB)")


if __name__ == "__main__":
    main()
