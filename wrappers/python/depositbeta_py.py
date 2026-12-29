"""Zero-dependency Python wrapper for the compiled ``depositbeta`` Rust CLI.

Provides ergonomic CSV/JSON marshaling and NumPy-native return objects for:

1. **DSS (2017/2021)** deposit-channel pass-through estimation (`estimate_dss`)
   with bank / bank+quarter TWFE, asymmetric hike vs. cut slopes, HHI interactions,
   and Cameron-Gelbach-Miller two-way cluster standard errors & full VCOV matrix.
2. **JMPS (2023)** balance-sheet mark-to-market loss and uninsured-deposit run
   solvency grids plus critical rate-shock thresholds (`estimate_jmps`).
3. **FDIC Call Report + SOD HHI + UST yield curve** direct pipeline (`estimate_fdic`)
   and state HHI aggregation (`compute_state_hhi`).

Dependencies: Python standard library + ``numpy`` only (``pandas.DataFrame`` inputs
are accepted automatically via duck typing without importing ``pandas``).

Quickstart doctest (requires compiled ``depositbeta`` binary via ``cargo build --release``):

>>> import numpy as np
>>> rng = np.random.default_rng(7)
>>> n_banks, n_q = 10, 20
>>> bank_id = np.repeat(np.arange(1, n_banks + 1), n_q)
>>> quarter_id = np.tile(np.arange(1, n_q + 1), n_banks)
>>> dr_t = rng.normal(0.001, 0.004, size=n_q)
>>> delta_rate = np.tile(dr_t, n_banks)
>>> bank_hhi = np.clip(rng.uniform(0.08, 0.35, size=n_banks * n_q), 0.01, 0.99)
>>> outcome = (
...     0.40 * np.maximum(delta_rate, 0.0)
...     + 0.55 * np.minimum(delta_rate, 0.0)
...     - 0.25 * np.maximum(delta_rate, 0.0) * bank_hhi
...     - 0.10 * np.minimum(delta_rate, 0.0) * bank_hhi
...     + rng.normal(0.0, 0.0005, size=n_banks * n_q)
... )
>>> res = estimate_dss(
...     bank_id=bank_id,
...     quarter_id=quarter_id,
...     outcome=outcome,
...     delta_rate=delta_rate,
...     bank_hhi=bank_hhi,
...     spec="asym-twfe",
...     vcov="reghdfe",
...     threads=2,
... )
>>> res.spec, res.n_obs, res.n_banks, res.n_quarters
('asym-twfe', 200, 10, 20)
>>> isinstance(res.coef, np.ndarray) and res.coef.shape == (3,)
True
>>> isinstance(res.vcov, np.ndarray) and res.vcov.shape == (3, 3) and res.vcov_full
True
>>> bool(np.all(np.isfinite(res.se)) and np.all(res.se > 0.0))
True
>>> banks = {
...     "bank_id": np.array([1, 2], dtype=np.int64),
...     "bank_name": ["BankA", "BankB"],
...     "cash_and_reserves": np.array([100.0, 50.0]),
...     "insured_deposits": np.array([500.0, 400.0]),
...     "uninsured_deposits": np.array([300.0, 450.0]),
...     "secured_wholesale": np.array([50.0, 50.0]),
...     "unsecured_other_liabilities": np.array([50.0, 40.0]),
...     "book_equity": np.array([100.0, 60.0]),
...     "aoci_opt_out": np.array([1, 1], dtype=np.int64),
...     "deposit_beta": np.array([0.35, 0.45]),
...     "htm_book": np.array([250.0, 350.0]),
...     "htm_dur": np.array([5.5, 7.0]),
...     "htm_conv": np.array([35.0, 55.0]),
...     "afs_book": np.array([200.0, 150.0]),
...     "afs_dur": np.array([4.0, 5.0]),
...     "afs_conv": np.array([20.0, 30.0]),
...     "loan_book": np.array([400.0, 420.0]),
...     "loan_dur": np.array([3.5, 4.5]),
...     "loan_conv": np.array([15.0, 22.0]),
...     "other_book": np.array([50.0, 30.0]),
... }
>>> jres = estimate_jmps(
...     banks,
...     pricing="convexity",
...     haircut=0.05,
...     shocks_bps=[100.0, 300.0],
...     run_fractions=[0.0, 1.0],
...     threads=2,
... )
>>> jres.n_banks, jres.total_mtm_loss.shape
(2, (4,))
>>> bool(jres.total_mtm_loss[2] > jres.total_mtm_loss[0] > 0.0)
True
>>> cli_info()["crate"]
'depositbeta-cli'
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "DepositbetaCliError",
    "DssResult",
    "JmpsResult",
    "WaldTest",
    "cli_info",
    "compute_state_hhi",
    "estimate_dss",
    "estimate_fdic",
    "estimate_jmps",
    "find_binary",
]

VALID_SPECS = frozenset({"sym-bank", "asym-bank", "sym-twfe", "asym-twfe", "asym-twfe-bank"})
VALID_VCOVS = frozenset({"reghdfe", "fixest", "asymptotic"})
VALID_PRICING = frozenset({"duration", "convexity", "zero-coupon", "par-coupon"})
VALID_HHI_SCALES = frozenset({"unit", "doj"})

DSS_REQUIRED_COLS = ("bank_id", "quarter_id", "outcome", "delta_rate", "bank_hhi")
JMPS_REQUIRED_COLS = (
    "bank_id",
    "cash_and_reserves",
    "insured_deposits",
    "uninsured_deposits",
    "secured_wholesale",
    "unsecured_other_liabilities",
    "book_equity",
    "htm_book",
    "htm_dur",
    "htm_conv",
    "afs_book",
    "afs_dur",
    "afs_conv",
    "loan_book",
    "loan_dur",
    "loan_conv",
)


class DepositbetaCliError(RuntimeError):
    """Raised when the underlying ``depositbeta`` Rust binary exits with an error."""

    def __init__(self, message: str, returncode: int | None = None, stderr: str = "") -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr


@dataclass(frozen=True)
class WaldTest:
    """Linear Wald symmetry test result from ``depositbeta``."""

    label: str
    num_restrictions: int
    denom_df: float
    contrast_value: float | None
    contrast_se: float | None
    wald_chi2: float
    f_stat: float
    p_value_f: float
    p_value_chi2: float


@dataclass(frozen=True)
class DssResult:
    """NumPy-native estimation result for DSS (2017/2021) deposit-channel pass-through."""

    spec: str
    vcov_type: str
    names: tuple[str, ...]
    coef: np.ndarray
    se: np.ndarray
    t_stat: np.ndarray
    p_value: np.ndarray
    ci_lower: np.ndarray
    ci_upper: np.ndarray
    vcov: np.ndarray
    vcov_full: bool
    n_obs: int
    dropped_singletons: int
    n_banks: int
    n_quarters: int
    connected_components: int
    absorbed_fe_dof: int
    r2_full: float
    r2_within: float
    adj_r2_within: float
    rss: float
    n_bank_clusters: int
    n_time_clusters: int
    n_intersection_clusters: int
    inference_df: float
    dof_multiplier: float
    min_eigenvalue_raw: float
    psd_projected: bool
    projection_max_iterations: int
    projection_total_iterations: int
    projection_max_residual: float
    wald_tests: dict[str, WaldTest | None]
    pass_through_summary: dict[str, np.ndarray]
    load_ms: float
    compute_ms: float
    elapsed_ms: float
    threads: int
    raw: dict[str, Any]

    def coef_dict(self) -> dict[str, float]:
        """Return ``{name: estimate}`` dictionary."""
        return {n: float(v) for n, v in zip(self.names, self.coef, strict=True)}

    def se_dict(self) -> dict[str, float]:
        """Return ``{name: std_error}`` dictionary."""
        return {n: float(v) for n, v in zip(self.names, self.se, strict=True)}

    def as_matrix(self) -> np.ndarray:
        """Return ``(k, 6)`` float64 matrix ``[coef, se, t_stat, p_value, ci_lower, ci_upper]``."""
        return np.column_stack(
            (self.coef, self.se, self.t_stat, self.p_value, self.ci_lower, self.ci_upper)
        )

    def summary(self) -> str:
        """Format a compact publication-style regression summary table."""
        lines = [
            f"DSS Deposit-Channel Pass-Through ({self.spec}, vcov={self.vcov_type})",
            (
                f"N = {self.n_obs:,} (dropped={self.dropped_singletons:,}) | "
                f"Banks = {self.n_banks:,} | Quarters = {self.n_quarters:,} | "
                f"R2 = {self.r2_full:.4f} | Within R2 = {self.r2_within:.4f}"
            ),
            f"{'Parameter':<26} {'Estimate':>11} {'Std.Err.':>11} {'t-stat':>9} {'p-value':>11}",
            "-" * 72,
        ]
        for idx, name in enumerate(self.names):
            lines.append(
                f"{name:<26} {self.coef[idx]:>11.6f} {self.se[idx]:>11.6f} "
                f"{self.t_stat[idx]:>9.3f} {self.p_value[idx]:>11.4g}"
            )
        lines.append("-" * 72)
        lines.append(
            f"Timing: load={self.load_ms:.2f} ms, compute={self.compute_ms:.2f} ms, "
            f"elapsed={self.elapsed_ms:.2f} ms ({self.threads} threads)"
        )
        return "\n".join(lines)


@dataclass(frozen=True)
class JmpsResult:
    """NumPy-native result for JMPS (2023) MTM loss & uninsured-deposit run solvency."""

    n_banks: int
    rate_shock_decimal: np.ndarray
    rate_shock_bps: np.ndarray
    run_fraction: np.ndarray
    total_book_assets: np.ndarray
    total_mtm_loss: np.ndarray
    total_htm_loss: np.ndarray
    total_afs_loss: np.ndarray
    total_loan_loss: np.ndarray
    total_unrecognized_loss: np.ndarray
    n_mtm_insolvent: np.ndarray
    mtm_insolvent_asset_share: np.ndarray
    n_run_insolvent: np.ndarray
    run_insolvent_asset_share: np.ndarray
    total_insured_shortfall: np.ndarray
    uninsured_deposits_at_insolvent_banks: np.ndarray
    system_mtm_equity_ratio: np.ndarray
    n_mtm_breach_within_bound: int
    median_critical_shock_mtm_bps: float | None
    n_run50_breach_within_bound: int
    median_critical_shock_run50_bps: float | None
    n_run100_breach_within_bound: int
    median_critical_shock_run100_bps: float | None
    sample_bank_ids: np.ndarray
    sample_critical_shock_mtm: np.ndarray
    sample_critical_shock_run50: np.ndarray
    sample_critical_shock_run100: np.ndarray
    load_ms: float
    compute_ms: float
    elapsed_ms: float
    threads: int
    raw: dict[str, Any]

    def summary(self) -> str:
        """Format a compact ASCII stress-test grid summary."""
        lines = [
            f"JMPS (2023) Bank Solvency Grid (N = {self.n_banks:,} banks)",
            (
                f"{'Shock (bp)':>10} {'Run %':>8} {'MTM Loss':>14} "
                f"{'MTM Ins':>8} {'Run Ins':>8} {'Run Share':>10} {'FDIC Gap':>14}"
            ),
            "-" * 78,
        ]
        for i in range(self.rate_shock_bps.size):
            lines.append(
                f"{self.rate_shock_bps[i]:>+10.0f} {self.run_fraction[i] * 100.0:>7.1f}% "
                f"{self.total_mtm_loss[i]:>14.2f} {int(self.n_mtm_insolvent[i]):>8d} "
                f"{int(self.n_run_insolvent[i]):>8d} "
                f"{self.run_insolvent_asset_share[i] * 100.0:>9.2f}% "
                f"{self.total_insured_shortfall[i]:>14.2f}"
            )
        lines.append("-" * 78)
        lines.append(
            f"Timing: load={self.load_ms:.2f} ms, compute={self.compute_ms:.2f} ms, "
            f"elapsed={self.elapsed_ms:.2f} ms ({self.threads} threads)"
        )
        return "\n".join(lines)


def find_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``depositbeta`` Rust CLI binary.

    Search order:
    1. Explicit ``binary`` argument.
    2. ``DEPOSITBETA_BIN`` environment variable.
    3. ``CARGO_TARGET_DIR/{release,debug}/{depositbeta,depositbeta-cli}``.
    4. Repository root ``target/{release,debug}/...`` relative to this module.
    5. Current working directory ``target/{release,debug}/...``.
    6. System ``PATH`` (``depositbeta`` or ``depositbeta-cli``).
    """
    if binary is not None:
        p = Path(binary).expanduser()
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"Explicit depositbeta binary not found: {p}")

    env_bin = os.environ.get("DEPOSITBETA_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"DEPOSITBETA_BIN points to missing file: {p}")

    names = ("depositbeta.exe", "depositbeta", "depositbeta-cli.exe", "depositbeta-cli")
    candidates: list[Path] = []

    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        tdir = Path(cargo_target).expanduser()
        for profile in ("release", "debug"):
            for name in names:
                candidates.append(tdir / profile / name)

    repo_root = Path(__file__).resolve().parents[2]
    for base in (repo_root / "target", Path.cwd() / "target"):
        for profile in ("release", "debug"):
            for name in names:
                candidates.append(base / profile / name)

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    for exe in ("depositbeta", "depositbeta-cli"):
        found = shutil.which(exe)
        if found:
            return Path(found).resolve()

    raise FileNotFoundError(
        "Could not locate the compiled `depositbeta` Rust binary. "
        "Build it with `cargo build --release` or set DEPOSITBETA_BIN=/path/to/depositbeta."
    )


def _format_csv_cell(val: Any, *, integer: bool = False) -> str:
    if val is None:
        return ""
    if isinstance(val, (bool, np.bool_)):
        return "1" if bool(val) else "0"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            return ""
        if integer:
            if not fv.is_integer():
                raise ValueError(f"Expected integer-valued column entry, got {fv!r}")
            return str(int(fv))
        return repr(fv)
    return str(val)


def _write_table_csv(
    data: Any,
    dest: Path,
    required_cols: Sequence[str],
    int_cols: frozenset[str],
) -> None:
    """Marshal a DataFrame, column mapping, structured array, or row sequence to RFC-4180 CSV."""
    # Duck-typed pandas / polars DataFrame support with zero pandas import.
    if hasattr(data, "to_csv") and hasattr(data, "columns"):
        cols = [str(c) for c in data.columns]
        missing = [c for c in required_cols if c not in cols]
        if missing:
            raise ValueError(f"Input table is missing required columns: {missing}")
        data.to_csv(dest, index=False)
        return

    if isinstance(data, np.ndarray) and data.dtype.names is not None:
        col_map: dict[str, Any] = {name: data[name] for name in data.dtype.names}
    elif isinstance(data, Mapping):
        col_map = {str(k): v for k, v in data.items()}
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes, bytearray)):
        if len(data) == 0:
            raise ValueError("Input row sequence is empty")
        if not isinstance(data[0], Mapping):
            raise TypeError(
                "Expected a CSV path, DataFrame, dict of arrays, structured ndarray, "
                "or sequence of row dicts"
            )
        headers = list(data[0].keys())
        missing = [c for c in required_cols if c not in headers]
        if missing:
            raise ValueError(f"Input rows are missing required columns: {missing}")
        with dest.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            for row in data:
                writer.writerow(
                    [_format_csv_cell(row.get(h), integer=(h in int_cols)) for h in headers]
                )
        return
    else:
        raise TypeError(
            "Unsupported input type; pass a CSV path, DataFrame, dict of NumPy arrays, "
            "structured NumPy array, or sequence of row dicts"
        )

    missing = [c for c in required_cols if c not in col_map]
    if missing:
        raise ValueError(f"Input mapping is missing required columns: {missing}")

    headers = list(col_map.keys())
    arrays: list[Any] = []
    n_rows: int | None = None
    for h in headers:
        raw_col = col_map[h]
        arr = raw_col if isinstance(raw_col, np.ndarray) else list(raw_col)
        length = len(arr)
        if n_rows is None:
            n_rows = length
        elif length != n_rows:
            raise ValueError(
                f"Column `{h}` has length {length}, expected {n_rows} to match `{headers[0]}`"
            )
        arrays.append(arr)

    if not n_rows:
        raise ValueError("Input table has zero rows")

    is_int_flags = [h in int_cols for h in headers]
    with dest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for i in range(n_rows):
            writer.writerow(
                [
                    _format_csv_cell(arrays[j][i], integer=is_int_flags[j])
                    for j in range(len(headers))
                ]
            )


def _run_cli_json(
    bin_path: Path,
    args: Sequence[str],
    output_file: Path | None = None,
) -> dict[str, Any]:
    cmd = [str(bin_path), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise DepositbetaCliError(
            f"`depositbeta` exited with status {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}",
            returncode=proc.returncode,
            stderr=proc.stderr,
        )
    if output_file is not None:
        return json.loads(output_file.read_text(encoding="utf-8"))
    return json.loads(proc.stdout)


def _parse_wald(raw: dict[str, Any] | None) -> WaldTest | None:
    if raw is None:
        return None
    return WaldTest(
        label=str(raw["label"]),
        num_restrictions=int(raw["num_restrictions"]),
        denom_df=float(raw["denom_df"]),
        contrast_value=None if raw["contrast_value"] is None else float(raw["contrast_value"]),
        contrast_se=None if raw["contrast_se"] is None else float(raw["contrast_se"]),
        wald_chi2=float(raw["wald_chi2"]),
        f_stat=float(raw["f_stat"]),
        p_value_f=float(raw["p_value_f"]),
        p_value_chi2=float(raw["p_value_chi2"]),
    )


def _parse_dss_payload(payload: dict[str, Any], vcov_type: str) -> DssResult:
    if "dss" in payload:
        dss = payload["dss"]
    elif "dss_asymmetric_twfe" in payload:
        dss = payload["dss_asymmetric_twfe"]
    else:
        dss = payload

    coefs = dss["coefficients"]
    names = tuple(str(c["name"]) for c in coefs)
    coef = np.array([float(c["estimate"]) for c in coefs], dtype=np.float64)
    se = np.array([float(c["std_error"]) for c in coefs], dtype=np.float64)
    t_stat = np.array([float(c["t_stat"]) for c in coefs], dtype=np.float64)
    p_value = np.array([float(c["p_value"]) for c in coefs], dtype=np.float64)
    ci_lower = np.array([float(c["ci_lower"]) for c in coefs], dtype=np.float64)
    ci_upper = np.array([float(c["ci_upper"]) for c in coefs], dtype=np.float64)

    vcov_obj = dss["vcov"]
    if "matrix" in vcov_obj and vcov_obj["matrix"] is not None:
        vcov_mat = np.array(vcov_obj["matrix"], dtype=np.float64)
        vcov_full = True
    else:
        vcov_mat = np.diag(se**2)
        vcov_full = False

    wald_raw = dss.get("wald_tests", {})
    wald_tests = {
        key: _parse_wald(wald_raw.get(key))
        for key in ("baseline_symmetry", "joint_lag_symmetry", "hhi_symmetry")
    }

    pt_rows = dss.get("pass_through_summary", [])
    pt_fields = (
        "hhi_level",
        "hike_beta",
        "hike_se",
        "cut_beta",
        "cut_se",
        "asymmetry_wedge",
        "asymmetry_se",
    )
    pass_through_summary = {
        field: np.array(
            [np.nan if row.get(field) is None else float(row[field]) for row in pt_rows],
            dtype=np.float64,
        )
        for field in pt_fields
    }

    proj = dss["projection"]
    return DssResult(
        spec=str(dss["spec"]),
        vcov_type=vcov_type,
        names=names,
        coef=coef,
        se=se,
        t_stat=t_stat,
        p_value=p_value,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        vcov=vcov_mat,
        vcov_full=vcov_full,
        n_obs=int(dss["n_obs"]),
        dropped_singletons=int(dss["dropped_singletons"]),
        n_banks=int(dss["n_banks"]),
        n_quarters=int(dss["n_quarters"]),
        connected_components=int(dss["connected_components"]),
        absorbed_fe_dof=int(dss["absorbed_fe_dof"]),
        r2_full=float(dss["r2_full"]),
        r2_within=float(dss["r2_within"]),
        adj_r2_within=float(dss["adj_r2_within"]),
        rss=float(dss["rss"]),
        n_bank_clusters=int(vcov_obj["n_bank_clusters"]),
        n_time_clusters=int(vcov_obj["n_time_clusters"]),
        n_intersection_clusters=int(vcov_obj["n_intersection_clusters"]),
        inference_df=float(vcov_obj["inference_df"]),
        dof_multiplier=float(vcov_obj["dof_multiplier"]),
        min_eigenvalue_raw=float(vcov_obj["min_eigenvalue_raw"]),
        psd_projected=bool(vcov_obj["psd_projected"]),
        projection_max_iterations=int(proj["max_iterations_used"]),
        projection_total_iterations=int(proj["total_iterations"]),
        projection_max_residual=float(proj["max_orthogonality_residual"]),
        wald_tests=wald_tests,
        pass_through_summary=pass_through_summary,
        load_ms=float(payload.get("load_ms", 0.0)),
        compute_ms=float(payload.get("compute_ms", 0.0)),
        elapsed_ms=float(payload.get("elapsed_ms", 0.0)),
        threads=int(payload.get("threads", 1)),
        raw=payload,
    )


def _parse_jmps_payload(payload: dict[str, Any]) -> JmpsResult:
    cells = payload["grid_cells"]
    thr = payload["thresholds"]
    sample = thr.get("sample_banks", [])

    def _flt_col(key: str) -> np.ndarray:
        return np.array([float(c[key]) for c in cells], dtype=np.float64)

    def _int_col(key: str) -> np.ndarray:
        return np.array([int(c[key]) for c in cells], dtype=np.int64)

    def _opt_flt(val: Any) -> float | None:
        return None if val is None else float(val)

    return JmpsResult(
        n_banks=int(payload["n_banks"]),
        rate_shock_decimal=_flt_col("rate_shock_decimal"),
        rate_shock_bps=_flt_col("rate_shock_bps"),
        run_fraction=_flt_col("run_fraction"),
        total_book_assets=_flt_col("total_book_assets"),
        total_mtm_loss=_flt_col("total_mtm_loss"),
        total_htm_loss=_flt_col("total_htm_loss"),
        total_afs_loss=_flt_col("total_afs_loss"),
        total_loan_loss=_flt_col("total_loan_loss"),
        total_unrecognized_loss=_flt_col("total_unrecognized_loss"),
        n_mtm_insolvent=_int_col("n_mtm_insolvent"),
        mtm_insolvent_asset_share=_flt_col("mtm_insolvent_asset_share"),
        n_run_insolvent=_int_col("n_run_insolvent"),
        run_insolvent_asset_share=_flt_col("run_insolvent_asset_share"),
        total_insured_shortfall=_flt_col("total_insured_shortfall"),
        uninsured_deposits_at_insolvent_banks=_flt_col("uninsured_deposits_at_insolvent_banks"),
        system_mtm_equity_ratio=_flt_col("system_mtm_equity_ratio"),
        n_mtm_breach_within_bound=int(thr["n_mtm_breach_within_bound"]),
        median_critical_shock_mtm_bps=_opt_flt(thr["median_critical_shock_mtm_bps"]),
        n_run50_breach_within_bound=int(thr["n_run50_breach_within_bound"]),
        median_critical_shock_run50_bps=_opt_flt(thr["median_critical_shock_run50_bps"]),
        n_run100_breach_within_bound=int(thr["n_run100_breach_within_bound"]),
        median_critical_shock_run100_bps=_opt_flt(thr["median_critical_shock_run100_bps"]),
        sample_bank_ids=np.array([int(b["bank_id"]) for b in sample], dtype=np.int64),
        sample_critical_shock_mtm=np.array(
            [
                np.nan
                if b["critical_shock_mtm_equity"] is None
                else float(b["critical_shock_mtm_equity"])
                for b in sample
            ],
            dtype=np.float64,
        ),
        sample_critical_shock_run50=np.array(
            [
                np.nan
                if b["critical_shock_run_50pct"] is None
                else float(b["critical_shock_run_50pct"])
                for b in sample
            ],
            dtype=np.float64,
        ),
        sample_critical_shock_run100=np.array(
            [
                np.nan
                if b["critical_shock_run_100pct"] is None
                else float(b["critical_shock_run_100pct"])
                for b in sample
            ],
            dtype=np.float64,
        ),
        load_ms=float(payload.get("load_ms", 0.0)),
        compute_ms=float(payload.get("compute_ms", 0.0)),
        elapsed_ms=float(payload.get("elapsed_ms", 0.0)),
        threads=int(payload.get("threads", 1)),
        raw=payload,
    )


def estimate_dss(
    data: str | os.PathLike[str] | Mapping[str, Any] | np.ndarray | Sequence[Mapping[str, Any]] | None = None,
    *,
    bank_id: np.ndarray | Sequence[int] | None = None,
    quarter_id: np.ndarray | Sequence[int] | None = None,
    outcome: np.ndarray | Sequence[float] | None = None,
    delta_rate: np.ndarray | Sequence[float] | None = None,
    bank_hhi: np.ndarray | Sequence[float] | None = None,
    weight: np.ndarray | Sequence[float] | None = None,
    lagged_delta_rates: np.ndarray | Sequence[Sequence[float]] | None = None,
    controls: Mapping[str, np.ndarray | Sequence[float]] | np.ndarray | None = None,
    spec: str = "asym-twfe",
    vcov: str = "reghdfe",
    lags: int | None = None,
    weighted: bool = False,
    include_hhi_main: bool = True,
    use_ap: bool = False,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> DssResult:
    """Estimate a DSS (2017/2021) deposit-channel pass-through model via ``depositbeta``.

    Accepts either:
    - ``data``: path to a DSS CSV file, a pandas DataFrame, a dict of NumPy arrays,
      a structured NumPy array, or a list of row dicts; **or**
    - Direct NumPy arrays: ``bank_id``, ``quarter_id``, ``outcome``, ``delta_rate``,
      and ``bank_hhi`` (plus optional ``weight``, ``lagged_delta_rates``, ``controls``).
    """
    if spec not in VALID_SPECS:
        raise ValueError(f"Unknown spec `{spec}`; expected one of {sorted(VALID_SPECS)}")
    if vcov not in VALID_VCOVS:
        raise ValueError(f"Unknown vcov `{vcov}`; expected one of {sorted(VALID_VCOVS)}")
    if threads < 0:
        raise ValueError("threads must be >= 0")

    inferred_lags = 0
    table_obj: Any = data
    if data is None:
        if any(v is None for v in (bank_id, quarter_id, outcome, delta_rate, bank_hhi)):
            raise ValueError(
                "Pass either `data` or all of `bank_id`, `quarter_id`, `outcome`, "
                "`delta_rate`, and `bank_hhi`"
            )
        cols: dict[str, Any] = {
            "bank_id": np.asarray(bank_id),
            "quarter_id": np.asarray(quarter_id),
            "outcome": np.asarray(outcome, dtype=np.float64),
            "delta_rate": np.asarray(delta_rate, dtype=np.float64),
            "bank_hhi": np.asarray(bank_hhi, dtype=np.float64),
        }
        if weight is not None:
            cols["weight"] = np.asarray(weight, dtype=np.float64)
        if lagged_delta_rates is not None:
            lag_arr = np.asarray(lagged_delta_rates, dtype=np.float64)
            if lag_arr.ndim == 1:
                lag_arr = lag_arr[:, np.newaxis]
            if lag_arr.ndim != 2:
                raise ValueError("lagged_delta_rates must be a 1D or 2D array")
            inferred_lags = lag_arr.shape[1]
            for j in range(inferred_lags):
                cols[f"delta_rate_lag{j + 1}"] = lag_arr[:, j]
        if controls is not None:
            if isinstance(controls, Mapping):
                for name, vals in controls.items():
                    key = name if str(name).startswith("ctrl_") else f"ctrl_{name}"
                    cols[key] = np.asarray(vals, dtype=np.float64)
            else:
                ctrl_arr = np.asarray(controls, dtype=np.float64)
                if ctrl_arr.ndim == 1:
                    ctrl_arr = ctrl_arr[:, np.newaxis]
                if ctrl_arr.ndim != 2:
                    raise ValueError("controls must be a dict or a 1D/2D NumPy array")
                for j in range(ctrl_arr.shape[1]):
                    cols[f"ctrl_c{j}"] = ctrl_arr[:, j]
        table_obj = cols

    num_lags = inferred_lags if lags is None else int(lags)
    if num_lags < 0:
        raise ValueError("lags must be >= 0")

    bin_path = find_binary(binary)
    with tempfile.TemporaryDirectory(prefix="depositbeta_py_") as tmpdir:
        tmp = Path(tmpdir)
        out_json = tmp / "dss_out.json"
        if isinstance(table_obj, (str, os.PathLike)):
            in_csv = Path(table_obj).expanduser().resolve()
            if not in_csv.is_file():
                raise FileNotFoundError(f"Input CSV not found: {in_csv}")
        else:
            in_csv = tmp / "dss_in.csv"
            _write_table_csv(
                table_obj,
                in_csv,
                DSS_REQUIRED_COLS,
                frozenset({"bank_id", "quarter_id"}),
            )

        args = [
            "estimate",
            "--input",
            str(in_csv),
            "--output",
            str(out_json),
            "--spec",
            spec,
            "--vcov",
            vcov,
            "--lags",
            str(num_lags),
            "--vcov-matrix",
            "--quiet",
        ]
        if weighted:
            args.append("--weighted")
        if not include_hhi_main:
            args.append("--no-hhi-main")
        if use_ap:
            args.append("--ap")
        if threads > 0:
            args.extend(["--threads", str(threads)])

        payload = _run_cli_json(bin_path, args, output_file=out_json)

    return _parse_dss_payload(payload, vcov_type=vcov)


def estimate_jmps(
    banks: str | os.PathLike[str] | Mapping[str, Any] | np.ndarray | Sequence[Mapping[str, Any]],
    *,
    pricing: str = "convexity",
    haircut: float = 0.0,
    shocks_bps: Sequence[float] = (100.0, 200.0, 300.0, 400.0),
    run_fractions: Sequence[float] = (0.0, 0.5, 1.0),
    senior_wholesale: bool = False,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> JmpsResult:
    """Run a JMPS (2023) MTM loss & uninsured-deposit run solvency grid via ``depositbeta``."""
    if pricing not in VALID_PRICING:
        raise ValueError(f"Unknown pricing `{pricing}`; expected one of {sorted(VALID_PRICING)}")
    if not (0.0 <= float(haircut) < 1.0):
        raise ValueError("haircut must lie in [0, 1)")
    if not shocks_bps:
        raise ValueError("shocks_bps must be non-empty")
    if not run_fractions:
        raise ValueError("run_fractions must be non-empty")
    if threads < 0:
        raise ValueError("threads must be >= 0")

    bin_path = find_binary(binary)
    with tempfile.TemporaryDirectory(prefix="depositbeta_py_") as tmpdir:
        tmp = Path(tmpdir)
        out_json = tmp / "jmps_out.json"
        if isinstance(banks, (str, os.PathLike)):
            in_csv = Path(banks).expanduser().resolve()
            if not in_csv.is_file():
                raise FileNotFoundError(f"Input JMPS CSV not found: {in_csv}")
        else:
            in_csv = tmp / "jmps_in.csv"
            _write_table_csv(
                banks,
                in_csv,
                JMPS_REQUIRED_COLS,
                frozenset({"bank_id", "aoci_opt_out"}),
            )

        args = [
            "estimate",
            "--input",
            str(in_csv),
            "--output",
            str(out_json),
            "--pricing",
            pricing,
            "--haircut",
            repr(float(haircut)),
            "--shocks-bps",
            ",".join(repr(float(s)) for s in shocks_bps),
            "--run-fractions",
            ",".join(repr(float(r)) for r in run_fractions),
            "--quiet",
        ]
        if senior_wholesale:
            args.append("--senior-wholesale")
        if threads > 0:
            args.extend(["--threads", str(threads)])

        payload = _run_cli_json(bin_path, args, output_file=out_json)

    return _parse_jmps_payload(payload)


def estimate_fdic(
    call_reports: str | os.PathLike[str],
    sod: str | os.PathLike[str],
    ust: str | os.PathLike[str],
    *,
    tenor: str = "2Y",
    spec: str = "asym-twfe",
    vcov: str = "reghdfe",
    lags: int = 0,
    weighted: bool = False,
    include_hhi_main: bool = True,
    use_ap: bool = False,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> DssResult:
    """Estimate DSS pass-through directly from raw FDIC Call Reports + SOD HHI + UST CSVs."""
    if spec not in VALID_SPECS:
        raise ValueError(f"Unknown spec `{spec}`; expected one of {sorted(VALID_SPECS)}")
    if vcov not in VALID_VCOVS:
        raise ValueError(f"Unknown vcov `{vcov}`; expected one of {sorted(VALID_VCOVS)}")

    bin_path = find_binary(binary)
    with tempfile.TemporaryDirectory(prefix="depositbeta_py_") as tmpdir:
        out_json = Path(tmpdir) / "fdic_out.json"
        args = [
            "estimate",
            "--input",
            str(Path(call_reports).expanduser().resolve()),
            "--sod",
            str(Path(sod).expanduser().resolve()),
            "--ust",
            str(Path(ust).expanduser().resolve()),
            "--tenor",
            tenor,
            "--output",
            str(out_json),
            "--spec",
            spec,
            "--vcov",
            vcov,
            "--lags",
            str(int(lags)),
            "--vcov-matrix",
            "--quiet",
        ]
        if weighted:
            args.append("--weighted")
        if not include_hhi_main:
            args.append("--no-hhi-main")
        if use_ap:
            args.append("--ap")
        if threads > 0:
            args.extend(["--threads", str(threads)])

        payload = _run_cli_json(bin_path, args, output_file=out_json)

    return _parse_dss_payload(payload, vcov_type=vcov)


def compute_state_hhi(
    sod: str | os.PathLike[str],
    *,
    scale: str = "unit",
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Compute deposit-weighted state HHI series from an FDIC Summary of Deposits CSV."""
    if scale not in VALID_HHI_SCALES:
        raise ValueError(f"Unknown scale `{scale}`; expected one of {sorted(VALID_HHI_SCALES)}")
    bin_path = find_binary(binary)
    payload = _run_cli_json(
        bin_path,
        ["hhi", "--sod", str(Path(sod).expanduser().resolve()), "--scale", scale],
    )
    rows = payload.get("state_hhi", [])
    return {
        "n_sod_rows": int(payload["n_sod_rows"]),
        "n_state_years": int(payload["n_state_years"]),
        "elapsed_ms": float(payload["elapsed_ms"]),
        "state": np.array([str(r["state"]) for r in rows]),
        "year": np.array([int(r["year"]) for r in rows], dtype=np.int64),
        "hhi": np.array([float(r["hhi"]) for r in rows], dtype=np.float64),
        "raw": payload,
    }


def cli_info(binary: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return version, thread count, and default tolerances from ``depositbeta info``."""
    return _run_cli_json(find_binary(binary), ["info"])


def _demo() -> None:
    rng = np.random.default_rng(2026)
    n_banks, n_q = 50, 24
    bank_id = np.repeat(np.arange(1, n_banks + 1, dtype=np.int64), n_q)
    quarter_id = np.tile(np.arange(1, n_q + 1, dtype=np.int64), n_banks)
    dr_t = rng.normal(0.0005, 0.0045, size=n_q)
    delta_rate = np.tile(dr_t, n_banks)
    bank_hhi = np.clip(rng.uniform(0.08, 0.40, size=n_banks * n_q), 0.01, 0.99)
    bank_fe = np.repeat(rng.normal(0.0, 0.002, size=n_banks), n_q)
    outcome = (
        bank_fe
        + 0.42 * np.maximum(delta_rate, 0.0)
        + 0.58 * np.minimum(delta_rate, 0.0)
        - 0.25 * np.maximum(delta_rate, 0.0) * bank_hhi
        - 0.10 * np.minimum(delta_rate, 0.0) * bank_hhi
        + rng.normal(0.0, 0.0008, size=n_banks * n_q)
    )

    res = estimate_dss(
        bank_id=bank_id,
        quarter_id=quarter_id,
        outcome=outcome,
        delta_rate=delta_rate,
        bank_hhi=bank_hhi,
        spec="asym-bank",
        vcov="reghdfe",
    )
    print(res.summary())
    if res.wald_tests["baseline_symmetry"] is not None:
        w = res.wald_tests["baseline_symmetry"]
        print(f"Baseline symmetry Wald F = {w.f_stat:.3f}, p = {w.p_value_f:.4g}")


if __name__ == "__main__":
    import sys

    if "--doctest" in sys.argv:
        import doctest

        failures, attempted = doctest.testmod(verbose="-v" in sys.argv)
        sys.exit(1 if failures else 0)
    _demo()
