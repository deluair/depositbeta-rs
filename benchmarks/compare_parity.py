#!/usr/bin/env python3
"""Cross-language parity and speedup verifier: depositbeta-rs (release) vs Python oracle.

Runs:
  - Rust release CLI (`depositbeta parity` / `depositbeta bench` / `depositbeta estimate`)
  - Python oracle (`benchmarks/bench_python.py`)
across parity.csv (5,000 rows), parity_jmps.csv (500 banks), scale.csv (180,000 rows),
scale_jmps.csv (4,500 banks), and real FDIC Call Reports + SOD HHI + UST 2Y yields.

Verifies every scalar, coefficient, standard error, t-stat, p-value, CI, VCOV entry,
Wald test, pass-through summary, MTM loss, insolvent bank count, FDIC shortfall, and
critical solvency threshold against the 1e-9 parity tolerance target.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_TOL = 1e-9
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "benchmarks" / "data"
DEFAULT_PY_JSON = REPO_ROOT / "benchmarks" / "python_results.json"
DEFAULT_SUMMARY_JSON = REPO_ROOT / "benchmarks" / "parity_summary.json"


def _find_rust_bin() -> Path:
    target_dir = os.environ.get("CARGO_TARGET_DIR")
    candidates = []
    if target_dir:
        candidates.append(Path(target_dir) / "release" / "depositbeta")
    candidates.append(REPO_ROOT / "target" / "release" / "depositbeta")
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Compiled Rust binary `depositbeta` not found in {[str(c) for c in candidates]}"
    )


def _run_json_cmd(cmd: list[str], out_file: Path | None = None) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\nstderr: {proc.stderr}")
    if out_file is not None and out_file.exists():
        return json.loads(out_file.read_text(encoding="utf-8"))
    return json.loads(proc.stdout)


def _diff_tracker() -> dict[str, Any]:
    return {
        "max_abs_diff": 0.0,
        "max_rel_diff": 0.0,
        "worst_metric": 0.0,
        "worst_key": "",
        "n_checked": 0,
        "n_failed": 0,
        "failures": [],
    }


def _check_scalar(tr: dict[str, Any], key: str, rust_val: Any, py_val: Any, tol: float, scale_rel: bool = False) -> None:
    if rust_val is None and py_val is None:
        return
    if rust_val is None or py_val is None:
        tr["n_failed"] += 1
        tr["failures"].append({"key": key, "rust": rust_val, "python": py_val, "reason": "null_mismatch"})
        return
    rv = float(rust_val)
    pv = float(py_val)
    ad = abs(rv - pv)
    denom = max(1.0, abs(rv), abs(pv))
    rd = ad / denom
    tr["n_checked"] += 1
    metric = rd if scale_rel else ad
    tr["max_abs_diff"] = max(tr["max_abs_diff"], ad)
    tr["max_rel_diff"] = max(tr["max_rel_diff"], rd)
    if metric > tr["worst_metric"]:
        tr["worst_metric"] = metric
        tr["worst_key"] = key
    if metric > tol:
        tr["n_failed"] += 1
        if len(tr["failures"]) < 20:
            tr["failures"].append({"key": key, "rust": rv, "python": pv, "abs_diff": ad, "rel_diff": rd})


def _check_exact_int(tr: dict[str, Any], key: str, rust_val: Any, py_val: Any) -> None:
    tr["n_checked"] += 1
    if int(rust_val) != int(py_val):
        tr["n_failed"] += 1
        if len(tr["failures"]) < 20:
            tr["failures"].append({"key": key, "rust": rust_val, "python": py_val, "reason": "int_mismatch"})


def _compare_dss_result(tr: dict[str, Any], prefix: str, r: dict[str, Any], p: dict[str, Any], tol: float) -> None:
    for int_k in ("n_obs", "dropped_singletons", "n_banks", "n_quarters", "connected_components", "absorbed_fe_dof"):
        _check_exact_int(tr, f"{prefix}.{int_k}", r[int_k], p[int_k])
    for flt_k in ("r2_full", "r2_within", "adj_r2_within", "rss"):
        _check_scalar(tr, f"{prefix}.{flt_k}", r[flt_k], p[flt_k], tol)

    rc_list, pc_list = r["coefficients"], p["coefficients"]
    _check_exact_int(tr, f"{prefix}.n_coefs", len(rc_list), len(pc_list))
    for rc, pc in zip(rc_list, pc_list):
        if rc["name"] != pc["name"]:
            tr["n_failed"] += 1
            tr["failures"].append({"key": f"{prefix}.coef_name", "rust": rc["name"], "python": pc["name"]})
            continue
        for fld in ("estimate", "std_error", "t_stat", "p_value", "ci_lower", "ci_upper"):
            _check_scalar(tr, f"{prefix}.coef.{rc['name']}.{fld}", rc[fld], pc[fld], tol, scale_rel=(fld == "t_stat"))

    rv, pv = r["vcov"], p["vcov"]
    for int_k in ("n_bank_clusters", "n_time_clusters", "n_intersection_clusters"):
        _check_exact_int(tr, f"{prefix}.vcov.{int_k}", rv[int_k], pv[int_k])
    for flt_k in ("inference_df", "dof_multiplier", "min_eigenvalue_raw"):
        _check_scalar(tr, f"{prefix}.vcov.{flt_k}", rv[flt_k], pv[flt_k], tol)
    if bool(rv["psd_projected"]) != bool(pv["psd_projected"]):
        tr["n_failed"] += 1
        tr["failures"].append({"key": f"{prefix}.vcov.psd_projected", "rust": rv["psd_projected"], "python": pv["psd_projected"]})
    if "matrix" in rv and "matrix" in pv:
        for i, (rrow, prow) in enumerate(zip(rv["matrix"], pv["matrix"])):
            for j, (rij, pij) in enumerate(zip(rrow, prow)):
                _check_scalar(tr, f"{prefix}.vcov.matrix[{i}][{j}]", rij, pij, tol)

    for wk in ("baseline_symmetry", "joint_lag_symmetry", "hhi_symmetry"):
        rw, pw = r["wald_tests"][wk], p["wald_tests"][wk]
        if rw is None and pw is None:
            continue
        if rw is None or pw is None:
            _check_scalar(tr, f"{prefix}.wald.{wk}", rw, pw, tol)
            continue
        for fld in ("contrast_value", "contrast_se", "wald_chi2", "f_stat", "p_value_f", "p_value_chi2"):
            _check_scalar(tr, f"{prefix}.wald.{wk}.{fld}", rw[fld], pw[fld], tol, scale_rel=(fld in ("wald_chi2", "f_stat")))

    for idx, (rpt, ppt) in enumerate(zip(r["pass_through_summary"], p["pass_through_summary"])):
        for fld in ("hhi_level", "hike_beta", "hike_se", "cut_beta", "cut_se", "asymmetry_wedge", "asymmetry_se"):
            _check_scalar(tr, f"{prefix}.pt[{idx}].{fld}", rpt[fld], ppt[fld], tol)


def _compare_jmps_grid(tr: dict[str, Any], prefix: str, r_cells: list[dict[str, Any]], p_cells: list[dict[str, Any]], tol: float) -> None:
    _check_exact_int(tr, f"{prefix}.n_cells", len(r_cells), len(p_cells))
    for i, (rc, pc) in enumerate(zip(r_cells, p_cells)):
        for int_k in ("n_banks", "n_mtm_insolvent", "n_run_insolvent"):
            _check_exact_int(tr, f"{prefix}[{i}].{int_k}", rc[int_k], pc[int_k])
        # Dollar aggregates are in ~$1T (1e9 thousands USD), so use relative tolerance for large currency sums
        # and absolute tolerance for ratios/shares.
        for sum_k in (
            "total_book_assets",
            "total_mtm_loss",
            "total_htm_loss",
            "total_afs_loss",
            "total_loan_loss",
            "total_unrecognized_loss",
            "total_insured_shortfall",
            "uninsured_deposits_at_insolvent_banks",
        ):
            _check_scalar(tr, f"{prefix}[{i}].{sum_k}", rc[sum_k], pc[sum_k], tol, scale_rel=True)
        for abs_k in ("rate_shock_decimal", "rate_shock_bps", "run_fraction", "mtm_insolvent_asset_share", "run_insolvent_asset_share", "system_mtm_equity_ratio"):
            _check_scalar(tr, f"{prefix}[{i}].{abs_k}", rc[abs_k], pc[abs_k], tol, scale_rel=False)


def _compare_jmps_thresholds(tr: dict[str, Any], prefix: str, rt: dict[str, Any], pt: dict[str, Any], tol: float) -> None:
    for int_k in ("n_banks", "n_mtm_breach_within_bound", "n_run50_breach_within_bound", "n_run100_breach_within_bound"):
        _check_exact_int(tr, f"{prefix}.{int_k}", rt[int_k], pt[int_k])
    for flt_k in ("median_critical_shock_mtm_bps", "median_critical_shock_run50_bps", "median_critical_shock_run100_bps"):
        _check_scalar(tr, f"{prefix}.{flt_k}", rt[flt_k], pt[flt_k], tol, scale_rel=True)
    for i, (rb, pb) in enumerate(zip(rt["sample_banks"], pt["sample_banks"])):
        _check_exact_int(tr, f"{prefix}.sample[{i}].bank_id", rb["bank_id"], pb["bank_id"])
        for flt_k in ("critical_shock_mtm_equity", "critical_shock_run_50pct", "critical_shock_run_100pct"):
            _check_scalar(tr, f"{prefix}.sample[{i}].{flt_k}", rb[flt_k], pb[flt_k], tol)


def _compare_key_estimates_dss(tr: dict[str, Any], prefix: str, r: dict[str, Any], p: dict[str, Any], tol: float) -> None:
    for int_k in ("n_obs", "n_banks", "n_quarters"):
        _check_exact_int(tr, f"{prefix}.{int_k}", r[int_k], p[int_k])
    _check_scalar(tr, f"{prefix}.r2_within", r["r2_within"], p["r2_within"], tol)
    for rc, pc in zip(r["coefficients"], p["coefficients"]):
        _check_scalar(tr, f"{prefix}.coef.{rc['name']}.estimate", rc["estimate"], pc["estimate"], tol)
        _check_scalar(tr, f"{prefix}.coef.{rc['name']}.std_error", rc["std_error"], pc["std_error"], tol)


def _compare_key_estimates_jmps(tr: dict[str, Any], prefix: str, r: dict[str, Any], p: dict[str, Any], tol: float) -> None:
    for int_k in ("n_banks", "grid_cells", "max_shock_full_run_insolvent", "thresholds_computed"):
        _check_exact_int(tr, f"{prefix}.{int_k}", r[int_k], p[int_k])
    _check_scalar(tr, f"{prefix}.max_shock_mtm_loss", r["max_shock_mtm_loss"], p["max_shock_mtm_loss"], tol, scale_rel=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare depositbeta-rs against independent Python oracle.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--python-json", type=Path, default=DEFAULT_PY_JSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--rerun-python", action="store_true")
    parser.add_argument("--real-data-dir", type=Path, default=Path(os.environ.get("REAL_DATA_DIR", "/tmp/rust-econ-fleet/real_data")))
    args = parser.parse_args()

    rust_bin = _find_rust_bin()
    parity_dss = args.data_dir / "parity.csv"
    scale_dss = args.data_dir / "scale.csv"
    parity_jmps = args.data_dir / "parity_jmps.csv"
    scale_jmps = args.data_dir / "scale_jmps.csv"

    if args.rerun_python or not args.python_json.exists():
        _run_json_cmd([
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "bench_python.py"),
            "--data-dir", str(args.data_dir),
            "--output", str(args.python_json),
            "--real-data-dir", str(args.real_data_dir),
            "--runs", str(args.runs),
        ])

    py_res = json.loads(args.python_json.read_text(encoding="utf-8"))
    th_arg = ["--threads", str(args.threads)] if args.threads > 0 else []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        rust_parity_path = tmp_path / "rust_parity.json"
        rust_parity = _run_json_cmd([
            str(rust_bin), "parity",
            "--input", str(parity_dss),
            "--jmps-input", str(parity_jmps),
            "--output", str(rust_parity_path),
            *th_arg,
        ], out_file=rust_parity_path)

        rust_bench_parity_dss = _run_json_cmd([
            str(rust_bin), "bench", "--input", str(parity_dss), "--runs", str(args.runs), *th_arg,
        ])
        rust_bench_scale_dss = _run_json_cmd([
            str(rust_bin), "bench", "--input", str(scale_dss), "--runs", str(args.runs), *th_arg,
        ])
        rust_bench_parity_jmps = _run_json_cmd([
            str(rust_bin), "bench", "--input", str(parity_jmps), "--runs", str(args.runs), *th_arg,
        ])
        rust_bench_scale_jmps = _run_json_cmd([
            str(rust_bin), "bench", "--input", str(scale_jmps), "--runs", str(args.runs), *th_arg,
        ])

        rust_real = None
        if (args.real_data_dir / "fdic_call_reports_real.csv").exists():
            rust_real = _run_json_cmd([
                str(rust_bin), "estimate",
                "--input", str(args.real_data_dir / "fdic_call_reports_real.csv"),
                "--sod", str(args.real_data_dir / "fdic_sod_hhi_real.csv"),
                "--ust", str(args.real_data_dir / "ust_yield_curve_real.csv"),
                "--tenor", "2Y",
                *th_arg,
            ])

    tr_dss = _diff_tracker()
    for spec_key in ("asym_bank_reghdfe", "asym_bank_fixest", "asym_twfe_reghdfe", "asym_twfe_fixest", "sym_bank_reghdfe", "sym_twfe_reghdfe"):
        _compare_dss_result(tr_dss, f"parity.dss.{spec_key}", rust_parity["dss"][spec_key], py_res["parity"]["dss"][spec_key], args.tol)
    # Also check internal Rust CG vs AP parity.
    _check_scalar(tr_dss, "parity.dss.rust_cg_vs_ap_coef", rust_parity["dss"]["cg_vs_ap_max_coef_diff"], 0.0, args.tol)
    _check_scalar(tr_dss, "parity.dss.rust_cg_vs_ap_se", rust_parity["dss"]["cg_vs_ap_max_se_diff"], 0.0, args.tol)

    tr_jmps = _diff_tracker()
    for grid_key in ("modified_duration", "duration_convexity", "exact_zero_coupon", "exact_par_coupon", "duration_convexity_haircut10_senior"):
        _compare_jmps_grid(tr_jmps, f"parity.jmps.{grid_key}", rust_parity["jmps"]["grids"][grid_key], py_res["parity"]["jmps"]["grids"][grid_key], args.tol)
    _compare_jmps_thresholds(tr_jmps, "parity.jmps.thresholds", rust_parity["jmps"]["thresholds"], py_res["parity"]["jmps"]["thresholds"], args.tol)

    tr_scale = _diff_tracker()
    _compare_key_estimates_dss(tr_scale, "scale.dss", rust_bench_scale_dss["key_estimates"], py_res["bench"]["scale_dss"]["key_estimates"], args.tol)
    _compare_key_estimates_jmps(tr_scale, "scale.jmps", rust_bench_scale_jmps["key_estimates"], py_res["bench"]["scale_jmps"]["key_estimates"], args.tol)

    tr_real = _diff_tracker()
    if rust_real is not None and py_res.get("real_fdic") is not None:
        _compare_dss_result(tr_real, "real.dss_asymmetric_bank_fe", rust_real["dss_asymmetric_bank_fe"], py_res["real_fdic"]["dss_asymmetric_bank_fe"], args.tol)
        _compare_dss_result(tr_real, "real.dss_asymmetric_twfe", rust_real["dss_asymmetric_twfe"], py_res["real_fdic"]["dss_asymmetric_twfe"], args.tol)

    def _speedup_block(r_b: dict[str, Any], p_b: dict[str, Any]) -> dict[str, Any]:
        r_comp = float(r_b["median_compute_ms"])
        p_comp = float(p_b["median_compute_ms"])
        r_e2e = float(r_b["median_end_to_end_ms"])
        p_e2e = float(p_b["median_end_to_end_ms"])
        return {
            "rust_load_ms": round(float(r_b["cold_load_ms"]), 3),
            "rust_compute_ms": round(r_comp, 3),
            "rust_e2e_ms": round(r_e2e, 3),
            "python_load_ms": round(float(p_b["load_ms"]), 3),
            "python_compute_ms": round(p_comp, 3),
            "python_e2e_ms": round(p_e2e, 3),
            "compute_speedup_x": round(p_comp / r_comp, 2) if r_comp > 0.0 else None,
            "e2e_speedup_x": round(p_e2e / r_e2e, 2) if r_e2e > 0.0 else None,
        }

    def _compare_optional_oracle(name: str, oracle_path: Path) -> dict[str, Any] | None:
        if not oracle_path.exists():
            return None
        ores = json.loads(oracle_path.read_text(encoding="utf-8"))
        pm = ores.get("parity_metrics") or ores.get("parity") or {}
        tr_o = _diff_tracker()
        if "dss" in pm:
            for spec_key in ("asym_bank_reghdfe", "asym_bank_fixest", "asym_twfe_reghdfe", "asym_twfe_fixest", "sym_bank_reghdfe", "sym_twfe_reghdfe"):
                if spec_key in pm["dss"]:
                    _compare_dss_result(tr_o, f"{name}.dss.{spec_key}", rust_parity["dss"][spec_key], pm["dss"][spec_key], args.tol)
        if "jmps" in pm and pm["jmps"] is not None:
            for grid_key in ("modified_duration", "duration_convexity", "exact_zero_coupon", "exact_par_coupon", "duration_convexity_haircut10_senior"):
                if grid_key in pm["jmps"].get("grids", {}):
                    _compare_jmps_grid(tr_o, f"{name}.jmps.{grid_key}", rust_parity["jmps"]["grids"][grid_key], pm["jmps"]["grids"][grid_key], args.tol)
            if "thresholds" in pm["jmps"]:
                _compare_jmps_thresholds(tr_o, f"{name}.jmps.thresholds", rust_parity["jmps"]["thresholds"], pm["jmps"]["thresholds"], args.tol)
        ob = ores.get("bench") or {}
        if "scale_dss" in ob and ob["scale_dss"] is not None:
            _compare_key_estimates_dss(tr_o, f"{name}.scale.dss", rust_bench_scale_dss["key_estimates"], ob["scale_dss"]["key_estimates"], args.tol)
        if "scale_jmps" in ob and ob["scale_jmps"] is not None:
            _compare_key_estimates_jmps(tr_o, f"{name}.scale.jmps", rust_bench_scale_jmps["key_estimates"], ob["scale_jmps"]["key_estimates"], args.tol)
        if rust_real is not None and ores.get("real_fdic") is not None:
            _compare_dss_result(tr_o, f"{name}.real.bank_fe", rust_real["dss_asymmetric_bank_fe"], ores["real_fdic"]["dss_asymmetric_bank_fe"], args.tol)
            _compare_dss_result(tr_o, f"{name}.real.twfe", rust_real["dss_asymmetric_twfe"], ores["real_fdic"]["dss_asymmetric_twfe"], args.tol)
        return tr_o

    tr_r = _compare_optional_oracle("r", REPO_ROOT / "benchmarks" / "r_results.json")
    tr_stata = _compare_optional_oracle("stata", REPO_ROOT / "benchmarks" / "stata_results.json")

    all_passed = (
        tr_dss["n_failed"] == 0
        and tr_jmps["n_failed"] == 0
        and tr_scale["n_failed"] == 0
        and tr_real["n_failed"] == 0
        and (tr_r is None or tr_r["n_failed"] == 0)
        and (tr_stata is None or tr_stata["n_failed"] == 0)
    )

    parity_block: dict[str, Any] = {
        "dss_5000": tr_dss,
        "jmps_500": tr_jmps,
        "scale_check": tr_scale,
        "real_fdic": tr_real,
    }
    if tr_r is not None:
        parity_block["r_oracle"] = tr_r
    if tr_stata is not None:
        parity_block["stata_oracle"] = tr_stata

    summary = {
        "passed": all_passed,
        "tolerance": args.tol,
        "rust_bin": str(rust_bin),
        "threads": rust_bench_scale_dss["threads"],
        "python_peak_rss_mb": round(float(py_res["peak_rss_mb"]), 2),
        "parity": parity_block,
        "timings": {
            "parity_dss_5000": _speedup_block(rust_bench_parity_dss, py_res["bench"]["parity_dss"]),
            "scale_dss_180000": _speedup_block(rust_bench_scale_dss, py_res["bench"]["scale_dss"]),
            "parity_jmps_500": _speedup_block(rust_bench_parity_jmps, py_res["bench"]["parity_jmps"]),
            "scale_jmps_4500": _speedup_block(rust_bench_scale_jmps, py_res["bench"]["scale_jmps"]),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
