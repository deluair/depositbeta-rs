#!/usr/bin/env python3
"""Independent vectorized Python reference & benchmark oracle for depositbeta-rs.

Implements:
  1. Drechsler, Savov & Schnabl (2017/2021) deposit-channel pass-through estimator:
     - Iterative singleton pruning (Correia 2015) via vectorized np.bincount
     - Exact bipartite connected components via scipy.sparse.csgraph.connected_components
     - Exact TWFE absorption via Schur complement (when G_T <= 500) or vectorized AP
     - OLS / WLS via statsmodels.api.OLS / WLS
     - Two-way bank + quarter cluster SEs via sparse score aggregation, reghdfe & fixest
       DOF/small-sample multipliers, np.linalg.eigh PSD projection, scipy.stats t/F/chi2
  2. Jiang, Matvos, Piskorski & Seru (2023) MTM loss & uninsured-deposit run solvency:
     - Fully vectorized NumPy pricing kernels (modified duration, duration+convexity with
       monotone clamp, exact zero-coupon, exact semiannual par-coupon)
     - 2D rate-shock x run-fraction grid simulator (with optional fire-sale haircut & senior wholesale)
     - Vectorized safeguarded bisection root-finder for per-bank critical rate-shock thresholds
  3. Real FDIC Call Reports + Summary of Deposits HHI + US Treasury yield curve builder
     matching build_panel_from_fdic for end-to-end empirical parity verification.

Records wall-clock timing (load_ms, compute_ms, median_ms) and peak RSS (MB) into
benchmarks/python_results.json.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_OUT_JSON = Path(__file__).resolve().parent / "python_results.json"


def _peak_rss_mb() -> float:
    """Returns process peak RSS in MiB (Linux ru_maxrss is in KiB; macOS is bytes)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def _prune_singletons(
    bank_idx: np.ndarray,
    time_idx: np.ndarray,
    fe_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Iteratively removes singleton bank/quarter observations (Correia 2015)."""
    n_raw = len(bank_idx)
    active = np.ones(n_raw, dtype=bool)
    check_bank = fe_mode in ("bank", "twfe")
    check_time = fe_mode in ("time", "twfe")
    n_b_raw = int(bank_idx.max()) + 1
    n_t_raw = int(time_idx.max()) + 1

    if check_bank or check_time:
        while True:
            drop_mask = np.zeros(n_raw, dtype=bool)
            if check_bank:
                bc = np.bincount(bank_idx[active], minlength=n_b_raw)
                drop_mask |= active & (bc[bank_idx] < 2)
            if check_time:
                tc = np.bincount(time_idx[active], minlength=n_t_raw)
                drop_mask |= active & (tc[time_idx] < 2)
            if not np.any(drop_mask):
                break
            active &= ~drop_mask

    kept = np.flatnonzero(active)
    dropped = n_raw - len(kept)
    if len(kept) == 0:
        raise ValueError("All observations dropped as singletons")

    _, b_dense = np.unique(bank_idx[kept], return_inverse=True)
    _, t_dense = np.unique(time_idx[kept], return_inverse=True)
    return kept, b_dense.astype(np.int64), t_dense.astype(np.int64), dropped


def _connected_components_count(b_idx: np.ndarray, t_idx: np.ndarray, g_i: int, g_t: int) -> int:
    """Computes exact bipartite connected components via SciPy csgraph."""
    n = len(b_idx)
    rows = np.concatenate([b_idx, g_i + t_idx])
    cols = np.concatenate([g_i + t_idx, b_idx])
    data = np.ones(2 * n, dtype=np.int8)
    adj = sparse.csr_matrix((data, (rows, cols)), shape=(g_i + g_t, g_i + g_t))
    n_comp, _ = connected_components(csgraph=adj, directed=False)
    return int(n_comp)


def _demean_columns(
    cols: np.ndarray,
    b_idx: np.ndarray,
    t_idx: np.ndarray,
    g_i: int,
    g_t: int,
    fe_mode: str,
    weights: np.ndarray | None = None,
    tol: float = 1e-13,
    max_iter: int = 2000,
) -> tuple[np.ndarray, int, float]:
    """Absorbs fixed effects on column matrix (N, M) using exact Schur complement or AP."""
    n, m = cols.shape
    w = None if weights is None else weights.astype(np.float64, copy=False)

    if fe_mode == "pooled":
        if w is None:
            out = cols - cols.mean(axis=0, keepdims=True)
        else:
            wm = (w[:, None] * cols).sum(axis=0, keepdims=True) / w.sum()
            out = cols - wm
        res = float(np.max(np.abs(out.mean(axis=0)))) if w is None else float(
            np.max(np.abs((w[:, None] * out).sum(axis=0) / w.sum()))
        )
        return out, 1, res

    if fe_mode == "bank":
        out = cols.copy()
        denom = np.bincount(b_idx, weights=w, minlength=g_i)
        inv_d = np.where(denom > 0.0, 1.0 / denom, 0.0)
        max_r = 0.0
        for j in range(m):
            v = out[:, j]
            wv = v if w is None else w * v
            bmean = np.bincount(b_idx, weights=wv, minlength=g_i) * inv_d
            v -= bmean[b_idx]
            wv2 = v if w is None else w * v
            r = float(np.max(np.abs(np.bincount(b_idx, weights=wv2, minlength=g_i) * inv_d)))
            max_r = max(max_r, r)
        return out, 1, max_r

    if fe_mode == "time":
        out = cols.copy()
        denom = np.bincount(t_idx, weights=w, minlength=g_t)
        inv_d = np.where(denom > 0.0, 1.0 / denom, 0.0)
        max_r = 0.0
        for j in range(m):
            v = out[:, j]
            wv = v if w is None else w * v
            tmean = np.bincount(t_idx, weights=wv, minlength=g_t) * inv_d
            v -= tmean[t_idx]
            wv2 = v if w is None else w * v
            r = float(np.max(np.abs(np.bincount(t_idx, weights=wv2, minlength=g_t) * inv_d)))
            max_r = max(max_r, r)
        return out, 1, max_r

    # Bank + Time TWFE: exact sparse Schur complement when G_T <= 500 (independent of Rust CG/AP).
    b_denom = np.bincount(b_idx, weights=w, minlength=g_i)
    t_denom = np.bincount(t_idx, weights=w, minlength=g_t)
    inv_b = np.where(b_denom > 0.0, 1.0 / b_denom, 0.0)
    inv_t = np.where(t_denom > 0.0, 1.0 / t_denom, 0.0)

    if g_t <= 500:
        w_vals = np.ones(n, dtype=np.float64) if w is None else w
        # Build sparse bank-by-time weighted incidence matrix W_BT (G_I x G_T).
        w_bt = sparse.csr_matrix((w_vals, (b_idx, t_idx)), shape=(g_i, g_t))
        # Exact Schur complement matrix S = D_T' W D_T - (D_T' W D_I) (D_I' W D_I)^-1 (D_I' W D_T).
        s_mat = np.diag(t_denom) - (w_bt.T @ (w_bt.multiply(inv_b[:, None]))).toarray()
        s_mat = 0.5 * (s_mat + s_mat.T)

        # Solve S @ lambda = D_T' W M_I cols using SVD/lstsq (handles disconnected components).
        b_means = np.empty((g_i, m), dtype=np.float64)
        for j in range(m):
            wv = cols[:, j] if w is None else w * cols[:, j]
            b_means[:, j] = np.bincount(b_idx, weights=wv, minlength=g_i) * inv_b
        m_i_cols = cols - b_means[b_idx]

        rhs = np.empty((g_t, m), dtype=np.float64)
        for j in range(m):
            wv = m_i_cols[:, j] if w is None else w * m_i_cols[:, j]
            rhs[:, j] = np.bincount(t_idx, weights=wv, minlength=g_t)

        lam, _, _, _ = np.linalg.lstsq(s_mat, rhs, rcond=1e-13)
        out = m_i_cols - lam[t_idx]
        # One exact bank-mean polish pass removes any residual floating-point drift.
        max_r = 0.0
        max_rel_r = 0.0
        for j in range(m):
            v = out[:, j]
            col_scale = float(np.max(np.abs(cols[:, j])))
            wv = v if w is None else w * v
            bm = np.bincount(b_idx, weights=wv, minlength=g_i) * inv_b
            v -= bm[b_idx]
            wv2 = v if w is None else w * v
            rb = float(np.max(np.abs(np.bincount(b_idx, weights=wv2, minlength=g_i) * inv_b)))
            rt = float(np.max(np.abs(np.bincount(t_idx, weights=wv2, minlength=g_t) * inv_t)))
            rj = max(rb, rt)
            max_r = max(max_r, rj)
            if col_scale > 0.0:
                max_rel_r = max(max_rel_r, rj / col_scale)
        if max_rel_r <= tol:
            return out, 1, max_r

    # General fallback: vectorized Gauss-Seidel alternating projections (M_T M_I).
    out = cols.copy()
    max_iters = 0
    max_r = 0.0
    for j in range(m):
        v = out[:, j]
        scale = float(np.max(np.abs(v)))
        if scale == 0.0:
            continue
        iters = 0
        res = 0.0
        for it in range(1, max_iter + 1):
            iters = it
            wv = v if w is None else w * v
            bm = np.bincount(b_idx, weights=wv, minlength=g_i) * inv_b
            v -= bm[b_idx]
            wv = v if w is None else w * v
            tm = np.bincount(t_idx, weights=wv, minlength=g_t) * inv_t
            v -= tm[t_idx]
            wv = v if w is None else w * v
            rb = float(np.max(np.abs(np.bincount(b_idx, weights=wv, minlength=g_i) * inv_b)))
            rt = float(np.max(np.abs(np.bincount(t_idx, weights=wv, minlength=g_t) * inv_t)))
            res = max(rb, rt)
            if res <= tol * scale:
                break
        max_iters = max(max_iters, iters)
        max_r = max(max_r, res)
    return out, max_iters, max_r


def _wald_test(
    label: str,
    beta: np.ndarray,
    vcov: np.ndarray,
    r_mat: np.ndarray,
    q_vec: np.ndarray,
    denom_df: float,
) -> dict[str, Any] | None:
    """Computes linear Wald test H0: R beta = q with exact F and asymptotic chi2 p-values."""
    m = r_mat.shape[0]
    diff = r_mat @ beta - q_vec
    rvr = r_mat @ vcov @ r_mat.T
    rvr = 0.5 * (rvr + rvr.T)
    try:
        sol = np.linalg.solve(rvr, diff)
    except np.linalg.LinAlgError:
        return None
    w_stat = float(diff @ sol)
    if not np.isfinite(w_stat) or w_stat < 0.0:
        return None
    f_stat = w_stat / float(m)
    p_f = float(stats.f.sf(f_stat, dfn=m, dfd=denom_df))
    p_chi2 = float(stats.chi2.sf(w_stat, df=m))
    contrast_val = float(diff[0]) if m == 1 else None
    contrast_se = float(np.sqrt(max(float(rvr[0, 0]), 0.0))) if m == 1 else None
    return {
        "label": label,
        "num_restrictions": m,
        "denom_df": float(denom_df),
        "contrast_value": contrast_val,
        "contrast_se": contrast_se,
        "wald_chi2": w_stat,
        "f_stat": f_stat,
        "p_value_f": p_f,
        "p_value_chi2": p_chi2,
    }


def _linear_contrast_se(c: np.ndarray, beta: np.ndarray, vcov: np.ndarray) -> tuple[float, float]:
    est = float(c @ beta)
    var = max(0.0, float(c @ (vcov @ c)))
    return est, float(np.sqrt(var))


def estimate_dss_python(
    df: pd.DataFrame,
    spec: str,
    vcov_convention: str = "reghdfe",
    num_lags: int = 0,
    include_hhi_main: bool = True,
    weighted: bool = False,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Independent DSS (2017/2021) estimator matching depositbeta-core conventions."""
    fe_mode = "bank" if spec in ("sym-bank", "asym-bank") else "twfe"

    bank_raw = df["bank_id"].to_numpy(dtype=np.int64)
    qtr_raw = df["quarter_id"].to_numpy(dtype=np.int64)
    _, bank_codes = np.unique(bank_raw, return_inverse=True)
    _, qtr_codes = np.unique(qtr_raw, return_inverse=True)

    kept, b_idx, t_idx, dropped = _prune_singletons(bank_codes, qtr_codes, fe_mode)
    n_kept = len(kept)
    g_i = int(b_idx.max()) + 1
    g_t = int(t_idx.max()) + 1
    n_comp = _connected_components_count(b_idx, t_idx, g_i, g_t)
    k_fe = g_i if fe_mode == "bank" else (g_i + g_t - n_comp)

    y_kept = df["outcome"].to_numpy(dtype=np.float64)[kept]
    hhi_kept = df["bank_hhi"].to_numpy(dtype=np.float64)[kept]
    w_kept = df["weight"].to_numpy(dtype=np.float64)[kept] if (weighted and "weight" in df.columns) else None

    def rate_at(lag: int) -> np.ndarray:
        col = "delta_rate" if lag == 0 else f"delta_rate_lag{lag}"
        return df[col].to_numpy(dtype=np.float64)[kept]

    col_names: list[str] = []
    cols_list: list[np.ndarray] = []
    sym_base_cols: list[int] = []
    sym_hhi_cols: list[int] = []
    hike_base_cols: list[int] = []
    cut_base_cols: list[int] = []
    hike_hhi_cols: list[int] = []
    cut_hhi_cols: list[int] = []

    if spec == "sym-bank":
        for lag in range(num_lags + 1):
            sym_base_cols.append(len(col_names))
            col_names.append(f"delta_r_lag{lag}")
            cols_list.append(rate_at(lag))
        for lag in range(num_lags + 1):
            sym_hhi_cols.append(len(col_names))
            col_names.append(f"delta_r_x_hhi_lag{lag}")
            cols_list.append(rate_at(lag) * hhi_kept)
    elif spec in ("asym-bank", "asym-twfe-bank"):
        for lag in range(num_lags + 1):
            hike_base_cols.append(len(col_names))
            col_names.append(f"delta_r_hike_lag{lag}")
            cols_list.append(np.maximum(rate_at(lag), 0.0))
        for lag in range(num_lags + 1):
            cut_base_cols.append(len(col_names))
            col_names.append(f"delta_r_cut_lag{lag}")
            cols_list.append(np.minimum(rate_at(lag), 0.0))
        for lag in range(num_lags + 1):
            hike_hhi_cols.append(len(col_names))
            col_names.append(f"delta_r_hike_x_hhi_lag{lag}")
            cols_list.append(np.maximum(rate_at(lag), 0.0) * hhi_kept)
        for lag in range(num_lags + 1):
            cut_hhi_cols.append(len(col_names))
            col_names.append(f"delta_r_cut_x_hhi_lag{lag}")
            cols_list.append(np.minimum(rate_at(lag), 0.0) * hhi_kept)
    elif spec == "sym-twfe":
        for lag in range(num_lags + 1):
            sym_hhi_cols.append(len(col_names))
            col_names.append(f"delta_r_x_hhi_lag{lag}")
            cols_list.append(rate_at(lag) * hhi_kept)
    elif spec == "asym-twfe":
        for lag in range(num_lags + 1):
            hike_hhi_cols.append(len(col_names))
            col_names.append(f"delta_r_hike_x_hhi_lag{lag}")
            cols_list.append(np.maximum(rate_at(lag), 0.0) * hhi_kept)
        for lag in range(num_lags + 1):
            cut_hhi_cols.append(len(col_names))
            col_names.append(f"delta_r_cut_x_hhi_lag{lag}")
            cols_list.append(np.minimum(rate_at(lag), 0.0) * hhi_kept)
    else:
        raise ValueError(f"Unsupported spec: {spec}")

    hhi_main_raw: int | None = None
    if include_hhi_main:
        hhi_main_raw = len(col_names)
        col_names.append("bank_hhi")
        cols_list.append(hhi_kept)

    ctrl_cols = [c for c in df.columns if c.startswith("ctrl_")]
    for c in ctrl_cols:
        col_names.append(c[len("ctrl_"):])
        cols_list.append(df[c].to_numpy(dtype=np.float64)[kept])

    raw_mat = np.column_stack([y_kept] + cols_list)
    proj_mat, max_iters, max_orth_res = _demean_columns(
        raw_mat, b_idx, t_idx, g_i, g_t, fe_mode, weights=w_kept
    )
    y_tilde = proj_mat[:, 0]
    x_tilde_all = proj_mat[:, 1:]

    # Collinearity check identical to Rust (||x_tilde||_W / ||x||_W <= 1e-10).
    x_raw = raw_mat[:, 1:]
    if w_kept is None:
        raw_norms = np.linalg.norm(x_raw, axis=0)
        tilde_norms = np.linalg.norm(x_tilde_all, axis=0)
    else:
        sw = np.sqrt(w_kept)[:, None]
        raw_norms = np.linalg.norm(sw * x_raw, axis=0)
        tilde_norms = np.linalg.norm(sw * x_tilde_all, axis=0)
    collinear = [j for j in range(x_raw.shape[1]) if raw_norms[j] == 0.0 or (tilde_norms[j] / raw_norms[j]) <= 1e-10]

    drop_hhi = hhi_main_raw is not None and hhi_main_raw in collinear
    if any(j != hhi_main_raw for j in collinear):
        raise ValueError(f"Unexpected collinear columns: {collinear}")

    kept_map: dict[int, int] = {}
    active_cols: list[int] = []
    active_names: list[str] = []
    for j, cname in enumerate(col_names):
        if drop_hhi and j == hhi_main_raw:
            continue
        kept_map[j] = len(active_names)
        active_cols.append(j)
        active_names.append(cname)

    remap = lambda idxs: [kept_map[i] for i in idxs if i in kept_map]
    sym_base_cols = remap(sym_base_cols)
    sym_hhi_cols = remap(sym_hhi_cols)
    hike_base_cols = remap(hike_base_cols)
    cut_base_cols = remap(cut_base_cols)
    hike_hhi_cols = remap(hike_hhi_cols)
    cut_hhi_cols = remap(cut_hhi_cols)

    x_tilde = x_tilde_all[:, active_cols]
    k = x_tilde.shape[1]

    # Solve OLS / WLS via statsmodels.api (completely independent of Rust's Householder QR).
    if w_kept is None:
        fit = sm.OLS(y_tilde, x_tilde).fit()
        residuals = y_tilde - x_tilde @ fit.params
        scores = x_tilde * residuals[:, None]
    else:
        fit = sm.WLS(y_tilde, x_tilde, weights=w_kept).fit()
        residuals = y_tilde - x_tilde @ fit.params
        scores = x_tilde * (w_kept * residuals)[:, None]

    beta = np.asarray(fit.params, dtype=np.float64)
    bread = np.asarray(fit.normalized_cov_params, dtype=np.float64)
    bread = 0.5 * (bread + bread.T)

    # Intersection clusters (bank, quarter).
    cell_keys = b_idx * g_t + t_idx
    _, it_idx = np.unique(cell_keys, return_inverse=True)
    g_it = int(it_idx.max()) + 1
    it_one_to_one = (g_it == n_kept)

    # Two-way cluster meat matrices using vectorized sparse group summation.
    g_bank = sparse.csr_matrix((np.ones(n_kept), (np.arange(n_kept), b_idx)), shape=(n_kept, g_i))
    g_time = sparse.csr_matrix((np.ones(n_kept), (np.arange(n_kept), t_idx)), shape=(n_kept, g_t))
    u_bank = g_bank.T @ scores
    u_time = g_time.T @ scores
    meat_i = u_bank.T @ u_bank
    meat_t = u_time.T @ u_time
    if it_one_to_one:
        meat_it = scores.T @ scores
    else:
        g_it_mat = sparse.csr_matrix((np.ones(n_kept), (np.arange(n_kept), it_idx)), shape=(n_kept, g_it))
        u_it = g_it_mat.T @ scores
        meat_it = u_it.T @ u_it

    # Finite-sample adjustments matching reghdfe vs fixest defaults (k_unnested = 0 for BankOnly/TWFE under 2-way cluster).
    k_unnested = 0
    if vcov_convention == "reghdfe":
        dof_mult = float(n_kept - 1) / float(n_kept - k - k_unnested)
        c_i = float(g_i) / float(g_i - 1)
        c_t = float(g_t) / float(g_t - 1)
        c_it = float(g_it) / float(g_it - 1)
    elif vcov_convention == "fixest":
        dof_mult = float(n_kept - 1) / float(n_kept - k - k_unnested)
        g_min = float(min(g_i, g_t))
        c_i = c_t = c_it = g_min / (g_min - 1.0)
    elif vcov_convention == "asymptotic":
        dof_mult = 1.0
        c_i = c_t = c_it = 1.0
    else:
        raise ValueError(f"Unsupported vcov_convention: {vcov_convention}")

    meat = c_i * meat_i + c_t * meat_t - c_it * meat_it
    raw_vcov = dof_mult * (bread @ meat @ bread)
    raw_vcov = 0.5 * (raw_vcov + raw_vcov.T)

    # Cameron-Gelbach-Miller PSD spectral truncation via NumPy eigh.
    evals, evecs = np.linalg.eigh(raw_vcov)
    min_eval_raw = float(evals.min())
    psd_projected = min_eval_raw < 0.0
    if psd_projected:
        clamped = np.maximum(evals, 0.0)
        vcov = (evecs * clamped) @ evecs.T
        vcov = 0.5 * (vcov + vcov.T)
    else:
        vcov = raw_vcov

    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    inf_df = float(min(g_i, g_t) - 1)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=inf_df))

    coefficients = []
    for j, name in enumerate(active_names):
        est = float(beta[j])
        s = float(se[j])
        t_val = est / s if s > 0.0 else 0.0
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=inf_df)) if s > 0.0 else 1.0
        hw = t_crit * s
        coefficients.append({
            "name": name,
            "estimate": est,
            "std_error": s,
            "t_stat": t_val,
            "p_value": p_val,
            "ci_lower": est - hw,
            "ci_upper": est + hw,
        })

    # Goodness of fit.
    if w_kept is None:
        y_mean = float(y_kept.mean())
        tss_full = float(np.sum((y_kept - y_mean) ** 2))
        tss_within = float(np.sum(y_tilde ** 2))
        rss = float(np.sum(residuals ** 2))
    else:
        y_mean = float(np.dot(w_kept, y_kept) / np.sum(w_kept))
        tss_full = float(np.sum(w_kept * (y_kept - y_mean) ** 2))
        tss_within = float(np.sum(w_kept * (y_tilde ** 2)))
        rss = float(np.sum(w_kept * (residuals ** 2)))

    r2_full = 1.0 - rss / tss_full if tss_full > 0.0 else 0.0
    r2_within = 1.0 - rss / tss_within if tss_within > 0.0 else 0.0
    if tss_within > 0.0 and n_kept > k + k_fe and n_kept > k_fe:
        adj_r2_within = 1.0 - (rss / float(n_kept - k - k_fe)) / (tss_within / float(n_kept - k_fe))
    else:
        adj_r2_within = r2_within

    # Wald symmetry tests.
    baseline_sym = None
    if hike_base_cols and cut_base_cols:
        r_row = np.zeros((1, k), dtype=np.float64)
        r_row[0, hike_base_cols] = 1.0
        r_row[0, cut_base_cols] = -1.0
        baseline_sym = _wald_test("H0: sum(beta_hike) = sum(beta_cut)", beta, vcov, r_row, np.zeros(1), inf_df)

    joint_lag_sym = None
    if hike_base_cols and len(hike_base_cols) == len(cut_base_cols):
        m_r = len(hike_base_cols)
        r_mat = np.zeros((m_r, k), dtype=np.float64)
        for ri, (ch, cc) in enumerate(zip(hike_base_cols, cut_base_cols)):
            r_mat[ri, ch] = 1.0
            r_mat[ri, cc] = -1.0
        joint_lag_sym = _wald_test("H0: beta_hike_l = beta_cut_l for all l", beta, vcov, r_mat, np.zeros(m_r), inf_df)

    hhi_sym = None
    if hike_hhi_cols and cut_hhi_cols:
        r_row = np.zeros((1, k), dtype=np.float64)
        r_row[0, hike_hhi_cols] = 1.0
        r_row[0, cut_hhi_cols] = -1.0
        hhi_sym = _wald_test("H0: sum(gamma_hike) = sum(gamma_cut)", beta, vcov, r_row, np.zeros(1), inf_df)

    # Pass-through summary at HHI p25, mean, p75.
    pt_summary = []
    has_sym = bool(sym_base_cols)
    has_asym = bool(hike_base_cols and cut_base_cols)
    if has_sym or has_asym:
        hhi_levels = [
            float(np.quantile(hhi_kept, 0.25, method="linear")),
            float(np.mean(hhi_kept)),
            float(np.quantile(hhi_kept, 0.75, method="linear")),
        ]
        for h in hhi_levels:
            if has_sym:
                c = np.zeros(k, dtype=np.float64)
                c[sym_base_cols] = 1.0
                c[sym_hhi_cols] = h
                bh, seh = _linear_contrast_se(c, beta, vcov)
                pt_summary.append({
                    "hhi_level": h,
                    "hike_beta": bh,
                    "hike_se": seh,
                    "cut_beta": None,
                    "cut_se": None,
                    "asymmetry_wedge": None,
                    "asymmetry_se": None,
                })
            else:
                ch = np.zeros(k, dtype=np.float64)
                ch[hike_base_cols] = 1.0
                ch[hike_hhi_cols] = h
                cc = np.zeros(k, dtype=np.float64)
                cc[cut_base_cols] = 1.0
                cc[cut_hhi_cols] = h
                cd = ch - cc
                bh, seh = _linear_contrast_se(ch, beta, vcov)
                bc, sec = _linear_contrast_se(cc, beta, vcov)
                bd, sed = _linear_contrast_se(cd, beta, vcov)
                pt_summary.append({
                    "hhi_level": h,
                    "hike_beta": bh,
                    "hike_se": seh,
                    "cut_beta": bc,
                    "cut_se": sec,
                    "asymmetry_wedge": bd,
                    "asymmetry_se": sed,
                })

    return {
        "spec": spec,
        "n_obs": n_kept,
        "dropped_singletons": dropped,
        "n_banks": g_i,
        "n_quarters": g_t,
        "connected_components": n_comp,
        "absorbed_fe_dof": k_fe,
        "r2_full": r2_full,
        "r2_within": r2_within,
        "adj_r2_within": adj_r2_within,
        "rss": rss,
        "coefficients": coefficients,
        "vcov": {
            "n_bank_clusters": g_i,
            "n_time_clusters": g_t,
            "n_intersection_clusters": g_it,
            "inference_df": inf_df,
            "dof_multiplier": dof_mult,
            "min_eigenvalue_raw": min_eval_raw,
            "psd_projected": psd_projected,
            "matrix": vcov.tolist(),
        },
        "projection": {
            "max_iterations_used": max_iters,
            "max_orthogonality_residual": max_orth_res,
        },
        "wald_tests": {
            "baseline_symmetry": baseline_sym,
            "joint_lag_symmetry": joint_lag_sym,
            "hhi_symmetry": hhi_sym,
        },
        "pass_through_summary": pt_summary,
    }


def _jmps_bucket_loss_vec(
    book: np.ndarray,
    dur: np.ndarray,
    conv: np.ndarray,
    mat: np.ndarray,
    y0: np.ndarray,
    dr: float | np.ndarray,
    pricing_model: str,
    enforce_monotone_convexity: bool = True,
) -> np.ndarray:
    """Vectorized bucket MTM loss computation matching depositbeta-core::jmps exactly."""
    if pricing_model == "modified_duration":
        u = np.minimum(1.0, dur * dr)
        return book * u
    if pricing_model == "duration_convexity":
        if enforce_monotone_convexity:
            dr_eff = np.where((conv > 0.0) & (dr > 0.0), np.minimum(dr, np.divide(dur, conv, out=np.full_like(dur, np.inf), where=conv > 0.0)), dr)
        else:
            dr_eff = dr
        u = np.minimum(1.0, dur * dr_eff - 0.5 * conv * dr_eff * dr_eff)
        return book * u
    if pricing_model == "exact_zero_coupon":
        denom = 1.0 + y0 + dr
        p = np.where(mat > 0.0, ((1.0 + y0) / denom) ** mat, 1.0)
        return book * (1.0 - p)
    if pricing_model == "exact_par_coupon":
        n_per = 2.0 * mat
        y = y0 + dr
        z = 1.0 + 0.5 * y
        safe_y = np.where(np.abs(y) > 1e-10, y, 1.0)
        z_neg_n = z ** (-n_per)
        p_gen = (y0 / safe_y) * (1.0 - z_neg_n) + z_neg_n
        p_zero = 1.0 + 0.5 * n_per * y0
        p = np.where(mat > 0.0, np.where(np.abs(y) <= 1e-10, p_zero, p_gen), 1.0)
        return book * (1.0 - p)
    raise ValueError(f"Unsupported pricing model: {pricing_model}")


def _extract_jmps_arrays(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Maps flat JMPS CSV into exact 4-bucket arrays matching load_jmps_banks_csv."""
    htm_b = df["htm_book"].to_numpy(dtype=np.float64)
    htm_d = df["htm_dur"].to_numpy(dtype=np.float64)
    htm_c = df["htm_conv"].to_numpy(dtype=np.float64)
    afs_b = df["afs_book"].to_numpy(dtype=np.float64)
    afs_d = df["afs_dur"].to_numpy(dtype=np.float64)
    afs_c = df["afs_conv"].to_numpy(dtype=np.float64)
    ln_b = df["loan_book"].to_numpy(dtype=np.float64)
    ln_d = df["loan_dur"].to_numpy(dtype=np.float64)
    ln_c = df["loan_conv"].to_numpy(dtype=np.float64)
    oth_b = df["other_book"].to_numpy(dtype=np.float64) if "other_book" in df.columns else np.zeros(len(df))
    cash = df["cash_and_reserves"].to_numpy(dtype=np.float64)
    ins = df["insured_deposits"].to_numpy(dtype=np.float64)
    unins = df["uninsured_deposits"].to_numpy(dtype=np.float64)
    sec_w = df["secured_wholesale"].to_numpy(dtype=np.float64)
    eq = df["book_equity"].to_numpy(dtype=np.float64)
    opt_out = df["aoci_opt_out"].to_numpy(dtype=np.int64) != 0 if "aoci_opt_out" in df.columns else np.ones(len(df), dtype=bool)
    bank_id = df["bank_id"].to_numpy(dtype=np.int64)

    book_assets = cash + htm_b + afs_b + ln_b + oth_b
    return {
        "bank_id": bank_id,
        "cash": cash,
        "ins": ins,
        "unins": unins,
        "sec_w": sec_w,
        "eq": eq,
        "opt_out": opt_out,
        "book_assets": book_assets,
        "htm_b": htm_b,
        "htm_d": htm_d,
        "htm_c": htm_c,
        "htm_m": np.maximum(htm_d * 1.15, 0.0),
        "htm_y": np.full_like(htm_b, 0.02),
        "afs_b": afs_b,
        "afs_d": afs_d,
        "afs_c": afs_c,
        "afs_m": np.maximum(afs_d * 1.15, 0.0),
        "afs_y": np.full_like(afs_b, 0.02),
        "ln_b": ln_b,
        "ln_d": ln_d,
        "ln_c": ln_c,
        "ln_m": np.maximum(ln_d * 1.20, 0.0),
        "ln_y": np.full_like(ln_b, 0.038),
    }


def simulate_jmps_grid_python(
    arr: dict[str, np.ndarray],
    shocks: list[float],
    runs: list[float],
    pricing_model: str = "duration_convexity",
    fire_sale_haircut: float = 0.0,
    senior_secured_wholesale: bool = False,
) -> list[dict[str, Any]]:
    """Vectorized JMPS (2023) 2D rate-shock x run-fraction grid simulator."""
    n_banks = len(arr["bank_id"])
    book_assets = arr["book_assets"]
    total_book_assets = float(np.sum(book_assets))
    fire_ratio = fire_sale_haircut / (1.0 - fire_sale_haircut) if fire_sale_haircut > 0.0 else 0.0
    senior = arr["sec_w"] if senior_secured_wholesale else 0.0

    cells = []
    for dr in shocks:
        htm_loss = _jmps_bucket_loss_vec(arr["htm_b"], arr["htm_d"], arr["htm_c"], arr["htm_m"], arr["htm_y"], dr, pricing_model)
        afs_loss = _jmps_bucket_loss_vec(arr["afs_b"], arr["afs_d"], arr["afs_c"], arr["afs_m"], arr["afs_y"], dr, pricing_model)
        ln_loss = _jmps_bucket_loss_vec(arr["ln_b"], arr["ln_d"], arr["ln_c"], arr["ln_m"], arr["ln_y"], dr, pricing_model)
        tot_loss = htm_loss + afs_loss + ln_loss
        unrec_loss = np.where(arr["opt_out"], tot_loss, htm_loss + ln_loss)
        mtm_assets = np.maximum(0.0, book_assets - tot_loss)
        mtm_eq = arr["eq"] - tot_loss
        mtm_insolv = mtm_eq < 0.0

        sum_tot_loss = float(np.sum(tot_loss))
        sum_htm_loss = float(np.sum(htm_loss))
        sum_afs_loss = float(np.sum(afs_loss))
        sum_ln_loss = float(np.sum(ln_loss))
        sum_unrec_loss = float(np.sum(unrec_loss))
        n_mtm_insolv = int(np.sum(mtm_insolv))
        mtm_share = float(np.sum(book_assets[mtm_insolv])) / total_book_assets if total_book_assets > 0.0 else 0.0
        sum_mtm_assets = float(np.sum(mtm_assets))
        sys_eq_ratio = float(np.sum(mtm_eq)) / sum_mtm_assets if sum_mtm_assets > 0.0 else 0.0

        base_avail = mtm_assets - senior
        for s in runs:
            withdraw = s * arr["unins"]
            fs_loss = fire_ratio * np.maximum(withdraw - arr["cash"], 0.0)
            rem = base_avail - withdraw - fs_loss
            run_insolv = rem < arr["ins"]
            n_run_insolv = int(np.sum(run_insolv))
            run_share = float(np.sum(book_assets[run_insolv])) / total_book_assets if total_book_assets > 0.0 else 0.0
            shortfall = float(np.sum(arr["ins"][run_insolv] - rem[run_insolv]))
            unins_at_ins = float(np.sum(arr["unins"][run_insolv]))
            cells.append({
                "rate_shock_decimal": float(dr),
                "rate_shock_bps": float(dr * 10_000.0),
                "run_fraction": float(s),
                "n_banks": n_banks,
                "total_book_assets": total_book_assets,
                "total_mtm_loss": sum_tot_loss,
                "total_htm_loss": sum_htm_loss,
                "total_afs_loss": sum_afs_loss,
                "total_loan_loss": sum_ln_loss,
                "total_unrecognized_loss": sum_unrec_loss,
                "n_mtm_insolvent": n_mtm_insolv,
                "mtm_insolvent_asset_share": mtm_share,
                "n_run_insolvent": n_run_insolv,
                "run_insolvent_asset_share": run_share,
                "total_insured_shortfall": shortfall,
                "uninsured_deposits_at_insolvent_banks": unins_at_ins,
                "system_mtm_equity_ratio": sys_eq_ratio,
            })
    return cells


def _jmps_bucket_loss_and_deriv_vec(
    book: np.ndarray,
    dur: np.ndarray,
    conv: np.ndarray,
    mat: np.ndarray,
    y0: np.ndarray,
    dr: float | np.ndarray,
    pricing_model: str,
    enforce_monotone_convexity: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized bucket (MTM loss, d_loss/d_dr) matching depositbeta-core::jmps exactly."""
    if pricing_model == "modified_duration":
        u = dur * dr
        capped = u >= 1.0
        loss = book * np.where(capped, 1.0, u)
        d_loss = book * np.where(capped, 0.0, dur)
        return loss, d_loss
    if pricing_model == "duration_convexity":
        if enforce_monotone_convexity:
            crit = np.divide(dur, conv, out=np.full_like(dur, np.inf), where=conv > 0.0)
            clamped = (conv > 0.0) & (dr > 0.0) & (dr > crit)
            dr_eff = np.where(clamped, crit, dr)
        else:
            clamped = np.zeros_like(dur, dtype=bool)
            dr_eff = dr
        u = dur * dr_eff - 0.5 * conv * dr_eff * dr_eff
        capped = u >= 1.0
        loss = book * np.where(capped, 1.0, u)
        d_loss = book * np.where(capped | clamped, 0.0, dur - conv * dr_eff)
        return loss, d_loss
    if pricing_model == "exact_zero_coupon":
        denom = 1.0 + y0 + dr
        p = np.where(mat > 0.0, ((1.0 + y0) / denom) ** mat, 1.0)
        loss = book * (1.0 - p)
        d_loss = np.where(mat > 0.0, book * (mat / denom) * p, 0.0)
        return loss, d_loss
    if pricing_model == "exact_par_coupon":
        n_per = 2.0 * mat
        y = y0 + dr
        z = 1.0 + 0.5 * y
        safe_y = np.where(np.abs(y) > 1e-10, y, 1.0)
        z_neg_n = z ** (-n_per)
        one_minus_z_neg_n = 1.0 - z_neg_n
        p_gen = (y0 / safe_y) * one_minus_z_neg_n + z_neg_n
        p_zero = 1.0 + 0.5 * n_per * y0
        p = np.where(mat > 0.0, np.where(np.abs(y) <= 1e-10, p_zero, p_gen), 1.0)
        dp_gen = -(y0 / (safe_y * safe_y)) * one_minus_z_neg_n + 0.5 * n_per * (z_neg_n / z) * (y0 / safe_y - 1.0)
        d1 = -0.5 * n_per * (1.0 + 0.25 * (n_per + 1.0) * y0)
        d2 = 0.25 * n_per * (n_per + 1.0) * (1.0 + ((n_per + 2.0) / 6.0) * y0)
        dp_taylor = d1 + d2 * y
        dp_dy = np.where(
            mat > 0.0,
            np.where(np.abs(y) <= 1e-10, d1, np.where(np.abs(y) <= 1e-5, dp_taylor, dp_gen)),
            0.0,
        )
        return book * (1.0 - p), -book * dp_dy
    raise ValueError(f"Unsupported pricing model: {pricing_model}")


def compute_jmps_thresholds_python(
    arr: dict[str, np.ndarray],
    pricing_model: str = "duration_convexity",
    dr_max: float = 0.25,
    x_tol: float = 1e-12,
    max_iter: int = 200,
    sample_limit: int = 20,
) -> dict[str, Any]:
    """Vectorized active-set safeguarded Newton-Bisection solver for per-bank critical shocks.

    Matches depositbeta-core::jmps::solve_critical_shock algorithmically (analytical derivative
    with bracketed bisection fallback) and stopping tolerances (x_tol = 1e-12, f_tol = 1e-12 * max(A, 1)).
    """
    n = len(arr["bank_id"])

    def total_loss_and_deriv(dr: np.ndarray, idx: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if idx is None:
            l1, d1 = _jmps_bucket_loss_and_deriv_vec(arr["htm_b"], arr["htm_d"], arr["htm_c"], arr["htm_m"], arr["htm_y"], dr, pricing_model)
            l2, d2 = _jmps_bucket_loss_and_deriv_vec(arr["afs_b"], arr["afs_d"], arr["afs_c"], arr["afs_m"], arr["afs_y"], dr, pricing_model)
            l3, d3 = _jmps_bucket_loss_and_deriv_vec(arr["ln_b"], arr["ln_d"], arr["ln_c"], arr["ln_m"], arr["ln_y"], dr, pricing_model)
            return l1 + l2 + l3, d1 + d2 + d3
        l1, d1 = _jmps_bucket_loss_and_deriv_vec(arr["htm_b"][idx], arr["htm_d"][idx], arr["htm_c"][idx], arr["htm_m"][idx], arr["htm_y"][idx], dr, pricing_model)
        l2, d2 = _jmps_bucket_loss_and_deriv_vec(arr["afs_b"][idx], arr["afs_d"][idx], arr["afs_c"][idx], arr["afs_m"][idx], arr["afs_y"][idx], dr, pricing_model)
        l3, d3 = _jmps_bucket_loss_and_deriv_vec(arr["ln_b"][idx], arr["ln_d"][idx], arr["ln_c"][idx], arr["ln_m"][idx], arr["ln_y"][idx], dr, pricing_model)
        return l1 + l2 + l3, d1 + d2 + d3

    def solve_vec(kind: str, run_s: float = 0.0) -> np.ndarray:
        def eval_g_and_dg(dr_v: np.ndarray, idx: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
            loss, d_loss = total_loss_and_deriv(dr_v, idx)
            if kind == "mtm":
                eq = arr["eq"] if idx is None else arr["eq"][idx]
                return eq - loss, -d_loss
            ba = arr["book_assets"] if idx is None else arr["book_assets"][idx]
            unins = arr["unins"] if idx is None else arr["unins"][idx]
            ins = arr["ins"] if idx is None else arr["ins"][idx]
            raw_assets = ba - loss
            mtm_assets = np.maximum(0.0, raw_assets)
            d_mtm = np.where(raw_assets > 0.0, -d_loss, 0.0)
            return mtm_assets - run_s * unins - ins, d_mtm

        g0, _ = eval_g_and_dg(np.zeros(n))
        g_hi, _ = eval_g_and_dg(np.full(n, dr_max))
        out = np.full(n, np.nan, dtype=np.float64)
        out[g0 <= 0.0] = 0.0
        act = np.flatnonzero((g0 > 0.0) & (g_hi <= 0.0))
        if len(act) > 0:
            a = np.zeros(len(act), dtype=np.float64)
            b = np.full(len(act), dr_max, dtype=np.float64)
            x = 0.5 * (a + b)
            f_tol = x_tol * np.maximum(arr["book_assets"][act], 1.0)
            for _ in range(max_iter):
                gx, dgx = eval_g_and_dg(x, act)
                pos = gx > 0.0
                a = np.where(pos, x, a)
                b = np.where(~pos, x, b)
                width = b - a
                done = (gx == 0.0) | ((width <= x_tol) & (np.abs(gx) <= f_tol)) | (width <= 0.5 * x_tol)
                if np.any(done):
                    out[act[done]] = np.where((gx[done] == 0.0) | (np.abs(gx[done]) <= f_tol[done]), x[done], 0.5 * (a[done] + b[done]))
                    keep = ~done
                    if not np.any(keep):
                        break
                    act = act[keep]
                    a = a[keep]
                    b = b[keep]
                    x = x[keep]
                    gx = gx[keep]
                    dgx = dgx[keep]
                    f_tol = f_tol[keep]
                safe_dg = np.where(dgx < 0.0, dgx, -1.0)
                cand = x - gx / safe_dg
                use_newton = (dgx < 0.0) & np.isfinite(cand) & (cand > a) & (cand < b)
                x = np.where(use_newton, cand, 0.5 * (a + b))
            else:
                if len(act) > 0:
                    out[act] = 0.5 * (a + b)
        return out

    crit_mtm = solve_vec("mtm")
    crit_r50 = solve_vec("run", 0.50)
    crit_r100 = solve_vec("run", 1.00)

    def med_bps(v: np.ndarray) -> float | None:
        valid = v[np.isfinite(v)]
        if len(valid) == 0:
            return None
        return float(np.median(valid) * 10_000.0)

    def opt_f(v: float) -> float | None:
        return float(v) if np.isfinite(v) else None

    sample = [
        {
            "bank_id": int(arr["bank_id"][i]),
            "critical_shock_mtm_equity": opt_f(crit_mtm[i]),
            "critical_shock_run_50pct": opt_f(crit_r50[i]),
            "critical_shock_run_100pct": opt_f(crit_r100[i]),
        }
        for i in range(min(sample_limit, n))
    ]
    return {
        "n_banks": n,
        "n_mtm_breach_within_bound": int(np.sum(np.isfinite(crit_mtm))),
        "median_critical_shock_mtm_bps": med_bps(crit_mtm),
        "n_run50_breach_within_bound": int(np.sum(np.isfinite(crit_r50))),
        "median_critical_shock_run50_bps": med_bps(crit_r50),
        "n_run100_breach_within_bound": int(np.sum(np.isfinite(crit_r100))),
        "median_critical_shock_run100_bps": med_bps(crit_r100),
        "sample_banks": sample,
    }


def build_real_fdic_panel(real_dir: Path, tenor: str = "2Y") -> pd.DataFrame:
    """Rebuilds the real FDIC Call Report + SOD HHI + UST benchmark panel matching Rust."""
    cr = pd.read_csv(real_dir / "fdic_call_reports_real.csv")
    sod = pd.read_csv(real_dir / "fdic_sod_hhi_real.csv")
    ust = pd.read_csv(real_dir / "ust_yield_curve_real.csv")

    # 1. State HHI (deposit-weighted county HHI on [0, 1], fallback to state rows).
    sod_valid = sod.dropna(subset=["hhi"]).copy()
    sod_valid["hhi_unit"] = sod_valid["hhi"].astype(np.float64) / 10_000.0
    sod_valid["dep"] = sod_valid["total_deposits_thousands_usd"].astype(np.float64)
    sod_valid = sod_valid[sod_valid["dep"] > 0.0]

    county = sod_valid[sod_valid["geo_level"].str.lower() == "county"].copy()
    county["num"] = county["dep"] * county["hhi_unit"]
    grp = county.groupby(["state", "year"], as_index=False)[["num", "dep"]].sum()
    state_hhi_map: dict[str, dict[int, float]] = {}
    for row in grp.itertuples(index=False):
        state_hhi_map.setdefault(str(row.state), {})[int(row.year)] = float(np.clip(row.num / row.dep, 0.0, 1.0))

    state_rows = sod_valid[sod_valid["geo_level"].str.lower() == "state"]
    for row in state_rows.itertuples(index=False):
        d = state_hhi_map.setdefault(str(row.state), {})
        d.setdefault(int(row.year), float(row.hhi_unit))

    state_years_sorted = {st: sorted(yrs.keys()) for st, yrs in state_hhi_map.items()}

    def lookup_hhi(state: str, year: int) -> float | None:
        by_yr = state_hhi_map.get(state)
        if not by_yr:
            return None
        if (year - 1) in by_yr:
            return by_yr[year - 1]
        if year in by_yr:
            return by_yr[year]
        yrs = state_years_sorted[state]
        best = min(yrs, key=lambda y: (abs(y - year), y))
        return by_yr[best]

    # 2. Quarterly average UST benchmark rate & first differences.
    ust_t = ust[ust["tenor"].str.upper() == tenor.upper()].dropna(subset=["yield_pct"]).copy()
    ust_dt = pd.to_datetime(ust_t["date"])
    ust_t["qid"] = ust_dt.dt.year * 4 + (ust_dt.dt.quarter - 1)
    q_rates = ust_t.groupby("qid")["yield_pct"].mean() / 100.0
    rate_map = {int(k): float(v) for k, v in q_rates.items()}
    dr_map = {qid: rate_map[qid] - rate_map[qid - 1] for qid in rate_map if (qid - 1) in rate_map}

    # 3. YTD-to-quarterly interest expense de-accumulation per bank.
    cr_dt = pd.to_datetime(cr["report_date"])
    cr = cr.copy()
    cr["year"] = cr_dt.dt.year.astype(int)
    cr["quarter"] = cr_dt.dt.quarter.astype(int)
    cr["qid"] = cr["year"] * 4 + (cr["quarter"] - 1)
    cr = cr.sort_values(["idrssd", "qid"]).drop_duplicates(subset=["idrssd", "qid"], keep="first")

    rows = []
    for bank_id, g in cr.groupby("idrssd", sort=True):
        recs = list(g.itertuples(index=False))
        dep_rates = []
        for i, cur in enumerate(recs):
            ie = cur.interest_expense
            if pd.isna(ie) or not np.isfinite(ie):
                continue
            prev = recs[i - 1] if (i > 0 and recs[i - 1].qid == cur.qid - 1) else None
            if cur.quarter == 1:
                ie_q = float(ie)
            else:
                if prev is None or pd.isna(prev.interest_expense) or not np.isfinite(prev.interest_expense):
                    continue
                ie_q = float(ie) - float(prev.interest_expense)
            if (
                prev is not None
                and cur.total_deposits >= 0.0
                and prev.total_deposits >= 0.0
                and (cur.total_deposits + prev.total_deposits) > 0.0
            ):
                avg_dep = 0.5 * (float(cur.total_deposits) + float(prev.total_deposits))
            elif cur.total_deposits > 0.0:
                avg_dep = float(cur.total_deposits)
            else:
                continue
            r_dep = 4.0 * ie_q / avg_dep
            w_dep = float(prev.total_deposits) if (prev is not None and prev.total_deposits > 0.0) else float(cur.total_deposits)
            dep_rates.append((int(cur.qid), int(cur.year), str(cur.state).strip(), r_dep, w_dep))

        for i in range(1, len(dep_rates)):
            qid, year, state, r_cur, w_dep = dep_rates[i]
            prev_qid, _, _, r_prev, _ = dep_rates[i - 1]
            if prev_qid != qid - 1:
                continue
            if qid not in dr_map:
                continue
            hhi = lookup_hhi(state, year)
            if hhi is None:
                continue
            rows.append({
                "bank_id": int(bank_id),
                "quarter_id": qid,
                "outcome": r_cur - r_prev,
                "delta_rate": dr_map[qid],
                "bank_hhi": hhi,
                "weight": w_dep,
            })

    return pd.DataFrame(rows)


def _run_dss_parity_suite(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "asym_bank_reghdfe": estimate_dss_python(df, "asym-bank", "reghdfe"),
        "asym_bank_fixest": estimate_dss_python(df, "asym-bank", "fixest"),
        "asym_twfe_reghdfe": estimate_dss_python(df, "asym-twfe", "reghdfe"),
        "asym_twfe_fixest": estimate_dss_python(df, "asym-twfe", "fixest"),
        "sym_bank_reghdfe": estimate_dss_python(df, "sym-bank", "reghdfe"),
        "sym_twfe_reghdfe": estimate_dss_python(df, "sym-twfe", "reghdfe"),
    }


def _run_jmps_parity_suite(df: pd.DataFrame) -> dict[str, Any]:
    arr = _extract_jmps_arrays(df)
    shocks = [0.01, 0.02, 0.03, 0.04]
    runs = [0.0, 0.5, 1.0]
    grids = {
        "modified_duration": simulate_jmps_grid_python(arr, shocks, runs, "modified_duration", 0.0, False),
        "duration_convexity": simulate_jmps_grid_python(arr, shocks, runs, "duration_convexity", 0.0, False),
        "exact_zero_coupon": simulate_jmps_grid_python(arr, shocks, runs, "exact_zero_coupon", 0.0, False),
        "exact_par_coupon": simulate_jmps_grid_python(arr, shocks, runs, "exact_par_coupon", 0.0, False),
        "duration_convexity_haircut10_senior": simulate_jmps_grid_python(arr, shocks, runs, "duration_convexity", 0.10, True),
    }
    thresholds = compute_jmps_thresholds_python(arr, "duration_convexity", dr_max=0.25)
    return {
        "n_banks": len(df),
        "grids": grids,
        "thresholds": thresholds,
    }


def _bench_dss(path: Path, spec: str = "asym-twfe", vcov: str = "reghdfe", runs: int = 3) -> dict[str, Any]:
    t0 = time.perf_counter()
    df = pd.read_csv(path)
    load_ms = (time.perf_counter() - t0) * 1000.0

    t_c = time.perf_counter()
    res = estimate_dss_python(df, spec=spec, vcov_convention=vcov)
    cold_compute_ms = (time.perf_counter() - t_c) * 1000.0

    warm_ms = []
    for _ in range(runs):
        t_w = time.perf_counter()
        res = estimate_dss_python(df, spec=spec, vcov_convention=vcov)
        warm_ms.append((time.perf_counter() - t_w) * 1000.0)

    med_ms = float(np.median(warm_ms))
    return {
        "input_path": str(path),
        "n_rows": len(df),
        "runs": runs,
        "load_ms": load_ms,
        "cold_compute_ms": cold_compute_ms,
        "warm_compute_runs_ms": warm_ms,
        "median_ms": med_ms,
        "median_compute_ms": med_ms,
        "median_end_to_end_ms": load_ms + med_ms,
        "key_estimates": {
            "spec": res["spec"],
            "n_obs": res["n_obs"],
            "n_banks": res["n_banks"],
            "n_quarters": res["n_quarters"],
            "r2_within": res["r2_within"],
            "max_orthogonality_residual": res["projection"]["max_orthogonality_residual"],
            "coefficients": [
                {"name": c["name"], "estimate": c["estimate"], "std_error": c["std_error"]}
                for c in res["coefficients"]
            ],
        },
    }


def _bench_jmps(path: Path, runs: int = 3) -> dict[str, Any]:
    shocks = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05]
    run_fracs = [0.0, 0.25, 0.5, 0.75, 1.0]

    t0 = time.perf_counter()
    df = pd.read_csv(path)
    arr = _extract_jmps_arrays(df)
    load_ms = (time.perf_counter() - t0) * 1000.0

    t_c = time.perf_counter()
    grid = simulate_jmps_grid_python(arr, shocks, run_fracs, "duration_convexity")
    thr = compute_jmps_thresholds_python(arr, "duration_convexity")
    cold_compute_ms = (time.perf_counter() - t_c) * 1000.0

    warm_ms = []
    for _ in range(runs):
        t_w = time.perf_counter()
        grid = simulate_jmps_grid_python(arr, shocks, run_fracs, "duration_convexity")
        thr = compute_jmps_thresholds_python(arr, "duration_convexity")
        warm_ms.append((time.perf_counter() - t_w) * 1000.0)

    med_ms = float(np.median(warm_ms))
    last = grid[-1]
    return {
        "input_path": str(path),
        "n_banks": len(df),
        "runs": runs,
        "load_ms": load_ms,
        "cold_compute_ms": cold_compute_ms,
        "warm_compute_runs_ms": warm_ms,
        "median_ms": med_ms,
        "median_compute_ms": med_ms,
        "median_end_to_end_ms": load_ms + med_ms,
        "key_estimates": {
            "n_banks": len(df),
            "grid_cells": len(grid),
            "max_shock_mtm_loss": last["total_mtm_loss"],
            "max_shock_full_run_insolvent": last["n_run_insolvent"],
            "thresholds_computed": thr["n_banks"],
        },
        "thresholds": thr,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python oracle & benchmark for depositbeta-rs.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--real-data-dir", type=Path, default=Path(os.environ.get("REAL_DATA_DIR", "/tmp/rust-econ-fleet/real_data")))
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    t_all = time.perf_counter()
    parity_dss_path = args.data_dir / "parity.csv"
    scale_dss_path = args.data_dir / "scale.csv"
    parity_jmps_path = args.data_dir / "parity_jmps.csv"
    scale_jmps_path = args.data_dir / "scale_jmps.csv"

    parity_dss_df = pd.read_csv(parity_dss_path)
    parity_dss_suite = _run_dss_parity_suite(parity_dss_df)
    parity_dss_bench = _bench_dss(parity_dss_path, spec="asym-twfe", vcov="reghdfe", runs=args.runs)

    scale_dss_bench = _bench_dss(scale_dss_path, spec="asym-twfe", vcov="reghdfe", runs=args.runs)

    parity_jmps_df = pd.read_csv(parity_jmps_path)
    parity_jmps_suite = _run_jmps_parity_suite(parity_jmps_df)
    parity_jmps_bench = _bench_jmps(parity_jmps_path, runs=args.runs)

    scale_jmps_bench = _bench_jmps(scale_jmps_path, runs=args.runs)

    real_fdic_result: dict[str, Any] | None = None
    if (args.real_data_dir / "fdic_call_reports_real.csv").exists():
        t_r = time.perf_counter()
        real_df = build_real_fdic_panel(args.real_data_dir, tenor="2Y")
        real_load_ms = (time.perf_counter() - t_r) * 1000.0
        t_rc = time.perf_counter()
        real_bank = estimate_dss_python(real_df, "asym-bank", "reghdfe")
        real_twfe = estimate_dss_python(real_df, "asym-twfe", "reghdfe")
        real_compute_ms = (time.perf_counter() - t_rc) * 1000.0
        real_fdic_result = {
            "source_dir": str(args.real_data_dir),
            "tenor": "2Y",
            "n_panel_rows": len(real_df),
            "load_ms": real_load_ms,
            "compute_ms": real_compute_ms,
            "dss_asymmetric_bank_fe": real_bank,
            "dss_asymmetric_twfe": real_twfe,
        }

    payload = {
        "engine": "python",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "statsmodels_version": sm.__version__,
        "peak_rss_mb": _peak_rss_mb(),
        "scale_ms_median": float(scale_dss_bench["median_ms"]),
        "scale_n": int(scale_dss_bench["n_rows"]),
        "total_wall_ms": (time.perf_counter() - t_all) * 1000.0,
        "parity": {
            "dss": parity_dss_suite,
            "jmps": parity_jmps_suite,
        },
        "bench": {
            "parity_dss": parity_dss_bench,
            "scale_dss": scale_dss_bench,
            "parity_jmps": parity_jmps_bench,
            "scale_jmps": scale_jmps_bench,
        },
        "real_fdic": real_fdic_result,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "ok",
        "output": str(args.output),
        "peak_rss_mb": round(payload["peak_rss_mb"], 2),
        "scale_ms_median": round(payload["scale_ms_median"], 3),
        "parity_dss_ms": round(parity_dss_bench["median_ms"], 3),
        "scale_dss_ms": round(scale_dss_bench["median_ms"], 3),
        "parity_jmps_ms": round(parity_jmps_bench["median_ms"], 3),
        "scale_jmps_ms": round(scale_jmps_bench["median_ms"], 3),
    }))


if __name__ == "__main__":
    main()
