//! Drechsler, Savov & Schnabl (2017, QJE; 2021, JF) deposit-channel pass-through
//! estimator: bank + time two-way fixed effects, asymmetric rate-hike vs rate-cut
//! betas, distributed-lag cumulative pass-through, branch/bank deposit HHI
//! market-power interactions, and bank-specific deposit franchise duration.

use std::collections::{BTreeMap, HashMap};
use std::thread;

use crate::cluster::{
    compute_cluster_vcov_col_slices, wald_test, ClusterVcovConfig, ClusterVcovResult,
    WaldTestResult,
};
use crate::error::{DepositbetaError, Result};
use crate::hhi::{compute_state_hhi_from_sod, HhiScale};
use crate::io::{parse_calendar_quarter, CallReportRow, SodMarketRow};
use crate::linalg::{
    axpy_unrolled4, dot_unrolled4, norm_sq_unrolled4, qr_ols_solve_col_slices_into,
    qr_ols_solve_raw_into, student_t_critical_value, student_t_two_tailed_pvalue, sum_unrolled4,
    weighted_norm_sq_unrolled4, Matrix, NeumaierSum, QrWorkspace,
};
use crate::twfe::{
    build_panel_index, demean_flat_columns, FixedEffectMode, ProjectionDiagnostics, TwfeConfig,
};

/// Single bank–quarter observation in a DSS deposit-channel estimation panel.
#[derive(Debug, Clone)]
pub struct DepositPanelObs {
    /// Bank identifier (e.g., RSSD ID).
    pub bank_id: u64,
    /// Monotonic sequential quarter index (e.g., `year * 4 + (quarter - 1)`).
    pub quarter_id: i32,
    /// Dependent variable $\Delta y_{i,t}$ (typically $\Delta r_{i,t}^{\text{dep}}$ in decimal or pp,
    /// deposit spread change $\Delta s_{i,t}$, or log deposit growth $\Delta \ln D_{i,t}$).
    pub outcome: f64,
    /// Quarterly policy benchmark rate change $\Delta r_t$ (same rate unit as `outcome`).
    pub delta_rate: f64,
    /// Optional lagged policy rate changes $[\Delta r_{t-1}, \dots, \Delta r_{t-L}]$ for distributed lags.
    pub lagged_delta_rates: Vec<f64>,
    /// Bank deposit market concentration $H_{i,t} \in [0, 1]$ (deposit-weighted county HHI).
    pub bank_hhi: f64,
    /// Optional analytic observation weight $w_{i,t} > 0$ (e.g., lagged total deposits).
    pub weight: Option<f64>,
    /// Optional additional bank–quarter control variables $\mathbf{z}_{i,t}$.
    pub controls: Vec<f64>,
}

/// Complete DSS estimation panel with metadata for control column names.
#[derive(Debug, Clone)]
pub struct DepositPanel {
    /// Panel observations.
    pub observations: Vec<DepositPanelObs>,
    /// Names of optional control columns in `DepositPanelObs::controls`.
    pub control_names: Vec<String>,
}

/// Regression specification for the DSS deposit-channel estimator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DssModelSpec {
    /// Symmetric pass-through with Bank FE:
    /// $\Delta y_{it} = \alpha_i + \sum_\ell \beta_\ell \Delta r_{t-\ell} + \sum_\ell \gamma_\ell (\Delta r_{t-\ell} H_{it}) + \theta H_{it} + z_{it}^\top \delta + \varepsilon_{it}$.
    SymmetricBankFe,
    /// Asymmetric rate-hike vs rate-cut pass-through with Bank FE and HHI interactions:
    /// $\Delta y_{it} = \alpha_i + \sum_\ell (\beta_\ell^+ \Delta r_{t-\ell}^+ + \beta_\ell^- \Delta r_{t-\ell}^- + \gamma_\ell^+ \Delta r_{t-\ell}^+ H_{it} + \gamma_\ell^- \Delta r_{t-\ell}^- H_{it}) + \theta H_{it} + z_{it}^\top \delta + \varepsilon_{it}$.
    AsymmetricBankFe,
    /// Symmetric Bank + Quarter TWFE identifying within-quarter HHI pass-through slope $\gamma_\ell$:
    /// $\Delta y_{it} = \alpha_i + \lambda_t + \sum_\ell \gamma_\ell (\Delta r_{t-\ell} H_{it}) + \theta H_{it} + z_{it}^\top \delta + \varepsilon_{it}$.
    SymmetricTwoWayFe,
    /// Asymmetric Bank + Quarter TWFE identifying within-quarter asymmetric HHI interactions $\gamma_\ell^+, \gamma_\ell^-$:
    /// $\Delta y_{it} = \alpha_i + \lambda_t + \sum_\ell (\gamma_\ell^+ \Delta r_{t-\ell}^+ H_{it} + \gamma_\ell^- \Delta r_{t-\ell}^- H_{it}) + \theta H_{it} + z_{it}^\top \delta + \varepsilon_{it}$.
    AsymmetricTwoWayFe,
    /// Asymmetric Bank + Quarter TWFE with bank-varying effective shocks $\Delta r_{it}^+, \Delta r_{it}^-$
    /// and HHI interactions (identifies both baseline and interaction terms jointly with TWFE).
    AsymmetricTwoWayFeBankShock,
}

/// Configuration for running the DSS deposit-channel pass-through estimator.
#[derive(Debug, Clone)]
pub struct DssConfig {
    /// Economic specification to estimate.
    pub spec: DssModelSpec,
    /// Number of distributed lags $L \ge 0$ (`0` = contemporaneous only; `3` = 4-quarter DSS cumulative).
    pub num_lags: usize,
    /// Include the main effect $\theta H_{i,t}$ (automatically dropped if time-invariant within bank).
    pub include_hhi_main_effect: bool,
    /// Use observation weights from `DepositPanelObs::weight` for WLS if present.
    pub weighted: bool,
    /// Significance level $\alpha$ for two-sided confidence intervals (default `0.05` for 95% CI).
    pub alpha: f64,
    /// Two-way fixed-effects projection configuration.
    pub twfe: TwfeConfig,
    /// Cluster-robust variance–covariance configuration.
    pub vcov: ClusterVcovConfig,
}

impl Default for DssConfig {
    fn default() -> Self {
        Self {
            spec: DssModelSpec::AsymmetricBankFe,
            num_lags: 0,
            include_hhi_main_effect: true,
            weighted: false,
            alpha: 0.05,
            twfe: TwfeConfig {
                mode: FixedEffectMode::BankOnly,
                ..TwfeConfig::default()
            },
            vcov: ClusterVcovConfig::stata_reghdfe(),
        }
    }
}

/// Single estimated coefficient row with inference statistics.
#[derive(Debug, Clone)]
pub struct CoeffEstimate {
    /// Regressors' descriptive name (e.g., `"delta_r_hike_lag0"`, `"delta_r_hike_x_hhi_lag0"`).
    pub name: String,
    /// Point estimate $\hat{\beta}_j$.
    pub estimate: f64,
    /// Cluster-robust standard error $\operatorname{SE}(\hat{\beta}_j)$.
    pub std_error: f64,
    /// Student-$t$ statistic $\hat{\beta}_j / \operatorname{SE}(\hat{\beta}_j)$.
    pub t_stat: f64,
    /// Exact two-tailed Student-$t$ $p$-value with $\nu$ degrees of freedom.
    pub p_value: f64,
    /// Lower confidence bound at level $1 - \alpha$.
    pub ci_lower: f64,
    /// Upper confidence bound at level $1 - \alpha$.
    pub ci_upper: f64,
}

/// Evaluated cumulative pass-through at a specific market concentration level $h \in [0, 1]$.
#[derive(Debug, Clone)]
pub struct PassThroughAtHhi {
    /// Evaluated market concentration $h \in [0, 1]$.
    pub hhi_level: f64,
    /// Cumulative rate-hike pass-through $B^+(h)$ (or symmetric $B(h)$).
    pub hike_beta: f64,
    /// Standard error of $B^+(h)$.
    pub hike_se: f64,
    /// Cumulative rate-cut pass-through $B^-(h)$ (`None` for symmetric specs).
    pub cut_beta: Option<f64>,
    /// Standard error of $B^-(h)$ (`None` for symmetric specs).
    pub cut_se: Option<f64>,
    /// Asymmetry wedge $B^+(h) - B^-(h)$ (`None` for symmetric specs).
    pub asymmetry_wedge: Option<f64>,
    /// Standard error of $B^+(h) - B^-(h)$ (`None` for symmetric specs).
    pub asymmetry_se: Option<f64>,
}

/// Complete output of the DSS deposit-channel pass-through estimator.
#[derive(Debug, Clone)]
pub struct DssEstimationResult {
    /// Specification estimated.
    pub spec: DssModelSpec,
    /// Number of retained observations $N$ (post singleton pruning).
    pub n_obs: usize,
    /// Number of dropped singleton observations.
    pub dropped_singletons: usize,
    /// Number of distinct banks $N_I$.
    pub n_banks: usize,
    /// Number of distinct quarters $N_T$.
    pub n_quarters: usize,
    /// Connected components $C$ in the bank–quarter graph.
    pub connected_components: usize,
    /// Absorbed fixed-effect degrees of freedom $K_{\text{FE}}$.
    pub absorbed_fe_dof: usize,
    /// Full coefficient table.
    pub coefficients: Vec<CoeffEstimate>,
    /// Cluster-robust covariance and diagnostics.
    pub vcov: ClusterVcovResult,
    /// TWFE projection convergence and collinearity diagnostics.
    pub projection: ProjectionDiagnostics,
    /// Overall $R^2$ (including absorbed fixed effects).
    pub r2_full: f64,
    /// Within-$R^2$ on demeaned outcome $\tilde{y}$.
    pub r2_within: f64,
    /// Adjusted within-$R^2$.
    pub adj_r2_within: f64,
    /// Residual sum of squares $\text{RSS}$.
    pub rss: f64,
    /// Wald test of baseline hike vs cut symmetry ($H_0: \sum \beta_\ell^+ = \sum \beta_\ell^-$), when identified.
    pub baseline_symmetry_test: Option<WaldTestResult>,
    /// Joint lag-by-lag hike vs cut symmetry test ($H_0: \beta_\ell^+ = \beta_\ell^- \;\forall \ell \in 0..=L$), when identified.
    pub joint_lag_symmetry_test: Option<WaldTestResult>,
    /// Wald test of HHI-interaction hike vs cut symmetry ($H_0: \sum \gamma_\ell^+ = \sum \gamma_\ell^-$), when identified.
    pub hhi_symmetry_test: Option<WaldTestResult>,
    /// Cumulative pass-through evaluated at sample HHI p25, mean, and p75 (when baseline betas are identified).
    pub pass_through_summary: Vec<PassThroughAtHhi>,
}

/// Individual bank expense-beta and deposit franchise estimate (DSS 2021, JF).
#[derive(Debug, Clone)]
pub struct BankExpenseBeta {
    /// Bank identifier.
    pub bank_id: u64,
    /// Number of valid quarterly observations $T_i$.
    pub n_quarters: usize,
    /// Cumulative symmetric expense beta $\hat{\beta}_i^{\text{exp}} = \sum_{\ell=0}^L \hat{\beta}_{i,\ell}$.
    pub beta_symmetric: f64,
    /// Standard error of $\hat{\beta}_i^{\text{exp}}$.
    pub se_symmetric: f64,
    /// Cumulative rate-hike expense beta $\hat{\beta}_i^+$.
    pub beta_hike: Option<f64>,
    /// Cumulative rate-cut expense beta $\hat{\beta}_i^-$.
    pub beta_cut: Option<f64>,
    /// Bank-level time-series $R^2$.
    pub r2: f64,
    /// Deposit franchise duration sensitivity $D_i^{\text{DF}} = (1 - \hat{\beta}_i^{\text{exp}}) T_{\text{eff}}(r_0, H)$.
    pub franchise_duration: f64,
}

/// Decomposes a scalar rate change $\Delta r$ into $(\Delta r^+, \Delta r^-) = (\max(\Delta r, 0), \min(\Delta r, 0))$.
#[inline]
pub fn split_rate_change(delta_rate: f64) -> (f64, f64) {
    (delta_rate.max(0.0), delta_rate.min(0.0))
}

/// Computes the DSS (2021) deposit franchise effective duration factor
/// $T_{\text{eff}}(r, H) = (1 - (1 + r)^{-H}) / r$ (or $H$ at $r = 0$).
pub fn deposit_franchise_effective_horizon(benchmark_rate: f64, horizon_years: f64) -> Result<f64> {
    if !benchmark_rate.is_finite() || benchmark_rate < 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "benchmark_rate",
            message: format!("expected finite rate >= 0, got {benchmark_rate}"),
        });
    }
    if !horizon_years.is_finite() || horizon_years <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "horizon_years",
            message: format!("expected finite horizon > 0, got {horizon_years}"),
        });
    }
    if benchmark_rate == 0.0 {
        Ok(horizon_years)
    } else {
        Ok(-(-horizon_years * benchmark_rate.ln_1p()).exp_m1() / benchmark_rate)
    }
}

/// Linear contrast evaluation $(c^\top \hat{\beta}, \sqrt{c^\top \widehat{V} c})$.
fn linear_contrast_se(c: &[f64], beta: &[f64], vcov: &Matrix) -> Result<(f64, f64)> {
    let mut est = NeumaierSum::new();
    for (&ci, &bi) in c.iter().zip(beta.iter()) {
        est.add(ci * bi);
    }
    let vc = vcov.matvec(c)?;
    let mut var = NeumaierSum::new();
    for (&ci, &vci) in c.iter().zip(vc.iter()) {
        var.add(ci * vci);
    }
    Ok((est.total(), var.total().max(0.0).sqrt()))
}

/// Computes linear-interpolated empirical quantile $p \in [0, 1]$ of a non-empty sorted slice.
fn sorted_quantile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

#[inline]
fn rate_at_lag(obs: &DepositPanelObs, lag: usize) -> f64 {
    if lag == 0 {
        obs.delta_rate
    } else {
        obs.lagged_delta_rates[lag - 1]
    }
}

/// Estimates the Drechsler, Savov & Schnabl (2017/2021) deposit-channel pass-through model
/// on a bank–quarter [`DepositPanel`].
pub fn estimate_dss(panel: &DepositPanel, config: &DssConfig) -> Result<DssEstimationResult> {
    let n_raw = panel.observations.len();
    if n_raw == 0 {
        return Err(DepositbetaError::EmptyInput {
            context: "dss::estimate_dss",
        });
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "alpha",
            message: format!("expected finite alpha in (0, 1), got {}", config.alpha),
        });
    }

    let n_controls = panel.observations[0].controls.len();
    if !panel.control_names.is_empty() && panel.control_names.len() != n_controls {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n_controls,
            actual: panel.control_names.len(),
            context: "dss::estimate_dss (control_names)",
        });
    }

    // Validate observations and extract panel IDs + optional weights in a single pass.
    let mut bank_ids = Vec::with_capacity(n_raw);
    let mut quarter_ids = Vec::with_capacity(n_raw);
    let mut weights_raw = if config.weighted {
        Some(Vec::with_capacity(n_raw))
    } else {
        None
    };

    for (idx, obs) in panel.observations.iter().enumerate() {
        if !obs.outcome.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "outcome",
                index: idx,
            });
        }
        if !obs.delta_rate.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "delta_rate",
                index: idx,
            });
        }
        if !obs.bank_hhi.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "bank_hhi",
                index: idx,
            });
        }
        if obs.lagged_delta_rates.len() < config.num_lags {
            return Err(DepositbetaError::DimensionMismatch {
                expected: config.num_lags,
                actual: obs.lagged_delta_rates.len(),
                context: "dss::estimate_dss (lagged_delta_rates)",
            });
        }
        for &lr in obs.lagged_delta_rates.iter().take(config.num_lags) {
            if !lr.is_finite() {
                return Err(DepositbetaError::NonFiniteValue {
                    field: "lagged_delta_rates",
                    index: idx,
                });
            }
        }
        if obs.controls.len() != n_controls {
            return Err(DepositbetaError::DimensionMismatch {
                expected: n_controls,
                actual: obs.controls.len(),
                context: "dss::estimate_dss (controls)",
            });
        }
        for &c in &obs.controls {
            if !c.is_finite() {
                return Err(DepositbetaError::NonFiniteValue {
                    field: "controls",
                    index: idx,
                });
            }
        }
        if let Some(ref mut wv) = weights_raw {
            let w = obs
                .weight
                .ok_or_else(|| DepositbetaError::InvalidParameter {
                    name: "weight",
                    message: format!("weighted=true but observation {idx} has weight=None"),
                })?;
            if !w.is_finite() || w <= 0.0 {
                return Err(DepositbetaError::InvalidParameter {
                    name: "weight",
                    message: format!("observation {idx} has invalid weight {w}"),
                });
            }
            wv.push(w);
        }
        bank_ids.push(obs.bank_id);
        quarter_ids.push(obs.quarter_id);
    }

    // Align FixedEffectMode with the chosen DSS specification.
    let mut eff_twfe = config.twfe.clone();
    eff_twfe.mode = match config.spec {
        DssModelSpec::SymmetricBankFe | DssModelSpec::AsymmetricBankFe => {
            if eff_twfe.mode == FixedEffectMode::PooledIntercept {
                FixedEffectMode::PooledIntercept
            } else {
                FixedEffectMode::BankOnly
            }
        }
        DssModelSpec::SymmetricTwoWayFe
        | DssModelSpec::AsymmetricTwoWayFe
        | DssModelSpec::AsymmetricTwoWayFeBankShock => FixedEffectMode::BankAndTime,
    };

    // Prune singletons and build PanelIndex BEFORE constructing flat regressor columns.
    let index = build_panel_index(
        &bank_ids,
        &quarter_ids,
        eff_twfe.mode,
        eff_twfe.drop_singletons,
    )?;
    let n_kept = index.kept_indices.len();

    // Determine regressor column names and semantic column roles (zero Vec<Vec<f64>>).
    let lags = config.num_lags;
    let n_lag_terms = lags + 1;
    let mut col_names: Vec<String> = Vec::new();
    let mut sym_base_cols: Vec<usize> = Vec::new();
    let mut sym_hhi_cols: Vec<usize> = Vec::new();
    let mut hike_base_cols: Vec<usize> = Vec::new();
    let mut cut_base_cols: Vec<usize> = Vec::new();
    let mut hike_hhi_cols: Vec<usize> = Vec::new();
    let mut cut_hhi_cols: Vec<usize> = Vec::new();

    match config.spec {
        DssModelSpec::SymmetricBankFe => {
            for lag in 0..=lags {
                sym_base_cols.push(col_names.len());
                col_names.push(format!("delta_r_lag{lag}"));
            }
            for lag in 0..=lags {
                sym_hhi_cols.push(col_names.len());
                col_names.push(format!("delta_r_x_hhi_lag{lag}"));
            }
        }
        DssModelSpec::AsymmetricBankFe | DssModelSpec::AsymmetricTwoWayFeBankShock => {
            for lag in 0..=lags {
                hike_base_cols.push(col_names.len());
                col_names.push(format!("delta_r_hike_lag{lag}"));
            }
            for lag in 0..=lags {
                cut_base_cols.push(col_names.len());
                col_names.push(format!("delta_r_cut_lag{lag}"));
            }
            for lag in 0..=lags {
                hike_hhi_cols.push(col_names.len());
                col_names.push(format!("delta_r_hike_x_hhi_lag{lag}"));
            }
            for lag in 0..=lags {
                cut_hhi_cols.push(col_names.len());
                col_names.push(format!("delta_r_cut_x_hhi_lag{lag}"));
            }
        }
        DssModelSpec::SymmetricTwoWayFe => {
            for lag in 0..=lags {
                sym_hhi_cols.push(col_names.len());
                col_names.push(format!("delta_r_x_hhi_lag{lag}"));
            }
        }
        DssModelSpec::AsymmetricTwoWayFe => {
            for lag in 0..=lags {
                hike_hhi_cols.push(col_names.len());
                col_names.push(format!("delta_r_hike_x_hhi_lag{lag}"));
            }
            for lag in 0..=lags {
                cut_hhi_cols.push(col_names.len());
                col_names.push(format!("delta_r_cut_x_hhi_lag{lag}"));
            }
        }
    }

    let hhi_main_col_raw = if config.include_hhi_main_effect {
        let idx = col_names.len();
        col_names.push("bank_hhi".to_string());
        Some(idx)
    } else {
        None
    };

    let ctrl_start_col = col_names.len();
    for c in 0..n_controls {
        let name = if c < panel.control_names.len() {
            panel.control_names[c].clone()
        } else {
            format!("control_{c}")
        };
        col_names.push(name);
    }

    let k_raw = col_names.len();
    // Single flat column-major buffer [(k_raw + 1) * n_kept]: col 0 = y_kept, cols 1..=k_raw = X_kept.
    let mut raw_cols_flat = vec![0.0; (k_raw + 1) * n_kept];
    let fill_row = |dst: &mut [f64], row_i: usize, obs: &DepositPanelObs| {
        dst[row_i] = obs.outcome;
        let hhi = obs.bank_hhi;

        match config.spec {
            DssModelSpec::SymmetricBankFe => {
                for lag in 0..=lags {
                    let dr = rate_at_lag(obs, lag);
                    dst[(1 + lag) * n_kept + row_i] = dr;
                    dst[(1 + n_lag_terms + lag) * n_kept + row_i] = dr * hhi;
                }
            }
            DssModelSpec::AsymmetricBankFe | DssModelSpec::AsymmetricTwoWayFeBankShock => {
                for lag in 0..=lags {
                    let (rp, rm) = split_rate_change(rate_at_lag(obs, lag));
                    dst[(1 + lag) * n_kept + row_i] = rp;
                    dst[(1 + n_lag_terms + lag) * n_kept + row_i] = rm;
                    dst[(1 + 2 * n_lag_terms + lag) * n_kept + row_i] = rp * hhi;
                    dst[(1 + 3 * n_lag_terms + lag) * n_kept + row_i] = rm * hhi;
                }
            }
            DssModelSpec::SymmetricTwoWayFe => {
                for lag in 0..=lags {
                    let dr = rate_at_lag(obs, lag);
                    dst[(1 + lag) * n_kept + row_i] = dr * hhi;
                }
            }
            DssModelSpec::AsymmetricTwoWayFe => {
                for lag in 0..=lags {
                    let (rp, rm) = split_rate_change(rate_at_lag(obs, lag));
                    dst[(1 + lag) * n_kept + row_i] = rp * hhi;
                    dst[(1 + n_lag_terms + lag) * n_kept + row_i] = rm * hhi;
                }
            }
        }

        if let Some(hc) = hhi_main_col_raw {
            dst[(1 + hc) * n_kept + row_i] = hhi;
        }
        for c in 0..n_controls {
            dst[(1 + ctrl_start_col + c) * n_kept + row_i] = obs.controls[c];
        }
    };
    if index.dropped_singletons == 0 {
        for (row_i, obs) in panel.observations.iter().enumerate() {
            fill_row(&mut raw_cols_flat, row_i, obs);
        }
    } else {
        for (row_i, &orig) in index.kept_indices.iter().enumerate() {
            fill_row(&mut raw_cols_flat, row_i, &panel.observations[orig]);
        }
    }

    let kept_weights: Option<Vec<f64>> = weights_raw
        .as_ref()
        .map(|w| index.kept_indices.iter().map(|&orig| w[orig]).collect());

    // Compute tss_full directly from raw_cols_flat[0..n_kept] before dropping it (avoids cloning y_kept).
    let tss_full = {
        let y_raw = &raw_cols_flat[0..n_kept];
        match kept_weights.as_deref() {
            Some(w) => {
                let y_mean = dot_unrolled4(w, y_raw) / sum_unrolled4(w);
                let mut tss_f = NeumaierSum::new();
                for (&yi, &wi) in y_raw.iter().zip(w.iter()) {
                    let dy = yi - y_mean;
                    tss_f.add(wi * dy * dy);
                }
                tss_f.total()
            }
            None => {
                let y_mean = sum_unrolled4(y_raw) / (n_kept as f64);
                let mut tss_f = NeumaierSum::new();
                let mut yc = y_raw.chunks_exact(4);
                for chunk in &mut yc {
                    let d0 = chunk[0] - y_mean;
                    let d1 = chunk[1] - y_mean;
                    let d2 = chunk[2] - y_mean;
                    let d3 = chunk[3] - y_mean;
                    tss_f.add((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3));
                }
                for &yv in yc.remainder() {
                    let d = yv - y_mean;
                    tss_f.add(d * d);
                }
                tss_f.total()
            }
        }
    };
    let mut demeaned = demean_flat_columns(index, &raw_cols_flat, k_raw, kept_weights, &eff_twfe)?;
    drop(raw_cols_flat);

    // Auto-drop time-invariant bank_hhi main effect if absorbed by FEs; fail on any other collinear regressor.
    let drop_hhi_main = match hhi_main_col_raw {
        Some(hc) => demeaned.diagnostics.collinear_columns.contains(&hc),
        None => false,
    };
    let mut non_hhi_collinear = 0usize;
    for &c in &demeaned.diagnostics.collinear_columns {
        if Some(c) != hhi_main_col_raw {
            non_hhi_collinear += 1;
        }
    }
    if non_hhi_collinear > 0 {
        return Err(DepositbetaError::RankDeficient {
            rank: k_raw.saturating_sub(demeaned.diagnostics.collinear_columns.len()),
            expected_rank: k_raw - usize::from(drop_hhi_main),
            context: "dss::estimate_dss (regressor collinear with absorbed fixed effects)",
        });
    }

    let mut kept_col_map: Vec<Option<usize>> = vec![None; k_raw];
    let mut active_raw_cols: Vec<usize> = Vec::with_capacity(k_raw);
    let mut active_names: Vec<String> = Vec::with_capacity(k_raw);
    for (j, cname) in col_names.iter().enumerate() {
        if drop_hhi_main && Some(j) == hhi_main_col_raw {
            continue;
        }
        let new_idx = active_names.len();
        kept_col_map[j] = Some(new_idx);
        active_raw_cols.push(j);
        active_names.push(cname.clone());
    }

    let remap =
        |cols: &[usize]| -> Vec<usize> { cols.iter().filter_map(|&c| kept_col_map[c]).collect() };
    let sym_base_cols = remap(&sym_base_cols);
    let sym_hhi_cols = remap(&sym_hhi_cols);
    let hike_base_cols = remap(&hike_base_cols);
    let cut_base_cols = remap(&cut_base_cols);
    let hike_hhi_cols = remap(&hike_hhi_cols);
    let cut_hhi_cols = remap(&cut_hhi_cols);

    // Solve OLS, residuals (in-place inside col 0 of proj_cols_flat!), and cluster VCOV directly
    // on flat column-major slices (zero N x K transpose and zero residuals allocation!).
    let k_active = active_raw_cols.len();
    let w_kept = demeaned.weights.as_deref();
    let (y_tilde_mut, x_cols_region) = demeaned.proj_cols_flat.split_at_mut(n_kept);
    let active_x_cols: Vec<&[f64]> = active_raw_cols
        .iter()
        .map(|&raw_j| &x_cols_region[raw_j * n_kept..(raw_j + 1) * n_kept])
        .collect();

    let mut qr_ws = QrWorkspace::with_capacity(n_kept, k_active);
    let mut ols_coeffs = vec![0.0; k_active];
    let mut ols_bread = Matrix::zeros(k_active, k_active);
    let _ = qr_ols_solve_col_slices_into(
        n_kept,
        &active_x_cols,
        y_tilde_mut,
        w_kept,
        0.0,
        &mut qr_ws,
        &mut ols_coeffs,
        ols_bread.as_mut_slice(),
    )?;

    // Compute tss_within before overwriting y_tilde_mut in place with residuals e = y_tilde - X beta.
    let tss_within = match w_kept {
        Some(w) => weighted_norm_sq_unrolled4(y_tilde_mut, w),
        None => norm_sq_unrolled4(y_tilde_mut),
    };
    for (j, &bj) in ols_coeffs.iter().enumerate() {
        axpy_unrolled4(y_tilde_mut, -bj, active_x_cols[j]);
    }
    let residuals: &[f64] = y_tilde_mut;

    let vcov = compute_cluster_vcov_col_slices(
        &active_x_cols,
        residuals,
        &ols_bread,
        w_kept,
        &demeaned.index,
        eff_twfe.mode,
        &config.vcov,
        eff_twfe.num_threads,
    )?;

    let t_crit = student_t_critical_value(config.alpha, vcov.inference_df)?;
    let mut coefficients = Vec::with_capacity(k_active);
    for (j, name) in active_names.iter().enumerate() {
        let est = ols_coeffs[j];
        let se = vcov.std_errors[j];
        let t_stat = if se > 0.0 { est / se } else { 0.0 };
        let p_value = if se > 0.0 {
            student_t_two_tailed_pvalue(t_stat, vcov.inference_df)?
        } else {
            1.0
        };
        let half_width = t_crit * se;
        coefficients.push(CoeffEstimate {
            name: name.clone(),
            estimate: est,
            std_error: se,
            t_stat,
            p_value,
            ci_lower: est - half_width,
            ci_upper: est + half_width,
        });
    }

    // 4x-unrolled block-compensated residual sum of squares (full R^2, within R^2, adjusted within R^2).
    let rss = match w_kept {
        Some(w) => weighted_norm_sq_unrolled4(residuals, w),
        None => norm_sq_unrolled4(residuals),
    };

    let r2_full = if tss_full > 0.0 {
        1.0 - rss / tss_full
    } else {
        0.0
    };
    let r2_within = if tss_within > 0.0 {
        1.0 - rss / tss_within
    } else {
        0.0
    };
    let k_fe = demeaned.index.absorbed_dof;
    let adj_r2_within = if tss_within > 0.0 && n_kept > k_active + k_fe && n_kept > k_fe {
        1.0 - (rss / ((n_kept - k_active - k_fe) as f64)) / (tss_within / ((n_kept - k_fe) as f64))
    } else {
        r2_within
    };

    // Wald symmetry tests (gracefully None if exact noiseless fit yields zero contrast variance).
    let baseline_symmetry_test = if !hike_base_cols.is_empty() && !cut_base_cols.is_empty() {
        let mut r_row = vec![0.0; k_active];
        for &c in &hike_base_cols {
            r_row[c] = 1.0;
        }
        for &c in &cut_base_cols {
            r_row[c] = -1.0;
        }
        let r_mat = Matrix::from_vec(1, k_active, r_row)?;
        wald_test(
            "H0: sum(beta_hike) = sum(beta_cut)",
            &ols_coeffs,
            &vcov.vcov,
            &r_mat,
            &[0.0],
            vcov.inference_df,
        )
        .ok()
    } else {
        None
    };

    let joint_lag_symmetry_test = if !hike_base_cols.is_empty()
        && hike_base_cols.len() == cut_base_cols.len()
    {
        let m = hike_base_cols.len();
        let mut r_data = vec![0.0; m * k_active];
        for (row_idx, (&ch, &cc)) in hike_base_cols.iter().zip(cut_base_cols.iter()).enumerate() {
            r_data[row_idx * k_active + ch] = 1.0;
            r_data[row_idx * k_active + cc] = -1.0;
        }
        let r_mat = Matrix::from_vec(m, k_active, r_data)?;
        let q_zero = vec![0.0; m];
        wald_test(
            "H0: beta_hike_l = beta_cut_l for all l",
            &ols_coeffs,
            &vcov.vcov,
            &r_mat,
            &q_zero,
            vcov.inference_df,
        )
        .ok()
    } else {
        None
    };

    let hhi_symmetry_test = if !hike_hhi_cols.is_empty() && !cut_hhi_cols.is_empty() {
        let mut r_row = vec![0.0; k_active];
        for &c in &hike_hhi_cols {
            r_row[c] = 1.0;
        }
        for &c in &cut_hhi_cols {
            r_row[c] = -1.0;
        }
        let r_mat = Matrix::from_vec(1, k_active, r_row)?;
        wald_test(
            "H0: sum(gamma_hike) = sum(gamma_cut)",
            &ols_coeffs,
            &vcov.vcov,
            &r_mat,
            &[0.0],
            vcov.inference_df,
        )
        .ok()
    } else {
        None
    };

    // Cumulative pass-through summary at sample HHI p25, mean, and p75.
    let mut pass_through_summary = Vec::new();
    let has_sym_base = !sym_base_cols.is_empty();
    let has_asym_base = !hike_base_cols.is_empty() && !cut_base_cols.is_empty();
    if has_sym_base || has_asym_base {
        let mut hhis: Vec<f64> = demeaned
            .index
            .kept_indices
            .iter()
            .map(|&orig| panel.observations[orig].bank_hhi)
            .collect();
        hhis.sort_by(f64::total_cmp);
        let mut hhi_mean_acc = NeumaierSum::new();
        for &h in &hhis {
            hhi_mean_acc.add(h);
        }
        let hhi_levels = [
            sorted_quantile(&hhis, 0.25),
            hhi_mean_acc.total() / (hhis.len() as f64),
            sorted_quantile(&hhis, 0.75),
        ];

        for &h in &hhi_levels {
            if has_sym_base {
                let mut c = vec![0.0; k_active];
                for &j in &sym_base_cols {
                    c[j] = 1.0;
                }
                for &j in &sym_hhi_cols {
                    c[j] = h;
                }
                let (b_est, b_se) = linear_contrast_se(&c, &ols_coeffs, &vcov.vcov)?;
                pass_through_summary.push(PassThroughAtHhi {
                    hhi_level: h,
                    hike_beta: b_est,
                    hike_se: b_se,
                    cut_beta: None,
                    cut_se: None,
                    asymmetry_wedge: None,
                    asymmetry_se: None,
                });
            } else {
                let mut c_hike = vec![0.0; k_active];
                for &j in &hike_base_cols {
                    c_hike[j] = 1.0;
                }
                for &j in &hike_hhi_cols {
                    c_hike[j] = h;
                }
                let mut c_cut = vec![0.0; k_active];
                for &j in &cut_base_cols {
                    c_cut[j] = 1.0;
                }
                for &j in &cut_hhi_cols {
                    c_cut[j] = h;
                }
                let c_diff: Vec<f64> = c_hike
                    .iter()
                    .zip(c_cut.iter())
                    .map(|(&a, &b)| a - b)
                    .collect();

                let (bh, seh) = linear_contrast_se(&c_hike, &ols_coeffs, &vcov.vcov)?;
                let (bc, sec) = linear_contrast_se(&c_cut, &ols_coeffs, &vcov.vcov)?;
                let (bd, sed) = linear_contrast_se(&c_diff, &ols_coeffs, &vcov.vcov)?;
                pass_through_summary.push(PassThroughAtHhi {
                    hhi_level: h,
                    hike_beta: bh,
                    hike_se: seh,
                    cut_beta: Some(bc),
                    cut_se: Some(sec),
                    asymmetry_wedge: Some(bd),
                    asymmetry_se: Some(sed),
                });
            }
        }
    }

    Ok(DssEstimationResult {
        spec: config.spec,
        n_obs: n_kept,
        dropped_singletons: demeaned.index.dropped_singletons,
        n_banks: demeaned.index.unique_bank_ids.len(),
        n_quarters: demeaned.index.unique_time_ids.len(),
        connected_components: demeaned.index.connected_components,
        absorbed_fe_dof: k_fe,
        coefficients,
        vcov,
        projection: demeaned.diagnostics,
        r2_full,
        r2_within,
        adj_r2_within,
        rss,
        baseline_symmetry_test,
        joint_lag_symmetry_test,
        hhi_symmetry_test,
        pass_through_summary,
    })
}

/// Estimates bank-by-bank time-series deposit expense betas $\hat{\beta}_i^{\text{exp}}$
/// (DSS 2021, JF Section II) for all banks with at least `min_quarters` valid observations,
/// parallelized via `std::thread::scope`.
pub fn estimate_bank_specific_betas(
    panel: &DepositPanel,
    num_lags: usize,
    min_quarters: usize,
    benchmark_rate: f64,
    franchise_horizon_years: f64,
    num_threads: usize,
) -> Result<Vec<BankExpenseBeta>> {
    if panel.observations.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "dss::estimate_bank_specific_betas",
        });
    }
    let k_sym = num_lags + 2; // intercept + (num_lags + 1) slopes
    if min_quarters <= k_sym {
        return Err(DepositbetaError::InvalidParameter {
            name: "min_quarters",
            message: format!("min_quarters ({min_quarters}) must exceed num_lags + 2 ({k_sym})"),
        });
    }
    let t_eff = deposit_franchise_effective_horizon(benchmark_rate, franchise_horizon_years)?;

    // Group observations by bank_id deterministically in flat contiguous index slices (zero Vec<Vec<_>>).
    let mut valid_indices: Vec<usize> = panel
        .observations
        .iter()
        .enumerate()
        .filter_map(|(idx, obs)| {
            if obs.lagged_delta_rates.len() >= num_lags
                && obs.outcome.is_finite()
                && obs.delta_rate.is_finite()
                && obs
                    .lagged_delta_rates
                    .iter()
                    .take(num_lags)
                    .all(|v| v.is_finite())
            {
                Some(idx)
            } else {
                None
            }
        })
        .collect();
    valid_indices.sort_by_key(|&idx| (panel.observations[idx].bank_id, idx));

    let mut eligible: Vec<(u64, usize, usize)> = Vec::new();
    let mut pos = 0usize;
    while pos < valid_indices.len() {
        let bid = panel.observations[valid_indices[pos]].bank_id;
        let start = pos;
        pos += 1;
        while pos < valid_indices.len() && panel.observations[valid_indices[pos]].bank_id == bid {
            pos += 1;
        }
        if pos - start >= min_quarters {
            eligible.push((bid, start, pos));
        }
    }

    if eligible.is_empty() {
        return Ok(Vec::new());
    }

    let k_asym = 1 + 2 * (num_lags + 1);
    let max_t = eligible
        .iter()
        .map(|&(_, s, e)| e - s)
        .max()
        .unwrap_or(min_quarters);

    struct BankBetaWorkspace {
        qr_ws: QrWorkspace,
        y: Vec<f64>,
        x_sym: Vec<f64>,
        x_asym: Vec<f64>,
        coef_sym: Vec<f64>,
        bread_sym: Vec<f64>,
        coef_asym: Vec<f64>,
        bread_asym: Vec<f64>,
    }

    impl BankBetaWorkspace {
        fn new(max_rows: usize, k_sym: usize, k_asym: usize) -> Self {
            Self {
                qr_ws: QrWorkspace::with_capacity(max_rows, k_asym),
                y: Vec::with_capacity(max_rows),
                x_sym: Vec::with_capacity(max_rows * k_sym),
                x_asym: Vec::with_capacity(max_rows * k_asym),
                coef_sym: vec![0.0; k_sym],
                bread_sym: vec![0.0; k_sym * k_sym],
                coef_asym: vec![0.0; k_asym],
                bread_asym: vec![0.0; k_asym * k_asym],
            }
        }
    }

    let estimate_one = |bank_id: u64,
                        obs_indices: &[usize],
                        ws: &mut BankBetaWorkspace|
     -> Option<BankExpenseBeta> {
        let t_n = obs_indices.len();
        ws.y.clear();
        ws.x_sym.clear();
        for &obs_idx in obs_indices {
            let obs = &panel.observations[obs_idx];
            ws.y.push(obs.outcome);
            ws.x_sym.push(1.0);
            for lag in 0..=num_lags {
                ws.x_sym.push(rate_at_lag(obs, lag));
            }
        }

        qr_ols_solve_raw_into(
            t_n,
            k_sym,
            &ws.x_sym,
            &ws.y,
            None,
            0.0,
            &mut ws.qr_ws,
            &mut ws.coef_sym,
            &mut ws.bread_sym,
        )
        .ok()?;

        let mut beta_sym = NeumaierSum::new();
        for lag in 0..=num_lags {
            beta_sym.add(ws.coef_sym[lag + 1]);
        }
        let beta_symmetric = beta_sym.total();

        let y_mean = sum_unrolled4(&ws.y) / (t_n as f64);
        let mut rss = NeumaierSum::new();
        let mut tss = NeumaierSum::new();
        for (row_i, &yi) in ws.y.iter().enumerate() {
            let row_slice = &ws.x_sym[row_i * k_sym..(row_i + 1) * k_sym];
            let fi = dot_unrolled4(row_slice, &ws.coef_sym);
            let e = yi - fi;
            let dy = yi - y_mean;
            rss.add(e * e);
            tss.add(dy * dy);
        }
        let rss_val = rss.total();
        let tss_val = tss.total();
        let sigma2 = rss_val / ((t_n - k_sym) as f64);
        let r2 = if tss_val > 0.0 {
            1.0 - rss_val / tss_val
        } else {
            0.0
        };

        // Variance of sum_{l=0}^L beta_l = sigma^2 * 1^T B_{slopes} 1.
        let mut var_sum = NeumaierSum::new();
        for a in 1..k_sym {
            for b in 1..k_sym {
                var_sum.add(ws.bread_sym[a * k_sym + b]);
            }
        }
        let se_symmetric = (sigma2 * var_sum.total()).max(0.0).sqrt();

        // Optional asymmetric OLS if sufficient observations and full rank (zero heap alloc).
        let (beta_hike, beta_cut) = if t_n > k_asym {
            ws.x_asym.clear();
            ws.x_asym.resize(t_n * k_asym, 0.0);
            for (row_i, &obs_idx) in obs_indices.iter().enumerate() {
                let obs = &panel.observations[obs_idx];
                let row_off = row_i * k_asym;
                ws.x_asym[row_off] = 1.0;
                for lag in 0..=num_lags {
                    let (rp, rm) = split_rate_change(rate_at_lag(obs, lag));
                    ws.x_asym[row_off + 1 + lag] = rp;
                    ws.x_asym[row_off + 1 + (num_lags + 1) + lag] = rm;
                }
            }
            if qr_ols_solve_raw_into(
                t_n,
                k_asym,
                &ws.x_asym,
                &ws.y,
                None,
                0.0,
                &mut ws.qr_ws,
                &mut ws.coef_asym,
                &mut ws.bread_asym,
            )
            .is_ok()
            {
                let mut bh = NeumaierSum::new();
                let mut bc = NeumaierSum::new();
                for lag in 0..=num_lags {
                    bh.add(ws.coef_asym[1 + lag]);
                    bc.add(ws.coef_asym[1 + (num_lags + 1) + lag]);
                }
                (Some(bh.total()), Some(bc.total()))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        Some(BankExpenseBeta {
            bank_id,
            n_quarters: t_n,
            beta_symmetric,
            se_symmetric,
            beta_hike,
            beta_cut,
            r2,
            franchise_duration: (1.0 - beta_symmetric) * t_eff,
        })
    };

    let avail = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    let n_threads = if num_threads == 0 {
        avail.min(eligible.len()).max(1)
    } else {
        num_threads.min(eligible.len()).max(1)
    };

    if n_threads <= 1 {
        let mut ws = BankBetaWorkspace::new(max_t, k_sym, k_asym);
        let out = eligible
            .iter()
            .filter_map(|&(bid, s, e)| estimate_one(bid, &valid_indices[s..e], &mut ws))
            .collect();
        return Ok(out);
    }

    let chunk_size = eligible.len().div_ceil(n_threads);
    let mut shard_out: Vec<Vec<BankExpenseBeta>> = vec![Vec::new(); n_threads];
    let valid_ref = valid_indices.as_slice();

    thread::scope(|scope| {
        let mut handles = Vec::new();
        for (shard_idx, dst) in shard_out.iter_mut().enumerate() {
            let start = shard_idx * chunk_size;
            if start >= eligible.len() {
                break;
            }
            let end = (start + chunk_size).min(eligible.len());
            let slice = &eligible[start..end];
            handles.push(scope.spawn(move || {
                let shard_max_t = slice
                    .iter()
                    .map(|&(_, s, e)| e - s)
                    .max()
                    .unwrap_or(min_quarters);
                let mut ws = BankBetaWorkspace::new(shard_max_t, k_sym, k_asym);
                let mut local = Vec::with_capacity(slice.len());
                for &(bid, s, e) in slice {
                    if let Some(res) = estimate_one(bid, &valid_ref[s..e], &mut ws) {
                        local.push(res);
                    }
                }
                *dst = local;
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    let mut results = Vec::with_capacity(eligible.len());
    for chunk in shard_out {
        results.extend(chunk);
    }
    Ok(results)
}

/// Constructs a clean [`DepositPanel`] from raw FDIC Call Reports, FDIC Summary of Deposits
/// HHI records, and a quarterly benchmark policy rate series `(quarter_id, rate_decimal)`,
/// performing exact YTD-to-quarterly interest expense de-accumulation.
pub fn build_panel_from_fdic(
    call_reports: &[CallReportRow],
    sod_rows: &[SodMarketRow],
    quarterly_benchmark_rates: &[(i32, f64)],
    num_lags: usize,
) -> Result<DepositPanel> {
    if call_reports.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "dss::build_panel_from_fdic (call_reports)",
        });
    }
    if sod_rows.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "dss::build_panel_from_fdic (sod_rows)",
        });
    }
    if quarterly_benchmark_rates.len() < 2 {
        return Err(DepositbetaError::InvalidParameter {
            name: "quarterly_benchmark_rates",
            message:
                "expected at least 2 quarterly benchmark rate points to compute first differences"
                    .to_string(),
        });
    }

    // Build state HHI map state -> (year -> unit HHI) + sorted years for zero-allocation lookup.
    let state_hhi = compute_state_hhi_from_sod(sod_rows, HhiScale::Unit)?;
    let mut state_year_hhi: HashMap<&str, HashMap<u32, f64>> = HashMap::new();
    let mut state_years: HashMap<&str, Vec<u32>> = HashMap::new();
    for ((st, yr), &val) in &state_hhi {
        state_year_hhi
            .entry(st.as_str())
            .or_default()
            .insert(*yr, val);
        state_years.entry(st.as_str()).or_default().push(*yr);
    }
    for yrs in state_years.values_mut() {
        yrs.sort_unstable();
        yrs.dedup();
    }

    let lookup_state_hhi = |state: &str, year: i32| -> Option<f64> {
        let target_u32 = u32::try_from(year).ok()?;
        let by_yr = state_year_hhi.get(state)?;
        // Prefer lagged year (tau - 1) to avoid contemporaneous simultaneity per DSS (2017).
        if let Some(prev_yr) = target_u32.checked_sub(1) {
            if let Some(&h) = by_yr.get(&prev_yr) {
                return Some(h);
            }
        }
        if let Some(&h) = by_yr.get(&target_u32) {
            return Some(h);
        }
        let yrs = state_years.get(state)?;
        let best_yr = *yrs.iter().min_by_key(|&&y| y.abs_diff(target_u32))?;
        by_yr.get(&best_yr).copied()
    };

    // Build consecutive quarterly benchmark rate changes delta_r_t = r_t - r_{t-1}.
    let mut rate_map: BTreeMap<i32, f64> = BTreeMap::new();
    for (idx, &(qid, r)) in quarterly_benchmark_rates.iter().enumerate() {
        if !r.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "quarterly_benchmark_rates",
                index: idx,
            });
        }
        rate_map.insert(qid, r);
    }
    let mut delta_rate_map: HashMap<i32, f64> = HashMap::with_capacity(rate_map.len());
    for (&qid, &r) in &rate_map {
        if let Some(&r_prev) = rate_map.get(&(qid - 1)) {
            delta_rate_map.insert(qid, r - r_prev);
        }
    }

    // Group Call Reports by bank idrssd and sort chronologically by quarter_id.
    struct ParsedCall<'a> {
        quarter_id: i32,
        year: i32,
        quarter: u8,
        row: &'a CallReportRow,
    }
    let mut by_bank: BTreeMap<u64, Vec<ParsedCall<'_>>> = BTreeMap::new();
    for row in call_reports {
        let (year, quarter) = parse_calendar_quarter(&row.report_date)?;
        let quarter_id = year * 4 + (i32::from(quarter) - 1);
        by_bank.entry(row.idrssd).or_default().push(ParsedCall {
            quarter_id,
            year,
            quarter,
            row,
        });
    }

    let mut observations = Vec::new();

    for (bank_id, mut series) in by_bank {
        series.sort_by_key(|p| p.quarter_id);
        series.dedup_by_key(|p| p.quarter_id);

        // Pass 1: de-accumulate YTD interest expense into annualized quarterly deposit rate r_{i,t}^{dep}.
        let mut dep_rates: Vec<(i32, i32, &str, f64, f64)> = Vec::with_capacity(series.len());
        for i in 0..series.len() {
            let cur = &series[i];
            let Some(ie_ytd) = cur.row.interest_expense_ytd else {
                continue;
            };
            if !ie_ytd.is_finite() {
                continue;
            }
            let prev_opt = if i > 0 && series[i - 1].quarter_id == cur.quarter_id - 1 {
                Some(&series[i - 1])
            } else {
                None
            };

            let ie_q = if cur.quarter == 1 {
                ie_ytd
            } else {
                match prev_opt.and_then(|p| p.row.interest_expense_ytd) {
                    Some(prev_ie) if prev_ie.is_finite() => ie_ytd - prev_ie,
                    _ => continue,
                }
            };

            let avg_dep = match prev_opt {
                Some(p)
                    if cur.row.total_deposits >= 0.0
                        && p.row.total_deposits >= 0.0
                        && cur.row.total_deposits + p.row.total_deposits > 0.0 =>
                {
                    0.5 * (cur.row.total_deposits + p.row.total_deposits)
                }
                _ if cur.row.total_deposits > 0.0 => cur.row.total_deposits,
                _ => continue,
            };

            let dep_rate = 4.0 * ie_q / avg_dep;
            if !dep_rate.is_finite() {
                continue;
            }
            let weight_dep = prev_opt
                .map(|p| p.row.total_deposits)
                .filter(|&d| d > 0.0)
                .unwrap_or(cur.row.total_deposits);
            dep_rates.push((
                cur.quarter_id,
                cur.year,
                cur.row.state.as_str(),
                dep_rate,
                weight_dep,
            ));
        }

        // Pass 2: compute quarterly change delta_r_dep and attach benchmark shocks, lags, and HHI.
        for i in 1..dep_rates.len() {
            let (qid, year, state, r_cur, weight_dep) = dep_rates[i];
            let (prev_qid, _, _, r_prev, _) = dep_rates[i - 1];
            if prev_qid != qid - 1 {
                continue;
            }
            let Some(&dr_0) = delta_rate_map.get(&qid) else {
                continue;
            };
            let mut lags_vec = Vec::with_capacity(num_lags);
            let mut lags_ok = true;
            for l in 1..=num_lags {
                match delta_rate_map.get(&(qid - (l as i32))) {
                    Some(&dr_l) => lags_vec.push(dr_l),
                    None => {
                        lags_ok = false;
                        break;
                    }
                }
            }
            if !lags_ok {
                continue;
            }
            let Some(bank_hhi) = lookup_state_hhi(state, year) else {
                continue;
            };

            observations.push(DepositPanelObs {
                bank_id,
                quarter_id: qid,
                outcome: r_cur - r_prev,
                delta_rate: dr_0,
                lagged_delta_rates: lags_vec,
                bank_hhi,
                weight: if weight_dep > 0.0 {
                    Some(weight_dep)
                } else {
                    None
                },
                controls: Vec::new(),
            });
        }
    }

    Ok(DepositPanel {
        observations,
        control_names: Vec::new(),
    })
}
