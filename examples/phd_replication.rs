//! Worked PhD Empirical Replication & Monte Carlo Size/Power Study for `depositbeta-rs`.
//!
//! Run from the workspace root with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Contents:
//! - **Part A (Monte Carlo Finite-Sample Study):**
//!   - Table 1: Bias, RMSE, empirical SD, mean two-way SE, 95% CI coverage (two-way CGM vs.
//!     naive one-way bank clustering), and PSD projection rate across three panel sizes under
//!     two-way error dependence (bank AR(1) serial correlation + quarter-level slope shock).
//!   - Table 2: Finite-sample size ($\Delta\gamma = 0$) and power ($\Delta\gamma < 0$) of the
//!     two-way cluster Wald $F$-test for $H_0: \gamma^+ = \gamma^-$ across sample sizes.
//! - **Part B (Worked Empirical & Policy Exercise):**
//!   - Table 3: Multi-specification DSS (2017/2021) deposit-channel pass-through regressions
//!     (`sym-bank`, `asym-bank`, `asym-twfe`, `asym-twfe` WLS with `fixest` SSC), plus
//!     restricted Webb-6 Wild Cluster Bootstrap and pass-through evaluated at HHI p25/mean/p75.
//!   - Table 4: Bank-specific expense betas (DSS 2021) and JMPS (2023) MTM/run-solvency policy
//!     counterfactual across three regimes (Baseline, Fire-Sale + FHLB Seniority, DSS Franchise
//!     Offset) with critical rate-shock thresholds.
//!   - Table 5 (when public FDIC extracts are available locally): Real FDIC Call Report + SOD
//!     HHI + U.S. Treasury 2Y validation (`2022Q2--2026Q1`).

#![forbid(unsafe_code)]

use std::env;
use std::path::PathBuf;
use std::thread;
use std::time::Instant;

use depositbeta_core::cluster::{wild_cluster_bootstrap, ClusterVcovConfig, VcovType};
use depositbeta_core::dss::{
    build_panel_from_fdic, estimate_bank_specific_betas, estimate_dss, split_rate_change,
    DepositPanel, DepositPanelObs, DssConfig, DssEstimationResult, DssModelSpec,
};
use depositbeta_core::error::{DepositbetaError, Result};
use depositbeta_core::io::{load_call_reports_csv, load_sod_hhi_csv, load_ust_quarterly_rates_csv};
use depositbeta_core::jmps::{
    compute_system_solvency_thresholds, simulate_solvency_grid, FranchiseOffsetConfig, JmpsConfig,
    PricingModel, SolvencyGridResult,
};
use depositbeta_core::linalg::{qr_ols_solve, Matrix, NeumaierSum};
use depositbeta_core::rng::Rng;
use depositbeta_core::synth::{
    generate_dss_panel, generate_jmps_banks, SyntheticDssDgp, SyntheticJmpsConfig,
};
use depositbeta_core::twfe::{demean_system, FixedEffectMode, TwfeConfig};
use depositbeta_core::{WildBootstrapConfig, WildBootstrapWeights};

const MC_REPS: usize = 400;
const ALPHA: f64 = 0.05;
const TRUE_BETA_HIKE: f64 = 0.42;
const TRUE_BETA_CUT: f64 = 0.58;
const TRUE_GAMMA_HIKE: f64 = -0.25;
const TRUE_GAMMA_CUT: f64 = -0.10;
const TRUE_THETA_HHI: f64 = -0.002;
const HHI_MEAN: f64 = 0.315;
const BASE_QUARTER_ID: i32 = 2015 * 4;

#[derive(Debug, Clone, Copy)]
struct SampleGrid {
    label: &'static str,
    n_banks: usize,
    n_quarters: usize,
}

#[derive(Debug, Clone, Copy)]
struct McDgpParams {
    n_banks: usize,
    n_quarters: usize,
    gamma_hike: f64,
    gamma_cut: f64,
    sigma_bank_fe: f64,
    sigma_time_fe: f64,
    sigma_bank_ar: f64,
    rho_bank_ar: f64,
    sigma_time_slope: f64,
    sigma_eps: f64,
    dropout_prob: f64,
}

impl McDgpParams {
    fn baseline(n_banks: usize, n_quarters: usize, gamma_hike: f64, gamma_cut: f64) -> Self {
        Self {
            n_banks,
            n_quarters,
            gamma_hike,
            gamma_cut,
            sigma_bank_fe: 0.005,
            sigma_time_fe: 0.003,
            sigma_bank_ar: 0.0009,
            rho_bank_ar: 0.45,
            sigma_time_slope: 0.0005,
            sigma_eps: 0.0012,
            dropout_prob: 0.05,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct McRepOutcome {
    n_obs: usize,
    est_hike: f64,
    se_tw_hike: f64,
    covered_tw_hike: bool,
    covered_bank_hike: bool,
    est_cut: f64,
    se_tw_cut: f64,
    covered_tw_cut: bool,
    covered_bank_cut: bool,
    psd_projected: bool,
}

#[derive(Debug, Clone)]
struct ParamSummary {
    bias: f64,
    rmse: f64,
    emp_sd: f64,
    mean_se: f64,
    cov_tw: f64,
    cov_bank: f64,
}

#[derive(Debug, Clone)]
struct McGridSummary {
    label: &'static str,
    n_banks: usize,
    n_quarters: usize,
    mean_n_obs: f64,
    psd_rate: f64,
    hike: ParamSummary,
    cut: ParamSummary,
}

#[derive(Debug, Clone)]
struct PowerCell {
    reject_rate_tw: f64,
    reject_rate_bank: f64,
    mean_se_diff: f64,
}

#[derive(Debug, Clone)]
struct PowerRow {
    label: &'static str,
    n_banks: usize,
    n_quarters: usize,
    cells: Vec<PowerCell>,
}

fn generate_mc_panel(params: &McDgpParams, seed: u64) -> DepositPanel {
    let mut rng = Rng::seed_from_u64(seed);
    let pre_lags = 3usize;
    let total_t = params.n_quarters + pre_lags;
    let mut delta_rates = Vec::with_capacity(total_t);
    for t in 0..total_t {
        let phase = (t as f64) * std::f64::consts::TAU / 12.0;
        let base = 0.006 * phase.sin();
        let noise = 0.0015 * rng.standard_normal();
        delta_rates.push((base + noise).clamp(-0.015, 0.015));
    }

    let time_fe: Vec<f64> = (0..params.n_quarters)
        .map(|_| params.sigma_time_fe * rng.standard_normal())
        .collect();
    // Quarter-level slope shock orthogonal to bank/quarter intercepts; induces genuine
    // cross-sectional correlation in regressors' scores within quarter t.
    let time_slope_shock: Vec<f64> = (0..params.n_quarters)
        .map(|_| params.sigma_time_slope * rng.standard_normal())
        .collect();

    let bank_fe: Vec<f64> = (0..params.n_banks)
        .map(|_| params.sigma_bank_fe * rng.standard_normal())
        .collect();
    let bank_hhi_base: Vec<f64> = (0..params.n_banks)
        .map(|_| rng.uniform(0.08, 0.55))
        .collect();

    let ar_innov_scale =
        params.sigma_bank_ar * (1.0 - params.rho_bank_ar * params.rho_bank_ar).sqrt();
    let mut observations = Vec::with_capacity(params.n_banks * params.n_quarters);

    for i in 0..params.n_banks {
        let bank_id = 100_000 + (i as u64);
        let mut eta = params.sigma_bank_ar * rng.standard_normal();
        for t in 0..params.n_quarters {
            eta = params.rho_bank_ar * eta + ar_innov_scale * rng.standard_normal();
            if params.dropout_prob > 0.0 && rng.next_f64() < params.dropout_prob {
                continue;
            }
            let rt_idx = t + pre_lags;
            let dr = delta_rates[rt_idx];
            let (dr_pos, dr_neg) = split_rate_change(dr);
            let hhi = (bank_hhi_base[i] + 0.025 * rng.standard_normal()).clamp(0.04, 0.95);
            let eps = params.sigma_eps * rng.standard_normal();

            // Composite two-way clustered error: bank AR(1) + quarter HHI-slope shock + white noise.
            let u_it = eta + time_slope_shock[t] * (hhi - HHI_MEAN) + eps;
            let outcome = bank_fe[i]
                + time_fe[t]
                + TRUE_BETA_HIKE * dr_pos
                + TRUE_BETA_CUT * dr_neg
                + params.gamma_hike * (dr_pos * hhi)
                + params.gamma_cut * (dr_neg * hhi)
                + TRUE_THETA_HHI * hhi
                + u_it;

            observations.push(DepositPanelObs {
                bank_id,
                quarter_id: BASE_QUARTER_ID + (t as i32),
                outcome,
                delta_rate: dr,
                lagged_delta_rates: Vec::new(),
                bank_hhi: hhi,
                weight: None,
                controls: Vec::new(),
            });
        }
    }

    DepositPanel {
        observations,
        control_names: Vec::new(),
    }
}

fn run_single_replication(params: &McDgpParams, seed: u64) -> Result<McRepOutcome> {
    let panel = generate_mc_panel(params, seed);
    let twfe_cfg = TwfeConfig {
        mode: FixedEffectMode::BankAndTime,
        num_threads: 1,
        ..TwfeConfig::default()
    };

    let cfg_tw = DssConfig {
        spec: DssModelSpec::AsymmetricTwoWayFe,
        num_lags: 0,
        include_hhi_main_effect: true,
        weighted: false,
        alpha: ALPHA,
        twfe: twfe_cfg.clone(),
        vcov: ClusterVcovConfig::stata_reghdfe(),
    };
    let res_tw = estimate_dss(&panel, &cfg_tw)?;

    let cfg_bank = DssConfig {
        spec: DssModelSpec::AsymmetricTwoWayFe,
        num_lags: 0,
        include_hhi_main_effect: true,
        weighted: false,
        alpha: ALPHA,
        twfe: twfe_cfg,
        vcov: ClusterVcovConfig {
            vcov_type: VcovType::ClusterBank,
            ..ClusterVcovConfig::stata_reghdfe()
        },
    };
    let res_bank = estimate_dss(&panel, &cfg_bank)?;

    let c_tw_hike = res_tw
        .coefficients
        .first()
        .ok_or(DepositbetaError::EmptyInput {
            context: "mc hike coef (tw)",
        })?;
    let c_tw_cut = res_tw
        .coefficients
        .get(1)
        .ok_or(DepositbetaError::EmptyInput {
            context: "mc cut coef (tw)",
        })?;
    let c_b_hike = res_bank
        .coefficients
        .first()
        .ok_or(DepositbetaError::EmptyInput {
            context: "mc hike coef (bank)",
        })?;
    let c_b_cut = res_bank
        .coefficients
        .get(1)
        .ok_or(DepositbetaError::EmptyInput {
            context: "mc cut coef (bank)",
        })?;

    Ok(McRepOutcome {
        n_obs: res_tw.n_obs,
        est_hike: c_tw_hike.estimate,
        se_tw_hike: c_tw_hike.std_error,
        covered_tw_hike: c_tw_hike.ci_lower <= params.gamma_hike
            && params.gamma_hike <= c_tw_hike.ci_upper,
        covered_bank_hike: c_b_hike.ci_lower <= params.gamma_hike
            && params.gamma_hike <= c_b_hike.ci_upper,
        est_cut: c_tw_cut.estimate,
        se_tw_cut: c_tw_cut.std_error,
        covered_tw_cut: c_tw_cut.ci_lower <= params.gamma_cut
            && params.gamma_cut <= c_tw_cut.ci_upper,
        covered_bank_cut: c_b_cut.ci_lower <= params.gamma_cut
            && params.gamma_cut <= c_b_cut.ci_upper,
        psd_projected: res_tw.vcov.psd_projected,
    })
}

fn run_mc_batch(params: &McDgpParams, base_seed: u64, n_reps: usize) -> Result<Vec<McRepOutcome>> {
    let n_workers = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(n_reps.max(1));
    let master_rng = Rng::seed_from_u64(base_seed);
    let seeds: Vec<u64> = (0..n_reps)
        .map(|r| master_rng.split_stream(r as u64).next_u64())
        .collect();

    let chunk_size = n_reps.div_ceil(n_workers);
    let chunk_results: Vec<Result<Vec<McRepOutcome>>> = thread::scope(|scope| {
        let handles: Vec<_> = seeds
            .chunks(chunk_size)
            .map(|seed_chunk| {
                scope.spawn(move || -> Result<Vec<McRepOutcome>> {
                    let mut out = Vec::with_capacity(seed_chunk.len());
                    for &s in seed_chunk {
                        out.push(run_single_replication(params, s)?);
                    }
                    Ok(out)
                })
            })
            .collect();

        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(res) => res,
                Err(_) => Err(DepositbetaError::NumericalInstability {
                    context: "phd_replication::run_mc_batch",
                    detail: "worker thread terminated unexpectedly".to_string(),
                }),
            })
            .collect()
    });

    let mut all = Vec::with_capacity(n_reps);
    for chunk in chunk_results {
        all.extend(chunk?);
    }
    Ok(all)
}

fn summarize_param(
    ests: &[f64],
    ses: &[f64],
    cov_tw: &[bool],
    cov_bank: &[bool],
    truth: f64,
) -> ParamSummary {
    let r = ests.len() as f64;
    let mut sum_est = NeumaierSum::new();
    let mut sum_sq_err = NeumaierSum::new();
    let mut sum_se = NeumaierSum::new();
    let mut n_tw = 0usize;
    let mut n_bank = 0usize;
    for i in 0..ests.len() {
        let err = ests[i] - truth;
        sum_est.add(ests[i]);
        sum_sq_err.add(err * err);
        sum_se.add(ses[i]);
        if cov_tw[i] {
            n_tw += 1;
        }
        if cov_bank[i] {
            n_bank += 1;
        }
    }
    let mean_est = sum_est.total() / r;
    let mut sum_var = NeumaierSum::new();
    for &e in ests {
        let d = e - mean_est;
        sum_var.add(d * d);
    }
    let emp_sd = if ests.len() > 1 {
        (sum_var.total() / ((ests.len() - 1) as f64)).sqrt()
    } else {
        0.0
    };
    ParamSummary {
        bias: mean_est - truth,
        rmse: (sum_sq_err.total() / r).sqrt(),
        emp_sd,
        mean_se: sum_se.total() / r,
        cov_tw: (n_tw as f64) / r,
        cov_bank: (n_bank as f64) / r,
    }
}

fn run_mc_power_cell(
    params: &McDgpParams,
    base_seed: u64,
    n_reps: usize,
) -> Result<(f64, f64, f64)> {
    let n_workers = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(n_reps.max(1));
    let master_rng = Rng::seed_from_u64(base_seed);
    let seeds: Vec<u64> = (0..n_reps)
        .map(|r| master_rng.split_stream(r as u64).next_u64())
        .collect();
    let chunk_size = n_reps.div_ceil(n_workers);

    let chunks: Vec<Result<(usize, usize, f64)>> = thread::scope(|scope| {
        let handles: Vec<_> = seeds
            .chunks(chunk_size)
            .map(|seed_chunk| {
                scope.spawn(move || -> Result<(usize, usize, f64)> {
                    let twfe_cfg = TwfeConfig {
                        mode: FixedEffectMode::BankAndTime,
                        num_threads: 1,
                        ..TwfeConfig::default()
                    };
                    let cfg_tw = DssConfig {
                        spec: DssModelSpec::AsymmetricTwoWayFe,
                        num_lags: 0,
                        include_hhi_main_effect: true,
                        weighted: false,
                        alpha: ALPHA,
                        twfe: twfe_cfg.clone(),
                        vcov: ClusterVcovConfig::stata_reghdfe(),
                    };
                    let cfg_bank = DssConfig {
                        spec: DssModelSpec::AsymmetricTwoWayFe,
                        num_lags: 0,
                        include_hhi_main_effect: true,
                        weighted: false,
                        alpha: ALPHA,
                        twfe: twfe_cfg,
                        vcov: ClusterVcovConfig {
                            vcov_type: VcovType::ClusterBank,
                            ..ClusterVcovConfig::stata_reghdfe()
                        },
                    };
                    let mut rej_tw = 0usize;
                    let mut rej_bank = 0usize;
                    let mut se_sum = NeumaierSum::new();
                    for &s in seed_chunk {
                        let panel = generate_mc_panel(params, s);
                        let res_tw = estimate_dss(&panel, &cfg_tw)?;
                        let res_bank = estimate_dss(&panel, &cfg_bank)?;
                        if let Some(ref w) = res_tw.hhi_symmetry_test {
                            if w.p_value_f < ALPHA {
                                rej_tw += 1;
                            }
                            if let Some(se) = w.contrast_se {
                                se_sum.add(se);
                            }
                        }
                        if let Some(ref w) = res_bank.hhi_symmetry_test {
                            if w.p_value_f < ALPHA {
                                rej_bank += 1;
                            }
                        }
                    }
                    Ok((rej_tw, rej_bank, se_sum.total()))
                })
            })
            .collect();

        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(res) => res,
                Err(_) => Err(DepositbetaError::NumericalInstability {
                    context: "phd_replication::run_mc_power_cell",
                    detail: "worker thread terminated unexpectedly".to_string(),
                }),
            })
            .collect()
    });

    let mut total_tw = 0usize;
    let mut total_bank = 0usize;
    let mut total_se = NeumaierSum::new();
    for ch in chunks {
        let (rt, rb, ss) = ch?;
        total_tw += rt;
        total_bank += rb;
        total_se.add(ss);
    }
    let r = n_reps as f64;
    Ok((
        (total_tw as f64) / r,
        (total_bank as f64) / r,
        total_se.total() / r,
    ))
}

fn sorted_quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

fn sig_stars(p: f64) -> &'static str {
    if p < 0.01 {
        "^{***}"
    } else if p < 0.05 {
        "^{**}"
    } else if p < 0.10 {
        "^{*}"
    } else {
        ""
    }
}

fn fmt_coef_cell(res: &DssEstimationResult, name: &str) -> (String, String) {
    match res.coefficients.iter().find(|c| c.name == name) {
        Some(c) => {
            let stars = sig_stars(c.p_value);
            let est = if stars.is_empty() {
                format!("{:.4}", c.estimate)
            } else {
                format!("{:.4}${stars}$", c.estimate)
            };
            (est, format!("({:.4})", c.std_error))
        }
        None => ("---".to_string(), String::new()),
    }
}

fn print_latex_mc_table(summaries: &[McGridSummary]) {
    println!("% =======================================================================");
    println!("% Table 1: Monte Carlo Finite-Sample Performance (Asymmetric TWFE)");
    println!("% =======================================================================");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\caption{{Monte Carlo Finite-Sample Properties of Asymmetric TWFE Deposit-Channel Estimator ($R = {MC_REPS}$ Replications)}}");
    println!("\\label{{tab:mc_finite_sample}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{lrrrrrrrrr}}");
    println!("\\toprule");
    println!("Panel $(N_I, N_T)$ & $\\bar{{N}}$ & Param & Truth & Bias & RMSE & Emp.\\ SD & Mean SE & Cov.\\ TW & Cov.\\ Bank \\\\");
    println!("\\midrule");
    for s in summaries {
        println!(
            "{} $({}, {})$ & {:.0} & $\\gamma^+$ & {:.2} & {:+.4} & {:.4} & {:.4} & {:.4} & {:.1}\\% & {:.1}\\% \\\\",
            s.label,
            s.n_banks,
            s.n_quarters,
            s.mean_n_obs,
            TRUE_GAMMA_HIKE,
            s.hike.bias,
            s.hike.rmse,
            s.hike.emp_sd,
            s.hike.mean_se,
            100.0 * s.hike.cov_tw,
            100.0 * s.hike.cov_bank,
        );
        println!(
            "\\quad (PSD: {:.1}\\%) & & $\\gamma^-$ & {:.2} & {:+.4} & {:.4} & {:.4} & {:.4} & {:.1}\\% & {:.1}\\% \\\\",
            100.0 * s.psd_rate,
            TRUE_GAMMA_CUT,
            s.cut.bias,
            s.cut.rmse,
            s.cut.emp_sd,
            s.cut.mean_se,
            100.0 * s.cut.cov_tw,
            100.0 * s.cut.cov_bank,
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{minipage}}{{0.96\\linewidth}}");
    println!("\\footnotesize \\textit{{Notes:}} Unbalanced panels (5\\% random attrition) generated with bank AR(1) serial correlation ($\\rho_I = 0.45$, $\\sigma_{{\\text{{AR}}}} = 0.0009$), quarter-level HHI slope shock ($\\sigma_{{\\nu}} = 0.0005$), and idiosyncratic noise ($\\sigma_{{\\varepsilon}} = 0.0012$). Cov.\\ TW reports empirical 95\\% CI coverage using Cameron--Gelbach--Miller (2011) / \\texttt{{reghdfe}} two-way clustering; Cov.\\ Bank reports naive one-way bank clustering. PSD denotes the share of replications where raw $\\widehat{{V}}_{{\\text{{TW}}}}$ had a negative eigenvalue and required Jacobi spectral projection.");
    println!("\\end{{minipage}}");
    println!("\\end{{table}}\n");
}

fn print_latex_power_table(deltas: &[f64], rows: &[PowerRow]) {
    println!("% =======================================================================");
    println!("% Table 2: Finite-Sample Size and Power of H0: gamma+ = gamma-");
    println!("% =======================================================================");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\caption{{Empirical Size ($\\Delta\\gamma = 0$) and Power ($\\Delta\\gamma < 0$) at Nominal 5\\% Level ($R = {MC_REPS}$ Replications)}}");
    println!("\\label{{tab:mc_size_power}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{lccccc}}");
    println!("\\toprule");
    print!("Panel $(N_I, N_T)$ / Estimator");
    for &dg in deltas {
        if dg.abs() < 1e-12 {
            print!(" & Size ($0.00$)");
        } else {
            print!(" & $\\Delta\\gamma = {dg:.2}$");
        }
    }
    println!(" \\\\");
    println!("\\midrule");
    for row in rows {
        print!(
            "{} $({}, {})$ -- TWFE CGM",
            row.label, row.n_banks, row.n_quarters
        );
        for c in &row.cells {
            print!(" & {:.3}", c.reject_rate_tw);
        }
        println!(" \\\\");
        print!("\\quad (Naive Bank-Only SE)");
        for c in &row.cells {
            print!(" & {:.3}", c.reject_rate_bank);
        }
        println!(" \\\\");
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{minipage}}{{0.96\\linewidth}}");
    println!("\\footnotesize \\textit{{Notes:}} Entries report rejection frequencies of the Wald $F$-test for $H_0: \\gamma^+ - \\gamma^- = 0$ at nominal $\\alpha = 0.05$ with $\\nu = \\min(G_I, G_T) - 1$ (two-way CGM) or $\\nu = G_I - 1$ (bank-only). $\\gamma^-$ is fixed at $-0.10$ and $\\gamma^+ = -0.10 + \\Delta\\gamma$. Under $\\Delta\\gamma = 0$, the target size is $0.050$.");
    println!("\\end{{minipage}}");
    println!("\\end{{table}}\n");
}

fn print_latex_dss_table(
    specs: &[(&str, &DssEstimationResult)],
    wcb_analytical_p: f64,
    wcb_p: f64,
    wcb_obs_stat: f64,
    wcb_dim: &str,
) {
    println!("% =======================================================================");
    println!("% Table 3: Multi-Specification DSS (2017/2021) Pass-Through Table");
    println!("% =======================================================================");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\caption{{Deposit-Channel Pass-Through Estimates Across Fixed-Effect, Weighting, and Inference Specifications}}");
    println!("\\label{{tab:dss_empirical}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{lcccc}}");
    println!("\\toprule");
    println!(
        " & {} & {} & {} & {} \\\\",
        specs[0].0, specs[1].0, specs[2].0, specs[3].0
    );
    println!("\\midrule");

    let rows = [
        ("delta_r_lag0", "$\\Delta r_t$"),
        ("delta_r_x_hhi_lag0", "$\\Delta r_t \\times H_{it}$"),
        ("delta_r_hike_lag0", "$\\Delta r_t^+$"),
        ("delta_r_cut_lag0", "$\\Delta r_t^-$"),
        ("delta_r_hike_x_hhi_lag0", "$\\Delta r_t^+ \\times H_{it}$"),
        ("delta_r_cut_x_hhi_lag0", "$\\Delta r_t^- \\times H_{it}$"),
        ("bank_hhi", "$H_{it}$"),
    ];

    for (key, label) in rows {
        let c0 = fmt_coef_cell(specs[0].1, key);
        let c1 = fmt_coef_cell(specs[1].1, key);
        let c2 = fmt_coef_cell(specs[2].1, key);
        let c3 = fmt_coef_cell(specs[3].1, key);
        if c0.0 == "---" && c1.0 == "---" && c2.0 == "---" && c3.0 == "---" {
            continue;
        }
        println!("{label} & {} & {} & {} & {} \\\\", c0.0, c1.0, c2.0, c3.0);
        println!(" & {} & {} & {} & {} \\\\", c0.1, c1.1, c2.1, c3.1);
    }

    println!("\\midrule");
    println!("Bank FE & Yes & Yes & Yes & Yes \\\\");
    println!("Quarter FE & No & No & Yes & Yes \\\\");
    println!("Weights & OLS & OLS & OLS & WLS \\\\");
    println!("Two-Way SSC & \\texttt{{reghdfe}} & \\texttt{{reghdfe}} & \\texttt{{reghdfe}} & \\texttt{{fixest}} \\\\");
    println!(
        "Observations ($N$) & {} & {} & {} & {} \\\\",
        specs[0].1.n_obs, specs[1].1.n_obs, specs[2].1.n_obs, specs[3].1.n_obs
    );
    println!(
        "Banks / Quarters & {}/{} & {}/{} & {}/{} & {}/{} \\\\",
        specs[0].1.n_banks,
        specs[0].1.n_quarters,
        specs[1].1.n_banks,
        specs[1].1.n_quarters,
        specs[2].1.n_banks,
        specs[2].1.n_quarters,
        specs[3].1.n_banks,
        specs[3].1.n_quarters,
    );
    println!(
        "Singletons Dropped & {} & {} & {} & {} \\\\",
        specs[0].1.dropped_singletons,
        specs[1].1.dropped_singletons,
        specs[2].1.dropped_singletons,
        specs[3].1.dropped_singletons,
    );
    println!(
        "Within $R^2$ & {:.4} & {:.4} & {:.4} & {:.4} \\\\",
        specs[0].1.r2_within, specs[1].1.r2_within, specs[2].1.r2_within, specs[3].1.r2_within,
    );
    println!(
        "Overall $R^2$ & {:.4} & {:.4} & {:.4} & {:.4} \\\\",
        specs[0].1.r2_full, specs[1].1.r2_full, specs[2].1.r2_full, specs[3].1.r2_full,
    );
    let sym_p = |r: &DssEstimationResult| -> String {
        r.hhi_symmetry_test
            .as_ref()
            .map(|w| format!("{:.4}", w.p_value_f))
            .unwrap_or_else(|| "---".to_string())
    };
    println!(
        "Wald $p$ ($\\gamma^+ = \\gamma^-$) & {} & {} & {} & {} \\\\",
        sym_p(specs[0].1),
        sym_p(specs[1].1),
        sym_p(specs[2].1),
        sym_p(specs[3].1),
    );
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{minipage}}{{0.96\\linewidth}}");
    println!("\\footnotesize \\textit{{Notes:}} Two-way bank and quarter cluster-robust standard errors in parentheses. $^{{***}} p<0.01$, $^{{**}} p<0.05$, $^{{*}} p<0.10$. Column (3) restricted Webb-6 Wild Cluster Bootstrap (399 draws, dimension \\texttt{{{wcb_dim}}}) for $H_0: \\gamma^+ - \\gamma^- = 0$: $|t_{{\\text{{obs}}}}| = {wcb_obs_stat:.3}$, analytical $F$ $p = {wcb_analytical_p:.4}$, WCB $p = {wcb_p:.4}$. Panel calibrated via \\texttt{{generate\\_dss\\_panel}} (200 banks $\\times$ 40 quarters, 4\\% attrition, seed \\texttt{{2026\\_0401}}).");
    println!("\\end{{minipage}}");
    println!("\\end{{table}}\n");
}

fn print_latex_jmps_table(regimes: &[(&str, &SolvencyGridResult)], scale_billions: f64) {
    println!("% =======================================================================");
    println!("% Table 4: JMPS (2023) Policy Counterfactual Stress-Test Grid");
    println!("% =======================================================================");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\caption{{JMPS (2023) Uninsured-Deposit Run Solvency Across Policy Counterfactuals (1,500 Banks)}}");
    println!("\\label{{tab:jmps_counterfactual}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{lrrrrrr}}");
    println!("\\toprule");
    println!("Regime / Shock & Run $s$ & MTM Loss (\\$B) & MTM Insolv. & Run Insolv. & Asset Share & DIF Shortfall (\\$B) \\\\");
    println!("\\midrule");
    for (r_idx, (label, grid)) in regimes.iter().enumerate() {
        if r_idx > 0 {
            println!("\\midrule");
        }
        for cell in &grid.cells {
            if !(cell.rate_shock_bps == 200.0 || cell.rate_shock_bps == 400.0) {
                continue;
            }
            if cell.run_fraction == 0.0 {
                continue;
            }
            println!(
                "{} ($+{:.0}$ bps) & {:.0}\\% & {:.1} & {} & {} & {:.1}\\% & {:.1} \\\\",
                label,
                cell.rate_shock_bps,
                100.0 * cell.run_fraction,
                cell.total_mtm_loss / scale_billions,
                cell.n_mtm_insolvent,
                cell.n_run_insolvent,
                100.0 * cell.run_insolvent_asset_share,
                cell.total_insured_shortfall / scale_billions,
            );
        }
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{minipage}}{{0.96\\linewidth}}");
    println!("\\footnotesize \\textit{{Notes:}} Synthetic cross-section of 1,500 banks calibrated to Q1 2022 FDIC Call Reports (assets in \\$ thousands converted to \\$ billions). Baseline uses JMPS Eq.\\ (2) ($\\phi = 0$, $\\psi = 0$, $\\omega_{{\\text{{DF}}}} = 0$). Fire-Sale + Seniority sets $\\phi = 0.05$ and $\\psi = 1$ (FHLB super-lien). DSS Franchise Offset adds $\\omega_{{\\text{{DF}}}} = 0.50$, $T_{{\\text{{eff}}}} = 8.0$ years, and bank-specific deposit betas.");
    println!("\\end{{minipage}}");
    println!("\\end{{table}}\n");
}

fn print_latex_fdic_table(bank_fe: &DssEstimationResult, twfe: &DssEstimationResult) {
    println!("% =======================================================================");
    println!("% Table 5: Real FDIC Empirical Validation (2022Q2--2026Q1, UST 2Y)");
    println!("% =======================================================================");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\caption{{Empirical Validation on Public FDIC Call Reports, SOD HHI, and U.S.\\ Treasury 2Y Yields (2022Q2--2026Q1)}}");
    println!("\\label{{tab:real_fdic}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{lcc}}");
    println!("\\toprule");
    println!(" & (1) Asym.\\ Bank FE & (2) Asym.\\ TWFE \\\\");
    println!("\\midrule");
    for (key, label) in [
        ("delta_r_hike_lag0", "$\\Delta r_t^+$"),
        ("delta_r_cut_lag0", "$\\Delta r_t^-$"),
        ("delta_r_hike_x_hhi_lag0", "$\\Delta r_t^+ \\times H_{it}$"),
        ("delta_r_cut_x_hhi_lag0", "$\\Delta r_t^- \\times H_{it}$"),
        ("bank_hhi", "$H_{it}$"),
    ] {
        let c0 = fmt_coef_cell(bank_fe, key);
        let c1 = fmt_coef_cell(twfe, key);
        println!("{label} & {} & {} \\\\", c0.0, c1.0);
        println!(" & {} & {} \\\\", c0.1, c1.1);
    }
    println!("\\midrule");
    println!(
        "Observations ($N$, singletons dropped) & {} ({}) & {} ({}) \\\\",
        bank_fe.n_obs, bank_fe.dropped_singletons, twfe.n_obs, twfe.dropped_singletons
    );
    println!(
        "Banks / Quarters / Components & {}/{}/{} & {}/{}/{} \\\\",
        bank_fe.n_banks,
        bank_fe.n_quarters,
        bank_fe.connected_components,
        twfe.n_banks,
        twfe.n_quarters,
        twfe.connected_components,
    );
    println!(
        "Within $R^2$ / Overall $R^2$ & {:.4} / {:.4} & {:.4} / {:.4} \\\\",
        bank_fe.r2_within, bank_fe.r2_full, twfe.r2_within, twfe.r2_full
    );
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{minipage}}{{0.96\\linewidth}}");
    println!("\\footnotesize \\textit{{Notes:}} Two-way cluster-robust standard errors (\\texttt{{reghdfe}} convention) in parentheses. $^{{***}} p<0.01$, $^{{**}} p<0.05$, $^{{*}} p<0.10$. State-level deposit-weighted SOD HHI proxy lagged one year on $[0, 1]$ scale; quarterly interest expense flows de-accumulated from YTD FFIEC 031/041 items.");
    println!("\\end{{minipage}}");
    println!("\\end{{table}}\n");
}

type TwfeDesign = (Vec<u64>, Vec<i32>, Vec<f64>, Matrix);

fn build_twfe_design_matrix(panel: &DepositPanel) -> Result<TwfeDesign> {
    let n = panel.observations.len();
    let mut bank_ids = Vec::with_capacity(n);
    let mut time_ids = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut col_hike_hhi = Vec::with_capacity(n);
    let mut col_cut_hhi = Vec::with_capacity(n);
    let mut col_hhi = Vec::with_capacity(n);
    for obs in &panel.observations {
        let (dr_pos, dr_neg) = split_rate_change(obs.delta_rate);
        bank_ids.push(obs.bank_id);
        time_ids.push(obs.quarter_id);
        y.push(obs.outcome);
        col_hike_hhi.push(dr_pos * obs.bank_hhi);
        col_cut_hhi.push(dr_neg * obs.bank_hhi);
        col_hhi.push(obs.bank_hhi);
    }
    let x = Matrix::from_columns(&[col_hike_hhi, col_cut_hhi, col_hhi])?;
    Ok((bank_ids, time_ids, y, x))
}

fn main() -> Result<()> {
    let total_start = Instant::now();
    println!("==========================================================================");
    println!("depositbeta-rs — PhD Empirical Replication & Monte Carlo Power Study");
    println!("==========================================================================\n");

    let grids = [
        SampleGrid {
            label: "Small",
            n_banks: 40,
            n_quarters: 16,
        },
        SampleGrid {
            label: "Medium",
            n_banks: 100,
            n_quarters: 28,
        },
        SampleGrid {
            label: "Large",
            n_banks: 250,
            n_quarters: 40,
        },
    ];

    // -----------------------------------------------------------------------
    // Part A1: Finite-sample bias, RMSE, 95% CI coverage (Table 1)
    // -----------------------------------------------------------------------
    let mc_start = Instant::now();
    let mut mc_summaries = Vec::with_capacity(grids.len());
    for (g_idx, grid) in grids.iter().enumerate() {
        let params = McDgpParams::baseline(
            grid.n_banks,
            grid.n_quarters,
            TRUE_GAMMA_HIKE,
            TRUE_GAMMA_CUT,
        );
        let seed = 2026_1229_u64.wrapping_add((g_idx as u64) * 100_000);
        let reps = run_mc_batch(&params, seed, MC_REPS)?;

        let est_h: Vec<f64> = reps.iter().map(|r| r.est_hike).collect();
        let se_h: Vec<f64> = reps.iter().map(|r| r.se_tw_hike).collect();
        let ct_h: Vec<bool> = reps.iter().map(|r| r.covered_tw_hike).collect();
        let cb_h: Vec<bool> = reps.iter().map(|r| r.covered_bank_hike).collect();

        let est_c: Vec<f64> = reps.iter().map(|r| r.est_cut).collect();
        let se_c: Vec<f64> = reps.iter().map(|r| r.se_tw_cut).collect();
        let ct_c: Vec<bool> = reps.iter().map(|r| r.covered_tw_cut).collect();
        let cb_c: Vec<bool> = reps.iter().map(|r| r.covered_bank_cut).collect();

        let mean_n = reps.iter().map(|r| r.n_obs as f64).sum::<f64>() / (reps.len() as f64);
        let psd_rate =
            (reps.iter().filter(|r| r.psd_projected).count() as f64) / (reps.len() as f64);

        mc_summaries.push(McGridSummary {
            label: grid.label,
            n_banks: grid.n_banks,
            n_quarters: grid.n_quarters,
            mean_n_obs: mean_n,
            psd_rate,
            hike: summarize_param(&est_h, &se_h, &ct_h, &cb_h, TRUE_GAMMA_HIKE),
            cut: summarize_param(&est_c, &se_c, &ct_c, &cb_c, TRUE_GAMMA_CUT),
        });
    }
    let mc_elapsed_ms = mc_start.elapsed().as_secs_f64() * 1e3;
    println!(
        "[Part A1] Baseline MC ({} grids x {} reps) completed in {:.1} ms.\n",
        grids.len(),
        MC_REPS,
        mc_elapsed_ms
    );
    print_latex_mc_table(&mc_summaries);

    // -----------------------------------------------------------------------
    // Part A2: Finite-sample size & power curve (Table 2)
    // -----------------------------------------------------------------------
    let pow_start = Instant::now();
    let deltas = [0.00_f64, -0.05, -0.10, -0.15, -0.25];
    let mut power_rows = Vec::with_capacity(grids.len());
    for (g_idx, grid) in grids.iter().enumerate() {
        let mut cells = Vec::with_capacity(deltas.len());
        for (d_idx, &dg) in deltas.iter().enumerate() {
            let params = McDgpParams::baseline(
                grid.n_banks,
                grid.n_quarters,
                TRUE_GAMMA_CUT + dg,
                TRUE_GAMMA_CUT,
            );
            let seed = 2026_9000_u64
                .wrapping_add((g_idx as u64) * 1_000_000)
                .wrapping_add((d_idx as u64) * 100_000);
            let (rej_tw, rej_bank, mean_se) = run_mc_power_cell(&params, seed, MC_REPS)?;
            cells.push(PowerCell {
                reject_rate_tw: rej_tw,
                reject_rate_bank: rej_bank,
                mean_se_diff: mean_se,
            });
        }
        power_rows.push(PowerRow {
            label: grid.label,
            n_banks: grid.n_banks,
            n_quarters: grid.n_quarters,
            cells,
        });
    }
    let pow_elapsed_ms = pow_start.elapsed().as_secs_f64() * 1e3;
    println!(
        "[Part A2] Size/power MC ({} grids x {} deltas x {} reps) completed in {:.1} ms.\n",
        grids.len(),
        deltas.len(),
        MC_REPS,
        pow_elapsed_ms
    );
    print_latex_power_table(&deltas, &power_rows);

    println!("% Diagnostics — Mean SE(gamma+ - gamma-) across power cells:");
    for row in &power_rows {
        let ses: Vec<String> = row
            .cells
            .iter()
            .map(|c| format!("{:.4}", c.mean_se_diff))
            .collect();
        println!(
            "%   {} ({}, {}): [{}]",
            row.label,
            row.n_banks,
            row.n_quarters,
            ses.join(", ")
        );
    }
    println!();

    // -----------------------------------------------------------------------
    // Part B1: Multi-specification DSS pass-through + WCB (Table 3)
    // -----------------------------------------------------------------------
    let dss_panel = generate_dss_panel(&SyntheticDssDgp {
        n_banks: 200,
        n_quarters: 40,
        dropout_prob: 0.04,
        seed: 2026_0401,
        ..SyntheticDssDgp::default()
    })?;

    let res_sym_bank = estimate_dss(
        &dss_panel,
        &DssConfig {
            spec: DssModelSpec::SymmetricBankFe,
            vcov: ClusterVcovConfig::stata_reghdfe(),
            ..DssConfig::default()
        },
    )?;
    let res_asym_bank = estimate_dss(
        &dss_panel,
        &DssConfig {
            spec: DssModelSpec::AsymmetricBankFe,
            vcov: ClusterVcovConfig::stata_reghdfe(),
            ..DssConfig::default()
        },
    )?;
    let res_asym_twfe = estimate_dss(
        &dss_panel,
        &DssConfig {
            spec: DssModelSpec::AsymmetricTwoWayFe,
            twfe: TwfeConfig {
                mode: FixedEffectMode::BankAndTime,
                ..TwfeConfig::default()
            },
            vcov: ClusterVcovConfig::stata_reghdfe(),
            ..DssConfig::default()
        },
    )?;
    let res_asym_wls = estimate_dss(
        &dss_panel,
        &DssConfig {
            spec: DssModelSpec::AsymmetricTwoWayFe,
            weighted: true,
            twfe: TwfeConfig {
                mode: FixedEffectMode::BankAndTime,
                ..TwfeConfig::default()
            },
            vcov: ClusterVcovConfig::fixest_default(),
            ..DssConfig::default()
        },
    )?;

    // Restricted Webb-6 Wild Cluster Bootstrap on Column (3) for H0: gamma+ - gamma- = 0.
    let (bank_ids, time_ids, y, x) = build_twfe_design_matrix(&dss_panel)?;
    let demeaned = demean_system(
        &bank_ids,
        &time_ids,
        &y,
        &x,
        None,
        &TwfeConfig {
            mode: FixedEffectMode::BankAndTime,
            ..TwfeConfig::default()
        },
    )?;
    let qr_sol = qr_ols_solve(&demeaned.x_tilde, &demeaned.y_tilde, None, 0.0)?;
    let r_mat = Matrix::from_vec(1, 3, vec![1.0, -1.0, 0.0])?;
    let wcb_res = wild_cluster_bootstrap(
        &demeaned.x_tilde,
        &demeaned.y_tilde,
        &qr_sol.coefficients,
        &qr_sol.bread,
        None,
        &demeaned.index,
        FixedEffectMode::BankAndTime,
        &ClusterVcovConfig::stata_reghdfe(),
        &r_mat,
        &[0.0],
        &WildBootstrapConfig {
            n_boot: 399,
            weight_dist: WildBootstrapWeights::Webb6,
            seed: 2026_0402,
            num_threads: 0,
        },
    )?;
    let wcb_analytical_p = res_asym_twfe
        .hhi_symmetry_test
        .as_ref()
        .map(|w| w.p_value_f)
        .unwrap_or(f64::NAN);

    print_latex_dss_table(
        &[
            ("(1) Sym.\\ Bank FE", &res_sym_bank),
            ("(2) Asym.\\ Bank FE", &res_asym_bank),
            ("(3) Asym.\\ TWFE", &res_asym_twfe),
            ("(4) Asym.\\ TWFE (WLS)", &res_asym_wls),
        ],
        wcb_analytical_p,
        wcb_res.p_value,
        wcb_res.observed_stat,
        wcb_res.bootstrapped_dimension,
    );

    println!("% Column (2) Cumulative Pass-Through at HHI Quantiles (p25, mean, p75):");
    for pt in &res_asym_bank.pass_through_summary {
        println!(
            "%   HHI = {:.3} | Hike B+ = {:.4} (SE {:.4}) | Cut B- = {:.4} (SE {:.4}) | Wedge = {:+.4} (SE {:.4})",
            pt.hhi_level,
            pt.hike_beta,
            pt.hike_se,
            pt.cut_beta.unwrap_or(f64::NAN),
            pt.cut_se.unwrap_or(f64::NAN),
            pt.asymmetry_wedge.unwrap_or(f64::NAN),
            pt.asymmetry_se.unwrap_or(f64::NAN),
        );
    }
    println!();

    // -----------------------------------------------------------------------
    // Part B2: DSS (2021) expense betas + JMPS (2023) policy counterfactual (Table 4)
    // -----------------------------------------------------------------------
    let bank_betas = estimate_bank_specific_betas(&dss_panel, 1, 20, 0.04, 8.0, 0)?;
    let mut betas_sorted: Vec<f64> = bank_betas.iter().map(|b| b.beta_symmetric).collect();
    betas_sorted.sort_by(f64::total_cmp);
    let mut dur_sorted: Vec<f64> = bank_betas.iter().map(|b| b.franchise_duration).collect();
    dur_sorted.sort_by(f64::total_cmp);
    println!(
        "% DSS (2021) Bank-Specific Expense Betas (N_banks = {}):",
        bank_betas.len()
    );
    println!(
        "%   beta_exp:       p25 = {:.4}, median = {:.4}, p75 = {:.4}",
        sorted_quantile(&betas_sorted, 0.25),
        sorted_quantile(&betas_sorted, 0.50),
        sorted_quantile(&betas_sorted, 0.75),
    );
    println!(
        "%   D_DF (8y, 4%):  p25 = {:.4}, median = {:.4}, p75 = {:.4}\n",
        sorted_quantile(&dur_sorted, 0.25),
        sorted_quantile(&dur_sorted, 0.50),
        sorted_quantile(&dur_sorted, 0.75),
    );

    let banks = generate_jmps_banks(&SyntheticJmpsConfig {
        n_banks: 1_500,
        seed: 2026_0311,
    })?;
    let shocks = [0.01_f64, 0.02, 0.03, 0.04];
    let runs = [0.0_f64, 0.5, 1.0];

    let cfg_base = JmpsConfig {
        pricing_model: PricingModel::DurationConvexity {
            enforce_monotone_convexity: true,
        },
        fire_sale_haircut: 0.0,
        senior_secured_wholesale: false,
        franchise_offset: FranchiseOffsetConfig::default(),
        ..JmpsConfig::default()
    };
    let cfg_fs = JmpsConfig {
        fire_sale_haircut: 0.05,
        senior_secured_wholesale: true,
        ..cfg_base
    };
    let cfg_df = JmpsConfig {
        franchise_offset: FranchiseOffsetConfig {
            weight: 0.50,
            effective_horizon: 8.0,
            default_deposit_beta: 0.35,
        },
        ..cfg_fs
    };

    let grid_base = simulate_solvency_grid(&banks, &shocks, &runs, &cfg_base)?;
    let grid_fs = simulate_solvency_grid(&banks, &shocks, &runs, &cfg_fs)?;
    let grid_df = simulate_solvency_grid(&banks, &shocks, &runs, &cfg_df)?;

    // Book values from generate_jmps_banks are in $ thousands; divide by 1e6 for $ billions.
    print_latex_jmps_table(
        &[
            ("Baseline JMPS", &grid_base),
            ("Fire-Sale + FHLB", &grid_fs),
            ("DSS Franchise Off.", &grid_df),
        ],
        1_000_000.0,
    );

    let thr_base = compute_system_solvency_thresholds(&banks, &cfg_base)?;
    let thr_fs = compute_system_solvency_thresholds(&banks, &cfg_fs)?;
    println!(
        "% Critical Rate-Shock Solvency Thresholds (in bps; finite banks within [0, 2500 bps]):"
    );
    for (label, thr) in [("Baseline JMPS", &thr_base), ("Fire-Sale + FHLB", &thr_fs)] {
        let mut mtm: Vec<f64> = thr
            .iter()
            .filter_map(|t| t.critical_shock_mtm_equity.map(|v| v * 10_000.0))
            .collect();
        let mut r50: Vec<f64> = thr
            .iter()
            .filter_map(|t| t.critical_shock_run_50pct.map(|v| v * 10_000.0))
            .collect();
        let mut r100: Vec<f64> = thr
            .iter()
            .filter_map(|t| t.critical_shock_run_100pct.map(|v| v * 10_000.0))
            .collect();
        mtm.sort_by(f64::total_cmp);
        r50.sort_by(f64::total_cmp);
        r100.sort_by(f64::total_cmp);
        println!(
            "%   {label}: MTM p10={:.0}/med={:.0} bps (n={}) | Run50 p10={:.0}/med={:.0} bps (n={}) | Run100 p10={:.0}/med={:.0} bps (n={})",
            sorted_quantile(&mtm, 0.10),
            sorted_quantile(&mtm, 0.50),
            mtm.len(),
            sorted_quantile(&r50, 0.10),
            sorted_quantile(&r50, 0.50),
            r50.len(),
            sorted_quantile(&r100, 0.10),
            sorted_quantile(&r100, 0.50),
            r100.len(),
        );
    }
    println!();

    // -----------------------------------------------------------------------
    // Part B3: Conditional real FDIC empirical validation (Table 5)
    // -----------------------------------------------------------------------
    let real_dir = env::var("DEPOSITBETA_REAL_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp/rust-econ-fleet/real_data"));
    let call_path = real_dir.join("fdic_call_reports_real.csv");
    let sod_path = real_dir.join("fdic_sod_hhi_real.csv");
    let ust_path = real_dir.join("ust_yield_curve_real.csv");

    if call_path.is_file() && sod_path.is_file() && ust_path.is_file() {
        let calls = load_call_reports_csv(&call_path)?;
        let sod = load_sod_hhi_csv(&sod_path)?;
        let ust = load_ust_quarterly_rates_csv(&ust_path, "2Y")?;
        let real_panel = build_panel_from_fdic(&calls, &sod, &ust, 0)?;
        let real_bank_fe = estimate_dss(
            &real_panel,
            &DssConfig {
                spec: DssModelSpec::AsymmetricBankFe,
                vcov: ClusterVcovConfig::stata_reghdfe(),
                ..DssConfig::default()
            },
        )?;
        let real_twfe = estimate_dss(
            &real_panel,
            &DssConfig {
                spec: DssModelSpec::AsymmetricTwoWayFe,
                twfe: TwfeConfig {
                    mode: FixedEffectMode::BankAndTime,
                    ..TwfeConfig::default()
                },
                vcov: ClusterVcovConfig::stata_reghdfe(),
                ..DssConfig::default()
            },
        )?;
        print_latex_fdic_table(&real_bank_fe, &real_twfe);
    } else {
        println!(
            "% [Part B3] Real FDIC CSVs not found in {} — skipping Table 5 (set DEPOSITBETA_REAL_DATA_DIR to enable).\n",
            real_dir.display()
        );
    }

    println!(
        "% Done. Total wall-clock elapsed: {:.2} s",
        total_start.elapsed().as_secs_f64()
    );
    Ok(())
}
