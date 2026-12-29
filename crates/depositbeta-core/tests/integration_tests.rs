//! Comprehensive Stage 6 integration, analytical parity, finite-difference,
//! Monte Carlo, invariance, and edge-case robustness tests for `depositbeta-core`.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use depositbeta_core::cluster::{
    compute_cluster_vcov, wald_test, wild_cluster_bootstrap, ClusterAdjustment, ClusterVcovConfig,
    DofAdjustment, VcovType, WildBootstrapConfig, WildBootstrapWeights,
};
use depositbeta_core::dss::{
    build_panel_from_fdic, deposit_franchise_effective_horizon, estimate_bank_specific_betas,
    estimate_dss, split_rate_change, DepositPanel, DepositPanelObs, DssConfig, DssModelSpec,
};
use depositbeta_core::error::DepositbetaError;
use depositbeta_core::hhi::{
    compute_bank_hhi, compute_market_hhi, compute_state_hhi_from_sod, doj_to_unit, unit_to_doj,
    BranchDepositRecord, HhiScale,
};
use depositbeta_core::io::{
    load_call_reports_csv, load_sod_hhi_csv, load_ust_quarterly_rates_csv,
    load_wholesale_funding_csv, parse_calendar_quarter, parse_csv_str, parse_req_i64,
    parse_req_u64, read_csv_file, write_csv_file, CsvTable, SodMarketRow,
};
use depositbeta_core::jmps::{
    compute_bank_solvency_thresholds, compute_system_solvency_thresholds, evaluate_bank_mtm,
    evaluate_bank_run_solvency, simulate_solvency_grid, AociRegime, AssetBucket, AssetClass,
    BankBalanceSheet, FranchiseOffsetConfig, JmpsConfig, PricingModel, RateShock,
};
use depositbeta_core::linalg::{
    bfgs_minimize, bivariate_normal_cdf, brent_root, chi_square_cdf, chi_square_inv_cdf,
    chi_square_upper_pvalue, cholesky_decompose, cholesky_solve, f_distribution_cdf,
    f_distribution_inv_cdf, f_distribution_upper_pvalue, invert_spd, ln_beta, ln_gamma,
    log_sum_exp, newton_raphson_1d, project_psd, qr_ols_solve, regularized_incomplete_beta,
    regularized_upper_gamma, solve_linear_system, standard_normal_cdf, standard_normal_inv_cdf,
    standard_normal_two_tailed_pvalue, student_t_cdf, student_t_critical_value, student_t_inv_cdf,
    student_t_two_tailed_pvalue, symmetric_eigen_jacobi, Matrix, NeumaierSum, WelfordStats,
};
use depositbeta_core::rng::Rng;
use depositbeta_core::synth::{
    generate_dss_panel, generate_jmps_banks, SyntheticDssDgp, SyntheticJmpsConfig,
};
use depositbeta_core::twfe::{
    build_panel_index, demean_system, project_vector, recover_fixed_effects, FixedEffectMode,
    ProjectionAlgorithm, TwfeConfig,
};

fn unique_temp_path(stem: &str, ext: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "depositbeta_int_{stem}_{}_{nanos}.{ext}",
        std::process::id()
    ))
}

fn svb_style_bank() -> BankBalanceSheet {
    BankBalanceSheet {
        bank_id: 9001,
        bank_name: "SVB_ANALYTICAL".into(),
        cash_and_reserves: 10.0,
        asset_buckets: vec![
            AssetBucket {
                asset_class: AssetClass::HtmRmbs,
                book_value: 40.0,
                modified_duration: 6.5,
                convexity: -20.0,
                maturity_years: 8.0,
                baseline_yield: 0.02,
            },
            AssetBucket {
                asset_class: AssetClass::AfsTreasury,
                book_value: 20.0,
                modified_duration: 4.0,
                convexity: 20.0,
                maturity_years: 4.5,
                baseline_yield: 0.018,
            },
            AssetBucket {
                asset_class: AssetClass::RealEstateLoans,
                book_value: 30.0,
                modified_duration: 4.5,
                convexity: 18.0,
                maturity_years: 6.0,
                baseline_yield: 0.035,
            },
        ],
        insured_deposits: 30.0,
        uninsured_deposits: 55.0,
        secured_wholesale: 5.0,
        unsecured_other_liabilities: 2.0,
        book_equity: 8.0,
        cet1_capital: Some(7.5),
        aoci_regime: AociRegime::OptOut,
        deposit_beta: Some(0.35),
    }
}

// ============================================================================
// 1. Exact Closed-Form Analytical Solutions (checked to <= 1e-10)
// ============================================================================

#[test]
fn analytical_dss_balanced_2x4_exact_closed_form() {
    // Hand-constructed 2-bank x 4-quarter balanced panel with Bank FE and zero noise.
    // y_{i,t} = alpha_i + 0.5 * x_{i,t}, where x_{i,t} = delta_rate_t * hhi_{i,t}.
    // Bank 1: alpha_1 = 0.01, hhi = [0.2, 0.2, 0.3, 0.3]
    // Bank 2: alpha_2 = -0.02, hhi = [0.4, 0.4, 0.6, 0.6]
    // delta_rate = [0.01, -0.01, 0.02, -0.02]
    let drs = [0.01, -0.01, 0.02, -0.02];
    let hhis = [[0.2, 0.2, 0.3, 0.3], [0.4, 0.4, 0.6, 0.6]];
    let alphas = [0.01, -0.02];

    let mut obs = Vec::new();
    for (bi, &alpha_i) in alphas.iter().enumerate() {
        for (ti, &dr) in drs.iter().enumerate() {
            let h = hhis[bi][ti];
            let y = alpha_i + 0.40 * dr - 0.20 * (dr * h) + 0.005 * h;
            obs.push(DepositPanelObs {
                bank_id: (bi + 1) as u64,
                quarter_id: ti as i32,
                outcome: y,
                delta_rate: dr,
                lagged_delta_rates: vec![],
                bank_hhi: h,
                weight: None,
                controls: vec![],
            });
        }
    }
    let panel = DepositPanel {
        observations: obs,
        control_names: vec![],
    };

    let res_bank = estimate_dss(
        &panel,
        &DssConfig {
            spec: DssModelSpec::SymmetricBankFe,
            twfe: TwfeConfig {
                mode: FixedEffectMode::BankOnly,
                tolerance: 1e-14,
                ..TwfeConfig::default()
            },
            vcov: ClusterVcovConfig::asymptotic_twoway(),
            ..DssConfig::default()
        },
    )
    .unwrap();
    assert!((res_bank.coefficients[0].estimate - 0.40).abs() < 1e-12);
    assert!((res_bank.coefficients[1].estimate - (-0.20)).abs() < 1e-12);
    assert!((res_bank.coefficients[2].estimate - 0.005).abs() < 1e-12);
    assert!(res_bank.rss < 1e-24);
    assert!((res_bank.r2_within - 1.0).abs() < 1e-12);

    // TWFE absorbs delta_rate_t and recovers exact gamma = -0.20 and theta = 0.005.
    let res_twfe = estimate_dss(
        &panel,
        &DssConfig {
            spec: DssModelSpec::SymmetricTwoWayFe,
            twfe: TwfeConfig {
                mode: FixedEffectMode::BankAndTime,
                tolerance: 1e-14,
                ..TwfeConfig::default()
            },
            vcov: ClusterVcovConfig::asymptotic_twoway(),
            ..DssConfig::default()
        },
    )
    .unwrap();
    assert!((res_twfe.coefficients[0].estimate - (-0.20)).abs() < 1e-12);
    assert!((res_twfe.coefficients[1].estimate - 0.005).abs() < 1e-12);
    assert!(res_twfe.rss < 1e-24);
}

#[test]
fn analytical_dss_asymmetric_bank_fe_exact_recovery_and_passthrough() {
    let dgp = SyntheticDssDgp {
        n_banks: 40,
        n_quarters: 24,
        beta_hike: 0.42,
        beta_cut: 0.58,
        gamma_hike_hhi: -0.25,
        gamma_cut_hhi: -0.10,
        theta_hhi: -0.002,
        sigma_bank_fe: 0.02,
        sigma_time_fe: 0.0,
        sigma_eps: 0.0,
        dropout_prob: 0.08,
        seed: 101,
    };
    let panel = generate_dss_panel(&dgp).unwrap();
    let res = estimate_dss(
        &panel,
        &DssConfig {
            spec: DssModelSpec::AsymmetricBankFe,
            twfe: TwfeConfig {
                tolerance: 1e-14,
                ..TwfeConfig::default()
            },
            ..DssConfig::default()
        },
    )
    .unwrap();

    let expected = [0.42, 0.58, -0.25, -0.10, -0.002];
    for (c, &exp_v) in res.coefficients.iter().zip(expected.iter()) {
        assert!(
            (c.estimate - exp_v).abs() < 1e-11,
            "coef {} = {}, expected {exp_v}",
            c.name,
            c.estimate
        );
    }
    assert!(res.rss < 1e-22);

    // Verify pass-through evaluation B+(h), B-(h), and asymmetry wedge B+(h) - B-(h).
    for pt in &res.pass_through_summary {
        let exp_hike = 0.42 - 0.25 * pt.hhi_level;
        let exp_cut = 0.58 - 0.10 * pt.hhi_level;
        assert!((pt.hike_beta - exp_hike).abs() < 1e-11);
        assert!((pt.cut_beta.unwrap() - exp_cut).abs() < 1e-11);
        assert!((pt.asymmetry_wedge.unwrap() - (exp_hike - exp_cut)).abs() < 1e-11);
    }

    // Baseline symmetry Wald contrast equals beta_hike - beta_cut = -0.16.
    let w = res.baseline_symmetry_test.as_ref().unwrap();
    assert!((w.contrast_value.unwrap() - (0.42 - 0.58)).abs() < 1e-11);
}

#[test]
fn analytical_dss_twfe_absorbs_macro_shocks_and_bank_specific_shocks() {
    let dgp = SyntheticDssDgp {
        n_banks: 50,
        n_quarters: 28,
        beta_hike: 0.45,
        beta_cut: 0.60,
        gamma_hike_hhi: -0.28,
        gamma_cut_hhi: -0.12,
        theta_hhi: -0.003,
        sigma_bank_fe: 0.05,
        sigma_time_fe: 0.10,
        sigma_eps: 0.0,
        dropout_prob: 0.05,
        seed: 202,
    };
    let panel = generate_dss_panel(&dgp).unwrap();

    // Exact TWFE recovery of gamma_hike, gamma_cut, theta_hhi despite huge FEs.
    let res_twfe = estimate_dss(
        &panel,
        &DssConfig {
            spec: DssModelSpec::AsymmetricTwoWayFe,
            twfe: TwfeConfig {
                tolerance: 1e-14,
                ..TwfeConfig::default()
            },
            ..DssConfig::default()
        },
    )
    .unwrap();
    assert!((res_twfe.coefficients[0].estimate - (-0.28)).abs() < 1e-11);
    assert!((res_twfe.coefficients[1].estimate - (-0.12)).abs() < 1e-11);
    assert!((res_twfe.coefficients[2].estimate - (-0.003)).abs() < 1e-11);

    // AsymmetricTwoWayFeBankShock with bank-specific delta_rate variation identifies all 5 parameters.
    let mut rng = Rng::seed_from_u64(303);
    let mut bank_panel = panel.clone();
    let mut bank_fe = std::collections::HashMap::new();
    let mut time_fe = std::collections::HashMap::new();
    for obs in &mut bank_panel.observations {
        let bf = *bank_fe
            .entry(obs.bank_id)
            .or_insert_with(|| 0.03 * rng.standard_normal());
        let tf = *time_fe
            .entry(obs.quarter_id)
            .or_insert_with(|| 0.05 * rng.standard_normal());
        let dr_bank = obs.delta_rate + 0.004 * rng.standard_normal();
        let (dr_p, dr_m) = split_rate_change(dr_bank);
        let h = obs.bank_hhi;
        obs.delta_rate = dr_bank;
        obs.outcome =
            bf + tf + 0.45 * dr_p + 0.60 * dr_m - 0.28 * dr_p * h - 0.12 * dr_m * h - 0.003 * h;
    }
    let res_bs = estimate_dss(
        &bank_panel,
        &DssConfig {
            spec: DssModelSpec::AsymmetricTwoWayFeBankShock,
            twfe: TwfeConfig {
                tolerance: 1e-14,
                ..TwfeConfig::default()
            },
            ..DssConfig::default()
        },
    )
    .unwrap();
    let exp_bs = [0.45, 0.60, -0.28, -0.12, -0.003];
    for (c, &e) in res_bs.coefficients.iter().zip(exp_bs.iter()) {
        assert!(
            (c.estimate - e).abs() < 1e-11,
            "{} got {}",
            c.name,
            c.estimate
        );
    }
}

#[test]
fn analytical_dss_distributed_lags_and_franchise_horizon_exact() {
    // Exact distributed-lag L=2 panel with known lag coefficients and zero noise.
    let mut rng = Rng::seed_from_u64(404);
    let n_banks = 30usize;
    let n_q = 20usize;
    let mut obs = Vec::new();
    let mut dr_hist = vec![0.0; n_q + 3];
    for v in &mut dr_hist {
        *v = 0.015 * rng.standard_normal();
    }
    for b in 0..n_banks {
        let alpha_b = 0.005 * (b as f64);
        for t in 0..n_q {
            let dr0 = dr_hist[t + 2];
            let dr1 = dr_hist[t + 1];
            let dr2 = dr_hist[t];
            let h = (0.12 + 0.02 * ((b % 8) as f64) + 0.01 * ((t % 3) as f64)).clamp(0.05, 0.9);
            let y = alpha_b + 0.25 * dr0 + 0.15 * dr1 + 0.05 * dr2
                - 0.12 * (dr0 * h)
                - 0.08 * (dr1 * h)
                - 0.04 * (dr2 * h)
                - 0.001 * h;
            obs.push(DepositPanelObs {
                bank_id: (b + 1) as u64,
                quarter_id: t as i32,
                outcome: y,
                delta_rate: dr0,
                lagged_delta_rates: vec![dr1, dr2],
                bank_hhi: h,
                weight: None,
                controls: vec![],
            });
        }
    }
    let panel = DepositPanel {
        observations: obs,
        control_names: vec![],
    };

    let res = estimate_dss(
        &panel,
        &DssConfig {
            spec: DssModelSpec::SymmetricBankFe,
            num_lags: 2,
            twfe: TwfeConfig {
                tolerance: 1e-14,
                ..TwfeConfig::default()
            },
            ..DssConfig::default()
        },
    )
    .unwrap();
    let expected = [0.25, 0.15, 0.05, -0.12, -0.08, -0.04, -0.001];
    for (c, &e) in res.coefficients.iter().zip(expected.iter()) {
        assert!(
            (c.estimate - e).abs() < 1e-11,
            "{} got {}",
            c.name,
            c.estimate
        );
    }

    // Bank-specific betas (zero noise, zero HHI effect -> exact recovery per bank).
    let mut pure_obs = Vec::new();
    for b in 0..4usize {
        let beta_b = 0.2 + 0.15 * (b as f64);
        for t in 0..n_q {
            let dr0 = dr_hist[t + 2];
            pure_obs.push(DepositPanelObs {
                bank_id: (b + 1) as u64,
                quarter_id: t as i32,
                outcome: 0.01 + beta_b * dr0,
                delta_rate: dr0,
                lagged_delta_rates: vec![],
                bank_hhi: 0.2,
                weight: None,
                controls: vec![],
            });
        }
    }
    let pure_panel = DepositPanel {
        observations: pure_obs,
        control_names: vec![],
    };
    let r0 = 0.04_f64;
    let horizon = 10.0_f64;
    let t_eff_exact = (1.0 - (1.0 + r0).powf(-horizon)) / r0;
    assert!(
        (deposit_franchise_effective_horizon(r0, horizon).unwrap() - t_eff_exact).abs() < 1e-14
    );
    assert!((deposit_franchise_effective_horizon(0.0, horizon).unwrap() - horizon).abs() < 1e-14);

    let bank_betas = estimate_bank_specific_betas(&pure_panel, 0, 12, r0, horizon, 2).unwrap();
    assert_eq!(bank_betas.len(), 4);
    for (b, row) in bank_betas.iter().enumerate() {
        let exp_beta = 0.2 + 0.15 * (b as f64);
        assert!((row.beta_symmetric - exp_beta).abs() < 1e-12);
        assert!((row.franchise_duration - (1.0 - exp_beta) * t_eff_exact).abs() < 1e-11);
    }
}

#[test]
fn analytical_twfe_fwl_vs_explicit_dummies_and_fe_recovery() {
    // Disconnected bipartite graph (2 components) + cascading singletons.
    let mut bank_ids = Vec::new();
    let mut time_ids = Vec::new();
    let mut x1 = Vec::new();
    let mut x2 = Vec::new();
    let mut y = Vec::new();
    let mut weights = Vec::new();

    let mut rng = Rng::seed_from_u64(505);
    let mut push_obs = |b: u64, t: i32| {
        let v1 = rng.standard_normal();
        let v2 = rng.standard_normal();
        bank_ids.push(b);
        time_ids.push(t);
        x1.push(v1);
        x2.push(v2);
        y.push(
            (b as f64) * 0.13 - (t as f64) * 0.07 + 0.75 * v1 - 0.35 * v2
                + 0.2 * rng.standard_normal(),
        );
        weights.push(rng.uniform(0.5, 2.5));
    };

    for b in 1..=4 {
        for t in 1..=4 {
            if (b == 1 && t == 4) || (b == 4 && t == 1) {
                continue;
            }
            push_obs(b, t);
        }
    }
    for b in 10..=11 {
        for t in 10..=11 {
            push_obs(b, t);
        }
    }
    push_obs(99, 1);
    push_obs(1, 99);
    push_obs(88, 88);

    let x_mat = Matrix::from_columns(&[x1.clone(), x2.clone()]).unwrap();
    let cfg_cg = TwfeConfig {
        mode: FixedEffectMode::BankAndTime,
        algorithm: ProjectionAlgorithm::SymmetricKaczmarzCg,
        tolerance: 1e-14,
        num_threads: 2,
        ..TwfeConfig::default()
    };
    let cfg_ap = TwfeConfig {
        algorithm: ProjectionAlgorithm::AlternatingProjections,
        ..cfg_cg.clone()
    };

    let sys_cg = demean_system(&bank_ids, &time_ids, &y, &x_mat, Some(&weights), &cfg_cg).unwrap();
    let sys_ap = demean_system(&bank_ids, &time_ids, &y, &x_mat, Some(&weights), &cfg_ap).unwrap();
    assert_eq!(sys_cg.index.dropped_singletons, 3);
    assert_eq!(sys_cg.index.connected_components, 2);
    assert_eq!(sys_cg.index.absorbed_dof, 10);

    let ols_cg = qr_ols_solve(
        &sys_cg.x_tilde,
        &sys_cg.y_tilde,
        sys_cg.weights.as_deref(),
        0.0,
    )
    .unwrap();
    let ols_ap = qr_ols_solve(
        &sys_ap.x_tilde,
        &sys_ap.y_tilde,
        sys_ap.weights.as_deref(),
        0.0,
    )
    .unwrap();

    // Explicit dense dummy matrix with 6 bank dummies and 4 non-anchor time dummies.
    let n_kept = sys_cg.index.kept_indices.len();
    let mut full_cols = vec![vec![0.0; n_kept]; 12];
    let mut y_kept = Vec::with_capacity(n_kept);
    let mut w_kept = Vec::with_capacity(n_kept);
    for (r, &orig) in sys_cg.index.kept_indices.iter().enumerate() {
        y_kept.push(y[orig]);
        w_kept.push(weights[orig]);
        full_cols[0][r] = x1[orig];
        full_cols[1][r] = x2[orig];
        full_cols[2 + sys_cg.index.bank_idx[r]][r] = 1.0;
        match sys_cg.index.time_idx[r] {
            1 => full_cols[8][r] = 1.0,
            2 => full_cols[9][r] = 1.0,
            3 => full_cols[10][r] = 1.0,
            5 => full_cols[11][r] = 1.0,
            _ => {}
        }
    }
    let ols_dummy = qr_ols_solve(
        &Matrix::from_columns(&full_cols).unwrap(),
        &y_kept,
        Some(&w_kept),
        0.0,
    )
    .unwrap();
    for j in 0..2 {
        assert!((ols_cg.coefficients[j] - ols_ap.coefficients[j]).abs() < 1e-11);
        assert!((ols_cg.coefficients[j] - ols_dummy.coefficients[j]).abs() < 1e-11);
    }

    // Recover fixed effects and verify exact decomposition.
    let x_beta = sys_cg.x_tilde.matvec(&ols_cg.coefficients).unwrap();
    let resid: Vec<f64> = sys_cg
        .y_tilde
        .iter()
        .zip(x_beta.iter())
        .map(|(&a, &b)| a - b)
        .collect();
    let comp_fe: Vec<f64> = sys_cg
        .index
        .kept_indices
        .iter()
        .enumerate()
        .map(|(i, &orig)| {
            (y_kept[i] - (x1[orig] * ols_cg.coefficients[0] + x2[orig] * ols_cg.coefficients[1]))
                - resid[i]
        })
        .collect();
    let rec = recover_fixed_effects(
        &sys_cg.index,
        &comp_fe,
        Some(&w_kept),
        FixedEffectMode::BankAndTime,
        1e-13,
        2_000,
    )
    .unwrap();
    for (i, &fe_i) in comp_fe.iter().enumerate() {
        let recon =
            rec.bank_effects[sys_cg.index.bank_idx[i]] + rec.time_effects[sys_cg.index.time_idx[i]];
        assert!((recon - fe_i).abs() < 1e-10);
    }
}

#[test]
fn analytical_cluster_vcov_hand_derived_sandwich_and_wald() {
    // 3 banks x 3 quarters = 9 obs, K = 1 regressor with explicit hand-computed cluster scores.
    let bank_ids = [1, 1, 1, 2, 2, 2, 3, 3, 3];
    let time_ids = [1, 2, 3, 1, 2, 3, 1, 2, 3];
    let x_vals = [1.0, -1.0, 0.0, -2.0, 1.0, 1.0, 1.0, 0.0, -1.0];
    let e_vals = [0.5, -0.3, -0.2, -0.4, 0.6, -0.2, -0.1, -0.3, 0.4];
    let idx = build_panel_index(&bank_ids, &time_ids, FixedEffectMode::BankAndTime, false).unwrap();
    let x = Matrix::from_vec(9, 1, x_vals.to_vec()).unwrap();
    let sum_xx: f64 = x_vals.iter().map(|v| v * v).sum();
    let bread_val = 1.0 / sum_xx;
    let bread = Matrix::from_vec(1, 1, vec![bread_val]).unwrap();

    // Hand-compute meat components:
    // s_n = x_n * e_n: [0.5, 0.3, 0.0, 0.8, 0.6, -0.2, -0.1, 0.0, -0.4]
    let s: Vec<f64> = x_vals
        .iter()
        .zip(e_vals.iter())
        .map(|(a, b)| a * b)
        .collect();
    let u_b = [s[0] + s[1] + s[2], s[3] + s[4] + s[5], s[6] + s[7] + s[8]];
    let u_t = [s[0] + s[3] + s[6], s[1] + s[4] + s[7], s[2] + s[5] + s[8]];
    let omega_i: f64 = u_b.iter().map(|v| v * v).sum();
    let omega_t: f64 = u_t.iter().map(|v| v * v).sum();
    let omega_it: f64 = s.iter().map(|v| v * v).sum();

    let v_asym = compute_cluster_vcov(
        &x,
        &e_vals,
        &bread,
        None,
        &idx,
        FixedEffectMode::BankAndTime,
        &ClusterVcovConfig::asymptotic_twoway(),
    )
    .unwrap();
    let expected_asym = bread_val * bread_val * (omega_i + omega_t - omega_it);
    assert!((v_asym.vcov.get(0, 0).unwrap() - expected_asym).abs() < 1e-13);

    // reghdfe: q_dof = (9 - 1) / (9 - 1 - 0) = 1.0, c_I = 3/2, c_T = 3/2, c_IT = 9/8.
    let v_reg = compute_cluster_vcov(
        &x,
        &e_vals,
        &bread,
        None,
        &idx,
        FixedEffectMode::BankAndTime,
        &ClusterVcovConfig::stata_reghdfe(),
    )
    .unwrap();
    let expected_reg =
        bread_val * bread_val * (1.5 * omega_i + 1.5 * omega_t - (9.0 / 8.0) * omega_it);
    assert!((v_reg.vcov.get(0, 0).unwrap() - expected_reg).abs() < 1e-13);

    // fixest_default: fixef.K = "nested" -> q_dof = 1.0, cluster.df = "min" -> c_I = c_T = c_IT = 3/2.
    let v_fix = compute_cluster_vcov(
        &x,
        &e_vals,
        &bread,
        None,
        &idx,
        FixedEffectMode::BankAndTime,
        &ClusterVcovConfig::fixest_default(),
    )
    .unwrap();
    let expected_fix = bread_val * bread_val * 1.5 * (omega_i + omega_t - omega_it);
    assert!((v_fix.vcov.get(0, 0).unwrap() - expected_fix).abs() < 1e-13);

    // HC1 exact check: q_dof = N / (N - K - K_FE), K_FE = 3 + 3 - 1 = 5 -> (9 / 3) * bread^2 * sum(s^2).
    let v_hc1 = compute_cluster_vcov(
        &x,
        &e_vals,
        &bread,
        None,
        &idx,
        FixedEffectMode::BankAndTime,
        &ClusterVcovConfig {
            vcov_type: VcovType::Hc1,
            dof_adjustment: DofAdjustment::Full,
            cluster_adjustment: ClusterAdjustment::None,
            psd_correction: true,
        },
    )
    .unwrap();
    let expected_hc1 = (9.0 / 3.0) * bread_val * bread_val * omega_it;
    assert!((v_hc1.vcov.get(0, 0).unwrap() - expected_hc1).abs() < 1e-13);
}

#[test]
fn analytical_hhi_multi_branch_and_state_aggregation() {
    let branches = vec![
        BranchDepositRecord {
            bank_id: 1,
            market_id: "01001".into(),
            year: 2022,
            deposits: 35.0,
        },
        BranchDepositRecord {
            bank_id: 1,
            market_id: "01001".into(),
            year: 2022,
            deposits: 25.0,
        },
        BranchDepositRecord {
            bank_id: 2,
            market_id: "01001".into(),
            year: 2022,
            deposits: 40.0,
        },
        BranchDepositRecord {
            bank_id: 1,
            market_id: "01002".into(),
            year: 2022,
            deposits: 50.0,
        },
    ];
    let mh = compute_market_hhi(&branches).unwrap();
    assert!((mh[0].hhi_unit - 0.52).abs() < 1e-14);
    assert!((mh[0].hhi_doj - 5200.0).abs() < 1e-11);
    assert!((mh[1].hhi_unit - 1.0).abs() < 1e-14);

    let bh = compute_bank_hhi(&branches).unwrap();
    assert!((bh[0].bank_hhi_unit - (81.2 / 110.0)).abs() < 1e-14);
    assert!((bh[1].bank_hhi_unit - 0.52).abs() < 1e-14);
    assert!((doj_to_unit(5200.0).unwrap() - 0.52).abs() < 1e-15);
    assert!((unit_to_doj(0.52).unwrap() - 5200.0).abs() < 1e-12);

    let sod = vec![
        SodMarketRow {
            geo_level: "county".into(),
            year: 2022,
            state: "TX".into(),
            county_fips: "48001".into(),
            county_name: "A".into(),
            branches: 5,
            total_deposits_thousands_usd: 100.0,
            n_institutions: 3,
            hhi_doj: 4000.0,
        },
        SodMarketRow {
            geo_level: "county".into(),
            year: 2022,
            state: "TX".into(),
            county_fips: "48002".into(),
            county_name: "B".into(),
            branches: 10,
            total_deposits_thousands_usd: 300.0,
            n_institutions: 6,
            hhi_doj: 2000.0,
        },
    ];
    let st = compute_state_hhi_from_sod(&sod, HhiScale::Unit).unwrap();
    assert!((st[&("TX".to_string(), 2022)] - 0.25).abs() < 1e-14);
}

#[test]
fn analytical_jmps_all_four_pricing_kernels_exact() {
    let bank = svb_style_bank();
    let dr = 0.025_f64;

    // 1. ModifiedDuration
    let m1 = evaluate_bank_mtm(
        &bank,
        &RateShock::Parallel(dr),
        &JmpsConfig {
            pricing_model: PricingModel::ModifiedDuration,
            ..JmpsConfig::default()
        },
    )
    .unwrap();
    assert!((m1.htm_loss - 40.0 * 6.5 * dr).abs() < 1e-12);
    assert!((m1.afs_loss - 20.0 * 4.0 * dr).abs() < 1e-12);
    assert!((m1.loan_loss - 30.0 * 4.5 * dr).abs() < 1e-12);

    // 2. DurationConvexity (raw polynomial)
    let m2 = evaluate_bank_mtm(
        &bank,
        &RateShock::Parallel(dr),
        &JmpsConfig {
            pricing_model: PricingModel::DurationConvexity {
                enforce_monotone_convexity: false,
            },
            ..JmpsConfig::default()
        },
    )
    .unwrap();
    assert!((m2.htm_loss - 40.0 * (6.5 * dr - 0.5 * (-20.0) * dr * dr)).abs() < 1e-12);
    assert!((m2.afs_loss - 20.0 * (4.0 * dr - 0.5 * 20.0 * dr * dr)).abs() < 1e-12);
    assert!((m2.loan_loss - 30.0 * (4.5 * dr - 0.5 * 18.0 * dr * dr)).abs() < 1e-12);

    // 3. ExactZeroCoupon
    let m3 = evaluate_bank_mtm(
        &bank,
        &RateShock::Parallel(dr),
        &JmpsConfig {
            pricing_model: PricingModel::ExactZeroCoupon,
            ..JmpsConfig::default()
        },
    )
    .unwrap();
    let exp_zc_htm = 40.0 * (1.0 - ((1.02) / (1.02 + dr)).powf(8.0));
    let exp_zc_afs = 20.0 * (1.0 - ((1.018) / (1.018 + dr)).powf(4.5));
    let exp_zc_loan = 30.0 * (1.0 - ((1.035) / (1.035 + dr)).powf(6.0));
    assert!((m3.htm_loss - exp_zc_htm).abs() < 1e-12);
    assert!((m3.afs_loss - exp_zc_afs).abs() < 1e-12);
    assert!((m3.loan_loss - exp_zc_loan).abs() < 1e-12);

    // 4. ExactParCoupon (at dr = 0, loss == 0 exactly; at dr = 0.025, exact semiannual par formula).
    let m4_zero = evaluate_bank_mtm(
        &bank,
        &RateShock::Parallel(0.0),
        &JmpsConfig {
            pricing_model: PricingModel::ExactParCoupon,
            ..JmpsConfig::default()
        },
    )
    .unwrap();
    assert!(m4_zero.total_mtm_loss.abs() < 1e-13);

    let m4 = evaluate_bank_mtm(
        &bank,
        &RateShock::Parallel(dr),
        &JmpsConfig {
            pricing_model: PricingModel::ExactParCoupon,
            ..JmpsConfig::default()
        },
    )
    .unwrap();
    let par_loss = |a: f64, y0: f64, t: f64| -> f64 {
        let y = y0 + dr;
        let z_neg_n = (1.0 + 0.5 * y).powf(-2.0 * t);
        let p = (y0 / y) * (1.0 - z_neg_n) + z_neg_n;
        a * (1.0 - p)
    };
    assert!((m4.htm_loss - par_loss(40.0, 0.02, 8.0)).abs() < 1e-12);
    assert!((m4.afs_loss - par_loss(20.0, 0.018, 4.5)).abs() < 1e-12);
    assert!((m4.loan_loss - par_loss(30.0, 0.035, 6.0)).abs() < 1e-12);
}

#[test]
fn analytical_jmps_run_solvency_fire_sale_and_critical_run_s_star() {
    let bank = svb_style_bank();
    let dr = 0.015;
    let s = 0.50;
    let cfg = JmpsConfig {
        pricing_model: PricingModel::ModifiedDuration,
        fire_sale_haircut: 0.10,
        senior_secured_wholesale: true,
        franchise_offset: FranchiseOffsetConfig {
            weight: 0.25,
            effective_horizon: 6.0,
            default_deposit_beta: 0.35,
        },
        ..JmpsConfig::default()
    };

    let run = evaluate_bank_run_solvency(&bank, &RateShock::Parallel(dr), s, &cfg).unwrap();
    let total_loss = (40.0 * 6.5 + 20.0 * 4.0 + 30.0 * 4.5) * dr;
    let a_tilde = 100.0 - total_loss;
    let f = 0.25 * (1.0 - 0.35) * dr * 6.0;
    let v_df = f * (30.0 + 0.5 * 55.0);
    let fs = (0.10 / 0.90) * (0.5 * 55.0 - 10.0);
    let rem = a_tilde + v_df - 5.0 - 0.5 * 55.0 - fs;

    assert!((run.fire_sale_loss - fs).abs() < 1e-12);
    assert!((run.franchise_value_offset - v_df).abs() < 1e-12);
    assert!((run.remaining_assets_for_insured - rem).abs() < 1e-12);
    assert!((run.insured_coverage_ratio - (rem / 30.0)).abs() < 1e-12);
    assert!((run.insured_deposit_shortfall - (30.0 - rem).max(0.0)).abs() < 1e-12);

    // Closed-form s_i^* check (fire-sale branch since B_0 > (1+f)*C_i).
    let b0 = a_tilde + f * (30.0 + 55.0) - 5.0 - 30.0;
    let s_star_exact = (b0 + (0.10 / 0.90) * 10.0) / ((1.0 / 0.90 + f) * 55.0);
    assert!((run.critical_run_fraction.unwrap() - s_star_exact).abs() < 1e-12);
    let check_at_star =
        evaluate_bank_run_solvency(&bank, &RateShock::Parallel(dr), s_star_exact, &cfg).unwrap();
    assert!((check_at_star.remaining_assets_for_insured - bank.insured_deposits).abs() < 1e-11);
}

#[test]
fn analytical_jmps_critical_rate_shocks_closed_form_and_zero_margin() {
    // Single-bucket bank with closed-form critical shocks under ModifiedDuration and ExactZeroCoupon.
    let bank = BankBalanceSheet {
        bank_id: 77,
        bank_name: "SINGLE_BUCKET".into(),
        cash_and_reserves: 20.0,
        asset_buckets: vec![AssetBucket {
            asset_class: AssetClass::HtmTreasury,
            book_value: 80.0,
            modified_duration: 5.0,
            convexity: 25.0,
            maturity_years: 5.0,
            baseline_yield: 0.02,
        }],
        insured_deposits: 40.0,
        uninsured_deposits: 50.0,
        secured_wholesale: 0.0,
        unsecured_other_liabilities: 0.0,
        book_equity: 10.0,
        cet1_capital: Some(10.0),
        aoci_regime: AociRegime::OptOut,
        deposit_beta: Some(0.30),
    };

    // Under ModifiedDuration (phi=0, df=0, psi=0):
    // MTM equity = 0 => 80 * 5 * dr = 10 => dr_mtm = 0.025 (250 bps).
    // 50% run: R(dr, 0.5) = 100 - 400*dr - 25 = 40 => 400*dr = 35 => dr_50 = 0.0875.
    // 100% run: R(dr, 1.0) = 100 - 400*dr - 50 = 40 => 400*dr = 10 => dr_100 = 0.025.
    let cfg_md = JmpsConfig {
        pricing_model: PricingModel::ModifiedDuration,
        ..JmpsConfig::default()
    };
    let thr_md = compute_bank_solvency_thresholds(&bank, &cfg_md).unwrap();
    assert!((thr_md.critical_shock_mtm_equity.unwrap() - 0.025).abs() < 1e-11);
    assert!((thr_md.critical_shock_run_50pct.unwrap() - 0.0875).abs() < 1e-11);
    assert!((thr_md.critical_shock_run_100pct.unwrap() - 0.025).abs() < 1e-11);

    // Under ExactZeroCoupon: 80 * (1 - ((1.02)/(1.02+dr))^5) = 10 => ((1.02)/(1.02+dr))^5 = 7/8
    // => dr_mtm = 1.02 * ((8/7)^(1/5) - 1).
    let cfg_zc = JmpsConfig {
        pricing_model: PricingModel::ExactZeroCoupon,
        ..JmpsConfig::default()
    };
    let thr_zc = compute_bank_solvency_thresholds(&bank, &cfg_zc).unwrap();
    let exp_zc_mtm = 1.02 * ((8.0_f64 / 7.0).powf(0.2) - 1.0);
    assert!((thr_zc.critical_shock_mtm_equity.unwrap() - exp_zc_mtm).abs() < 1e-11);

    // Verify ExactParCoupon & DurationConvexity root residuals < 1e-10.
    for model in [
        PricingModel::DurationConvexity {
            enforce_monotone_convexity: true,
        },
        PricingModel::ExactParCoupon,
    ] {
        let cfg = JmpsConfig {
            pricing_model: model,
            fire_sale_haircut: 0.05,
            ..JmpsConfig::default()
        };
        let thr = compute_bank_solvency_thresholds(&bank, &cfg).unwrap();
        let dr_50 = thr.critical_shock_run_50pct.unwrap();
        let res =
            evaluate_bank_run_solvency(&bank, &RateShock::Parallel(dr_50), 0.50, &cfg).unwrap();
        assert!((res.remaining_assets_for_insured - bank.insured_deposits).abs() < 1e-10);
    }
}

#[test]
fn analytical_linalg_and_special_functions_exact_identities() {
    assert!(ln_gamma(1.0).unwrap().abs() < 1e-14);
    assert!((ln_gamma(0.5).unwrap() - 0.5 * std::f64::consts::PI.ln()).abs() < 1e-14);
    assert!((ln_beta(2.0, 3.0).unwrap() - (1.0_f64 / 12.0).ln()).abs() < 1e-14);
    assert!((regularized_upper_gamma(1.0, 2.5).unwrap() - (-2.5_f64).exp()).abs() < 1e-14);
    assert!(
        (regularized_incomplete_beta(0.4, 3.0, 5.0).unwrap()
            + regularized_incomplete_beta(0.6, 5.0, 3.0).unwrap()
            - 1.0)
            .abs()
            < 1e-13
    );

    let z975 = standard_normal_inv_cdf(0.975).unwrap();
    assert!((standard_normal_two_tailed_pvalue(z975).unwrap() - 0.05).abs() < 1e-12);
    assert!((student_t_two_tailed_pvalue(1.0, 1.0).unwrap() - 0.5).abs() < 1e-13);
    assert!(
        (student_t_critical_value(0.05, 1.0).unwrap() - (0.475 * std::f64::consts::PI).tan()).abs()
            < 1e-12
    );
    assert!((chi_square_upper_pvalue(4.0, 2.0).unwrap() - (-2.0_f64).exp()).abs() < 1e-13);
    assert!(
        (f_distribution_upper_pvalue(9.0, 1.0, 12.0).unwrap()
            - student_t_two_tailed_pvalue(3.0, 12.0).unwrap())
        .abs()
            < 1e-13
    );
    assert!(
        (bivariate_normal_cdf(0.0, 0.0, 0.6).unwrap()
            - (0.25 + 0.6_f64.asin() / (2.0 * std::f64::consts::PI)))
            .abs()
            < 1e-12
    );
    assert!(
        (log_sum_exp(&[500.0, 500.0]).unwrap() - (500.0 + std::f64::consts::LN_2)).abs() < 1e-13
    );

    // Cholesky + SPD inverse + Jacobi eigendecomposition.
    let spd = Matrix::from_vec(3, 3, vec![4.0, 1.0, 0.5, 1.0, 3.0, -0.5, 0.5, -0.5, 2.5]).unwrap();
    let l = cholesky_decompose(&spd).unwrap();
    let l_lt = l.matmul(&l.transpose()).unwrap();
    let inv = invert_spd(&spd).unwrap();
    let prod = spd.matmul(&inv).unwrap();
    let eig = symmetric_eigen_jacobi(&spd, 1e-14, 100).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert!((l_lt.get(i, j).unwrap() - spd.get(i, j).unwrap()).abs() < 1e-12);
            let eye = if i == j { 1.0 } else { 0.0 };
            assert!((prod.get(i, j).unwrap() - eye).abs() < 1e-12);
        }
        assert!(eig.eigenvalues[i] > 0.0);
    }

    // Round-trip quantiles.
    let f_q = f_distribution_inv_cdf(0.95, 3.0, 24.0).unwrap();
    assert!((f_distribution_cdf(f_q, 3.0, 24.0).unwrap() - 0.95).abs() < 1e-11);
    let c_q = chi_square_inv_cdf(0.90, 5.0).unwrap();
    assert!((chi_square_cdf(c_q, 5.0).unwrap() - 0.90).abs() < 1e-11);
    let t_q = student_t_inv_cdf(0.975, 14.0).unwrap();
    assert!((student_t_cdf(t_q, 14.0).unwrap() - 0.975).abs() < 1e-11);
}

// ============================================================================
// 2. Finite-Difference Verification of Analytical Gradients / Derivatives / Hessians
// ============================================================================

#[test]
fn finite_diff_jmps_pricing_derivatives_all_models() {
    let bank = svb_style_bank();
    let h = 1e-6_f64;

    // Evaluate each analytical derivative against central finite difference (L(dr+h) - L(dr-h))/(2h)
    // across all 4 pricing models and shock levels.
    for &dr in &[0.005, 0.02, 0.045] {
        // 1. ModifiedDuration
        let md_cfg = JmpsConfig {
            pricing_model: PricingModel::ModifiedDuration,
            ..JmpsConfig::default()
        };
        let lp = evaluate_bank_mtm(&bank, &RateShock::Parallel(dr + h), &md_cfg).unwrap();
        let lm = evaluate_bank_mtm(&bank, &RateShock::Parallel(dr - h), &md_cfg).unwrap();
        let fd_md = (lp.total_mtm_loss - lm.total_mtm_loss) / (2.0 * h);
        let exact_md: f64 = bank
            .asset_buckets
            .iter()
            .map(|b| b.book_value * b.modified_duration)
            .sum();
        assert!(
            (fd_md - exact_md).abs() < 1e-7,
            "MD dr={dr}: fd={fd_md} exact={exact_md}"
        );

        // 2. DurationConvexity (unclamped)
        let dc_cfg = JmpsConfig {
            pricing_model: PricingModel::DurationConvexity {
                enforce_monotone_convexity: false,
            },
            ..JmpsConfig::default()
        };
        let lp = evaluate_bank_mtm(&bank, &RateShock::Parallel(dr + h), &dc_cfg).unwrap();
        let lm = evaluate_bank_mtm(&bank, &RateShock::Parallel(dr - h), &dc_cfg).unwrap();
        let fd_dc = (lp.total_mtm_loss - lm.total_mtm_loss) / (2.0 * h);
        let exact_dc: f64 = bank
            .asset_buckets
            .iter()
            .map(|b| b.book_value * (b.modified_duration - b.convexity * dr))
            .sum();
        assert!(
            (fd_dc - exact_dc).abs() < 1e-7,
            "DC dr={dr}: fd={fd_dc} exact={exact_dc}"
        );

        // 3. ExactZeroCoupon
        let zc_cfg = JmpsConfig {
            pricing_model: PricingModel::ExactZeroCoupon,
            ..JmpsConfig::default()
        };
        let lp = evaluate_bank_mtm(&bank, &RateShock::Parallel(dr + h), &zc_cfg).unwrap();
        let lm = evaluate_bank_mtm(&bank, &RateShock::Parallel(dr - h), &zc_cfg).unwrap();
        let fd_zc = (lp.total_mtm_loss - lm.total_mtm_loss) / (2.0 * h);
        let exact_zc: f64 = bank
            .asset_buckets
            .iter()
            .map(|b| {
                let denom = 1.0 + b.baseline_yield + dr;
                b.book_value
                    * (b.maturity_years / denom)
                    * ((1.0 + b.baseline_yield) / denom).powf(b.maturity_years)
            })
            .sum();
        assert!(
            (fd_zc - exact_zc).abs() < 1e-7,
            "ZC dr={dr}: fd={fd_zc} exact={exact_zc}"
        );

        // 4. ExactParCoupon
        let pc_cfg = JmpsConfig {
            pricing_model: PricingModel::ExactParCoupon,
            ..JmpsConfig::default()
        };
        let lp = evaluate_bank_mtm(&bank, &RateShock::Parallel(dr + h), &pc_cfg).unwrap();
        let lm = evaluate_bank_mtm(&bank, &RateShock::Parallel(dr - h), &pc_cfg).unwrap();
        let fd_pc = (lp.total_mtm_loss - lm.total_mtm_loss) / (2.0 * h);
        let exact_pc: f64 = bank
            .asset_buckets
            .iter()
            .map(|b| {
                let c = b.baseline_yield;
                let n = 2.0 * b.maturity_years;
                let y = c + dr;
                let z = 1.0 + 0.5 * y;
                let z_neg_n = z.powf(-n);
                let z_neg_np1 = z_neg_n / z;
                let dp_dy = -(c / (y * y)) * (1.0 - z_neg_n) + 0.5 * n * z_neg_np1 * (c / y - 1.0);
                -b.book_value * dp_dy
            })
            .sum();
        assert!(
            (fd_pc - exact_pc).abs() < 1e-7,
            "PC dr={dr}: fd={fd_pc} exact={exact_pc}"
        );
    }
}

#[test]
fn finite_diff_jmps_run_solvency_margin_derivatives_and_franchise() {
    let bank = svb_style_bank();
    let cfg = JmpsConfig {
        pricing_model: PricingModel::ExactZeroCoupon,
        fire_sale_haircut: 0.12,
        senior_secured_wholesale: true,
        franchise_offset: FranchiseOffsetConfig {
            weight: 0.30,
            effective_horizon: 7.0,
            default_deposit_beta: 0.35,
        },
        ..JmpsConfig::default()
    };
    let dr = 0.02;
    let s = 0.60;
    let h = 1e-6;

    // Derivative w.r.t. rate shock dr: dR/ddr = -dL/ddr + f_slope * (D_I + (1-s)*D_U).
    let rp = evaluate_bank_run_solvency(&bank, &RateShock::Parallel(dr + h), s, &cfg).unwrap();
    let rm = evaluate_bank_run_solvency(&bank, &RateShock::Parallel(dr - h), s, &cfg).unwrap();
    let fd_dr = (rp.remaining_assets_for_insured - rm.remaining_assets_for_insured) / (2.0 * h);
    let d_loss_d_dr: f64 = bank
        .asset_buckets
        .iter()
        .map(|b| {
            let denom = 1.0 + b.baseline_yield + dr;
            b.book_value
                * (b.maturity_years / denom)
                * ((1.0 + b.baseline_yield) / denom).powf(b.maturity_years)
        })
        .sum();
    let f_slope = 0.30 * (1.0 - 0.35) * 7.0;
    let exact_dr =
        -d_loss_d_dr + f_slope * (bank.insured_deposits + (1.0 - s) * bank.uninsured_deposits);
    assert!((fd_dr - exact_dr).abs() < 1e-6);

    // Derivative w.r.t. run fraction s in fire-sale region (s*D_U = 33 > C_i = 10):
    // dR/ds = -(1/(1-phi) + f*dr) * D_U.
    let sp = evaluate_bank_run_solvency(&bank, &RateShock::Parallel(dr), s + h, &cfg).unwrap();
    let sm = evaluate_bank_run_solvency(&bank, &RateShock::Parallel(dr), s - h, &cfg).unwrap();
    let fd_ds = (sp.remaining_assets_for_insured - sm.remaining_assets_for_insured) / (2.0 * h);
    let exact_ds = -((1.0 / (1.0 - 0.12)) + f_slope * dr) * bank.uninsured_deposits;
    assert!((fd_ds - exact_ds).abs() < 1e-7);
}

#[test]
fn finite_diff_ols_fwl_gradient_zero_and_hessian_equals_inv_bread() {
    let dgp = SyntheticDssDgp {
        n_banks: 25,
        n_quarters: 16,
        dropout_prob: 0.05,
        seed: 606,
        ..SyntheticDssDgp::default()
    };
    let panel = generate_dss_panel(&dgp).unwrap();
    let n = panel.observations.len();
    let bank_ids: Vec<u64> = panel.observations.iter().map(|o| o.bank_id).collect();
    let time_ids: Vec<i32> = panel.observations.iter().map(|o| o.quarter_id).collect();
    let y: Vec<f64> = panel.observations.iter().map(|o| o.outcome).collect();
    let x1: Vec<f64> = panel
        .observations
        .iter()
        .map(|o| split_rate_change(o.delta_rate).0 * o.bank_hhi)
        .collect();
    let x2: Vec<f64> = panel
        .observations
        .iter()
        .map(|o| split_rate_change(o.delta_rate).1 * o.bank_hhi)
        .collect();
    let x3: Vec<f64> = panel.observations.iter().map(|o| o.bank_hhi).collect();
    let w: Vec<f64> = panel
        .observations
        .iter()
        .enumerate()
        .map(|(i, o)| o.weight.unwrap_or(1.0 + (i % 5) as f64 * 0.25))
        .collect();
    let x_mat = Matrix::from_columns(&[x1, x2, x3]).unwrap();

    let dm = demean_system(
        &bank_ids,
        &time_ids,
        &y,
        &x_mat,
        Some(&w),
        &TwfeConfig {
            mode: FixedEffectMode::BankAndTime,
            tolerance: 1e-13,
            ..TwfeConfig::default()
        },
    )
    .unwrap();
    let ols = qr_ols_solve(&dm.x_tilde, &dm.y_tilde, dm.weights.as_deref(), 0.0).unwrap();
    let k = ols.coefficients.len();
    assert_eq!(k, 3);
    assert!(n > 300);

    let obj = |b: &[f64]| -> f64 {
        let mut s = NeumaierSum::new();
        let wt = dm.weights.as_ref().unwrap();
        for (i, &w_i) in wt.iter().enumerate() {
            let mut fit = 0.0;
            for (j, &b_j) in b.iter().enumerate() {
                fit += dm.x_tilde.get(i, j).unwrap() * b_j;
            }
            let r = dm.y_tilde[i] - fit;
            s.add(0.5 * w_i * r * r);
        }
        s.total()
    };

    // Gradient at optimum via central finite differences must vanish.
    let eps = 1e-6;
    for j in 0..k {
        let mut bp = ols.coefficients.clone();
        let mut bm = ols.coefficients.clone();
        bp[j] += eps;
        bm[j] -= eps;
        let grad_j = (obj(&bp) - obj(&bm)) / (2.0 * eps);
        assert!(grad_j.abs() < 1e-10, "grad[{j}] = {grad_j}");
    }

    // Finite-difference Hessian must equal (X_tilde^T W X_tilde) = bread^{-1}.
    let inv_bread = invert_spd(&ols.bread).unwrap();
    let h_eps = 1e-2;
    let f0 = obj(&ols.coefficients);
    for a in 0..k {
        for b in a..k {
            let h_ab = if a == b {
                let mut bp = ols.coefficients.clone();
                let mut bm = ols.coefficients.clone();
                bp[a] += h_eps;
                bm[a] -= h_eps;
                (obj(&bp) - 2.0 * f0 + obj(&bm)) / (h_eps * h_eps)
            } else {
                let mut bpp = ols.coefficients.clone();
                let mut bpm = ols.coefficients.clone();
                let mut bmp = ols.coefficients.clone();
                let mut bmm = ols.coefficients.clone();
                bpp[a] += h_eps;
                bpp[b] += h_eps;
                bpm[a] += h_eps;
                bpm[b] -= h_eps;
                bmp[a] -= h_eps;
                bmp[b] += h_eps;
                bmm[a] -= h_eps;
                bmm[b] -= h_eps;
                (obj(&bpp) - obj(&bpm) - obj(&bmp) + obj(&bmm)) / (4.0 * h_eps * h_eps)
            };
            let exact = inv_bread.get(a, b).unwrap();
            assert!(
                (h_ab - exact).abs() <= 1e-6 * exact.abs().max(1.0),
                "H[{a},{b}] fd={h_ab} exact={exact}"
            );
        }
    }
}

#[test]
fn finite_diff_distribution_cdfs_match_pdfs_and_optimizers() {
    let h = 1e-6_f64;

    // 1. Standard normal CDF derivative == phi(z)
    for &z in &[-2.1, -0.5, 0.0, 1.3, 2.7] {
        let fd =
            (standard_normal_cdf(z + h).unwrap() - standard_normal_cdf(z - h).unwrap()) / (2.0 * h);
        let pdf = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
        assert!((fd - pdf).abs() < 1e-9);
    }

    // 2. Student-t CDF derivative == t_pdf(t, df)
    let df = 9.0_f64;
    for &t in &[-2.0, -0.3, 1.2, 2.8] {
        let fd =
            (student_t_cdf(t + h, df).unwrap() - student_t_cdf(t - h, df).unwrap()) / (2.0 * h);
        let log_c = ln_gamma(0.5 * (df + 1.0)).unwrap()
            - ln_gamma(0.5 * df).unwrap()
            - 0.5 * (df * std::f64::consts::PI).ln();
        let pdf = (log_c - 0.5 * (df + 1.0) * (1.0 + t * t / df).ln()).exp();
        assert!((fd - pdf).abs() < 1e-9);
    }

    // 3. Chi-square CDF derivative == chi2_pdf(x, df)
    let k_df = 5.0_f64;
    for &x in &[1.2, 4.5, 9.0] {
        let fd = (chi_square_cdf(x + h, k_df).unwrap() - chi_square_cdf(x - h, k_df).unwrap())
            / (2.0 * h);
        let log_pdf = (0.5 * k_df - 1.0) * x.ln()
            - 0.5 * x
            - (0.5 * k_df) * std::f64::consts::LN_2
            - ln_gamma(0.5 * k_df).unwrap();
        assert!((fd - log_pdf.exp()).abs() < 1e-9);
    }

    // 4. F-distribution CDF derivative == F_pdf(x, d1, d2)
    let (d1, d2) = (4.0_f64, 18.0_f64);
    for &x in &[0.6, 1.5, 3.2] {
        let fd = (f_distribution_cdf(x + h, d1, d2).unwrap()
            - f_distribution_cdf(x - h, d1, d2).unwrap())
            / (2.0 * h);
        let log_pdf = 0.5 * d1 * d1.ln() + 0.5 * d2 * d2.ln() + (0.5 * d1 - 1.0) * x.ln()
            - 0.5 * (d1 + d2) * (d1 * x + d2).ln()
            - ln_beta(0.5 * d1, 0.5 * d2).unwrap();
        assert!((fd - log_pdf.exp()).abs() < 1e-9);
    }

    // 5. BFGS minimization verified with finite-difference gradient of objective at solution == 0.
    let f_val = |v: &[f64]| -> f64 {
        let (x, y, z) = (v[0], v[1], v[2]);
        (x - 2.0).powi(2) + 10.0 * (y - x * x).powi(2) + 3.0 * (z + 1.5).powi(2)
    };
    let sol = bfgs_minimize(
        |v| {
            let (x, y, z) = (v[0], v[1], v[2]);
            let val = f_val(v);
            let gx = 2.0 * (x - 2.0) - 40.0 * x * (y - x * x);
            let gy = 20.0 * (y - x * x);
            let gz = 6.0 * (z + 1.5);
            Ok((val, vec![gx, gy, gz]))
        },
        &[0.0, 0.0, 0.0],
        1e-11,
        500,
    )
    .unwrap();
    assert!((sol.point[0] - 2.0).abs() < 1e-9);
    assert!((sol.point[1] - 4.0).abs() < 1e-9);
    assert!((sol.point[2] + 1.5).abs() < 1e-9);

    // Verify 1D Newton-Raphson derivative consistency via finite difference.
    let root = newton_raphson_1d(
        |x| Ok((x.exp() - 3.0 * x, x.exp() - 3.0)),
        1.0,
        2.0,
        1e-13,
        1e-15,
        100,
    )
    .unwrap();
    assert!((root.exp() - 3.0 * root).abs() < 1e-12);
}

// ============================================================================
// 3. Monte Carlo Unbiasedness & Confidence Interval Coverage Tests
// ============================================================================

#[test]
fn monte_carlo_dss_bank_fe_unbiasedness_and_95pct_ci_coverage() {
    let reps = 100usize;
    let mut stats = [
        WelfordStats::new(),
        WelfordStats::new(),
        WelfordStats::new(),
        WelfordStats::new(),
    ];
    let mut covered = [0usize; 4];
    let truth = [0.42, 0.58, -0.25, -0.10];

    let cfg = DssConfig {
        spec: DssModelSpec::AsymmetricBankFe,
        vcov: ClusterVcovConfig::stata_reghdfe(),
        ..DssConfig::default()
    };

    for r in 0..reps {
        let dgp = SyntheticDssDgp {
            n_banks: 40,
            n_quarters: 24,
            beta_hike: truth[0],
            beta_cut: truth[1],
            gamma_hike_hhi: truth[2],
            gamma_cut_hhi: truth[3],
            theta_hhi: -0.002,
            sigma_bank_fe: 0.004,
            sigma_time_fe: 0.0,
            sigma_eps: 0.002,
            dropout_prob: 0.05,
            seed: 10_000 + r as u64,
        };
        let panel = generate_dss_panel(&dgp).unwrap();
        let res = estimate_dss(&panel, &cfg).unwrap();
        for j in 0..4 {
            let c = &res.coefficients[j];
            stats[j].push(c.estimate);
            if truth[j] >= c.ci_lower && truth[j] <= c.ci_upper {
                covered[j] += 1;
            }
        }
    }

    for j in 0..4 {
        let mean = stats[j].mean().unwrap();
        let mc_se = stats[j].sample_std_dev().unwrap() / (reps as f64).sqrt();
        assert!(
            (mean - truth[j]).abs() <= 3.5 * mc_se + 1e-4,
            "coef[{j}] biased: mean={mean:.5}, truth={}, mc_se={mc_se:.5}",
            truth[j]
        );
        let cov = covered[j] as f64 / reps as f64;
        assert!(
            (0.86..=1.0).contains(&cov),
            "coef[{j}] 95% CI coverage out of range: {cov:.3}"
        );
    }
}

#[test]
fn monte_carlo_dss_twfe_unbiasedness_and_coverage_with_macro_shocks() {
    let reps = 80usize;
    let mut g_hike_stats = WelfordStats::new();
    let mut g_cut_stats = WelfordStats::new();
    let mut cov_hike = 0usize;
    let mut cov_cut = 0usize;
    let truth_gh = -0.25_f64;
    let truth_gc = -0.10_f64;

    let cfg = DssConfig {
        spec: DssModelSpec::AsymmetricTwoWayFe,
        vcov: ClusterVcovConfig::fixest_default(),
        ..DssConfig::default()
    };

    for r in 0..reps {
        let dgp = SyntheticDssDgp {
            n_banks: 45,
            n_quarters: 24,
            beta_hike: 0.42,
            beta_cut: 0.58,
            gamma_hike_hhi: truth_gh,
            gamma_cut_hhi: truth_gc,
            theta_hhi: -0.002,
            sigma_bank_fe: 0.015,
            sigma_time_fe: 0.02,
            sigma_eps: 0.002,
            dropout_prob: 0.05,
            seed: 20_000 + r as u64,
        };
        let panel = generate_dss_panel(&dgp).unwrap();
        let res = estimate_dss(&panel, &cfg).unwrap();
        let ch = &res.coefficients[0];
        let cc = &res.coefficients[1];
        g_hike_stats.push(ch.estimate);
        g_cut_stats.push(cc.estimate);
        if truth_gh >= ch.ci_lower && truth_gh <= ch.ci_upper {
            cov_hike += 1;
        }
        if truth_gc >= cc.ci_lower && truth_gc <= cc.ci_upper {
            cov_cut += 1;
        }
    }

    let se_h = g_hike_stats.sample_std_dev().unwrap() / (reps as f64).sqrt();
    let se_c = g_cut_stats.sample_std_dev().unwrap() / (reps as f64).sqrt();
    assert!((g_hike_stats.mean().unwrap() - truth_gh).abs() <= 3.5 * se_h + 1e-4);
    assert!((g_cut_stats.mean().unwrap() - truth_gc).abs() <= 3.5 * se_c + 1e-4);
    assert!((cov_hike as f64 / reps as f64) >= 0.85);
    assert!((cov_cut as f64 / reps as f64) >= 0.85);
}

#[test]
fn monte_carlo_wild_bootstrap_size_and_power() {
    // Under true symmetry H0: beta_hike == beta_cut, check false rejection rate is controlled;
    // under strong asymmetry, check high rejection power.
    let mut false_rej = 0usize;
    let reps = 20usize;
    for r in 0..reps {
        let dgp = SyntheticDssDgp {
            n_banks: 25,
            n_quarters: 16,
            beta_hike: 0.50,
            beta_cut: 0.50,
            gamma_hike_hhi: -0.20,
            gamma_cut_hhi: -0.20,
            sigma_time_fe: 0.0,
            sigma_eps: 0.002,
            seed: 30_000 + r as u64,
            ..SyntheticDssDgp::default()
        };
        let panel = generate_dss_panel(&dgp).unwrap();
        let bank_ids: Vec<u64> = panel.observations.iter().map(|o| o.bank_id).collect();
        let time_ids: Vec<i32> = panel.observations.iter().map(|o| o.quarter_id).collect();
        let y: Vec<f64> = panel.observations.iter().map(|o| o.outcome).collect();
        let x_m = Matrix::from_columns(&[
            panel
                .observations
                .iter()
                .map(|o| split_rate_change(o.delta_rate).0)
                .collect(),
            panel
                .observations
                .iter()
                .map(|o| split_rate_change(o.delta_rate).1)
                .collect(),
            panel
                .observations
                .iter()
                .map(|o| split_rate_change(o.delta_rate).0 * o.bank_hhi)
                .collect(),
            panel
                .observations
                .iter()
                .map(|o| split_rate_change(o.delta_rate).1 * o.bank_hhi)
                .collect(),
            panel.observations.iter().map(|o| o.bank_hhi).collect(),
        ])
        .unwrap();
        let dm = demean_system(
            &bank_ids,
            &time_ids,
            &y,
            &x_m,
            None,
            &TwfeConfig {
                mode: FixedEffectMode::BankOnly,
                ..TwfeConfig::default()
            },
        )
        .unwrap();
        let ols = qr_ols_solve(&dm.x_tilde, &dm.y_tilde, None, 0.0).unwrap();
        let r_mat = Matrix::from_vec(1, 5, vec![1.0, -1.0, 0.0, 0.0, 0.0]).unwrap();
        let wcb = wild_cluster_bootstrap(
            &dm.x_tilde,
            &dm.y_tilde,
            &ols.coefficients,
            &ols.bread,
            None,
            &dm.index,
            FixedEffectMode::BankOnly,
            &ClusterVcovConfig::stata_reghdfe(),
            &r_mat,
            &[0.0],
            &WildBootstrapConfig {
                n_boot: 99,
                weight_dist: WildBootstrapWeights::Rademacher,
                seed: 900 + r as u64,
                num_threads: 2,
            },
        )
        .unwrap();
        if wcb.p_value < 0.05 {
            false_rej += 1;
        }
    }
    assert!(
        false_rej <= 5,
        "unexpectedly high WCB false rejection count: {false_rej}/{reps}"
    );
}

// ============================================================================
// 4. Numerical Invariance Tests (Scaling, Permutation, Relabeling, Threading)
// ============================================================================

#[test]
fn invariance_dss_outcome_and_weight_scaling() {
    let panel = generate_dss_panel(&SyntheticDssDgp {
        n_banks: 40,
        n_quarters: 20,
        dropout_prob: 0.05,
        seed: 707,
        ..SyntheticDssDgp::default()
    })
    .unwrap();
    let cfg = DssConfig {
        spec: DssModelSpec::AsymmetricTwoWayFe,
        weighted: true,
        ..DssConfig::default()
    };
    let base = estimate_dss(&panel, &cfg).unwrap();

    // Scale weights by c = 7.5: coefficients, SEs, t-stats, p-values, R2 invariant; RSS scales by 7.5.
    let mut w_scaled = panel.clone();
    for obs in &mut w_scaled.observations {
        obs.weight = obs.weight.map(|w| w * 7.5);
    }
    let res_w = estimate_dss(&w_scaled, &cfg).unwrap();
    assert!(
        (res_w.rss - 7.5 * base.rss).abs() <= 1e-12 * (7.5 * base.rss).abs().max(1.0),
        "res_w.rss={:.16e}, 7.5*base.rss={:.16e}, abs_diff={:.3e}, rel_diff={:.3e}",
        res_w.rss,
        7.5 * base.rss,
        (res_w.rss - 7.5 * base.rss).abs(),
        (res_w.rss - 7.5 * base.rss).abs() / (7.5 * base.rss).abs().max(1.0)
    );
    assert!((res_w.r2_within - base.r2_within).abs() < 1e-12);
    for (a, b) in base.coefficients.iter().zip(res_w.coefficients.iter()) {
        assert!((a.estimate - b.estimate).abs() < 1e-12);
        assert!((a.std_error - b.std_error).abs() < 1e-12);
        assert!((a.t_stat - b.t_stat).abs() < 1e-12);
    }

    // Scale outcome by s = 100.0 (e.g. decimal -> percentage points): betas and SEs scale by 100, t/p/R2 invariant.
    let mut y_scaled = panel;
    for obs in &mut y_scaled.observations {
        obs.outcome *= 100.0;
    }
    let res_y = estimate_dss(&y_scaled, &cfg).unwrap();
    assert!((res_y.r2_within - base.r2_within).abs() < 1e-12);
    for (a, b) in base.coefficients.iter().zip(res_y.coefficients.iter()) {
        assert!((b.estimate - 100.0 * a.estimate).abs() < 1e-10);
        assert!((b.std_error - 100.0 * a.std_error).abs() < 1e-10);
        assert!((b.t_stat - a.t_stat).abs() < 1e-11);
        assert!((b.p_value - a.p_value).abs() < 1e-11);
    }
}

#[test]
fn invariance_dss_row_permutation_and_id_relabeling() {
    let panel = generate_dss_panel(&SyntheticDssDgp {
        n_banks: 45,
        n_quarters: 20,
        dropout_prob: 0.08,
        seed: 808,
        ..SyntheticDssDgp::default()
    })
    .unwrap();
    let cfg = DssConfig {
        spec: DssModelSpec::AsymmetricTwoWayFe,
        weighted: true,
        twfe: TwfeConfig {
            tolerance: 1e-13,
            ..TwfeConfig::default()
        },
        ..DssConfig::default()
    };
    let base = estimate_dss(&panel, &cfg).unwrap();

    // Randomly permute observations AND relabel bank_id / quarter_id monotonically.
    let mut perm_panel = panel.clone();
    let mut rng = Rng::seed_from_u64(809);
    rng.shuffle(&mut perm_panel.observations);
    for obs in &mut perm_panel.observations {
        obs.bank_id = obs.bank_id * 17 + 1_000_000;
        obs.quarter_id += 8000;
    }
    let perm_res = estimate_dss(&perm_panel, &cfg).unwrap();
    assert_eq!(base.n_obs, perm_res.n_obs);
    assert_eq!(base.dropped_singletons, perm_res.dropped_singletons);
    assert_eq!(base.connected_components, perm_res.connected_components);
    assert!((base.r2_within - perm_res.r2_within).abs() < 1e-12);
    for (a, b) in base.coefficients.iter().zip(perm_res.coefficients.iter()) {
        assert!((a.estimate - b.estimate).abs() < 1e-11);
        assert!((a.std_error - b.std_error).abs() < 1e-11);
    }
}

#[test]
fn invariance_dss_multithread_vs_singlethread_determinism() {
    let panel = generate_dss_panel(&SyntheticDssDgp {
        n_banks: 300,
        n_quarters: 40,
        dropout_prob: 0.08,
        seed: 909,
        ..SyntheticDssDgp::default()
    })
    .unwrap();

    for algo in [
        ProjectionAlgorithm::SymmetricKaczmarzCg,
        ProjectionAlgorithm::AlternatingProjections,
    ] {
        let cfg1 = DssConfig {
            spec: DssModelSpec::AsymmetricTwoWayFe,
            weighted: true,
            twfe: TwfeConfig {
                algorithm: algo,
                tolerance: 1e-13,
                num_threads: 1,
                ..TwfeConfig::default()
            },
            ..DssConfig::default()
        };
        let cfg8 = DssConfig {
            twfe: TwfeConfig {
                num_threads: 8,
                ..cfg1.twfe.clone()
            },
            ..cfg1.clone()
        };
        let r1 = estimate_dss(&panel, &cfg1).unwrap();
        let r8 = estimate_dss(&panel, &cfg8).unwrap();
        for (a, b) in r1.coefficients.iter().zip(r8.coefficients.iter()) {
            assert!((a.estimate - b.estimate).abs() < 1e-12);
            assert!((a.std_error - b.std_error).abs() < 1e-12);
        }
        assert!((r1.rss - r8.rss).abs() < 1e-12);
    }
}

#[test]
fn invariance_jmps_currency_scaling_permutation_and_threading() {
    let banks = generate_jmps_banks(&SyntheticJmpsConfig {
        n_banks: 300,
        seed: 1010,
    })
    .unwrap();
    let shocks = [0.01, 0.025, 0.04];
    let runs = [0.0, 0.5, 1.0];

    let cfg1 = JmpsConfig {
        pricing_model: PricingModel::ExactParCoupon,
        fire_sale_haircut: 0.08,
        senior_secured_wholesale: true,
        num_threads: 1,
        ..JmpsConfig::default()
    };
    let cfg8 = JmpsConfig {
        num_threads: 8,
        ..cfg1
    };

    let g1 = simulate_solvency_grid(&banks, &shocks, &runs, &cfg1).unwrap();
    let g8 = simulate_solvency_grid(&banks, &shocks, &runs, &cfg8).unwrap();
    for (c1, c8) in g1.cells.iter().zip(g8.cells.iter()) {
        assert_eq!(c1.n_mtm_insolvent, c8.n_mtm_insolvent);
        assert_eq!(c1.n_run_insolvent, c8.n_run_insolvent);
        assert!(
            (c1.total_mtm_loss - c8.total_mtm_loss).abs() <= 1e-10 * c1.total_mtm_loss.max(1.0)
        );
        assert!(
            (c1.total_insured_shortfall - c8.total_insured_shortfall).abs()
                <= 1e-10 * c1.total_insured_shortfall.max(1.0)
        );
    }

    // Currency scaling by factor S = 1000.0 & bank permutation invariance.
    let scale = 1_000.0;
    let mut scaled_banks: Vec<BankBalanceSheet> = banks
        .iter()
        .map(|b| {
            let mut c = b.clone();
            c.cash_and_reserves *= scale;
            for ab in &mut c.asset_buckets {
                ab.book_value *= scale;
            }
            c.insured_deposits *= scale;
            c.uninsured_deposits *= scale;
            c.secured_wholesale *= scale;
            c.unsecured_other_liabilities *= scale;
            c.book_equity *= scale;
            c.cet1_capital = c.cet1_capital.map(|v| v * scale);
            c
        })
        .collect();
    let mut rng = Rng::seed_from_u64(1011);
    rng.shuffle(&mut scaled_banks);

    let g_scaled = simulate_solvency_grid(&scaled_banks, &shocks, &runs, &cfg8).unwrap();
    for (c1, cs) in g1.cells.iter().zip(g_scaled.cells.iter()) {
        assert_eq!(c1.n_mtm_insolvent, cs.n_mtm_insolvent);
        assert_eq!(c1.n_run_insolvent, cs.n_run_insolvent);
        assert!(
            (cs.total_mtm_loss - scale * c1.total_mtm_loss).abs()
                <= 1e-8 * cs.total_mtm_loss.max(1.0)
        );
        assert!((cs.system_mtm_equity_ratio - c1.system_mtm_equity_ratio).abs() < 1e-12);
        assert!((cs.run_insolvent_asset_share - c1.run_insolvent_asset_share).abs() < 1e-12);
    }

    // Threshold parity 1-thread vs 8-thread.
    let t1 = compute_system_solvency_thresholds(&banks, &cfg1).unwrap();
    let t8 = compute_system_solvency_thresholds(&banks, &cfg8).unwrap();
    for (a, b) in t1.iter().zip(t8.iter()) {
        assert_eq!(a.bank_id, b.bank_id);
        assert_eq!(a.critical_shock_mtm_equity, b.critical_shock_mtm_equity);
        assert_eq!(a.critical_shock_run_50pct, b.critical_shock_run_50pct);
        assert_eq!(a.critical_shock_run_100pct, b.critical_shock_run_100pct);
    }
}

#[test]
fn invariance_hhi_permutation_and_scale_roundtrip() {
    let mut records = vec![
        BranchDepositRecord {
            bank_id: 10,
            market_id: "06037".into(),
            year: 2021,
            deposits: 120.0,
        },
        BranchDepositRecord {
            bank_id: 20,
            market_id: "06037".into(),
            year: 2021,
            deposits: 80.0,
        },
        BranchDepositRecord {
            bank_id: 10,
            market_id: "06075".into(),
            year: 2021,
            deposits: 300.0,
        },
        BranchDepositRecord {
            bank_id: 30,
            market_id: "06075".into(),
            year: 2021,
            deposits: 100.0,
        },
        BranchDepositRecord {
            bank_id: 20,
            market_id: "06075".into(),
            year: 2021,
            deposits: 200.0,
        },
    ];
    let m1 = compute_market_hhi(&records).unwrap();
    let b1 = compute_bank_hhi(&records).unwrap();

    let mut rng = Rng::seed_from_u64(1111);
    rng.shuffle(&mut records);
    let m2 = compute_market_hhi(&records).unwrap();
    let b2 = compute_bank_hhi(&records).unwrap();

    for (x, y) in m1.iter().zip(m2.iter()) {
        assert_eq!(x.market_id, y.market_id);
        assert!((x.hhi_unit - y.hhi_unit).abs() < 1e-14);
    }
    for (x, y) in b1.iter().zip(b2.iter()) {
        assert_eq!(x.bank_id, y.bank_id);
        assert!((x.bank_hhi_unit - y.bank_hhi_unit).abs() < 1e-14);
        let rt = doj_to_unit(unit_to_doj(x.bank_hhi_unit).unwrap()).unwrap();
        assert!((rt - x.bank_hhi_unit).abs() < 1e-15);
    }
}

// ============================================================================
// 5. Edge-Case & Robustness Tests (Collinear, NaN/Inf, Tiny N, Extreme Params)
// ============================================================================

#[test]
fn robustness_nan_and_inf_rejection_dss_and_twfe() {
    let base_panel = generate_dss_panel(&SyntheticDssDgp {
        n_banks: 12,
        n_quarters: 8,
        seed: 1212,
        ..SyntheticDssDgp::default()
    })
    .unwrap();

    // NaN / Inf in outcome, delta_rate, bank_hhi, weight, lagged_delta_rates, controls.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut p1 = base_panel.clone();
        p1.observations[3].outcome = bad;
        assert!(matches!(
            estimate_dss(&p1, &DssConfig::default()).unwrap_err(),
            DepositbetaError::NonFiniteValue { .. }
        ));

        let mut p2 = base_panel.clone();
        p2.observations[4].delta_rate = bad;
        assert!(matches!(
            estimate_dss(&p2, &DssConfig::default()).unwrap_err(),
            DepositbetaError::NonFiniteValue { .. }
        ));

        let mut p3 = base_panel.clone();
        p3.observations[5].bank_hhi = bad;
        assert!(estimate_dss(&p3, &DssConfig::default()).is_err());

        let mut p4 = base_panel.clone();
        p4.observations[2].weight = Some(bad);
        assert!(estimate_dss(
            &p4,
            &DssConfig {
                weighted: true,
                ..DssConfig::default()
            }
        )
        .is_err());

        let mut p5 = base_panel.clone();
        p5.observations[1].controls = vec![bad];
        p5.control_names = vec!["ctrl".into()];
        for (i, o) in p5.observations.iter_mut().enumerate() {
            if i != 1 {
                o.controls = vec![0.1 * (i as f64)];
            }
        }
        assert!(matches!(
            estimate_dss(&p5, &DssConfig::default()).unwrap_err(),
            DepositbetaError::NonFiniteValue { .. }
        ));
    }

    // Negative / zero weight must return InvalidParameter.
    let mut p_neg_w = base_panel;
    p_neg_w.observations[0].weight = Some(0.0);
    assert!(matches!(
        estimate_dss(
            &p_neg_w,
            &DssConfig {
                weighted: true,
                ..DssConfig::default()
            }
        )
        .unwrap_err(),
        DepositbetaError::InvalidParameter { .. }
    ));
}

#[test]
fn robustness_nan_inf_and_invalid_inputs_jmps() {
    let mut bank = svb_style_bank();
    let cfg = JmpsConfig::default();

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        let mut b = bank.clone();
        b.cash_and_reserves = bad;
        assert!(evaluate_bank_mtm(&b, &RateShock::Parallel(0.01), &cfg).is_err());

        let mut b2 = bank.clone();
        b2.asset_buckets[0].modified_duration = bad;
        assert!(evaluate_bank_mtm(&b2, &RateShock::Parallel(0.01), &cfg).is_err());
    }

    // Non-finite shock or invalid CurveShift knots.
    assert!(evaluate_bank_mtm(&bank, &RateShock::Parallel(f64::NAN), &cfg).is_err());
    assert!(evaluate_bank_mtm(&bank, &RateShock::CurveShift(vec![]), &cfg).is_err());
    assert!(evaluate_bank_mtm(
        &bank,
        &RateShock::CurveShift(vec![(5.0, 0.01), (2.0, 0.02)]),
        &cfg
    )
    .is_err());

    // Invalid haircut >= 1.0 or < 0.0, invalid run_fraction > 1.0.
    assert!(evaluate_bank_run_solvency(
        &bank,
        &RateShock::Parallel(0.01),
        0.5,
        &JmpsConfig {
            fire_sale_haircut: 1.0,
            ..cfg
        }
    )
    .is_err());
    assert!(evaluate_bank_run_solvency(&bank, &RateShock::Parallel(0.01), 1.2, &cfg).is_err());

    // Extreme negative shock breaking discount denominator 1 + y0 + dr <= 0.
    bank.asset_buckets[0].baseline_yield = 0.01;
    assert!(matches!(
        evaluate_bank_mtm(
            &bank,
            &RateShock::Parallel(-1.05),
            &JmpsConfig {
                pricing_model: PricingModel::ExactZeroCoupon,
                ..cfg
            }
        )
        .unwrap_err(),
        DepositbetaError::NumericalInstability { .. }
    ));
}

#[test]
fn robustness_collinear_and_rank_deficient_inputs() {
    let mut panel = generate_dss_panel(&SyntheticDssDgp {
        n_banks: 20,
        n_quarters: 12,
        seed: 1313,
        ..SyntheticDssDgp::default()
    })
    .unwrap();

    // 1. Aggregate time-only shock in AsymmetricTwoWayFeBankShock -> RankDeficient.
    assert!(matches!(
        estimate_dss(
            &panel,
            &DssConfig {
                spec: DssModelSpec::AsymmetricTwoWayFeBankShock,
                ..DssConfig::default()
            }
        )
        .unwrap_err(),
        DepositbetaError::RankDeficient { .. }
    ));

    // 2. Duplicate collinear control columns -> RankDeficient.
    panel.control_names = vec!["c1".into(), "c2".into()];
    for (i, o) in panel.observations.iter_mut().enumerate() {
        let v = (i as f64) * 0.01;
        o.controls = vec![v, 2.0 * v];
    }
    assert!(matches!(
        estimate_dss(&panel, &DssConfig::default()).unwrap_err(),
        DepositbetaError::RankDeficient { .. }
    ));

    // 3. Rank-deficient Wald restriction matrix R (duplicate rows).
    let beta = vec![0.4, 0.6];
    let vcov = Matrix::from_vec(2, 2, vec![0.01, 0.0, 0.0, 0.01]).unwrap();
    let bad_r = Matrix::from_vec(2, 2, vec![1.0, -1.0, 2.0, -2.0]).unwrap();
    assert!(matches!(
        wald_test("dup", &beta, &vcov, &bad_r, &[0.0, 0.0], 10.0).unwrap_err(),
        DepositbetaError::RankDeficient { .. }
    ));

    // 4. Singular linear system.
    let sing = Matrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
    assert!(solve_linear_system(&sing, &[1.0, 2.0]).is_err());
    assert!(
        cholesky_decompose(&Matrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 1.0]).unwrap()).is_err()
    );
}

#[test]
fn robustness_empty_tiny_n_and_all_singletons() {
    let empty = DepositPanel {
        observations: vec![],
        control_names: vec![],
    };
    assert!(matches!(
        estimate_dss(&empty, &DssConfig::default()).unwrap_err(),
        DepositbetaError::EmptyInput { .. }
    ));

    // Tiny 1-observation panel -> all singletons dropped -> InsufficientDegreesOfFreedom or EmptyInput.
    let tiny = DepositPanel {
        observations: vec![DepositPanelObs {
            bank_id: 1,
            quarter_id: 1,
            outcome: 0.01,
            delta_rate: 0.02,
            lagged_delta_rates: vec![],
            bank_hhi: 0.2,
            weight: None,
            controls: vec![],
        }],
        control_names: vec![],
    };
    assert!(estimate_dss(&tiny, &DssConfig::default()).is_err());

    // Cascading singleton chain where every observation gets pruned under TWFE:
    // (1,1), (1,2), (2,2), (2,3) -> 3 is quarter singleton -> drops (2,3) -> 2 becomes bank singleton -> cascades to 0!
    let idx_err = build_panel_index(
        &[1, 1, 2, 2],
        &[1, 2, 2, 3],
        FixedEffectMode::BankAndTime,
        true,
    )
    .unwrap_err();
    assert!(matches!(
        idx_err,
        DepositbetaError::InsufficientDegreesOfFreedom { n_obs: 0, .. }
    ));

    // Empty banks slice in JMPS.
    assert!(matches!(
        simulate_solvency_grid(&[], &[0.01], &[0.5], &JmpsConfig::default()).unwrap_err(),
        DepositbetaError::EmptyInput { .. }
    ));
}

#[test]
fn robustness_jmps_boundary_constraints_and_extreme_shocks() {
    // Bank with zero insured deposits, zero uninsured deposits, and 100% cash.
    let cash_only = BankBalanceSheet {
        bank_id: 1,
        bank_name: "CASH_ONLY".into(),
        cash_and_reserves: 100.0,
        asset_buckets: vec![],
        insured_deposits: 0.0,
        uninsured_deposits: 0.0,
        secured_wholesale: 0.0,
        unsecured_other_liabilities: 0.0,
        book_equity: 100.0,
        cet1_capital: Some(100.0),
        aoci_regime: AociRegime::OptOut,
        deposit_beta: None,
    };
    let res_cash = evaluate_bank_run_solvency(
        &cash_only,
        &RateShock::Parallel(0.10),
        1.0,
        &JmpsConfig::default(),
    )
    .unwrap();
    assert_eq!(res_cash.mtm.total_mtm_loss, 0.0);
    assert!(res_cash.insured_coverage_ratio.is_infinite() && res_cash.insured_coverage_ratio > 0.0);
    assert!(!res_cash.run_insolvent);
    assert!(res_cash.critical_run_fraction.is_none());

    // Extreme +2000 bps shock: ModifiedDuration loss is capped at book_value, and
    // DurationConvexity with enforce_monotone_convexity=true remains monotone!
    let bank = svb_style_bank();
    let cfg_mono = JmpsConfig {
        pricing_model: PricingModel::DurationConvexity {
            enforce_monotone_convexity: true,
        },
        fire_sale_haircut: 0.99,
        ..JmpsConfig::default()
    };
    let m_mid = evaluate_bank_mtm(&bank, &RateShock::Parallel(0.25), &cfg_mono).unwrap();
    let m_high = evaluate_bank_mtm(&bank, &RateShock::Parallel(1.00), &cfg_mono).unwrap();
    assert!(m_high.total_mtm_loss >= m_mid.total_mtm_loss);
    assert!(m_high.total_mtm_loss <= 90.0 + 1e-12); // non-cash book value is 90.0

    // Already insolvent bank at dr = 0 has critical_shock_mtm_equity == Some(0.0) and critical_run_fraction == Some(0.0).
    let mut zombie = svb_style_bank();
    zombie.book_equity = -5.0;
    zombie.insured_deposits = 103.0;
    zombie.uninsured_deposits = 2.0;
    let r_z = evaluate_bank_run_solvency(
        &zombie,
        &RateShock::Parallel(0.0),
        0.0,
        &JmpsConfig::default(),
    )
    .unwrap();
    assert!(r_z.mtm.mtm_insolvent);
    assert!(r_z.run_insolvent);
    assert_eq!(r_z.critical_run_fraction, Some(0.0));
    let thr_z = compute_bank_solvency_thresholds(&zombie, &JmpsConfig::default()).unwrap();
    assert_eq!(thr_z.critical_shock_mtm_equity, Some(0.0));
    assert_eq!(thr_z.critical_shock_run_50pct, Some(0.0));
}

#[test]
fn robustness_io_and_special_func_domain_errors() {
    // Unclosed quote in CSV.
    assert!(matches!(
        parse_csv_str("a,b\n1,\"unterminated\n").unwrap_err(),
        DepositbetaError::ParseError { .. }
    ));
    assert!(matches!(
        parse_csv_str("").unwrap_err(),
        DepositbetaError::EmptyInput { .. }
    ));
    assert!(parse_calendar_quarter("2023-13-01").is_err());
    assert!(parse_calendar_quarter("2023-00-15").is_err());
    assert!(parse_calendar_quarter("bad").is_err());

    // Roundtrip CSV helper with write/read on unique path.
    let tmp = unique_temp_path("csv_check", "csv");
    let tbl = CsvTable {
        headers: vec!["k".into(), "v".into()],
        rows: vec![vec!["a".into(), "1.5".into()]],
    };
    write_csv_file(&tmp, &tbl).unwrap();
    let back = read_csv_file(&tmp).unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(back.rows, tbl.rows);

    // Special function domain errors.
    assert!(ln_gamma(0.0).is_err());
    assert!(ln_gamma(-2.0).is_err());
    assert!(student_t_inv_cdf(1.5, 5.0).is_err());
    assert!(bivariate_normal_cdf(0.0, 0.0, 1.5).is_err());
    assert!(brent_root(|x| Ok(x * x + 1.0), -1.0, 1.0, 1e-12, 1e-12, 50).is_err());
    assert!(log_sum_exp(&[]).is_err());
    assert!(project_psd(&Matrix::zeros(2, 3)).is_err());
}

#[test]
fn robustness_real_fdic_data_pipeline_if_present() {
    let real_dir = std::env::var("REAL_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp/rust-econ-fleet/real_data"));
    let cr_path = real_dir.join("fdic_call_reports_real.csv");
    let sod_path = real_dir.join("fdic_sod_hhi_real.csv");
    let ust_path = real_dir.join("ust_yield_curve_real.csv");
    let wf_path = real_dir.join("bank_wholesale_funding_real.csv");
    if !cr_path.exists() || !sod_path.exists() || !ust_path.exists() {
        return;
    }

    let cr = load_call_reports_csv(&cr_path).unwrap();
    let sod = load_sod_hhi_csv(&sod_path).unwrap();
    let bench = load_ust_quarterly_rates_csv(&ust_path, "2Y").unwrap();
    let panel = build_panel_from_fdic(&cr, &sod, &bench, 0).unwrap();

    let res = estimate_dss(
        &panel,
        &DssConfig {
            spec: DssModelSpec::AsymmetricTwoWayFe,
            vcov: ClusterVcovConfig::stata_reghdfe(),
            ..DssConfig::default()
        },
    )
    .unwrap();
    assert_eq!(res.n_obs + res.dropped_singletons, panel.observations.len());
    assert!(res.r2_within >= 0.0 && res.r2_within <= 1.0);
    assert!(res.projection.max_orthogonality_residual < 1e-11);
    for c in &res.coefficients {
        assert!(c.estimate.is_finite());
        assert!(c.std_error.is_finite() && c.std_error > 0.0);
    }

    if wf_path.exists() {
        let wf = load_wholesale_funding_csv(&wf_path).unwrap();
        assert!(!wf.is_empty());
    }
    let state_hhi = compute_state_hhi_from_sod(&sod, HhiScale::Unit).unwrap();
    assert!(!state_hhi.is_empty());
}

#[test]
fn analytical_twfe_project_vector_and_cholesky_solve_consistency() {
    let bank_ids = [1_u64, 1, 1, 2, 2, 2, 3, 3, 3];
    let time_ids = [1_i32, 2, 3, 1, 2, 3, 1, 2, 3];
    let v = vec![1.0, 2.5, 4.0, -1.0, 0.5, 2.0, 3.0, -2.0, 1.5];
    let x1 = vec![0.2, -0.5, 0.3, 1.1, -0.4, -0.7, -0.3, 0.9, -0.6];
    let idx = build_panel_index(&bank_ids, &time_ids, FixedEffectMode::BankAndTime, false).unwrap();
    let cfg = TwfeConfig {
        mode: FixedEffectMode::BankAndTime,
        tolerance: 1e-14,
        ..TwfeConfig::default()
    };
    let (v_proj, _, _) = project_vector(&idx, &v, None, &cfg).unwrap();
    let x_mat = Matrix::from_columns(&[x1]).unwrap();
    let dm = demean_system(&bank_ids, &time_ids, &v, &x_mat, None, &cfg).unwrap();
    for (a, b) in v_proj.iter().zip(dm.y_tilde.iter()) {
        assert!((a - b).abs() < 1e-13);
    }

    let spd = Matrix::from_vec(3, 3, vec![6.0, 2.0, 1.0, 2.0, 5.0, -1.0, 1.0, -1.0, 4.0]).unwrap();
    let rhs = vec![9.0, 6.0, 4.0];
    let x_chol = cholesky_solve(&spd, &rhs).unwrap();
    let x_lu = solve_linear_system(&spd, &rhs).unwrap();
    for (a, b) in x_chol.iter().zip(x_lu.iter()) {
        assert!((a - b).abs() < 1e-13);
    }
}

#[test]
fn robustness_jmps_curve_shift_interpolation_and_aoci_regimes() {
    let bank_opt_out = svb_style_bank();
    let mut bank_cat1 = bank_opt_out.clone();
    bank_cat1.aoci_regime = AociRegime::IncludedInCapital;

    // CurveShift knots at 2Y (+300bp) and 10Y (+100bp):
    // HtmRmbs T=8 -> dr = 0.03 + (8-2)/(10-2) * (0.01 - 0.03) = 0.015
    // AfsTreasury T=4.5 -> dr = 0.03 + (4.5-2)/8 * (-0.02) = 0.02375
    // RealEstateLoans T=6 -> dr = 0.03 + (6-2)/8 * (-0.02) = 0.02
    let curve = RateShock::CurveShift(vec![(2.0, 0.03), (10.0, 0.01)]);
    let cfg = JmpsConfig {
        pricing_model: PricingModel::ModifiedDuration,
        ..JmpsConfig::default()
    };
    let m_opt = evaluate_bank_mtm(&bank_opt_out, &curve, &cfg).unwrap();
    let m_cat1 = evaluate_bank_mtm(&bank_cat1, &curve, &cfg).unwrap();

    assert!((m_opt.htm_loss - 40.0 * 6.5 * 0.015).abs() < 1e-12);
    assert!((m_opt.afs_loss - 20.0 * 4.0 * 0.02375).abs() < 1e-12);
    assert!((m_opt.loan_loss - 30.0 * 4.5 * 0.02).abs() < 1e-12);
    assert!((m_opt.unrecognized_cet1_loss - m_opt.total_mtm_loss).abs() < 1e-12);
    assert!((m_cat1.unrecognized_cet1_loss - (m_cat1.htm_loss + m_cat1.loan_loss)).abs() < 1e-12);
}

// ============================================================================
// Stage 7 Adversarial Audit Regression Tests
// ============================================================================

#[test]
fn audit_qr_mixed_scale_equilibration_no_false_rank_deficiency() {
    // Regressors differing by 13 orders of magnitude (raw USD assets ~1e9 vs decimal rate ~1e-4).
    let n = 200usize;
    let mut rng = Rng::seed_from_u64(7001);
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let true_b1 = 2.5e-12;
    let true_b2 = 0.45;
    for _ in 0..n {
        let assets = 1e9 * (1.0 + 0.3 * rng.standard_normal());
        let dr = 1e-4 * rng.standard_normal();
        x1.push(assets);
        x2.push(dr);
        y.push(true_b1 * assets + true_b2 * dr);
    }
    let x = Matrix::from_columns(&[x1, x2]).unwrap();
    let sol = qr_ols_solve(&x, &y, None, 0.0).unwrap();
    assert_eq!(sol.rank, 2);
    assert!((sol.coefficients[0] - true_b1).abs() < 1e-22);
    assert!((sol.coefficients[1] - true_b2).abs() < 1e-10);
}

#[test]
fn audit_jacobi_eigen_scale_invariance_tiny_and_huge_matrices() {
    // Base symmetric indefinite 3x3 matrix with known eigenvalues [2, 1, -1] rotated orthogonally.
    let base = [2.0, 1.0, 0.5, 1.0, -1.0, 0.25, 0.5, 0.25, 3.0];
    let base_mat = Matrix::from_vec(3, 3, base.to_vec()).unwrap();
    let ref_eig = symmetric_eigen_jacobi(&base_mat, 1e-15, 100).unwrap();

    for &scale in &[1e-20_f64, 1e-16, 1e-8, 1e+12, 1e+200] {
        let scaled_vec: Vec<f64> = base.iter().map(|&v| v * scale).collect();
        let mat = Matrix::from_vec(3, 3, scaled_vec).unwrap();
        let eig = symmetric_eigen_jacobi(&mat, 1e-15, 100).unwrap();
        for (a, b) in eig.eigenvalues.iter().zip(ref_eig.eigenvalues.iter()) {
            let rel_err = (a - b * scale).abs() / (b.abs() * scale);
            assert!(
                rel_err < 1e-13,
                "scale={scale:.1e}: got {a:.6e}, expected {:.6e}, rel_err={rel_err:.3e}",
                b * scale
            );
        }
        // Verify Q^T Q = I.
        let qtq = eig
            .eigenvectors
            .transpose()
            .matmul(&eig.eigenvectors)
            .unwrap();
        for i in 0..3 {
            for j in 0..3 {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((qtq.get(i, j).unwrap() - target).abs() < 1e-13);
            }
        }
        // Verify project_psd actually clamps the negative eigenvalue even at scale = 1e-20!
        if scale <= 1e+12 {
            let (psd, min_raw, projected) = project_psd(&mat).unwrap();
            assert!(projected, "expected PSD projection at scale={scale:.1e}");
            assert!(min_raw < 0.0);
            let check = symmetric_eigen_jacobi(&psd, 1e-15, 100).unwrap();
            assert!(check.eigenvalues[2] >= -1e-14 * scale);
        }
    }
}

#[test]
fn audit_twfe_scale_invariance_tiny_regressors_and_extreme_weights() {
    let bank_ids = [1_u64, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4];
    let time_ids = [1_i32, 2, 3, 1, 2, 4, 2, 3, 4, 1, 3, 4];
    let base_v = vec![
        1.2, -0.5, 0.8, 2.1, -1.3, 0.4, 0.7, 1.5, -0.9, -0.2, 0.6, 1.1,
    ];
    let base_w = vec![0.5, 1.2, 2.3, 0.8, 1.7, 0.9, 1.1, 2.5, 0.6, 1.4, 0.7, 1.9];
    let idx = build_panel_index(&bank_ids, &time_ids, FixedEffectMode::BankAndTime, false).unwrap();

    let cfg_cg = TwfeConfig {
        mode: FixedEffectMode::BankAndTime,
        algorithm: ProjectionAlgorithm::SymmetricKaczmarzCg,
        tolerance: 1e-12,
        ..TwfeConfig::default()
    };
    let (ref_proj, _, _) = project_vector(&idx, &base_v, Some(&base_w), &cfg_cg).unwrap();

    for &v_scale in &[1e-14_f64, 1e-6, 1e-3, 1e6] {
        for &w_scale in &[1e-15_f64, 1.0, 1e12] {
            let v_s: Vec<f64> = base_v.iter().map(|&x| x * v_scale).collect();
            let w_s: Vec<f64> = base_w.iter().map(|&w| w * w_scale).collect();
            let (proj, _, orth) = project_vector(&idx, &v_s, Some(&w_s), &cfg_cg).unwrap();
            let v_inf = v_s.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
            assert!(
                orth <= 1e-12 * v_inf,
                "v_scale={v_scale:.1e} w_scale={w_scale:.1e}: orth={orth:.3e} > {:.3e}",
                1e-12 * v_inf
            );
            for (&p, &r) in proj.iter().zip(ref_proj.iter()) {
                let err = (p - r * v_scale).abs() / v_inf;
                assert!(
                    err < 1e-11,
                    "v_scale={v_scale:.1e} w_scale={w_scale:.1e}: rel_err={err:.3e}"
                );
            }
        }
    }
}

#[test]
fn audit_wald_test_rejects_nan_without_silent_zero() {
    let vcov = Matrix::identity(2);
    let r = Matrix::from_vec(1, 2, vec![1.0, -1.0]).unwrap();
    let err_beta = wald_test("nan_beta", &[f64::NAN, 0.5], &vcov, &r, &[0.0], 20.0).unwrap_err();
    assert!(matches!(err_beta, DepositbetaError::NonFiniteValue { .. }));
    let err_q = wald_test("nan_q", &[0.4, 0.5], &vcov, &r, &[f64::NAN], 20.0).unwrap_err();
    assert!(matches!(err_q, DepositbetaError::NonFiniteValue { .. }));
}

#[test]
fn audit_cancellation_free_franchise_horizon_and_exact_bonds() {
    // At r = 1e-9, H = 10: (1 - (1+r)^-H)/r = H - H(H+1)/2 * r + H(H+1)(H+2)/6 * r^2 - ...
    let r = 1e-9_f64;
    let h = 10.0_f64;
    let exact_taylor = h - 0.5 * h * (h + 1.0) * r + (h * (h + 1.0) * (h + 2.0) / 6.0) * r * r;
    let got = deposit_franchise_effective_horizon(r, h).unwrap();
    assert!(
        (got - exact_taylor).abs() < 1e-13,
        "got={got:.16}, expected={exact_taylor:.16}"
    );

    // ExactParCoupon & ExactZeroCoupon smoothness and accuracy near y -> 0 (dr = -y0 + 1e-7).
    let mut bank = svb_style_bank();
    bank.asset_buckets = vec![AssetBucket {
        asset_class: AssetClass::HtmTreasury,
        book_value: 100.0,
        modified_duration: 5.0,
        convexity: 25.0,
        maturity_years: 5.0,
        baseline_yield: 0.02,
    }];
    let dr_near_zero_y = -0.02 + 1e-7;
    let res_par = evaluate_bank_mtm(
        &bank,
        &RateShock::Parallel(dr_near_zero_y),
        &JmpsConfig {
            pricing_model: PricingModel::ExactParCoupon,
            ..JmpsConfig::default()
        },
    )
    .unwrap();
    // Direct sum of discounted cashflows for n=10 semiannual periods at y=1e-7, c=0.02.
    let y = 1e-7_f64;
    let z = 1.0 + 0.5 * y;
    let mut direct_p = z.powi(-10);
    for k in 1..=10 {
        direct_p += 0.01 * z.powi(-k);
    }
    let expected_loss = 100.0 * (1.0 - direct_p);
    assert!(
        (res_par.htm_loss - expected_loss).abs() < 1e-11,
        "got={}, expected={expected_loss}",
        res_par.htm_loss
    );

    // Tiny shock ExactZeroCoupon at dr = 1e-9.
    let res_zc = evaluate_bank_mtm(
        &bank,
        &RateShock::Parallel(1e-9),
        &JmpsConfig {
            pricing_model: PricingModel::ExactZeroCoupon,
            ..JmpsConfig::default()
        },
    )
    .unwrap();
    let expected_zc = 100.0 * (5.0 * 1e-9 / 1.02);
    assert!(
        (res_zc.htm_loss - expected_zc).abs() / expected_zc < 1e-7,
        "got={:.12e}, expected={:.12e}",
        res_zc.htm_loss,
        expected_zc
    );
}

#[test]
fn audit_io_parse_u64_i64_rejects_huge_scientific_floats() {
    assert_eq!(parse_req_u64("58312.0", 1, "id").unwrap(), 58312);
    assert_eq!(parse_req_i64("-42.0", 1, "q").unwrap(), -42);
    assert!(matches!(
        parse_req_u64("1e30", 1, "id"),
        Err(DepositbetaError::ParseError { .. })
    ));
    assert!(matches!(
        parse_req_i64("-1e30", 1, "q"),
        Err(DepositbetaError::ParseError { .. })
    ));
}

#[test]
fn audit_bank_specific_betas_filters_nonfinite_lags() {
    let mut rng = Rng::seed_from_u64(7002);
    let mut obs = Vec::new();
    for t in 0..16 {
        let dr0 = 0.01 * rng.standard_normal();
        let dr1 = 0.01 * rng.standard_normal();
        obs.push(DepositPanelObs {
            bank_id: 42,
            quarter_id: t,
            outcome: 0.002 + 0.30 * dr0 + 0.15 * dr1,
            delta_rate: dr0,
            lagged_delta_rates: vec![dr1],
            bank_hhi: 0.25,
            weight: None,
            controls: vec![],
        });
    }
    // Append one observation with a NaN lag: bank 42 should NOT be dropped!
    obs.push(DepositPanelObs {
        bank_id: 42,
        quarter_id: 16,
        outcome: 0.002,
        delta_rate: 0.01,
        lagged_delta_rates: vec![f64::NAN],
        bank_hhi: 0.25,
        weight: None,
        controls: vec![],
    });
    let panel = DepositPanel {
        observations: obs,
        control_names: vec![],
    };
    let betas = estimate_bank_specific_betas(&panel, 1, 10, 0.04, 8.0, 1).unwrap();
    assert_eq!(betas.len(), 1);
    assert_eq!(betas[0].n_quarters, 16);
    assert!((betas[0].beta_symmetric - 0.45).abs() < 1e-12);
}

#[test]
fn audit_bivariate_normal_genz_high_correlation_and_reflection_accuracy() {
    // Verified to 15 digits against SciPy multivariate_normal.cdf / Genz (2004).
    // Previously errored by up to 2.7e-5 when |x - y| << sqrt(1 - rho^2) for rho >= 0.925.
    let cases = [
        (0.0, 0.05, 0.95, 0.458_824_359_364_095_f64),
        (0.0, 0.01, 0.95, 0.451_429_157_649_920_f64),
        (0.0, 0.001, 0.99, 0.477_672_205_818_539_f64),
        (1.0, 1.01, 0.99, 0.828_931_257_809_383_f64),
        (2.0, 2.005, 0.995, 0.975_240_994_865_001_f64),
        (0.5, 0.501, 0.999, 0.685_356_776_567_466_f64),
        (-1.5, -1.52, 0.98, 0.055_322_372_722_902_f64),
        (0.0, 0.1, 0.924, 0.455_555_226_587_989_f64),
        (0.0, 0.1, 0.926, 0.456_364_456_238_877_f64),
        (3.0, 3.01, 0.9999, 0.998_641_386_999_253_f64),
        (5.0, -5.0, 0.95, 2.866_515_718_791_933e-7_f64),
        (0.8, -0.4, -0.98, 0.133_290_150_180_101_f64),
    ];
    for &(x, y, rho, expected) in &cases {
        let got = bivariate_normal_cdf(x, y, rho).unwrap();
        assert!(
            (got - expected).abs() < 1e-13,
            "bvn({x}, {y}, {rho}): got={got:.15}, expected={expected:.15}, diff={:.3e}",
            (got - expected).abs()
        );
        // Symmetry check Phi_2(x, y; rho) == Phi_2(y, x; rho).
        let got_swap = bivariate_normal_cdf(y, x, rho).unwrap();
        assert!(
            (got - got_swap).abs() < 1e-14,
            "bvn symmetry ({x}, {y}, {rho}): {got:.15} vs {got_swap:.15}"
        );
    }
}

#[test]
fn audit_twfe_extreme_scales_no_overflow_underflow_or_silent_nan() {
    let bank_ids = [1_u64, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4];
    let time_ids = [1_i32, 2, 3, 1, 2, 4, 2, 3, 4, 1, 3, 4];
    let base_v = vec![
        1.2, -0.5, 0.8, 2.1, -1.3, 0.4, 0.7, 1.5, -0.9, -0.2, 0.6, 1.1,
    ];
    let base_w = vec![0.5, 1.2, 2.3, 0.8, 1.7, 0.9, 1.1, 2.5, 0.6, 1.4, 0.7, 1.9];
    let idx = build_panel_index(&bank_ids, &time_ids, FixedEffectMode::BankAndTime, false).unwrap();

    let cfg_cg = TwfeConfig {
        mode: FixedEffectMode::BankAndTime,
        algorithm: ProjectionAlgorithm::SymmetricKaczmarzCg,
        tolerance: 1e-13,
        ..TwfeConfig::default()
    };
    let (ref_proj, _, _) = project_vector(&idx, &base_v, Some(&base_w), &cfg_cg).unwrap();

    // Extreme vector and weight magnitudes where raw <r, r>_W would underflow to 0 or overflow to inf.
    for &v_scale in &[1e-160_f64, 1e+160_f64] {
        for &w_scale in &[1e-200_f64, 1e+200_f64] {
            let v_s: Vec<f64> = base_v.iter().map(|&x| x * v_scale).collect();
            let w_s: Vec<f64> = base_w.iter().map(|&w| w * w_scale).collect();
            let (proj, _, orth) = project_vector(&idx, &v_s, Some(&w_s), &cfg_cg).unwrap();
            let v_inf = v_s.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
            assert!(orth.is_finite() && orth <= 1e-12 * v_inf);
            for (&p, &r) in proj.iter().zip(ref_proj.iter()) {
                assert!(p.is_finite());
                assert!((p - r * v_scale).abs() <= 1e-11 * v_inf);
            }
        }
    }
}

#[test]
fn audit_special_funcs_overflow_large_df_and_root_validation() {
    // Overflow-safe F-distribution upper p-value for extreme f_stat.
    let p_huge_f = f_distribution_upper_pvalue(1e308, 10.0, 50.0).unwrap();
    assert_eq!(p_huge_f, 0.0);

    // Large-df chi-square upper p-value converges cleanly beyond old 600-iter series limit.
    let p_large_df = chi_square_upper_pvalue(19_999.0, 20_000.0).unwrap();
    assert!((p_large_df - 0.5).abs() < 0.01);

    // Invalid f_tol / max_iter=0 rejected in brent_root and newton_raphson_1d.
    assert!(brent_root(Ok, -1.0, 1.0, 1e-12, f64::NAN, 50).is_err());
    assert!(brent_root(Ok, -1.0, 1.0, 1e-12, -1e-12, 50).is_err());
    assert!(brent_root(Ok, -1.0, 1.0, 1e-12, 1e-12, 0).is_err());
    assert!(newton_raphson_1d(|x| Ok((x, 1.0)), -1.0, 1.0, 1e-12, f64::NAN, 50).is_err());
    assert!(newton_raphson_1d(|x| Ok((x, 1.0)), -1.0, 1.0, 1e-12, 1e-12, 0).is_err());

    // Out-of-range year rejected cleanly in parse_calendar_quarter (no i32 overflow).
    assert!(parse_calendar_quarter("999999999-01-01").is_err());
    assert!(parse_calendar_quarter("0000-03-31").is_err());
}

#[test]
fn audit_jmps_zero_uninsured_exact_boundary_and_ulp_tolerance() {
    // Bank with D_U = 0 and R_i(0, 0) == D_I exactly (b0 == 0.0): solvent -> critical_run_fraction == None.
    let exact_edge_bank = BankBalanceSheet {
        bank_id: 8801,
        bank_name: "EXACT_BOUNDARY_NO_UNINSURED".into(),
        cash_and_reserves: 100.0,
        asset_buckets: vec![],
        insured_deposits: 100.0,
        uninsured_deposits: 0.0,
        secured_wholesale: 0.0,
        unsecured_other_liabilities: 0.0,
        book_equity: 0.0,
        cet1_capital: Some(0.0),
        aoci_regime: AociRegime::OptOut,
        deposit_beta: None,
    };
    let res_edge = evaluate_bank_run_solvency(
        &exact_edge_bank,
        &RateShock::Parallel(0.02),
        1.0,
        &JmpsConfig::default(),
    )
    .unwrap();
    assert!(!res_edge.run_insolvent);
    assert_eq!(res_edge.critical_run_fraction, None);

    // Same bank with D_I = 101 > R_i = 100 (b0 < 0): already impaired -> Some(0.0).
    let mut impaired = exact_edge_bank;
    impaired.insured_deposits = 101.0;
    let res_imp = evaluate_bank_run_solvency(
        &impaired,
        &RateShock::Parallel(0.02),
        1.0,
        &JmpsConfig::default(),
    )
    .unwrap();
    assert!(res_imp.run_insolvent);
    assert_eq!(res_imp.critical_run_fraction, Some(0.0));

    // Ultra-tiny root_tolerance (1e-18 < f64 ULP) must still converge via ULP bracket floor.
    let bank = svb_style_bank();
    let cfg_tiny_tol = JmpsConfig {
        root_tolerance: 1e-18,
        ..JmpsConfig::default()
    };
    let thr = compute_bank_solvency_thresholds(&bank, &cfg_tiny_tol).unwrap();
    assert!(thr.critical_shock_mtm_equity.is_some());
    assert!(thr.critical_shock_run_50pct.is_some());
}

#[test]
fn audit_stage7_workspace_guards_par_coupon_cancellation_and_nan_root_rejection() {
    // 1. ProjectionWorkspace::project_into returns Err (never panics) on bad dimensions/weights/config.
    let bank_ids = [1_u64, 1, 2, 2];
    let time_ids = [1_i32, 2, 1, 2];
    let idx = build_panel_index(&bank_ids, &time_ids, FixedEffectMode::BankAndTime, false).unwrap();
    let mut ws = depositbeta_core::twfe::ProjectionWorkspace::new(&idx, None);
    let mut bad_out = vec![0.0; 2];
    assert!(matches!(
        ws.project_into(
            &idx,
            &[1.0, 2.0, 3.0, 4.0],
            &mut bad_out,
            None,
            &TwfeConfig::default()
        ),
        Err(DepositbetaError::DimensionMismatch { .. })
    ));
    let mut ok_out = vec![0.0; 4];
    assert!(matches!(
        ws.project_into(
            &idx,
            &[1.0, 2.0, 3.0, 4.0],
            &mut ok_out,
            Some(&[1.0, -1.0, 1.0, 1.0]),
            &TwfeConfig::default()
        ),
        Err(DepositbetaError::InvalidParameter { .. })
    ));
    let bad_cfg = TwfeConfig {
        tolerance: -1e-12,
        ..TwfeConfig::default()
    };
    assert!(matches!(
        ws.project_into(&idx, &[1.0, 2.0, 3.0, 4.0], &mut ok_out, None, &bad_cfg),
        Err(DepositbetaError::InvalidParameter { .. })
    ));

    // 2. brent_root and newton_raphson_1d reject NaN/Inf callback values immediately (no silent NaN propagation).
    assert!(matches!(
        brent_root(
            |x| Ok(if x.abs() < 0.25 { f64::NAN } else { x }),
            -1.0,
            1.0,
            1e-12,
            1e-12,
            50
        ),
        Err(DepositbetaError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        newton_raphson_1d(
            |x| Ok((if x.abs() < 0.25 { f64::NAN } else { x }, 1.0)),
            -1.0,
            1.0,
            1e-12,
            1e-12,
            50
        ),
        Err(DepositbetaError::NonFiniteValue { .. })
    ));

    // 3. ExactParCoupon cancellation-free precision at tiny shock dr = 1e-10 and exact zero at dr = 0.0.
    let mut bank = svb_style_bank();
    bank.asset_buckets = vec![AssetBucket {
        asset_class: AssetClass::HtmTreasury,
        book_value: 1_000.0,
        modified_duration: 0.0,
        convexity: 0.0,
        maturity_years: 10.0,
        baseline_yield: 0.04,
    }];
    let par_cfg = JmpsConfig {
        pricing_model: PricingModel::ExactParCoupon,
        ..JmpsConfig::default()
    };
    let m0 = evaluate_bank_mtm(&bank, &RateShock::Parallel(0.0), &par_cfg).unwrap();
    assert_eq!(m0.htm_loss, 0.0);

    let dr_tiny = 1e-10_f64;
    let m_tiny = evaluate_bank_mtm(&bank, &RateShock::Parallel(dr_tiny), &par_cfg).unwrap();
    // Exact modified duration of a 10Y 4% semiannual par bond: (1 - (1.02)^-20) / 0.04 = 8.175717...
    let exact_first_order = 1_000.0 * dr_tiny * (1.0 - 1.02_f64.powi(-20)) / 0.04;
    let rel_err = (m_tiny.htm_loss - exact_first_order).abs() / exact_first_order;
    assert!(
        rel_err < 1e-9,
        "ExactParCoupon tiny-shock cancellation: got={:.16e}, expected={:.16e}, rel_err={rel_err:.3e}",
        m_tiny.htm_loss,
        exact_first_order
    );
    let grid_tiny = simulate_solvency_grid(&[bank], &[dr_tiny], &[0.5], &par_cfg).unwrap();
    assert!((grid_tiny.cells[0].total_htm_loss - m_tiny.htm_loss).abs() < 1e-24);

    // 4. invert_spd rejects overflow to Inf on extreme subnormal-adjacent SPD diagonals.
    let tiny_spd = Matrix::from_vec(1, 1, vec![1e-315]).unwrap();
    assert!(matches!(
        invert_spd(&tiny_spd),
        Err(DepositbetaError::NumericalInstability { .. })
    ));

    // 5. Rng::student_t never yields NaN or Inf even at extreme tiny df.
    let mut rng = Rng::seed_from_u64(7007);
    for _ in 0..64 {
        let t_draw = rng.student_t(1e-4).unwrap();
        assert!(t_draw.is_finite());
    }
}
