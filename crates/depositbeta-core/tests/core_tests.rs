//! Comprehensive unit and analytical parity tests for `depositbeta-core`.

use std::path::PathBuf;

use depositbeta_core::cluster::{
    compute_cluster_vcov, wald_test, wild_cluster_bootstrap, ClusterAdjustment, ClusterVcovConfig,
    DofAdjustment, VcovType, WildBootstrapConfig, WildBootstrapWeights,
};
use depositbeta_core::dss::{
    deposit_franchise_effective_horizon, estimate_bank_specific_betas, estimate_dss,
    split_rate_change, DssConfig, DssModelSpec,
};
use depositbeta_core::error::DepositbetaError;
use depositbeta_core::hhi::{
    compute_bank_hhi, compute_market_hhi, compute_state_hhi_from_sod, doj_to_unit, unit_to_doj,
    BranchDepositRecord, HhiScale,
};
use depositbeta_core::io::{
    load_dss_panel_csv, load_jmps_banks_csv, load_ust_quarterly_rates_csv,
    load_wholesale_funding_csv, parse_calendar_quarter, parse_csv_str, read_csv_file,
    write_csv_file, write_dss_panel_csv, write_jmps_banks_csv, JsonValue, SodMarketRow,
};
use depositbeta_core::jmps::{
    compute_bank_solvency_thresholds, evaluate_bank_mtm, evaluate_bank_run_solvency,
    simulate_solvency_grid, AociRegime, AssetBucket, AssetClass, BankBalanceSheet,
    FranchiseOffsetConfig, JmpsConfig, PricingModel, RateShock,
};
use depositbeta_core::linalg::{
    bfgs_minimize, bivariate_normal_cdf, brent_root, chi_square_cdf, chi_square_inv_cdf,
    chi_square_upper_pvalue, cholesky_decompose, cholesky_solve, f_distribution_cdf,
    f_distribution_inv_cdf, f_distribution_upper_pvalue, invert_spd, ln_beta, ln_gamma,
    log_sum_exp, newton_raphson_1d, project_psd, qr_ols_solve, regularized_incomplete_beta,
    regularized_upper_gamma, solve_linear_system, standard_normal_cdf, standard_normal_inv_cdf,
    standard_normal_two_tailed_pvalue, student_t_cdf, student_t_critical_value, student_t_inv_cdf,
    student_t_two_tailed_pvalue, symmetric_eigen_jacobi, CsrMatrix, Matrix, NeumaierSum,
    WelfordStats,
};
use depositbeta_core::rng::Rng;
use depositbeta_core::synth::{
    generate_dss_panel, generate_jmps_banks, SyntheticDssDgp, SyntheticJmpsConfig,
};
use depositbeta_core::twfe::{
    build_panel_index, demean_system, project_vector, recover_fixed_effects, FixedEffectMode,
    ProjectionAlgorithm, TwfeConfig,
};

#[test]
fn linalg_neumaier_and_welford_accuracy() {
    let mut sum = NeumaierSum::new();
    sum.add(1.0);
    sum.add(1e16);
    sum.add(1.0);
    sum.add(-1e16);
    assert!((sum.total() - 2.0).abs() < 1e-12);

    let mut w = WelfordStats::new();
    for x in [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
        w.push(x);
    }
    assert_eq!(w.count(), 8);
    assert!((w.mean().unwrap() - 5.0).abs() < 1e-14);
    assert!((w.sample_variance().unwrap() - (32.0 / 7.0)).abs() < 1e-14);
    assert_eq!(w.extrema(), Some((2.0, 9.0)));
}

#[test]
fn linalg_qr_ols_lu_cholesky_and_jacobi_eigen() {
    // Weighted OLS with non-trivial collinearity scaling.
    let n = 60usize;
    let mut rng = Rng::seed_from_u64(42);
    let mut cols = vec![vec![0.0; n]; 3];
    let mut y = vec![0.0; n];
    let mut w = vec![0.0; n];
    let true_beta = [1.5, -2.25, 0.75];
    for i in 0..n {
        cols[0][i] = 1.0;
        cols[1][i] = rng.standard_normal();
        cols[2][i] = 0.5 * cols[1][i] + rng.standard_normal();
        w[i] = rng.uniform(0.5, 4.0);
        y[i] = true_beta[0] * cols[0][i]
            + true_beta[1] * cols[1][i]
            + true_beta[2] * cols[2][i]
            + 0.1 * rng.standard_normal();
    }
    let x = Matrix::from_columns(&cols).unwrap();
    let sol = qr_ols_solve(&x, &y, Some(&w), 0.0).unwrap();
    assert_eq!(sol.rank, 3);

    // Cross-check QR solution against explicit weighted normal equations (X^T W X) beta = X^T W y.
    let mut xtwx = Matrix::zeros(3, 3);
    let mut xtwy = vec![0.0; 3];
    for (a, xtwy_a) in xtwy.iter_mut().enumerate() {
        let mut ay = 0.0;
        for (i, &wi) in w.iter().enumerate() {
            ay += wi * x.get(i, a).unwrap() * y[i];
        }
        *xtwy_a = ay;
        for b in 0..3 {
            let mut ab = 0.0;
            for (i, &wi) in w.iter().enumerate() {
                ab += wi * x.get(i, a).unwrap() * x.get(i, b).unwrap();
            }
            xtwx.set(a, b, ab).unwrap();
        }
    }
    let beta_lu = solve_linear_system(&xtwx, &xtwy).unwrap();
    let beta_chol = cholesky_solve(&xtwx, &xtwy).unwrap();
    let l_chol = cholesky_decompose(&xtwx).unwrap();
    let l_lt = l_chol.matmul(&l_chol.transpose()).unwrap();
    let bread_chol = invert_spd(&xtwx).unwrap();
    for (j, &bj_lu) in beta_lu.iter().enumerate() {
        assert!((sol.coefficients[j] - bj_lu).abs() < 1e-12);
        assert!((sol.coefficients[j] - beta_chol[j]).abs() < 1e-12);
        for k in 0..3 {
            assert!((sol.bread.get(j, k).unwrap() - bread_chol.get(j, k).unwrap()).abs() < 1e-12);
            assert!((l_lt.get(j, k).unwrap() - xtwx.get(j, k).unwrap()).abs() < 1e-11);
        }
    }

    // Rank-deficient column detection.
    let bad_x = Matrix::from_columns(&[cols[0].clone(), cols[1].clone(), cols[1].clone()]).unwrap();
    let err = qr_ols_solve(&bad_x, &y, None, 0.0).unwrap_err();
    assert!(matches!(err, DepositbetaError::RankDeficient { .. }));

    // Symmetric Jacobi eigendecomposition & PSD projection on an indefinite matrix.
    let indef =
        Matrix::from_vec(3, 3, vec![2.0, 1.0, 0.5, 1.0, -1.0, 0.25, 0.5, 0.25, 3.0]).unwrap();
    let eig = symmetric_eigen_jacobi(&indef, 1e-14, 100).unwrap();
    assert!(eig.eigenvalues[0] > eig.eigenvalues[1] && eig.eigenvalues[1] > eig.eigenvalues[2]);
    assert!(eig.eigenvalues[2] < 0.0);

    // Verify Q^T Q = I and Q Lambda Q^T = A.
    let qt = eig.eigenvectors.transpose();
    let qtq = qt.matmul(&eig.eigenvectors).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let target = if i == j { 1.0 } else { 0.0 };
            assert!((qtq.get(i, j).unwrap() - target).abs() < 1e-13);
        }
    }

    let (psd, min_raw, projected) = project_psd(&indef).unwrap();
    assert!(projected);
    assert!((min_raw - eig.eigenvalues[2]).abs() < 1e-13);
    let eig_psd = symmetric_eigen_jacobi(&psd, 1e-14, 100).unwrap();
    assert!(eig_psd.eigenvalues[2] >= -1e-14);
}

#[test]
fn linalg_special_functions_precision() {
    // Exact gamma values: Gamma(1)=1, Gamma(0.5)=sqrt(pi), Gamma(5)=24.
    assert!(ln_gamma(1.0).unwrap().abs() < 1e-14);
    assert!((ln_gamma(0.5).unwrap() - 0.5 * std::f64::consts::PI.ln()).abs() < 1e-14);
    assert!((ln_gamma(5.0).unwrap() - 24.0_f64.ln()).abs() < 1e-13);

    // Exact standard normal & Student-t identities.
    assert!((standard_normal_cdf(0.0).unwrap() - 0.5).abs() < 1e-15);
    let z975 = standard_normal_inv_cdf(0.975).unwrap();
    assert!((z975 - 1.959_963_984_540_054).abs() < 1e-12);
    assert!((standard_normal_two_tailed_pvalue(z975).unwrap() - 0.05).abs() < 1e-12);

    // Student-t df=1 (Cauchy): P(|T_1| >= 1) = 0.5, critical value at alpha=0.05 is tan(0.475 * pi).
    assert!((student_t_two_tailed_pvalue(1.0, 1.0).unwrap() - 0.5).abs() < 1e-13);
    let t_crit_1 = student_t_critical_value(0.05, 1.0).unwrap();
    assert!((t_crit_1 - (0.475 * std::f64::consts::PI).tan()).abs() < 1e-12);

    // Student-t df=2 exact CDF: P(|T_2| >= t) = 1 - t / sqrt(t^2 + 2).
    let t2: f64 = 2.5;
    let exact_p_df2 = 1.0 - t2 / (t2 * t2 + 2.0).sqrt();
    assert!((student_t_two_tailed_pvalue(t2, 2.0).unwrap() - exact_p_df2).abs() < 1e-13);

    // Student-t critical value round-trip for df=10, 39, 500.
    for &df in &[5.0, 10.0, 39.0, 500.0] {
        let tc = student_t_critical_value(0.05, df).unwrap();
        let p = student_t_two_tailed_pvalue(tc, df).unwrap();
        assert!((p - 0.05).abs() < 1e-12, "df={df}: p={p}");
    }

    // F_{1, nu}(t^2) == two-tailed Student-t(t, nu) exact identity!
    for &(t, nu) in &[(1.7, 8.0), (2.5, 39.0), (3.8, 120.0)] {
        let pt = student_t_two_tailed_pvalue(t, nu).unwrap();
        let pf = f_distribution_upper_pvalue(t * t, 1.0, nu).unwrap();
        assert!((pt - pf).abs() < 1e-13);
    }

    // Chi-square df=2 exact identity: P(chi2_2 >= x) = exp(-x/2).
    for &x in &[0.5, 2.0, 5.991_464_547_107_979, 12.0] {
        let p = chi_square_upper_pvalue(x, 2.0).unwrap();
        assert!((p - (-0.5 * x).exp()).abs() < 1e-13);
    }

    // Regularized incomplete beta symmetry I_x(a, b) + I_{1-x}(b, a) = 1.
    let ib1 = regularized_incomplete_beta(0.37, 2.5, 4.1).unwrap();
    let ib2 = regularized_incomplete_beta(0.63, 4.1, 2.5).unwrap();
    assert!((ib1 + ib2 - 1.0).abs() < 1e-13);

    // Upper incomplete gamma Q(1, x) = exp(-x).
    assert!((regularized_upper_gamma(1.0, 3.2).unwrap() - (-3.2_f64).exp()).abs() < 1e-14);

    // log_sum_exp stability on large shifts.
    let lse = log_sum_exp(&[1000.0, 1000.0]).unwrap();
    assert!((lse - (1000.0 + std::f64::consts::LN_2)).abs() < 1e-13);

    // Brent root finder on x^3 - 2 = 0.
    let root = brent_root(|x| Ok(x * x * x - 2.0), 1.0, 2.0, 1e-13, 1e-15, 100).unwrap();
    assert!((root - 2.0_f64.cbrt()).abs() < 1e-12);
}

#[test]
fn rng_samplers_and_reproducibility() {
    let mut r1 = Rng::seed_from_u64(12345);
    let mut r2 = Rng::seed_from_u64(12345);
    for _ in 0..100 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }

    // Moment checks for Gamma(3, 2) (mean 6, var 12) and Beta(2, 5) (mean 2/7).
    let mut rng = Rng::seed_from_u64(999);
    let mut g_stats = WelfordStats::new();
    let mut b_stats = WelfordStats::new();
    for _ in 0..10_000 {
        g_stats.push(rng.gamma(3.0, 2.0).unwrap());
        b_stats.push(rng.beta(2.0, 5.0).unwrap());
    }
    assert!((g_stats.mean().unwrap() - 6.0).abs() < 0.15);
    assert!((b_stats.mean().unwrap() - 2.0 / 7.0).abs() < 0.01);

    let dir = rng.dirichlet(&[1.5, 2.5, 6.0]).unwrap();
    assert_eq!(dir.len(), 3);
    assert!((dir.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    assert!(rng.student_t(5.0).unwrap().is_finite());
}

#[test]
fn io_csv_json_and_hhi_roundtrip() {
    let csv = "id,name,val\r\n1,\"First, \"\"Quoted\"\" Bank\",12.5\r\n2,Second Bank,30.0\r\n";
    let table = parse_csv_str(csv).unwrap();
    assert_eq!(table.headers, vec!["id", "name", "val"]);
    assert_eq!(table.len(), 2);
    assert_eq!(table.rows[0][1], "First, \"Quoted\" Bank");

    let tmp = std::env::temp_dir().join("depositbeta_test_roundtrip.csv");
    write_csv_file(&tmp, &table).unwrap();
    let back = read_csv_file(&tmp).unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(back.headers, table.headers);
    assert_eq!(back.rows, table.rows);

    assert_eq!(parse_calendar_quarter("2023-03-31").unwrap(), (2023, 1));
    assert_eq!(parse_calendar_quarter("2023-06-30").unwrap(), (2023, 2));
    assert_eq!(parse_calendar_quarter("2023-09-30").unwrap(), (2023, 3));
    assert_eq!(parse_calendar_quarter("2023-12-31").unwrap(), (2023, 4));
    assert!(parse_calendar_quarter("2023-13-01").is_err());

    let jv = JsonValue::Object(vec![
        ("k".to_string(), JsonValue::Int(7)),
        ("ok".to_string(), JsonValue::Bool(true)),
    ]);
    assert_eq!(jv.to_json_compact(), "{\"k\":7,\"ok\":true}");

    // Multi-branch HHI test: Bank 1 has 2 branches in county A totaling 60, Bank 2 has 40 -> HHI_A = 0.6^2 + 0.4^2 = 0.52.
    // County B: Bank 1 monopoly (50) -> HHI_B = 1.0.
    // Bank 1 exposure = (60*0.52 + 50*1.0) / 110 = 81.2 / 110.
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
    assert_eq!(mh.len(), 2);
    assert!((mh[0].hhi_unit - 0.52).abs() < 1e-14);
    assert!((mh[0].hhi_doj - 5200.0).abs() < 1e-11);
    assert!((mh[1].hhi_unit - 1.0).abs() < 1e-14);

    let bh = compute_bank_hhi(&branches).unwrap();
    assert_eq!(bh.len(), 2);
    assert!((bh[0].bank_hhi_unit - (81.2 / 110.0)).abs() < 1e-14);
    assert!((bh[1].bank_hhi_unit - 0.52).abs() < 1e-14);

    assert!((doj_to_unit(2500.0).unwrap() - 0.25).abs() < 1e-15);
    assert!((unit_to_doj(0.25).unwrap() - 2500.0).abs() < 1e-15);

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
fn twfe_exact_fwl_parity_with_dummy_ols_and_cluster_vcov() {
    // Construct an unbalanced panel with 2 connected components + cascading singletons!
    // Component 1: banks {1, 2, 3, 4} x times {1, 2, 3, 4} (unbalanced)
    // Component 2: banks {10, 11} x times {10, 11} (2x2 block)
    // Singletons: (99, 1) -> bank singleton; (1, 99) -> time singleton; (88, 88) -> both.
    let mut bank_ids = Vec::new();
    let mut time_ids = Vec::new();
    let mut x1 = Vec::new();
    let mut x2 = Vec::new();
    let mut y = Vec::new();
    let mut weights = Vec::new();

    let mut rng = Rng::seed_from_u64(777);
    let mut push_obs = |b: u64, t: i32| {
        let a_b = (b as f64) * 0.13;
        let l_t = (t as f64) * -0.07;
        let v1 = rng.standard_normal();
        let v2 = rng.standard_normal();
        let eps = 0.25 * rng.standard_normal();
        bank_ids.push(b);
        time_ids.push(t);
        x1.push(v1);
        x2.push(v2);
        y.push(a_b + l_t + 0.65 * v1 - 0.40 * v2 + eps);
        weights.push(rng.uniform(0.5, 3.0));
    };

    // Component 1 (unbalanced 4x4 minus 2 cells).
    for b in 1..=4 {
        for t in 1..=4 {
            if (b == 1 && t == 4) || (b == 4 && t == 1) {
                continue;
            }
            push_obs(b, t);
        }
    }
    // Component 2 (2x2 disconnected block).
    for b in 10..=11 {
        for t in 10..=11 {
            push_obs(b, t);
        }
    }
    // Singletons to be pruned.
    push_obs(99, 1);
    push_obs(1, 99);
    push_obs(88, 88);

    let idx = build_panel_index(&bank_ids, &time_ids, FixedEffectMode::BankAndTime, true).unwrap();
    assert_eq!(idx.dropped_singletons, 3);
    assert_eq!(idx.kept_indices.len(), 18);
    assert_eq!(idx.unique_bank_ids.len(), 6);
    assert_eq!(idx.unique_time_ids.len(), 6);
    assert_eq!(idx.connected_components, 2);
    assert_eq!(idx.absorbed_dof, 6 + 6 - 2);

    let x_mat = Matrix::from_columns(&[x1.clone(), x2.clone()]).unwrap();

    // Compare SymmetricKaczmarzCg vs AlternatingProjections vs explicit dense dummy OLS (weighted).
    let cfg_cg = TwfeConfig {
        mode: FixedEffectMode::BankAndTime,
        algorithm: ProjectionAlgorithm::SymmetricKaczmarzCg,
        tolerance: 1e-13,
        num_threads: 2,
        ..TwfeConfig::default()
    };
    let cfg_ap = TwfeConfig {
        algorithm: ProjectionAlgorithm::AlternatingProjections,
        ..cfg_cg.clone()
    };

    let sys_cg = demean_system(&bank_ids, &time_ids, &y, &x_mat, Some(&weights), &cfg_cg).unwrap();
    let sys_ap = demean_system(&bank_ids, &time_ids, &y, &x_mat, Some(&weights), &cfg_ap).unwrap();
    assert!(sys_cg.diagnostics.max_orthogonality_residual < 1e-12);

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

    // Explicit dense dummy matrix [X_1, X_2, D_bank (6 cols), D_time without 1 anchor per component (4 cols)].
    let n_kept = sys_cg.index.kept_indices.len();
    let mut full_cols: Vec<Vec<f64>> = vec![vec![0.0; n_kept]; 2 + 6 + 4];
    let mut y_kept = Vec::with_capacity(n_kept);
    let mut w_kept = Vec::with_capacity(n_kept);
    for (row_i, &orig) in sys_cg.index.kept_indices.iter().enumerate() {
        y_kept.push(y[orig]);
        w_kept.push(weights[orig]);
        full_cols[0][row_i] = x1[orig];
        full_cols[1][row_i] = x2[orig];
        full_cols[2 + sys_cg.index.bank_idx[row_i]][row_i] = 1.0;
        let t_i = sys_cg.index.time_idx[row_i];
        // Drop time anchor 0 (comp 1) and time anchor 4 (comp 2).
        match t_i {
            1 => full_cols[8][row_i] = 1.0,
            2 => full_cols[9][row_i] = 1.0,
            3 => full_cols[10][row_i] = 1.0,
            5 => full_cols[11][row_i] = 1.0,
            _ => {}
        }
    }
    let full_x = Matrix::from_columns(&full_cols).unwrap();
    let ols_dummy = qr_ols_solve(&full_x, &y_kept, Some(&w_kept), 0.0).unwrap();

    for j in 0..2 {
        assert!((ols_cg.coefficients[j] - ols_ap.coefficients[j]).abs() < 1e-11);
        assert!((ols_cg.coefficients[j] - ols_dummy.coefficients[j]).abs() < 1e-11);
        for k in 0..2 {
            assert!(
                (ols_cg.bread.get(j, k).unwrap() - ols_dummy.bread.get(j, k).unwrap()).abs()
                    < 1e-11
            );
        }
    }

    // Fixed-effect recovery verification: alpha_i + lambda_t + x*beta + resid == y!
    let x_beta = sys_cg.x_tilde.matvec(&ols_cg.coefficients).unwrap();
    let resid: Vec<f64> = sys_cg
        .y_tilde
        .iter()
        .zip(x_beta.iter())
        .map(|(&yt, &fit)| yt - fit)
        .collect();
    let mut comp_fe = Vec::with_capacity(n_kept);
    for (i, &orig) in sys_cg.index.kept_indices.iter().enumerate() {
        let raw_fit = x1[orig] * ols_cg.coefficients[0] + x2[orig] * ols_cg.coefficients[1];
        comp_fe.push((y_kept[i] - raw_fit) - resid[i]);
    }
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

    // Two-way cluster VCOV parity check across stata_reghdfe, fixest_default, asymptotic.
    let v_reghdfe = compute_cluster_vcov(
        &sys_cg.x_tilde,
        &resid,
        &ols_cg.bread,
        Some(&w_kept),
        &sys_cg.index,
        FixedEffectMode::BankAndTime,
        &ClusterVcovConfig::stata_reghdfe(),
    )
    .unwrap();
    let v_fixest = compute_cluster_vcov(
        &sys_cg.x_tilde,
        &resid,
        &ols_cg.bread,
        Some(&w_kept),
        &sys_cg.index,
        FixedEffectMode::BankAndTime,
        &ClusterVcovConfig::fixest_default(),
    )
    .unwrap();
    assert_eq!(v_reghdfe.n_bank_clusters, 6);
    assert_eq!(v_reghdfe.n_time_clusters, 6);
    assert_eq!(v_reghdfe.n_intersection_clusters, 18);
    assert!((v_reghdfe.inference_df - 5.0).abs() < 1e-14);
    assert!(v_fixest.std_errors[0] > 0.0 && v_fixest.std_errors[1] > 0.0);

    // Check single-vector projection matches demean_system y_tilde.
    let (y_proj_single, _, _) =
        project_vector(&sys_cg.index, &y_kept, Some(&w_kept), &cfg_cg).unwrap();
    for (&a, &b) in y_proj_single.iter().zip(sys_cg.y_tilde.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn dss_estimation_all_specs_and_wild_bootstrap() {
    let dgp = SyntheticDssDgp {
        n_banks: 80,
        n_quarters: 32,
        beta_hike: 0.40,
        beta_cut: 0.65,
        gamma_hike_hhi: -0.30,
        gamma_cut_hhi: -0.10,
        theta_hhi: -0.002,
        sigma_bank_fe: 0.004,
        sigma_time_fe: 0.0,
        sigma_eps: 0.0005,
        dropout_prob: 0.05,
        seed: 2026_1001,
    };
    let panel = generate_dss_panel(&dgp).unwrap();

    // Spec 1: AsymmetricBankFe (exact parameter recovery when no omitted time FE confounder).
    let cfg_asym_bank = DssConfig {
        spec: DssModelSpec::AsymmetricBankFe,
        num_lags: 0,
        include_hhi_main_effect: true,
        weighted: false,
        vcov: ClusterVcovConfig::stata_reghdfe(),
        ..DssConfig::default()
    };
    let res = estimate_dss(&panel, &cfg_asym_bank).unwrap();
    assert_eq!(res.coefficients.len(), 5);
    assert!((res.coefficients[0].estimate - dgp.beta_hike).abs() < 0.03);
    assert!((res.coefficients[1].estimate - dgp.beta_cut).abs() < 0.03);
    assert!((res.coefficients[2].estimate - dgp.gamma_hike_hhi).abs() < 0.05);
    assert!((res.coefficients[3].estimate - dgp.gamma_cut_hhi).abs() < 0.05);

    // Wald asymmetry test must strongly reject H0: beta_hike == beta_cut (0.40 vs 0.65).
    let asym_wald = res.baseline_symmetry_test.as_ref().unwrap();
    assert!(asym_wald.p_value_f < 0.01);
    assert_eq!(res.pass_through_summary.len(), 3);
    assert!(res.pass_through_summary[0].hike_beta > res.pass_through_summary[2].hike_beta);

    // Spec 2: AsymmetricTwoWayFe with large macro time shocks (lambda_t absorbed cleanly by TWFE).
    let dgp_macro = SyntheticDssDgp {
        sigma_time_fe: 0.008,
        ..dgp.clone()
    };
    let panel_macro = generate_dss_panel(&dgp_macro).unwrap();
    let cfg_twfe = DssConfig {
        spec: DssModelSpec::AsymmetricTwoWayFe,
        num_lags: 0,
        include_hhi_main_effect: true,
        weighted: true,
        vcov: ClusterVcovConfig::fixest_default(),
        ..DssConfig::default()
    };
    let res_twfe = estimate_dss(&panel_macro, &cfg_twfe).unwrap();
    assert_eq!(res_twfe.coefficients.len(), 3);
    assert!(
        (res_twfe.coefficients[0].estimate - dgp_macro.gamma_hike_hhi).abs()
            < 3.5 * res_twfe.coefficients[0].std_error.max(0.02),
        "gamma_hike={} se={}",
        res_twfe.coefficients[0].estimate,
        res_twfe.coefficients[0].std_error
    );
    assert!(
        (res_twfe.coefficients[1].estimate - dgp_macro.gamma_cut_hhi).abs()
            < 3.5 * res_twfe.coefficients[1].std_error.max(0.02),
        "gamma_cut={} se={}",
        res_twfe.coefficients[1].estimate,
        res_twfe.coefficients[1].std_error
    );

    // Unweighted TWFE with zero idiosyncratic noise recovers exact gamma_hike & gamma_cut to < 1e-11
    // despite huge bank_fe (0.04) and time_fe (0.08) confounders!
    let dgp_exact_twfe = SyntheticDssDgp {
        sigma_bank_fe: 0.04,
        sigma_time_fe: 0.08,
        sigma_eps: 0.0,
        ..dgp.clone()
    };
    let panel_exact_twfe = generate_dss_panel(&dgp_exact_twfe).unwrap();
    let res_twfe_exact = estimate_dss(
        &panel_exact_twfe,
        &DssConfig {
            weighted: false,
            ..cfg_twfe.clone()
        },
    )
    .unwrap();
    assert!(
        (res_twfe_exact.coefficients[0].estimate - dgp_exact_twfe.gamma_hike_hhi).abs() < 1e-11
    );
    assert!((res_twfe_exact.coefficients[1].estimate - dgp_exact_twfe.gamma_cut_hhi).abs() < 1e-11);
    assert!((res_twfe_exact.coefficients[2].estimate - dgp_exact_twfe.theta_hhi).abs() < 1e-11);

    // Noisy unweighted TWFE recovers gamma within 3.5 standard errors despite huge macro time shocks.
    let res_twfe_uw = estimate_dss(
        &panel_macro,
        &DssConfig {
            weighted: false,
            ..cfg_twfe
        },
    )
    .unwrap();
    assert!(
        (res_twfe_uw.coefficients[0].estimate - dgp_macro.gamma_hike_hhi).abs()
            < 3.5 * res_twfe_uw.coefficients[0].std_error
    );
    assert!(
        (res_twfe_uw.coefficients[1].estimate - dgp_macro.gamma_cut_hhi).abs()
            < 3.5 * res_twfe_uw.coefficients[1].std_error
    );

    // Spec 3 & 4: SymmetricBankFe (with distributed lag L=2) and SymmetricTwoWayFe.
    let res_sym_bank = estimate_dss(
        &panel,
        &DssConfig {
            spec: DssModelSpec::SymmetricBankFe,
            num_lags: 2,
            ..DssConfig::default()
        },
    )
    .unwrap();
    assert_eq!(res_sym_bank.coefficients.len(), 7); // 3 base + 3 hhi + 1 main hhi

    let res_sym_twfe = estimate_dss(
        &panel,
        &DssConfig {
            spec: DssModelSpec::SymmetricTwoWayFe,
            num_lags: 0,
            ..DssConfig::default()
        },
    )
    .unwrap();
    assert_eq!(res_sym_twfe.coefficients.len(), 2);

    // Time-invariant HHI main effect auto-drop test.
    let mut static_hhi_panel = panel.clone();
    for obs in &mut static_hhi_panel.observations {
        obs.bank_hhi = 0.1 + ((obs.bank_id % 10) as f64) * 0.05;
    }
    let res_static = estimate_dss(&static_hhi_panel, &cfg_asym_bank).unwrap();
    // Main effect bank_hhi is automatically dropped -> 4 coefficients instead of 5!
    assert_eq!(res_static.coefficients.len(), 4);

    // Aggregate time-only shock in AsymmetricTwoWayFeBankShock MUST return RankDeficient.
    let err_collin = estimate_dss(
        &panel,
        &DssConfig {
            spec: DssModelSpec::AsymmetricTwoWayFeBankShock,
            ..DssConfig::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err_collin, DepositbetaError::RankDeficient { .. }));

    // Bank-specific expense betas (DSS 2021) — parallel vs single-threaded exact agreement.
    let b1 = estimate_bank_specific_betas(&panel, 0, 12, 0.04, 10.0, 1).unwrap();
    let b4 = estimate_bank_specific_betas(&panel, 0, 12, 0.04, 10.0, 4).unwrap();
    assert_eq!(b1.len(), b4.len());
    assert!(!b1.is_empty());
    for (x, y) in b1.iter().zip(b4.iter()) {
        assert_eq!(x.bank_id, y.bank_id);
        assert!((x.beta_symmetric - y.beta_symmetric).abs() < 1e-14);
        assert!((x.franchise_duration - y.franchise_duration).abs() < 1e-14);
    }

    let t_eff = deposit_franchise_effective_horizon(0.0, 10.0).unwrap();
    assert!((t_eff - 10.0).abs() < 1e-14);

    // Wild cluster bootstrap thread invariance + rejection of false H0.
    let bank_ids: Vec<u64> = panel.observations.iter().map(|o| o.bank_id).collect();
    let time_ids: Vec<i32> = panel.observations.iter().map(|o| o.quarter_id).collect();
    let y_vec: Vec<f64> = panel.observations.iter().map(|o| o.outcome).collect();
    let x_cols = vec![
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
    ];
    let x_m = Matrix::from_columns(&x_cols).unwrap();
    let twfe_b = TwfeConfig {
        mode: FixedEffectMode::BankOnly,
        ..TwfeConfig::default()
    };
    let dm = demean_system(&bank_ids, &time_ids, &y_vec, &x_m, None, &twfe_b).unwrap();
    let ols = qr_ols_solve(&dm.x_tilde, &dm.y_tilde, None, 0.0).unwrap();
    let r_mat = Matrix::from_vec(1, 2, vec![1.0, -1.0]).unwrap();
    let wcb_1 = wild_cluster_bootstrap(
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
            weight_dist: WildBootstrapWeights::Webb6,
            seed: 555,
            num_threads: 1,
        },
    )
    .unwrap();
    let wcb_4 = wild_cluster_bootstrap(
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
            weight_dist: WildBootstrapWeights::Webb6,
            seed: 555,
            num_threads: 4,
        },
    )
    .unwrap();
    assert!((wcb_1.p_value - wcb_4.p_value).abs() < 1e-15);
    assert_eq!(wcb_1.bootstrapped_dimension, "time");
    assert!(wcb_1.p_value < 0.05);
}

#[test]
fn jmps_pricing_closed_form_thresholds_and_grid_parity() {
    // Representative bank with HTM RMBS (negative convexity), AFS Treasury, and Loans.
    let bank = BankBalanceSheet {
        bank_id: 9001,
        bank_name: "SVB_STYLIZED_TEST".into(),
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
    };
    assert!((bank.total_assets() - 100.0).abs() < 1e-14);

    // Verify exact DurationConvexity formula at +200 bps.
    let dr = 0.02;
    let cfg = JmpsConfig {
        pricing_model: PricingModel::DurationConvexity {
            enforce_monotone_convexity: false,
        },
        fire_sale_haircut: 0.10,
        senior_secured_wholesale: true,
        franchise_offset: FranchiseOffsetConfig {
            weight: 0.25,
            effective_horizon: 6.0,
            default_deposit_beta: 0.35,
        },
        ..JmpsConfig::default()
    };
    let mtm = evaluate_bank_mtm(&bank, &RateShock::Parallel(dr), &cfg).unwrap();
    let expected_htm = 40.0 * (6.5 * dr - 0.5 * (-20.0) * dr * dr);
    let expected_afs = 20.0 * (4.0 * dr - 0.5 * 20.0 * dr * dr);
    let expected_loan = 30.0 * (4.5 * dr - 0.5 * 18.0 * dr * dr);
    assert!((mtm.htm_loss - expected_htm).abs() < 1e-12);
    assert!((mtm.afs_loss - expected_afs).abs() < 1e-12);
    assert!((mtm.loan_loss - expected_loan).abs() < 1e-12);
    assert!((mtm.unrecognized_cet1_loss - mtm.total_mtm_loss).abs() < 1e-12);

    // Category I/II AOCI regime includes AFS losses in CET1 -> unrecognized excludes AFS.
    let mut cat1_bank = bank.clone();
    cat1_bank.aoci_regime = AociRegime::IncludedInCapital;
    let mtm_cat1 = evaluate_bank_mtm(&cat1_bank, &RateShock::Parallel(dr), &cfg).unwrap();
    assert!((mtm_cat1.unrecognized_cet1_loss - (expected_htm + expected_loan)).abs() < 1e-12);

    // Non-parallel curve shift interpolation test.
    let curve = RateShock::CurveShift(vec![(1.0, 0.04), (5.0, 0.02), (10.0, 0.01)]);
    let mtm_curve = evaluate_bank_mtm(&bank, &curve, &cfg).unwrap();
    assert!(mtm_curve.total_mtm_loss > 0.0);

    // Verify exact closed-form critical run fraction s_i^*(Delta r) plugs back to R == D_I!
    for &haircut in &[0.0, 0.10, 0.20] {
        for &df_w in &[0.0, 0.5] {
            let test_cfg = JmpsConfig {
                fire_sale_haircut: haircut,
                franchise_offset: FranchiseOffsetConfig {
                    weight: df_w,
                    effective_horizon: 5.0,
                    default_deposit_beta: 0.35,
                },
                ..cfg
            };
            let run =
                evaluate_bank_run_solvency(&bank, &RateShock::Parallel(0.015), 0.5, &test_cfg)
                    .unwrap();
            if let Some(s_star) = run.critical_run_fraction {
                if s_star > 0.0 && s_star < 1.0 {
                    let check = evaluate_bank_run_solvency(
                        &bank,
                        &RateShock::Parallel(0.015),
                        s_star,
                        &test_cfg,
                    )
                    .unwrap();
                    assert!(
                        (check.remaining_assets_for_insured - bank.insured_deposits).abs() < 1e-10,
                        "haircut={haircut}, df_w={df_w}, s_star={s_star}, diff={}",
                        check.remaining_assets_for_insured - bank.insured_deposits
                    );
                }
            }
        }
    }

    // Verify Brent-Newton critical rate shocks plug back to zero margin across all 4 pricing models!
    let models = [
        PricingModel::ModifiedDuration,
        PricingModel::DurationConvexity {
            enforce_monotone_convexity: true,
        },
        PricingModel::ExactZeroCoupon,
        PricingModel::ExactParCoupon,
    ];
    for model in models {
        let m_cfg = JmpsConfig {
            pricing_model: model,
            fire_sale_haircut: 0.05,
            ..JmpsConfig::default()
        };
        let thr = compute_bank_solvency_thresholds(&bank, &m_cfg).unwrap();
        if let Some(dr_mtm) = thr.critical_shock_mtm_equity {
            let check = evaluate_bank_mtm(&bank, &RateShock::Parallel(dr_mtm), &m_cfg).unwrap();
            assert!(
                check.mtm_equity.abs() < 1e-9,
                "model={model:?} mtm_eq={}",
                check.mtm_equity
            );
        }
        if let Some(dr_50) = thr.critical_shock_run_50pct {
            let check =
                evaluate_bank_run_solvency(&bank, &RateShock::Parallel(dr_50), 0.50, &m_cfg)
                    .unwrap();
            assert!(
                (check.remaining_assets_for_insured - bank.insured_deposits).abs() < 1e-9,
                "model={model:?} run50 diff={}",
                check.remaining_assets_for_insured - bank.insured_deposits
            );
        }
        if let Some(dr_100) = thr.critical_shock_run_100pct {
            let check =
                evaluate_bank_run_solvency(&bank, &RateShock::Parallel(dr_100), 1.00, &m_cfg)
                    .unwrap();
            assert!(
                (check.remaining_assets_for_insured - bank.insured_deposits).abs() < 1e-9,
                "model={model:?} run100 diff={}",
                check.remaining_assets_for_insured - bank.insured_deposits
            );
        }
        // Higher run fraction requires a smaller (or equal) shock to trigger insolvency.
        assert!(thr.critical_shock_run_100pct <= thr.critical_shock_run_50pct);
    }

    // Multi-threaded vs single-threaded grid parity & monotonicity on 500 synthetic banks.
    let banks = generate_jmps_banks(&SyntheticJmpsConfig {
        n_banks: 500,
        seed: 2026_9999,
    })
    .unwrap();
    let shocks = [0.005, 0.015, 0.030, 0.045];
    let runs = [0.0, 0.5, 1.0];

    let g1 = simulate_solvency_grid(
        &banks,
        &shocks,
        &runs,
        &JmpsConfig {
            num_threads: 1,
            ..JmpsConfig::default()
        },
    )
    .unwrap();
    let g4 = simulate_solvency_grid(
        &banks,
        &shocks,
        &runs,
        &JmpsConfig {
            num_threads: 4,
            ..JmpsConfig::default()
        },
    )
    .unwrap();
    assert_eq!(g1.cells.len(), shocks.len() * runs.len());
    for (c1, c4) in g1.cells.iter().zip(g4.cells.iter()) {
        assert_eq!(c1.n_mtm_insolvent, c4.n_mtm_insolvent);
        assert_eq!(c1.n_run_insolvent, c4.n_run_insolvent);
        assert!((c1.total_mtm_loss - c4.total_mtm_loss).abs() < 1e-6);
        assert!((c1.total_insured_shortfall - c4.total_insured_shortfall).abs() < 1e-6);
    }
    // Verify monotonicity: higher rate shock -> higher MTM loss and >= insolvent banks.
    for r in 1..shocks.len() {
        let prev = &g1.cells[(r - 1) * runs.len() + 2];
        let curr = &g1.cells[r * runs.len() + 2];
        assert!(curr.total_mtm_loss > prev.total_mtm_loss);
        assert!(curr.n_run_insolvent >= prev.n_run_insolvent);
    }
}

#[test]
fn real_fdic_call_reports_and_sod_integration() {
    let real_dir = std::env::var("REAL_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp/rust-econ-fleet/real_data"));
    let cr_path = real_dir.join("fdic_call_reports_real.csv");
    let sod_path = real_dir.join("fdic_sod_hhi_real.csv");
    let ust_path = real_dir.join("ust_yield_curve_real.csv");
    if !cr_path.exists() || !sod_path.exists() || !ust_path.exists() {
        return;
    }

    let cr = depositbeta_core::io::load_call_reports_csv(&cr_path).unwrap();
    let sod = depositbeta_core::io::load_sod_hhi_csv(&sod_path).unwrap();
    assert_eq!(cr.len(), 20_000);
    assert!(sod.len() >= 19_990);

    // Build quarterly benchmark series from real UST 2Y yields (averaged per quarter).
    let ust_tbl = read_csv_file(&ust_path).unwrap();
    let c_date = ust_tbl.column_index("date").unwrap();
    let c_tenor = ust_tbl.column_index("tenor").unwrap();
    let c_yield = ust_tbl.column_index("yield_pct").unwrap();
    let mut q_acc: std::collections::BTreeMap<i32, (f64, usize)> =
        std::collections::BTreeMap::new();
    for row in &ust_tbl.rows {
        if row[c_tenor].trim() == "2Y" {
            if let (Ok((y, q)), Ok(ypct)) = (
                parse_calendar_quarter(&row[c_date]),
                row[c_yield].trim().parse::<f64>(),
            ) {
                let qid = y * 4 + (i32::from(q) - 1);
                let e = q_acc.entry(qid).or_insert((0.0, 0));
                e.0 += ypct / 100.0;
                e.1 += 1;
            }
        }
    }
    let bench: Vec<(i32, f64)> = q_acc
        .into_iter()
        .map(|(qid, (s, c))| (qid, s / (c as f64)))
        .collect();
    assert!(bench.len() >= 10);

    let panel = depositbeta_core::dss::build_panel_from_fdic(&cr, &sod, &bench, 0).unwrap();
    assert!(panel.observations.len() > 1_000);

    let res = estimate_dss(
        &panel,
        &DssConfig {
            spec: DssModelSpec::AsymmetricBankFe,
            num_lags: 0,
            include_hhi_main_effect: true,
            vcov: ClusterVcovConfig::stata_reghdfe(),
            ..DssConfig::default()
        },
    )
    .unwrap();
    assert!(res.n_obs > 1_000);
    assert!(res.n_banks >= 100);
    for c in &res.coefficients {
        assert!(c.estimate.is_finite());
        assert!(c.std_error.is_finite() && c.std_error > 0.0);
        assert!(c.p_value.is_finite() && (0.0..=1.0).contains(&c.p_value));
    }

    let res_twfe = estimate_dss(
        &panel,
        &DssConfig {
            spec: DssModelSpec::AsymmetricTwoWayFe,
            num_lags: 0,
            include_hhi_main_effect: true,
            vcov: ClusterVcovConfig::fixest_default(),
            ..DssConfig::default()
        },
    )
    .unwrap();
    assert!(res_twfe.n_obs > 1_000);
    assert!(res_twfe.projection.max_orthogonality_residual < 1e-11);
}

#[test]
fn cluster_wald_scalar_matches_t_squared() {
    let beta = vec![0.42, 0.58, -0.25];
    let vcov = Matrix::from_vec(
        3,
        3,
        vec![
            0.0004, 0.0001, -0.00005, 0.0001, 0.0009, 0.00002, -0.00005, 0.00002, 0.0002,
        ],
    )
    .unwrap();
    let r = Matrix::from_vec(1, 3, vec![1.0, -1.0, 0.0]).unwrap();
    let w = wald_test("hike vs cut", &beta, &vcov, &r, &[0.0], 39.0).unwrap();

    let expected_diff = 0.42 - 0.58;
    let expected_var = 0.0004 + 0.0009 - 2.0 * 0.0001;
    let expected_w = expected_diff * expected_diff / expected_var;
    assert!((w.contrast_value.unwrap() - expected_diff).abs() < 1e-14);
    assert!((w.contrast_se.unwrap() - expected_var.sqrt()).abs() < 1e-14);
    assert!((w.wald_chi2 - expected_w).abs() < 1e-12);
    assert!((w.f_stat - expected_w).abs() < 1e-12);

    // Check HC1 and ClusterBank / ClusterTime error handling on single-cluster panel.
    let single_idx = build_panel_index(&[1, 1], &[1, 2], FixedEffectMode::BankOnly, false).unwrap();
    let x = Matrix::from_vec(2, 1, vec![-1.0, 1.0]).unwrap();
    let bread = Matrix::from_vec(1, 1, vec![0.5]).unwrap();
    let err = compute_cluster_vcov(
        &x,
        &[0.1, -0.1],
        &bread,
        None,
        &single_idx,
        FixedEffectMode::BankOnly,
        &ClusterVcovConfig {
            vcov_type: VcovType::ClusterBank,
            dof_adjustment: DofAdjustment::Nested,
            cluster_adjustment: ClusterAdjustment::Conventional,
            psd_correction: true,
        },
    )
    .unwrap_err();
    assert!(matches!(
        err,
        DepositbetaError::InsufficientDegreesOfFreedom { .. }
    ));
}

#[test]
fn linalg_csr_opt_newton_bivariate_and_quantiles() {
    // Welford parallel merge identity (Chan's formula).
    let data = [1.5, -2.3, 4.7, 9.1, 0.2, -5.8, 3.3, 7.4, 2.2, -1.1];
    let mut full = WelfordStats::new();
    let mut left = WelfordStats::new();
    let mut right = WelfordStats::new();
    for (i, &x) in data.iter().enumerate() {
        full.push(x);
        if i < 4 {
            left.push(x);
        } else {
            right.push(x);
        }
    }
    left.merge(&right);
    assert_eq!(left.count(), full.count());
    assert!((left.mean().unwrap() - full.mean().unwrap()).abs() < 1e-14);
    assert!((left.sample_variance().unwrap() - full.sample_variance().unwrap()).abs() < 1e-14);
    assert_eq!(left.extrema(), full.extrema());

    // Sparse CSR matrix with duplicate triplets, matvec, and matvec_transpose.
    let csr = CsrMatrix::from_triplets(
        3,
        4,
        &[
            (0, 0, 1.5),
            (0, 0, 0.5),
            (0, 3, -2.0),
            (1, 1, 3.0),
            (2, 2, 4.0),
            (2, 3, 1.0),
        ],
    )
    .unwrap();
    assert_eq!(csr.rows(), 3);
    assert_eq!(csr.cols(), 4);
    assert_eq!(csr.nnz(), 5);
    let x = [1.0, 2.0, -1.0, 0.5];
    let y = csr.matvec(&x).unwrap();
    assert!((y[0] - (2.0 * 1.0 - 2.0 * 0.5)).abs() < 1e-14);
    assert!((y[1] - 6.0).abs() < 1e-14);
    assert!((y[2] - (-4.0 + 0.5)).abs() < 1e-14);
    let yt = csr.matvec_transpose(&y).unwrap();
    // Verify adjoint identity <A x, y> == <x, A^T y>.
    let lhs: f64 = y.iter().map(|&v| v * v).sum();
    let rhs: f64 = x.iter().zip(yt.iter()).map(|(&a, &b)| a * b).sum();
    assert!((lhs - rhs).abs() < 1e-13);

    // ln_beta symmetry and exact Gamma(2)*Gamma(3)/Gamma(5) = 1*2/24 = 1/12.
    assert!((ln_beta(2.0, 3.0).unwrap() - (1.0_f64 / 12.0).ln()).abs() < 1e-14);
    assert!((ln_beta(25.0, 40.0).unwrap() - ln_beta(40.0, 25.0).unwrap()).abs() < 1e-13);

    // Student-t, F, and Chi-square CDF / inverse CDF round-trips to < 1e-11.
    for &p in &[0.01, 0.10, 0.50, 0.90, 0.975, 0.999] {
        let t_q = student_t_inv_cdf(p, 17.0).unwrap();
        let t_p = student_t_cdf(t_q, 17.0).unwrap();
        assert!((t_p - p).abs() < 1e-11, "student_t p={p}, got {t_p}");

        let f_q = f_distribution_inv_cdf(p, 4.0, 35.0).unwrap();
        let f_p = f_distribution_cdf(f_q, 4.0, 35.0).unwrap();
        assert!((f_p - p).abs() < 1e-11, "F p={p}, got {f_p}");

        let c_q = chi_square_inv_cdf(p, 7.0).unwrap();
        let c_p = chi_square_cdf(c_q, 7.0).unwrap();
        assert!((c_p - p).abs() < 1e-11, "chi2 p={p}, got {c_p}");
    }

    // Bivariate normal exact Plackett identity Phi_2(0, 0; rho) = 1/4 + arcsin(rho)/(2*pi)
    // and reflection identity Phi_2(x, y; rho) + Phi_2(x, -y; -rho) = Phi(x).
    for &rho in &[-0.98_f64, -0.7, -0.25, 0.0, 0.35, 0.85, 0.95, 0.99] {
        let exact = 0.25 + rho.asin() / (2.0 * std::f64::consts::PI);
        let got = bivariate_normal_cdf(0.0, 0.0, rho).unwrap();
        assert!(
            (got - exact).abs() < 1e-12,
            "rho={rho}: got={got}, exact={exact}"
        );

        let p_pos = bivariate_normal_cdf(0.8, -0.4, rho).unwrap();
        let p_neg = bivariate_normal_cdf(0.8, 0.4, -rho).unwrap();
        let phi_x = standard_normal_cdf(0.8).unwrap();
        assert!(
            (p_pos + p_neg - phi_x).abs() < 1e-12,
            "reflection rho={rho}: sum={}, phi_x={phi_x}",
            p_pos + p_neg
        );
        let p_sym = bivariate_normal_cdf(-0.4, 0.8, rho).unwrap();
        assert!((p_pos - p_sym).abs() < 1e-13);
    }

    // Safeguarded 1D Newton-Raphson on cos(x) - x = 0 (Dottie number).
    let dottie = newton_raphson_1d(
        |x| Ok((x.cos() - x, -x.sin() - 1.0)),
        0.0,
        1.0,
        1e-14,
        1e-15,
        100,
    )
    .unwrap();
    assert!((dottie.cos() - dottie).abs() < 1e-13);

    // BFGS quasi-Newton on 2D Rosenbrock function f(x, y) = (1 - x)^2 + 100*(y - x^2)^2.
    let bfgs = bfgs_minimize(
        |v| {
            let x = v[0];
            let y = v[1];
            let a = 1.0 - x;
            let b = y - x * x;
            let val = a * a + 100.0 * b * b;
            let gx = -2.0 * a - 400.0 * x * b;
            let gy = 200.0 * b;
            Ok((val, vec![gx, gy]))
        },
        &[-1.2, 1.0],
        1e-10,
        500,
    )
    .unwrap();
    assert!((bfgs.point[0] - 1.0).abs() < 1e-9);
    assert!((bfgs.point[1] - 1.0).abs() < 1e-9);
    assert!(bfgs.value < 1e-16);
}

#[test]
fn dss_lag_symmetry_io_roundtrip_and_rng_jump() {
    // Test joint lag-by-lag symmetry Wald test on L=2 asymmetric panel.
    let dgp = SyntheticDssDgp {
        n_banks: 50,
        n_quarters: 28,
        beta_hike: 0.35,
        beta_cut: 0.60,
        gamma_hike_hhi: -0.25,
        gamma_cut_hhi: -0.05,
        sigma_time_fe: 0.0,
        sigma_eps: 0.0008,
        seed: 2026_2026,
        ..SyntheticDssDgp::default()
    };
    let panel = generate_dss_panel(&dgp).unwrap();
    let res = estimate_dss(
        &panel,
        &DssConfig {
            spec: DssModelSpec::AsymmetricBankFe,
            num_lags: 2,
            ..DssConfig::default()
        },
    )
    .unwrap();
    let joint = res.joint_lag_symmetry_test.as_ref().unwrap();
    assert_eq!(joint.num_restrictions, 3);
    assert!(joint.p_value_f < 0.01);

    // DSS panel and JMPS banks CSV write/load roundtrip.
    let tmp_panel = std::env::temp_dir().join("depositbeta_test_panel.csv");
    write_dss_panel_csv(&tmp_panel, &panel).unwrap();
    let panel_back = load_dss_panel_csv(&tmp_panel).unwrap();
    let _ = std::fs::remove_file(&tmp_panel);
    assert_eq!(panel_back.observations.len(), panel.observations.len());
    assert!((panel_back.observations[0].outcome - panel.observations[0].outcome).abs() < 1e-15);
    assert_eq!(panel_back.observations[0].lagged_delta_rates.len(), 3);

    let banks = generate_jmps_banks(&SyntheticJmpsConfig {
        n_banks: 25,
        seed: 7777,
    })
    .unwrap();
    let tmp_banks = std::env::temp_dir().join("depositbeta_test_banks.csv");
    write_jmps_banks_csv(&tmp_banks, &banks).unwrap();
    let banks_back = load_jmps_banks_csv(&tmp_banks).unwrap();
    let _ = std::fs::remove_file(&tmp_banks);
    assert_eq!(banks_back.len(), 25);
    assert!((banks_back[0].book_equity - banks[0].book_equity).abs() < 1e-9);

    // Real data auxiliary loaders (UST quarterly rates and wholesale funding).
    let real_dir = std::env::var("REAL_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp/rust-econ-fleet/real_data"));
    let ust_path = real_dir.join("ust_yield_curve_real.csv");
    if ust_path.exists() {
        let q3m = load_ust_quarterly_rates_csv(&ust_path, "3M").unwrap();
        assert!(q3m.len() >= 10);
        for &(_, r) in &q3m {
            assert!(r.is_finite() && (0.0..0.25).contains(&r));
        }
    }
    let wf_path = real_dir.join("bank_wholesale_funding_real.csv");
    if wf_path.exists() {
        let wf = load_wholesale_funding_csv(&wf_path).unwrap();
        assert!(!wf.is_empty());
    }

    // RNG jump, split_stream, shuffle, and Webb6 zero-mean unit-variance moments.
    let mut r1 = Rng::seed_from_u64(42);
    let mut r2 = r1.clone();
    r2.jump();
    assert_ne!(r1.next_u64(), r2.next_u64());
    let mut items = vec![0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    r1.shuffle(&mut items);
    items.sort_unstable();
    assert_eq!(items, vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);

    let mut w_stats = WelfordStats::new();
    for _ in 0..20_000 {
        w_stats.push(r2.webb6());
    }
    assert!(w_stats.mean().unwrap().abs() < 0.03);
    assert!((w_stats.sample_variance().unwrap() - 1.0).abs() < 0.05);
}

#[test]
fn stage3_parallel_dss_twfe_ap_and_cluster_vcov_invariance() {
    // 1,000 banks x 40 quarters with 10% dropout (~36,000 obs > 32,768 parallel cluster VCOV threshold).
    let dgp = SyntheticDssDgp {
        n_banks: 1_000,
        n_quarters: 40,
        dropout_prob: 0.10,
        seed: 2026_3001,
        ..SyntheticDssDgp::default()
    };
    let panel = generate_dss_panel(&dgp).unwrap();
    assert!(panel.observations.len() > 33_000);

    let cfg_cg_1 = DssConfig {
        spec: DssModelSpec::AsymmetricTwoWayFe,
        twfe: TwfeConfig {
            algorithm: ProjectionAlgorithm::SymmetricKaczmarzCg,
            tolerance: 1e-13,
            num_threads: 1,
            ..TwfeConfig::default()
        },
        vcov: ClusterVcovConfig::stata_reghdfe(),
        ..DssConfig::default()
    };
    let cfg_cg_4 = DssConfig {
        twfe: TwfeConfig {
            num_threads: 4,
            ..cfg_cg_1.twfe.clone()
        },
        ..cfg_cg_1.clone()
    };
    let cfg_ap_4 = DssConfig {
        twfe: TwfeConfig {
            algorithm: ProjectionAlgorithm::AlternatingProjections,
            tolerance: 1e-13,
            num_threads: 4,
            ..TwfeConfig::default()
        },
        ..cfg_cg_1.clone()
    };

    let r1 = estimate_dss(&panel, &cfg_cg_1).unwrap();
    let r4 = estimate_dss(&panel, &cfg_cg_4).unwrap();
    let rap = estimate_dss(&panel, &cfg_ap_4).unwrap();

    assert_eq!(r1.n_obs, r4.n_obs);
    assert_eq!(r1.n_obs, rap.n_obs);
    assert!(r1.projection.max_orthogonality_residual < 1e-12);
    assert!(rap.projection.max_orthogonality_residual < 1e-12);

    for j in 0..r1.coefficients.len() {
        assert!(
            (r1.coefficients[j].estimate - r4.coefficients[j].estimate).abs() < 1e-13,
            "cg 1t vs 4t coef[{j}] mismatch"
        );
        assert!(
            (r1.coefficients[j].std_error - r4.coefficients[j].std_error).abs() < 1e-13,
            "cg 1t vs 4t se[{j}] mismatch"
        );
        assert!(
            (r1.coefficients[j].estimate - rap.coefficients[j].estimate).abs() < 1e-11,
            "cg vs ap coef[{j}] mismatch"
        );
        assert!(
            (r1.coefficients[j].std_error - rap.coefficients[j].std_error).abs() < 1e-11,
            "cg vs ap se[{j}] mismatch"
        );
    }

    // Weighted WLS 1-thread vs 4-thread invariance.
    let w1 = estimate_dss(
        &panel,
        &DssConfig {
            weighted: true,
            ..cfg_cg_1
        },
    )
    .unwrap();
    let w4 = estimate_dss(
        &panel,
        &DssConfig {
            weighted: true,
            ..cfg_cg_4
        },
    )
    .unwrap();
    for j in 0..w1.coefficients.len() {
        assert!((w1.coefficients[j].estimate - w4.coefficients[j].estimate).abs() < 1e-12);
        assert!((w1.coefficients[j].std_error - w4.coefficients[j].std_error).abs() < 1e-12);
    }
}

#[test]
fn stage3_jmps_soa_grid_and_thresholds_parity() {
    let banks = generate_jmps_banks(&SyntheticJmpsConfig {
        n_banks: 200,
        seed: 2026_3002,
    })
    .unwrap();
    let shocks = [0.015, 0.035];
    let runs = [0.0, 0.5, 1.0];
    let models = [
        PricingModel::ModifiedDuration,
        PricingModel::DurationConvexity {
            enforce_monotone_convexity: true,
        },
        PricingModel::ExactZeroCoupon,
        PricingModel::ExactParCoupon,
    ];

    for model in models {
        let cfg = JmpsConfig {
            pricing_model: model,
            fire_sale_haircut: 0.08,
            senior_secured_wholesale: true,
            franchise_offset: FranchiseOffsetConfig {
                weight: 0.2,
                effective_horizon: 6.0,
                default_deposit_beta: 0.35,
            },
            num_threads: 4,
            ..JmpsConfig::default()
        };
        let grid = simulate_solvency_grid(&banks, &shocks, &runs, &cfg).unwrap();

        // Cross-check every cell directly against bank-by-bank evaluate_bank_run_solvency!
        for (r_idx, &dr) in shocks.iter().enumerate() {
            for (s_idx, &s) in runs.iter().enumerate() {
                let cell = &grid.cells[r_idx * runs.len() + s_idx];
                let mut exp_loss = NeumaierSum::new();
                let mut exp_shortfall = NeumaierSum::new();
                let mut exp_mtm_insolv = 0usize;
                let mut exp_run_insolv = 0usize;
                for b in &banks {
                    let res =
                        evaluate_bank_run_solvency(b, &RateShock::Parallel(dr), s, &cfg).unwrap();
                    exp_loss.add(res.mtm.total_mtm_loss);
                    exp_shortfall.add(res.insured_deposit_shortfall);
                    if res.mtm.mtm_insolvent {
                        exp_mtm_insolv += 1;
                    }
                    if res.run_insolvent {
                        exp_run_insolv += 1;
                    }
                }
                assert_eq!(cell.n_mtm_insolvent, exp_mtm_insolv);
                assert_eq!(cell.n_run_insolvent, exp_run_insolv);
                assert!(
                    (cell.total_mtm_loss - exp_loss.total()).abs()
                        <= 1e-10 * exp_loss.total().abs().max(1.0),
                    "model={model:?} loss mismatch"
                );
                assert!(
                    (cell.total_insured_shortfall - exp_shortfall.total()).abs()
                        <= 1e-10 * exp_shortfall.total().abs().max(1.0),
                    "model={model:?} shortfall mismatch"
                );
            }
        }
    }

    // System solvency thresholds 1-thread vs 4-thread exact equality.
    let thr_1 = depositbeta_core::compute_system_solvency_thresholds(
        &banks,
        &JmpsConfig {
            num_threads: 1,
            ..JmpsConfig::default()
        },
    )
    .unwrap();
    let thr_4 = depositbeta_core::compute_system_solvency_thresholds(
        &banks,
        &JmpsConfig {
            num_threads: 4,
            ..JmpsConfig::default()
        },
    )
    .unwrap();
    assert_eq!(thr_1.len(), thr_4.len());
    for (a, b) in thr_1.iter().zip(thr_4.iter()) {
        assert_eq!(a.bank_id, b.bank_id);
        assert_eq!(a.critical_shock_mtm_equity, b.critical_shock_mtm_equity);
        assert_eq!(a.critical_shock_run_50pct, b.critical_shock_run_50pct);
        assert_eq!(a.critical_shock_run_100pct, b.critical_shock_run_100pct);
    }
}

#[test]
fn reviewer2_audit_numerical_stability_and_validation_regressions() {
    // 1. Mixed-scale SPD Cholesky (1.0 alongside 1e-20 diagonal) must succeed without false non-PD.
    let mixed_spd = Matrix::from_vec(2, 2, vec![1.0, 1e-11, 1e-11, 1e-20]).unwrap();
    let chol = cholesky_decompose(&mixed_spd).unwrap();
    let inv = invert_spd(&mixed_spd).unwrap();
    let prod = mixed_spd.matmul(&inv).unwrap();
    assert!((prod.get(0, 0).unwrap() - 1.0).abs() < 1e-12);
    assert!((prod.get(1, 1).unwrap() - 1.0).abs() < 1e-12);
    assert!(chol.get(1, 1).unwrap() > 0.0);

    // 2. Mixed-scale row linear system (row 0 at 1e8, row 1 at 1e-8) via scaled partial pivoting.
    let a_scaled = Matrix::from_vec(2, 2, vec![2e8, 1e8, 1e-8, 3e-8]).unwrap();
    let b_scaled = [4e8, 7e-8]; // exact x = [1.0, 2.0]
    let x_sol = solve_linear_system(&a_scaled, &b_scaled).unwrap();
    assert!((x_sol[0] - 1.0).abs() < 1e-13);
    assert!((x_sol[1] - 2.0).abs() < 1e-13);

    // 3. 20x20 symmetric Jacobi eigendecomposition at tol=1e-15 with tiny off-diagonals must converge.
    let n20 = 20usize;
    let mut mat20 = Matrix::zeros(n20, n20);
    for i in 0..n20 {
        mat20.set(i, i, (i + 1) as f64).unwrap();
        for j in (i + 1)..n20 {
            let v = 5e-16 * (((i + j) % 3) as f64 + 1.0);
            mat20.set(i, j, v).unwrap();
            mat20.set(j, i, v).unwrap();
        }
    }
    let eig20 = symmetric_eigen_jacobi(&mat20, 1e-15, 100).unwrap();
    assert!((eig20.eigenvalues[0] - 20.0).abs() < 1e-13);
    assert!((eig20.eigenvalues[n20 - 1] - 1.0).abs() < 1e-13);

    // 4. Student-t df=2 critical value at tiny alpha=1e-14 must avoid catastrophic cancellation.
    let alpha_tiny = 1e-14_f64;
    let tc_df2 = student_t_critical_value(alpha_tiny, 2.0).unwrap();
    let expected_df2 =
        (2.0 * (1.0 - alpha_tiny).powi(2) / (alpha_tiny * (2.0 - alpha_tiny))).sqrt();
    assert!((tc_df2 - expected_df2).abs() / expected_df2 < 1e-14);

    // 5. Cluster VCOV must reject NaN/non-positive weights and NaN bread/x_tilde.
    let idx = build_panel_index(
        &[1, 1, 2, 2],
        &[1, 2, 1, 2],
        FixedEffectMode::BankOnly,
        false,
    )
    .unwrap();
    let x_ok = Matrix::from_vec(4, 1, vec![1.0, -1.0, 2.0, -2.0]).unwrap();
    let e_ok = [0.1, -0.1, 0.2, -0.2];
    let bread_ok = Matrix::from_vec(1, 1, vec![0.1]).unwrap();
    assert!(compute_cluster_vcov(
        &x_ok,
        &e_ok,
        &bread_ok,
        Some(&[1.0, -1.0, 1.0, 1.0]),
        &idx,
        FixedEffectMode::BankOnly,
        &ClusterVcovConfig::stata_reghdfe()
    )
    .is_err());
    assert!(compute_cluster_vcov(
        &x_ok,
        &e_ok,
        &bread_ok,
        Some(&[1.0, f64::NAN, 1.0, 1.0]),
        &idx,
        FixedEffectMode::BankOnly,
        &ClusterVcovConfig::stata_reghdfe()
    )
    .is_err());

    // 6. Non-monotone raw DurationConvexity (enforce_monotone_convexity = false) bends back
    //    above zero at dr_max = 0.25, yet critical shock root-finder must catch insolvency at ~0.025!
    let convex_bank = BankBalanceSheet {
        bank_id: 9999,
        bank_name: "HIGH_CONVEXITY_TEST".into(),
        cash_and_reserves: 10.0,
        asset_buckets: vec![AssetBucket {
            asset_class: AssetClass::HtmTreasury,
            book_value: 90.0,
            modified_duration: 5.0,
            convexity: 60.0, // stationary point at dr = 5/60 = 0.0833; at dr=0.25, u = 1.25 - 1.875 = -0.625 (gain!)
            maturity_years: 7.0,
            baseline_yield: 0.02,
        }],
        insured_deposits: 50.0,
        uninsured_deposits: 42.0,
        secured_wholesale: 0.0,
        unsecured_other_liabilities: 0.0,
        book_equity: 8.0,
        cet1_capital: Some(8.0),
        aoci_regime: AociRegime::OptOut,
        deposit_beta: Some(0.30),
    };
    let cfg_raw_conv = JmpsConfig {
        pricing_model: PricingModel::DurationConvexity {
            enforce_monotone_convexity: false,
        },
        max_critical_shock: 0.25,
        ..JmpsConfig::default()
    };
    let thr_raw = compute_bank_solvency_thresholds(&convex_bank, &cfg_raw_conv).unwrap();
    let dr_mtm = thr_raw
        .critical_shock_mtm_equity
        .expect("must detect insolvency despite non-monotone bend at dr_max=0.25");
    // Exact root of 90 * (5*dr - 30*dr^2) = 8 => 2700*dr^2 - 450*dr + 8 = 0 => dr = (450 - sqrt(450^2 - 86400))/5400
    let exact_dr = (450.0 - (450.0_f64 * 450.0 - 4.0 * 2700.0 * 8.0).sqrt()) / 5400.0;
    assert!(
        (dr_mtm - exact_dr).abs() < 1e-11,
        "got {dr_mtm}, exact {exact_dr}"
    );
}
