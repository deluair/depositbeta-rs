//! Zero-dependency production CLI for `depositbeta-rs`.
//!
//! Supports Drechsler, Savov & Schnabl (2017/2021) deposit-channel pass-through
//! estimation (bank + quarter TWFE via alternating projections / Kaczmarz-CG and
//! two-way bank + quarter cluster SEs) and Jiang, Matvos, Piskorski & Seru (2023)
//! HTM/AFS/Loan MTM loss & uninsured-deposit run solvency simulation.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use depositbeta_core::dss::{build_panel_from_fdic, estimate_dss};
use depositbeta_core::hhi::compute_state_hhi_from_sod;
use depositbeta_core::io::{
    load_call_reports_csv, load_dss_panel_csv, load_jmps_banks_csv, load_sod_hhi_csv,
    load_ust_quarterly_rates_csv, StreamingCsvReader,
};
use depositbeta_core::jmps::{compute_system_solvency_thresholds, simulate_solvency_grid};
use depositbeta_core::synth::{generate_dss_panel, generate_jmps_banks};
use depositbeta_core::{
    BankBalanceSheet, BankSolvencyThresholds, ClusterVcovConfig, DepositPanel, DssConfig,
    DssEstimationResult, DssModelSpec, HhiScale, JmpsConfig, JsonValue, PricingModel,
    ProjectionAlgorithm, SolvencyGridResult, SyntheticDssDgp, SyntheticJmpsConfig, TwfeConfig,
    WaldTestResult,
};

fn print_usage() {
    println!(
        "\
depositbeta {version}
Bank deposit beta (DSS 2017/2021) & uninsured-deposit run solvency (JMPS 2023) in pure base Rust.

USAGE:
    depositbeta <COMMAND> [OPTIONS]

PRODUCTION COMMANDS:
    estimate    Estimate DSS pass-through or JMPS solvency on a CSV input and output JSON + elapsed_ms
                --input <csv> [--output <json>] [--threads N] [--spec <spec>] [--vcov <vcov>]
                [--lags N] [--weighted] [--no-hhi-main] [--ap] [--vcov-matrix] [--quiet]
                [--jmps-input <csv>] [--pricing <model>] [--haircut <f>] [--senior-wholesale]
                [--shocks-bps <list>] [--run-fractions <list>] [--sod <csv>] [--ust <csv>]
    parity      Run exact cross-language parity suite on a parity CSV and write machine-readable JSON
                --input <csv> [--output <json>] [--threads N] [--jmps-input <csv>] [--sod <csv>] [--ust <csv>]
    bench       Run cold + warm end-to-end timing benchmarks and report median ms + key estimates
                --input <csv> [--runs 3] [--threads N] [--output <json>] [--spec <spec>] [--vcov <vcov>]
    demo        Run self-contained synthetic DSS + JMPS showcase and print formatted summary
                [--threads N] [--output <json>]

UTILITY COMMANDS:
    dss         Run synthetic DSS panel estimation (--n-banks, --n-quarters, --spec, --vcov, --threads)
    jmps        Run synthetic JMPS solvency grid (--n-banks, --pricing, --haircut, --shocks-bps, --runs, --threads)
    hhi         Compute deposit-weighted state HHI summaries from an FDIC SOD CSV (--sod, --scale)
    info        Print default estimator configuration and build metadata as JSON
    help        Show this help message

OPTIONS:
    -h, --help      Print help information
    -V, --version   Print version information",
        version = env!("CARGO_PKG_VERSION")
    );
}

fn find_flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let prefix = format!("{flag}=");
    for i in 0..args.len() {
        if args[i] == flag {
            return args.get(i + 1).map(String::as_str);
        }
        if let Some(val) = args[i].strip_prefix(&prefix) {
            return Some(val);
        }
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_threads(args: &[String]) -> Result<usize, String> {
    match find_flag_value(args, "--threads") {
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| format!("invalid --threads value `{v}`")),
        None => Ok(0),
    }
}

fn effective_threads(requested: usize) -> usize {
    let avail = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    if requested == 0 {
        avail.max(1)
    } else {
        requested
    }
}

fn parse_spec(s: &str) -> Result<DssModelSpec, String> {
    match s {
        "sym-bank" => Ok(DssModelSpec::SymmetricBankFe),
        "asym-bank" => Ok(DssModelSpec::AsymmetricBankFe),
        "sym-twfe" => Ok(DssModelSpec::SymmetricTwoWayFe),
        "asym-twfe" => Ok(DssModelSpec::AsymmetricTwoWayFe),
        "asym-twfe-bank" => Ok(DssModelSpec::AsymmetricTwoWayFeBankShock),
        other => Err(format!(
            "unknown --spec `{other}` (expected sym-bank|asym-bank|sym-twfe|asym-twfe|asym-twfe-bank)"
        )),
    }
}

fn spec_label(spec: DssModelSpec) -> &'static str {
    match spec {
        DssModelSpec::SymmetricBankFe => "sym-bank",
        DssModelSpec::AsymmetricBankFe => "asym-bank",
        DssModelSpec::SymmetricTwoWayFe => "sym-twfe",
        DssModelSpec::AsymmetricTwoWayFe => "asym-twfe",
        DssModelSpec::AsymmetricTwoWayFeBankShock => "asym-twfe-bank",
    }
}

fn parse_vcov(s: &str) -> Result<ClusterVcovConfig, String> {
    match s {
        "reghdfe" => Ok(ClusterVcovConfig::stata_reghdfe()),
        "fixest" => Ok(ClusterVcovConfig::fixest_default()),
        "asymptotic" => Ok(ClusterVcovConfig::asymptotic_twoway()),
        other => Err(format!(
            "unknown --vcov `{other}` (expected reghdfe|fixest|asymptotic)"
        )),
    }
}

fn parse_pricing(s: &str) -> Result<PricingModel, String> {
    match s {
        "duration" => Ok(PricingModel::ModifiedDuration),
        "convexity" => Ok(PricingModel::DurationConvexity {
            enforce_monotone_convexity: true,
        }),
        "zero-coupon" => Ok(PricingModel::ExactZeroCoupon),
        "par-coupon" => Ok(PricingModel::ExactParCoupon),
        other => Err(format!(
            "unknown --pricing `{other}` (expected duration|convexity|zero-coupon|par-coupon)"
        )),
    }
}

fn parse_shocks_bps(args: &[String], default: &[f64]) -> Result<Vec<f64>, String> {
    if let Some(s) = find_flag_value(args, "--shocks-bps") {
        s.split(',')
            .map(|tok| {
                tok.trim()
                    .parse::<f64>()
                    .map(|bps| bps / 10_000.0)
                    .map_err(|_| format!("invalid shock bps `{tok}`"))
            })
            .collect()
    } else {
        Ok(default.to_vec())
    }
}

fn parse_runs_grid(
    args: &[String],
    default: &[f64],
    allow_runs_flag: bool,
) -> Result<Vec<f64>, String> {
    let raw = if let Some(s) = find_flag_value(args, "--run-fractions") {
        Some(s)
    } else if allow_runs_flag {
        find_flag_value(args, "--runs")
    } else {
        None
    };
    if let Some(s) = raw {
        return s
            .split(',')
            .map(|tok| {
                tok.trim()
                    .parse::<f64>()
                    .map_err(|_| format!("invalid run fraction `{tok}`"))
            })
            .collect();
    }
    Ok(default.to_vec())
}

fn emit_json(
    payload: &JsonValue,
    output_path: Option<&str>,
    print_stdout: bool,
) -> Result<(), String> {
    let text = payload.to_json_pretty();
    if let Some(path_str) = output_path {
        let p = Path::new(path_str);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create parent dirs for `{path_str}`: {e}"))?;
            }
        }
        let mut with_nl = String::with_capacity(text.len() + 1);
        with_nl.push_str(&text);
        with_nl.push('\n');
        fs::write(p, with_nl).map_err(|e| format!("failed to write `{path_str}`: {e}"))?;
    }
    if print_stdout {
        println!("{text}");
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputKind {
    DssPanel,
    JmpsBanks,
    FdicCallReports,
}

impl InputKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::DssPanel => "dss_panel",
            Self::JmpsBanks => "jmps_banks",
            Self::FdicCallReports => "fdic_call_reports",
        }
    }
}

fn detect_input_kind(path: &Path) -> Result<InputKind, String> {
    let reader = StreamingCsvReader::open(path).map_err(|e| e.to_string())?;
    let has = |col: &str| reader.column_index(col).is_some();

    if has("bank_id") && has("quarter_id") && has("outcome") && has("delta_rate") && has("bank_hhi")
    {
        return Ok(InputKind::DssPanel);
    }
    if has("bank_id")
        && has("cash_and_reserves")
        && has("insured_deposits")
        && has("uninsured_deposits")
        && has("htm_book")
    {
        return Ok(InputKind::JmpsBanks);
    }
    if has("idrssd") && has("report_date") && has("total_assets") && has("total_deposits") {
        return Ok(InputKind::FdicCallReports);
    }

    Err(format!(
        "unrecognized CSV schema in `{}` (headers: {:?}); expected DSS panel, JMPS bank balance sheet, or FDIC Call Report columns",
        path.display(),
        reader.headers()
    ))
}

fn resolve_companion_file(
    explicit: Option<&str>,
    input_path: &Path,
    default_filename: &str,
) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        return Ok(PathBuf::from(p));
    }
    if let Some(dir) = input_path.parent() {
        let candidate = dir.join(default_filename);
        if candidate.exists() {
            return Ok(candidate);
        }
    }
    if let Ok(real_dir) = env::var("REAL_DATA_DIR") {
        let candidate = Path::new(&real_dir).join(default_filename);
        if candidate.exists() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "could not locate companion `{default_filename}` beside `{}` or in $REAL_DATA_DIR; pass explicit flag",
        input_path.display()
    ))
}

enum LoadedDataset {
    Dss(DepositPanel),
    Jmps(Vec<BankBalanceSheet>),
}

fn load_dataset(
    input_path: &Path,
    args: &[String],
    num_lags: usize,
) -> Result<(InputKind, LoadedDataset), String> {
    let kind = detect_input_kind(input_path)?;
    match kind {
        InputKind::DssPanel => {
            let panel = load_dss_panel_csv(input_path).map_err(|e| e.to_string())?;
            Ok((kind, LoadedDataset::Dss(panel)))
        }
        InputKind::JmpsBanks => {
            let banks = load_jmps_banks_csv(input_path).map_err(|e| e.to_string())?;
            Ok((kind, LoadedDataset::Jmps(banks)))
        }
        InputKind::FdicCallReports => {
            let sod_path = resolve_companion_file(
                find_flag_value(args, "--sod"),
                input_path,
                "fdic_sod_hhi_real.csv",
            )?;
            let ust_path = resolve_companion_file(
                find_flag_value(args, "--ust"),
                input_path,
                "ust_yield_curve_real.csv",
            )?;
            let tenor = find_flag_value(args, "--tenor").unwrap_or("2Y");
            let cr = load_call_reports_csv(input_path).map_err(|e| e.to_string())?;
            let sod = load_sod_hhi_csv(&sod_path).map_err(|e| e.to_string())?;
            let bench = load_ust_quarterly_rates_csv(&ust_path, tenor)
                .or_else(|_| load_ust_quarterly_rates_csv(&ust_path, "3M"))
                .map_err(|e| e.to_string())?;
            let panel =
                build_panel_from_fdic(&cr, &sod, &bench, num_lags).map_err(|e| e.to_string())?;
            Ok((kind, LoadedDataset::Dss(panel)))
        }
    }
}

fn wald_to_json(w: &WaldTestResult) -> JsonValue {
    JsonValue::Object(vec![
        ("label".to_string(), JsonValue::String(w.label.clone())),
        (
            "num_restrictions".to_string(),
            JsonValue::Int(w.num_restrictions as i64),
        ),
        ("denom_df".to_string(), JsonValue::Float(w.denom_df)),
        (
            "contrast_value".to_string(),
            match w.contrast_value {
                Some(v) => JsonValue::Float(v),
                None => JsonValue::Null,
            },
        ),
        (
            "contrast_se".to_string(),
            match w.contrast_se {
                Some(v) => JsonValue::Float(v),
                None => JsonValue::Null,
            },
        ),
        ("wald_chi2".to_string(), JsonValue::Float(w.wald_chi2)),
        ("f_stat".to_string(), JsonValue::Float(w.f_stat)),
        ("p_value_f".to_string(), JsonValue::Float(w.p_value_f)),
        ("p_value_chi2".to_string(), JsonValue::Float(w.p_value_chi2)),
    ])
}

fn dss_result_to_json(res: &DssEstimationResult, include_vcov_matrix: bool) -> JsonValue {
    let coeffs_json: Vec<JsonValue> = res
        .coefficients
        .iter()
        .map(|c| {
            JsonValue::Object(vec![
                ("name".to_string(), JsonValue::String(c.name.clone())),
                ("estimate".to_string(), JsonValue::Float(c.estimate)),
                ("std_error".to_string(), JsonValue::Float(c.std_error)),
                ("t_stat".to_string(), JsonValue::Float(c.t_stat)),
                ("p_value".to_string(), JsonValue::Float(c.p_value)),
                ("ci_lower".to_string(), JsonValue::Float(c.ci_lower)),
                ("ci_upper".to_string(), JsonValue::Float(c.ci_upper)),
            ])
        })
        .collect();

    let pt_json: Vec<JsonValue> = res
        .pass_through_summary
        .iter()
        .map(|pt| {
            JsonValue::Object(vec![
                ("hhi_level".to_string(), JsonValue::Float(pt.hhi_level)),
                ("hike_beta".to_string(), JsonValue::Float(pt.hike_beta)),
                ("hike_se".to_string(), JsonValue::Float(pt.hike_se)),
                (
                    "cut_beta".to_string(),
                    pt.cut_beta.map_or(JsonValue::Null, JsonValue::Float),
                ),
                (
                    "cut_se".to_string(),
                    pt.cut_se.map_or(JsonValue::Null, JsonValue::Float),
                ),
                (
                    "asymmetry_wedge".to_string(),
                    pt.asymmetry_wedge.map_or(JsonValue::Null, JsonValue::Float),
                ),
                (
                    "asymmetry_se".to_string(),
                    pt.asymmetry_se.map_or(JsonValue::Null, JsonValue::Float),
                ),
            ])
        })
        .collect();

    let mut vcov_fields = vec![
        (
            "n_bank_clusters".to_string(),
            JsonValue::Int(res.vcov.n_bank_clusters as i64),
        ),
        (
            "n_time_clusters".to_string(),
            JsonValue::Int(res.vcov.n_time_clusters as i64),
        ),
        (
            "n_intersection_clusters".to_string(),
            JsonValue::Int(res.vcov.n_intersection_clusters as i64),
        ),
        (
            "inference_df".to_string(),
            JsonValue::Float(res.vcov.inference_df),
        ),
        (
            "dof_multiplier".to_string(),
            JsonValue::Float(res.vcov.dof_multiplier),
        ),
        (
            "min_eigenvalue_raw".to_string(),
            JsonValue::Float(res.vcov.min_eigenvalue_raw),
        ),
        (
            "psd_projected".to_string(),
            JsonValue::Bool(res.vcov.psd_projected),
        ),
    ];
    if include_vcov_matrix {
        let k = res.vcov.vcov.rows();
        let mut rows_json = Vec::with_capacity(k);
        for i in 0..k {
            let mut row = Vec::with_capacity(k);
            for j in 0..k {
                row.push(JsonValue::Float(res.vcov.vcov.get(i, j).unwrap_or(0.0)));
            }
            rows_json.push(JsonValue::Array(row));
        }
        vcov_fields.push(("matrix".to_string(), JsonValue::Array(rows_json)));
    }

    let wald_json = JsonValue::Object(vec![
        (
            "baseline_symmetry".to_string(),
            res.baseline_symmetry_test
                .as_ref()
                .map_or(JsonValue::Null, wald_to_json),
        ),
        (
            "joint_lag_symmetry".to_string(),
            res.joint_lag_symmetry_test
                .as_ref()
                .map_or(JsonValue::Null, wald_to_json),
        ),
        (
            "hhi_symmetry".to_string(),
            res.hhi_symmetry_test
                .as_ref()
                .map_or(JsonValue::Null, wald_to_json),
        ),
    ]);

    let proj_json = JsonValue::Object(vec![
        (
            "max_iterations_used".to_string(),
            JsonValue::Int(res.projection.max_iterations_used as i64),
        ),
        (
            "total_iterations".to_string(),
            JsonValue::Int(res.projection.total_iterations as i64),
        ),
        (
            "max_orthogonality_residual".to_string(),
            JsonValue::Float(res.projection.max_orthogonality_residual),
        ),
    ]);

    JsonValue::Object(vec![
        (
            "spec".to_string(),
            JsonValue::String(spec_label(res.spec).to_string()),
        ),
        ("n_obs".to_string(), JsonValue::Int(res.n_obs as i64)),
        (
            "dropped_singletons".to_string(),
            JsonValue::Int(res.dropped_singletons as i64),
        ),
        ("n_banks".to_string(), JsonValue::Int(res.n_banks as i64)),
        (
            "n_quarters".to_string(),
            JsonValue::Int(res.n_quarters as i64),
        ),
        (
            "connected_components".to_string(),
            JsonValue::Int(res.connected_components as i64),
        ),
        (
            "absorbed_fe_dof".to_string(),
            JsonValue::Int(res.absorbed_fe_dof as i64),
        ),
        ("r2_full".to_string(), JsonValue::Float(res.r2_full)),
        ("r2_within".to_string(), JsonValue::Float(res.r2_within)),
        (
            "adj_r2_within".to_string(),
            JsonValue::Float(res.adj_r2_within),
        ),
        ("rss".to_string(), JsonValue::Float(res.rss)),
        ("coefficients".to_string(), JsonValue::Array(coeffs_json)),
        ("vcov".to_string(), JsonValue::Object(vcov_fields)),
        ("projection".to_string(), proj_json),
        ("wald_tests".to_string(), wald_json),
        (
            "pass_through_summary".to_string(),
            JsonValue::Array(pt_json),
        ),
    ])
}

fn jmps_grid_to_json(grid: &SolvencyGridResult) -> JsonValue {
    let cells: Vec<JsonValue> = grid
        .cells
        .iter()
        .map(|c| {
            JsonValue::Object(vec![
                (
                    "rate_shock_decimal".to_string(),
                    JsonValue::Float(c.rate_shock_decimal),
                ),
                (
                    "rate_shock_bps".to_string(),
                    JsonValue::Float(c.rate_shock_bps),
                ),
                ("run_fraction".to_string(), JsonValue::Float(c.run_fraction)),
                ("n_banks".to_string(), JsonValue::Int(c.n_banks as i64)),
                (
                    "total_book_assets".to_string(),
                    JsonValue::Float(c.total_book_assets),
                ),
                (
                    "total_mtm_loss".to_string(),
                    JsonValue::Float(c.total_mtm_loss),
                ),
                (
                    "total_htm_loss".to_string(),
                    JsonValue::Float(c.total_htm_loss),
                ),
                (
                    "total_afs_loss".to_string(),
                    JsonValue::Float(c.total_afs_loss),
                ),
                (
                    "total_loan_loss".to_string(),
                    JsonValue::Float(c.total_loan_loss),
                ),
                (
                    "total_unrecognized_loss".to_string(),
                    JsonValue::Float(c.total_unrecognized_loss),
                ),
                (
                    "n_mtm_insolvent".to_string(),
                    JsonValue::Int(c.n_mtm_insolvent as i64),
                ),
                (
                    "mtm_insolvent_asset_share".to_string(),
                    JsonValue::Float(c.mtm_insolvent_asset_share),
                ),
                (
                    "n_run_insolvent".to_string(),
                    JsonValue::Int(c.n_run_insolvent as i64),
                ),
                (
                    "run_insolvent_asset_share".to_string(),
                    JsonValue::Float(c.run_insolvent_asset_share),
                ),
                (
                    "total_insured_shortfall".to_string(),
                    JsonValue::Float(c.total_insured_shortfall),
                ),
                (
                    "uninsured_deposits_at_insolvent_banks".to_string(),
                    JsonValue::Float(c.uninsured_deposits_at_insolvent_banks),
                ),
                (
                    "system_mtm_equity_ratio".to_string(),
                    JsonValue::Float(c.system_mtm_equity_ratio),
                ),
            ])
        })
        .collect();
    JsonValue::Array(cells)
}

fn median_f64(mut vals: Vec<f64>) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some(0.5 * (vals[mid - 1] + vals[mid]))
    }
}

fn thresholds_summary_to_json(
    thresholds: &[BankSolvencyThresholds],
    sample_limit: usize,
) -> JsonValue {
    let mut mtm_shocks = Vec::new();
    let mut run50_shocks = Vec::new();
    let mut run100_shocks = Vec::new();
    for t in thresholds {
        if let Some(v) = t.critical_shock_mtm_equity {
            mtm_shocks.push(v);
        }
        if let Some(v) = t.critical_shock_run_50pct {
            run50_shocks.push(v);
        }
        if let Some(v) = t.critical_shock_run_100pct {
            run100_shocks.push(v);
        }
    }

    let sample: Vec<JsonValue> = thresholds
        .iter()
        .take(sample_limit)
        .map(|t| {
            JsonValue::Object(vec![
                ("bank_id".to_string(), JsonValue::Int(t.bank_id as i64)),
                (
                    "critical_shock_mtm_equity".to_string(),
                    t.critical_shock_mtm_equity
                        .map_or(JsonValue::Null, JsonValue::Float),
                ),
                (
                    "critical_shock_run_50pct".to_string(),
                    t.critical_shock_run_50pct
                        .map_or(JsonValue::Null, JsonValue::Float),
                ),
                (
                    "critical_shock_run_100pct".to_string(),
                    t.critical_shock_run_100pct
                        .map_or(JsonValue::Null, JsonValue::Float),
                ),
            ])
        })
        .collect();

    JsonValue::Object(vec![
        (
            "n_banks".to_string(),
            JsonValue::Int(thresholds.len() as i64),
        ),
        (
            "n_mtm_breach_within_bound".to_string(),
            JsonValue::Int(mtm_shocks.len() as i64),
        ),
        (
            "median_critical_shock_mtm_bps".to_string(),
            median_f64(mtm_shocks).map_or(JsonValue::Null, |v| JsonValue::Float(v * 10_000.0)),
        ),
        (
            "n_run50_breach_within_bound".to_string(),
            JsonValue::Int(run50_shocks.len() as i64),
        ),
        (
            "median_critical_shock_run50_bps".to_string(),
            median_f64(run50_shocks).map_or(JsonValue::Null, |v| JsonValue::Float(v * 10_000.0)),
        ),
        (
            "n_run100_breach_within_bound".to_string(),
            JsonValue::Int(run100_shocks.len() as i64),
        ),
        (
            "median_critical_shock_run100_bps".to_string(),
            median_f64(run100_shocks).map_or(JsonValue::Null, |v| JsonValue::Float(v * 10_000.0)),
        ),
        ("sample_banks".to_string(), JsonValue::Array(sample)),
    ])
}

fn run_estimate_cmd(args: &[String]) -> Result<(), String> {
    let input_str = find_flag_value(args, "--input")
        .ok_or_else(|| "missing required `--input <csv>` argument".to_string())?;
    let output_path = find_flag_value(args, "--output");
    let threads = parse_threads(args)?;
    let num_lags = match find_flag_value(args, "--lags") {
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| format!("invalid --lags value `{v}`"))?,
        None => 0,
    };

    let t_total = Instant::now();
    let t_load = Instant::now();
    let (kind, dataset) = load_dataset(Path::new(input_str), args, num_lags)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1_000.0;

    let t_compute = Instant::now();
    let mut fields = vec![
        (
            "command".to_string(),
            JsonValue::String("estimate".to_string()),
        ),
        (
            "input_path".to_string(),
            JsonValue::String(input_str.to_string()),
        ),
        (
            "input_kind".to_string(),
            JsonValue::String(kind.as_str().to_string()),
        ),
        (
            "threads".to_string(),
            JsonValue::Int(effective_threads(threads) as i64),
        ),
    ];

    match dataset {
        LoadedDataset::Dss(panel) => {
            let vcov = match find_flag_value(args, "--vcov") {
                Some(v) => parse_vcov(v)?,
                None => ClusterVcovConfig::stata_reghdfe(),
            };
            let algo = if has_flag(args, "--ap") {
                ProjectionAlgorithm::AlternatingProjections
            } else {
                ProjectionAlgorithm::SymmetricKaczmarzCg
            };
            let weighted = has_flag(args, "--weighted");
            let include_hhi_main = !has_flag(args, "--no-hhi-main");
            let include_vcov = has_flag(args, "--vcov-matrix");
            let twfe_base = TwfeConfig {
                algorithm: algo,
                tolerance: 1e-13,
                num_threads: threads,
                ..TwfeConfig::default()
            };

            if let Some(spec_str) = find_flag_value(args, "--spec") {
                let spec = parse_spec(spec_str)?;
                let cfg = DssConfig {
                    spec,
                    num_lags,
                    include_hhi_main_effect: include_hhi_main,
                    weighted,
                    twfe: twfe_base,
                    vcov,
                    ..DssConfig::default()
                };
                let res = estimate_dss(&panel, &cfg).map_err(|e| e.to_string())?;
                fields.push(("dss".to_string(), dss_result_to_json(&res, include_vcov)));
            } else {
                let cfg_bank = DssConfig {
                    spec: DssModelSpec::AsymmetricBankFe,
                    num_lags,
                    include_hhi_main_effect: include_hhi_main,
                    weighted,
                    twfe: twfe_base.clone(),
                    vcov,
                    ..DssConfig::default()
                };
                let res_bank = estimate_dss(&panel, &cfg_bank).map_err(|e| e.to_string())?;
                let cfg_twfe = DssConfig {
                    spec: DssModelSpec::AsymmetricTwoWayFe,
                    num_lags,
                    include_hhi_main_effect: include_hhi_main,
                    weighted,
                    twfe: twfe_base,
                    vcov,
                    ..DssConfig::default()
                };
                let res_twfe = estimate_dss(&panel, &cfg_twfe).map_err(|e| e.to_string())?;
                fields.push((
                    "dss_asymmetric_bank_fe".to_string(),
                    dss_result_to_json(&res_bank, include_vcov),
                ));
                fields.push((
                    "dss_asymmetric_twfe".to_string(),
                    dss_result_to_json(&res_twfe, include_vcov),
                ));
            }

            if let Some(jmps_path) = find_flag_value(args, "--jmps-input") {
                let banks = load_jmps_banks_csv(Path::new(jmps_path)).map_err(|e| e.to_string())?;
                let mut jmps_cfg = JmpsConfig {
                    num_threads: threads,
                    senior_secured_wholesale: has_flag(args, "--senior-wholesale"),
                    ..JmpsConfig::default()
                };
                if let Some(p) = find_flag_value(args, "--pricing") {
                    jmps_cfg.pricing_model = parse_pricing(p)?;
                }
                if let Some(h) = find_flag_value(args, "--haircut") {
                    jmps_cfg.fire_sale_haircut = h
                        .parse::<f64>()
                        .map_err(|_| format!("invalid --haircut `{h}`"))?;
                }
                let shocks = parse_shocks_bps(args, &[0.01, 0.02, 0.03, 0.04])?;
                let runs = parse_runs_grid(args, &[0.0, 0.5, 1.0], true)?;
                let grid = simulate_solvency_grid(&banks, &shocks, &runs, &jmps_cfg)
                    .map_err(|e| e.to_string())?;
                let thresholds = compute_system_solvency_thresholds(&banks, &jmps_cfg)
                    .map_err(|e| e.to_string())?;
                fields.push((
                    "jmps".to_string(),
                    JsonValue::Object(vec![
                        ("n_banks".to_string(), JsonValue::Int(banks.len() as i64)),
                        ("grid_cells".to_string(), jmps_grid_to_json(&grid)),
                        (
                            "thresholds".to_string(),
                            thresholds_summary_to_json(&thresholds, 10),
                        ),
                    ]),
                ));
            }
        }
        LoadedDataset::Jmps(banks) => {
            let mut jmps_cfg = JmpsConfig {
                num_threads: threads,
                senior_secured_wholesale: has_flag(args, "--senior-wholesale"),
                ..JmpsConfig::default()
            };
            if let Some(p) = find_flag_value(args, "--pricing") {
                jmps_cfg.pricing_model = parse_pricing(p)?;
            }
            if let Some(h) = find_flag_value(args, "--haircut") {
                jmps_cfg.fire_sale_haircut = h
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --haircut `{h}`"))?;
            }
            let shocks = parse_shocks_bps(args, &[0.01, 0.02, 0.03, 0.04])?;
            let runs = parse_runs_grid(args, &[0.0, 0.5, 1.0], true)?;
            let grid = simulate_solvency_grid(&banks, &shocks, &runs, &jmps_cfg)
                .map_err(|e| e.to_string())?;
            let thresholds =
                compute_system_solvency_thresholds(&banks, &jmps_cfg).map_err(|e| e.to_string())?;
            fields.push(("n_banks".to_string(), JsonValue::Int(banks.len() as i64)));
            fields.push(("grid_cells".to_string(), jmps_grid_to_json(&grid)));
            fields.push((
                "thresholds".to_string(),
                thresholds_summary_to_json(&thresholds, 10),
            ));
        }
    }

    let compute_ms = t_compute.elapsed().as_secs_f64() * 1_000.0;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1_000.0;
    fields.push(("load_ms".to_string(), JsonValue::Float(load_ms)));
    fields.push(("compute_ms".to_string(), JsonValue::Float(compute_ms)));
    fields.push(("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)));

    let print_stdout = !(output_path.is_some() && has_flag(args, "--quiet"));
    emit_json(&JsonValue::Object(fields), output_path, print_stdout)
}

fn run_jmps_parity_section(
    banks: &[BankBalanceSheet],
    threads: usize,
) -> Result<JsonValue, String> {
    let shocks = [0.01, 0.02, 0.03, 0.04];
    let runs = [0.0, 0.5, 1.0];
    let models = [
        ("modified_duration", PricingModel::ModifiedDuration),
        (
            "duration_convexity",
            PricingModel::DurationConvexity {
                enforce_monotone_convexity: true,
            },
        ),
        ("exact_zero_coupon", PricingModel::ExactZeroCoupon),
        ("exact_par_coupon", PricingModel::ExactParCoupon),
    ];

    let mut grids = Vec::with_capacity(models.len() + 1);
    for (name, model) in models {
        let cfg = JmpsConfig {
            pricing_model: model,
            fire_sale_haircut: 0.0,
            num_threads: threads,
            ..JmpsConfig::default()
        };
        let g = simulate_solvency_grid(banks, &shocks, &runs, &cfg).map_err(|e| e.to_string())?;
        grids.push((name.to_string(), jmps_grid_to_json(&g)));
    }
    let cfg_fs = JmpsConfig {
        pricing_model: PricingModel::DurationConvexity {
            enforce_monotone_convexity: true,
        },
        fire_sale_haircut: 0.10,
        senior_secured_wholesale: true,
        num_threads: threads,
        ..JmpsConfig::default()
    };
    let g_fs = simulate_solvency_grid(banks, &shocks, &runs, &cfg_fs).map_err(|e| e.to_string())?;
    grids.push((
        "duration_convexity_haircut10_senior".to_string(),
        jmps_grid_to_json(&g_fs),
    ));

    let thr_cfg = JmpsConfig {
        pricing_model: PricingModel::DurationConvexity {
            enforce_monotone_convexity: true,
        },
        num_threads: threads,
        ..JmpsConfig::default()
    };
    let thresholds =
        compute_system_solvency_thresholds(banks, &thr_cfg).map_err(|e| e.to_string())?;

    Ok(JsonValue::Object(vec![
        ("n_banks".to_string(), JsonValue::Int(banks.len() as i64)),
        ("grids".to_string(), JsonValue::Object(grids)),
        (
            "thresholds".to_string(),
            thresholds_summary_to_json(&thresholds, 20),
        ),
    ]))
}

fn run_parity_cmd(args: &[String]) -> Result<(), String> {
    let input_str = find_flag_value(args, "--input")
        .ok_or_else(|| "missing required `--input <csv>` argument".to_string())?;
    let output_path = find_flag_value(args, "--output");
    let threads = parse_threads(args)?;
    let num_lags = match find_flag_value(args, "--lags") {
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| format!("invalid --lags value `{v}`"))?,
        None => 0,
    };

    let t_total = Instant::now();
    let (kind, dataset) = load_dataset(Path::new(input_str), args, num_lags)?;

    let mut fields = vec![
        (
            "command".to_string(),
            JsonValue::String("parity".to_string()),
        ),
        (
            "crate_version".to_string(),
            JsonValue::String(env!("CARGO_PKG_VERSION").to_string()),
        ),
        (
            "input_path".to_string(),
            JsonValue::String(input_str.to_string()),
        ),
        (
            "input_kind".to_string(),
            JsonValue::String(kind.as_str().to_string()),
        ),
        (
            "threads".to_string(),
            JsonValue::Int(effective_threads(threads) as i64),
        ),
    ];

    match dataset {
        LoadedDataset::Dss(panel) => {
            let twfe_cg = TwfeConfig {
                algorithm: ProjectionAlgorithm::SymmetricKaczmarzCg,
                tolerance: 1e-13,
                num_threads: threads,
                ..TwfeConfig::default()
            };
            let twfe_ap = TwfeConfig {
                algorithm: ProjectionAlgorithm::AlternatingProjections,
                tolerance: 1e-13,
                num_threads: threads,
                ..TwfeConfig::default()
            };

            let r_asym_bank_reghdfe = estimate_dss(
                &panel,
                &DssConfig {
                    spec: DssModelSpec::AsymmetricBankFe,
                    num_lags,
                    twfe: twfe_cg.clone(),
                    vcov: ClusterVcovConfig::stata_reghdfe(),
                    ..DssConfig::default()
                },
            )
            .map_err(|e| e.to_string())?;

            let r_asym_bank_fixest = estimate_dss(
                &panel,
                &DssConfig {
                    spec: DssModelSpec::AsymmetricBankFe,
                    num_lags,
                    twfe: twfe_cg.clone(),
                    vcov: ClusterVcovConfig::fixest_default(),
                    ..DssConfig::default()
                },
            )
            .map_err(|e| e.to_string())?;

            let r_asym_twfe_reghdfe = estimate_dss(
                &panel,
                &DssConfig {
                    spec: DssModelSpec::AsymmetricTwoWayFe,
                    num_lags,
                    twfe: twfe_cg.clone(),
                    vcov: ClusterVcovConfig::stata_reghdfe(),
                    ..DssConfig::default()
                },
            )
            .map_err(|e| e.to_string())?;

            let r_asym_twfe_fixest = estimate_dss(
                &panel,
                &DssConfig {
                    spec: DssModelSpec::AsymmetricTwoWayFe,
                    num_lags,
                    twfe: twfe_cg.clone(),
                    vcov: ClusterVcovConfig::fixest_default(),
                    ..DssConfig::default()
                },
            )
            .map_err(|e| e.to_string())?;

            let r_asym_twfe_ap = estimate_dss(
                &panel,
                &DssConfig {
                    spec: DssModelSpec::AsymmetricTwoWayFe,
                    num_lags,
                    twfe: twfe_ap,
                    vcov: ClusterVcovConfig::stata_reghdfe(),
                    ..DssConfig::default()
                },
            )
            .map_err(|e| e.to_string())?;

            let r_sym_bank_reghdfe = estimate_dss(
                &panel,
                &DssConfig {
                    spec: DssModelSpec::SymmetricBankFe,
                    num_lags,
                    twfe: twfe_cg.clone(),
                    vcov: ClusterVcovConfig::stata_reghdfe(),
                    ..DssConfig::default()
                },
            )
            .map_err(|e| e.to_string())?;

            let r_sym_twfe_reghdfe = estimate_dss(
                &panel,
                &DssConfig {
                    spec: DssModelSpec::SymmetricTwoWayFe,
                    num_lags,
                    twfe: twfe_cg,
                    vcov: ClusterVcovConfig::stata_reghdfe(),
                    ..DssConfig::default()
                },
            )
            .map_err(|e| e.to_string())?;

            let cg_vs_ap_max_coef_diff = r_asym_twfe_reghdfe
                .coefficients
                .iter()
                .zip(r_asym_twfe_ap.coefficients.iter())
                .fold(0.0_f64, |acc, (a, b)| {
                    acc.max((a.estimate - b.estimate).abs())
                });
            let cg_vs_ap_max_se_diff = r_asym_twfe_reghdfe
                .coefficients
                .iter()
                .zip(r_asym_twfe_ap.coefficients.iter())
                .fold(0.0_f64, |acc, (a, b)| {
                    acc.max((a.std_error - b.std_error).abs())
                });

            fields.push((
                "dss".to_string(),
                JsonValue::Object(vec![
                    (
                        "asym_bank_reghdfe".to_string(),
                        dss_result_to_json(&r_asym_bank_reghdfe, true),
                    ),
                    (
                        "asym_bank_fixest".to_string(),
                        dss_result_to_json(&r_asym_bank_fixest, true),
                    ),
                    (
                        "asym_twfe_reghdfe".to_string(),
                        dss_result_to_json(&r_asym_twfe_reghdfe, true),
                    ),
                    (
                        "asym_twfe_fixest".to_string(),
                        dss_result_to_json(&r_asym_twfe_fixest, true),
                    ),
                    (
                        "asym_twfe_ap_reghdfe".to_string(),
                        dss_result_to_json(&r_asym_twfe_ap, false),
                    ),
                    (
                        "sym_bank_reghdfe".to_string(),
                        dss_result_to_json(&r_sym_bank_reghdfe, true),
                    ),
                    (
                        "sym_twfe_reghdfe".to_string(),
                        dss_result_to_json(&r_sym_twfe_reghdfe, true),
                    ),
                    (
                        "cg_vs_ap_max_coef_diff".to_string(),
                        JsonValue::Float(cg_vs_ap_max_coef_diff),
                    ),
                    (
                        "cg_vs_ap_max_se_diff".to_string(),
                        JsonValue::Float(cg_vs_ap_max_se_diff),
                    ),
                ]),
            ));

            if let Some(jmps_path) = find_flag_value(args, "--jmps-input") {
                let banks = load_jmps_banks_csv(Path::new(jmps_path)).map_err(|e| e.to_string())?;
                fields.push((
                    "jmps".to_string(),
                    run_jmps_parity_section(&banks, threads)?,
                ));
            }
        }
        LoadedDataset::Jmps(banks) => {
            fields.push((
                "jmps".to_string(),
                run_jmps_parity_section(&banks, threads)?,
            ));
        }
    }

    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1_000.0;
    fields.push(("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)));

    let payload = JsonValue::Object(fields);
    emit_json(&payload, output_path, output_path.is_none())?;
    if let Some(p) = output_path {
        let ack = JsonValue::Object(vec![
            ("status".to_string(), JsonValue::String("ok".to_string())),
            ("output".to_string(), JsonValue::String(p.to_string())),
            ("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)),
        ]);
        println!("{}", ack.to_json_compact());
    }
    Ok(())
}

fn run_bench_cmd(args: &[String]) -> Result<(), String> {
    let input_str = find_flag_value(args, "--input")
        .ok_or_else(|| "missing required `--input <csv>` argument".to_string())?;
    let output_path = find_flag_value(args, "--output");
    let threads = parse_threads(args)?;
    let runs: usize = match find_flag_value(args, "--runs") {
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| format!("invalid --runs value `{v}`"))?,
        None => 3,
    };
    if runs == 0 {
        return Err("--runs must be >= 1".to_string());
    }
    let num_lags = match find_flag_value(args, "--lags") {
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| format!("invalid --lags value `{v}`"))?,
        None => 0,
    };

    let input_path = Path::new(input_str);
    let t_cold_total = Instant::now();
    let t_load = Instant::now();
    let (kind, dataset) = load_dataset(input_path, args, num_lags)?;
    let cold_load_ms = t_load.elapsed().as_secs_f64() * 1_000.0;

    let mut warm_runs_ms = Vec::with_capacity(runs);
    let cold_compute_ms: f64;
    let single_thread_ms: f64;
    let eff_threads = effective_threads(threads);
    let key_estimates: JsonValue;
    let n_rows_bench: usize;

    match dataset {
        LoadedDataset::Dss(panel) => {
            n_rows_bench = panel.observations.len();
            let spec = match find_flag_value(args, "--spec") {
                Some(s) => parse_spec(s)?,
                None => DssModelSpec::AsymmetricTwoWayFe,
            };
            let vcov = match find_flag_value(args, "--vcov") {
                Some(v) => parse_vcov(v)?,
                None => ClusterVcovConfig::stata_reghdfe(),
            };
            let algo = if has_flag(args, "--ap") {
                ProjectionAlgorithm::AlternatingProjections
            } else {
                ProjectionAlgorithm::SymmetricKaczmarzCg
            };
            let cfg = DssConfig {
                spec,
                num_lags,
                weighted: has_flag(args, "--weighted"),
                twfe: TwfeConfig {
                    algorithm: algo,
                    tolerance: 1e-13,
                    num_threads: threads,
                    ..TwfeConfig::default()
                },
                vcov,
                ..DssConfig::default()
            };

            // Cold compute run (first pass after CSV load).
            let t_c = Instant::now();
            let mut last_res = estimate_dss(&panel, &cfg).map_err(|e| e.to_string())?;
            cold_compute_ms = t_c.elapsed().as_secs_f64() * 1_000.0;

            // Warm compute runs.
            for _ in 0..runs {
                let t_w = Instant::now();
                last_res = estimate_dss(&panel, &cfg).map_err(|e| e.to_string())?;
                warm_runs_ms.push(t_w.elapsed().as_secs_f64() * 1_000.0);
            }

            if eff_threads > 1 {
                let mut cfg_1t = cfg.clone();
                cfg_1t.twfe.num_threads = 1;
                let _ = estimate_dss(&panel, &cfg_1t).map_err(|e| e.to_string())?;
                let mut runs_1t = Vec::with_capacity(runs);
                for _ in 0..runs {
                    let t_1 = Instant::now();
                    let _ = estimate_dss(&panel, &cfg_1t).map_err(|e| e.to_string())?;
                    runs_1t.push(t_1.elapsed().as_secs_f64() * 1_000.0);
                }
                single_thread_ms = median_f64(runs_1t).unwrap_or(cold_compute_ms);
            } else {
                single_thread_ms = median_f64(warm_runs_ms.clone()).unwrap_or(cold_compute_ms);
            }

            let coeffs: Vec<JsonValue> = last_res
                .coefficients
                .iter()
                .map(|c| {
                    JsonValue::Object(vec![
                        ("name".to_string(), JsonValue::String(c.name.clone())),
                        ("estimate".to_string(), JsonValue::Float(c.estimate)),
                        ("std_error".to_string(), JsonValue::Float(c.std_error)),
                    ])
                })
                .collect();

            key_estimates = JsonValue::Object(vec![
                (
                    "spec".to_string(),
                    JsonValue::String(spec_label(last_res.spec).to_string()),
                ),
                ("n_obs".to_string(), JsonValue::Int(last_res.n_obs as i64)),
                (
                    "n_banks".to_string(),
                    JsonValue::Int(last_res.n_banks as i64),
                ),
                (
                    "n_quarters".to_string(),
                    JsonValue::Int(last_res.n_quarters as i64),
                ),
                (
                    "r2_within".to_string(),
                    JsonValue::Float(last_res.r2_within),
                ),
                (
                    "max_orthogonality_residual".to_string(),
                    JsonValue::Float(last_res.projection.max_orthogonality_residual),
                ),
                ("coefficients".to_string(), JsonValue::Array(coeffs)),
            ]);
        }
        LoadedDataset::Jmps(banks) => {
            n_rows_bench = banks.len();
            let mut jmps_cfg = JmpsConfig {
                num_threads: threads,
                ..JmpsConfig::default()
            };
            if let Some(p) = find_flag_value(args, "--pricing") {
                jmps_cfg.pricing_model = parse_pricing(p)?;
            }
            let shocks = parse_shocks_bps(
                args,
                &[
                    0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05,
                ],
            )?;
            let run_fracs = parse_runs_grid(args, &[0.0, 0.25, 0.5, 0.75, 1.0], false)?;

            let t_c = Instant::now();
            let mut last_grid = simulate_solvency_grid(&banks, &shocks, &run_fracs, &jmps_cfg)
                .map_err(|e| e.to_string())?;
            let mut last_thr =
                compute_system_solvency_thresholds(&banks, &jmps_cfg).map_err(|e| e.to_string())?;
            cold_compute_ms = t_c.elapsed().as_secs_f64() * 1_000.0;

            for _ in 0..runs {
                let t_w = Instant::now();
                last_grid = simulate_solvency_grid(&banks, &shocks, &run_fracs, &jmps_cfg)
                    .map_err(|e| e.to_string())?;
                last_thr = compute_system_solvency_thresholds(&banks, &jmps_cfg)
                    .map_err(|e| e.to_string())?;
                warm_runs_ms.push(t_w.elapsed().as_secs_f64() * 1_000.0);
            }

            if eff_threads > 1 {
                let cfg_1t = JmpsConfig {
                    num_threads: 1,
                    ..jmps_cfg
                };
                let _ = simulate_solvency_grid(&banks, &shocks, &run_fracs, &cfg_1t)
                    .map_err(|e| e.to_string())?;
                let _ = compute_system_solvency_thresholds(&banks, &cfg_1t)
                    .map_err(|e| e.to_string())?;
                let mut runs_1t = Vec::with_capacity(runs);
                for _ in 0..runs {
                    let t_1 = Instant::now();
                    let _ = simulate_solvency_grid(&banks, &shocks, &run_fracs, &cfg_1t)
                        .map_err(|e| e.to_string())?;
                    let _ = compute_system_solvency_thresholds(&banks, &cfg_1t)
                        .map_err(|e| e.to_string())?;
                    runs_1t.push(t_1.elapsed().as_secs_f64() * 1_000.0);
                }
                single_thread_ms = median_f64(runs_1t).unwrap_or(cold_compute_ms);
            } else {
                single_thread_ms = median_f64(warm_runs_ms.clone()).unwrap_or(cold_compute_ms);
            }

            let last_cell = last_grid.cells.last();
            key_estimates = JsonValue::Object(vec![
                ("n_banks".to_string(), JsonValue::Int(banks.len() as i64)),
                (
                    "grid_cells".to_string(),
                    JsonValue::Int(last_grid.cells.len() as i64),
                ),
                (
                    "max_shock_mtm_loss".to_string(),
                    last_cell.map_or(JsonValue::Null, |c| JsonValue::Float(c.total_mtm_loss)),
                ),
                (
                    "max_shock_full_run_insolvent".to_string(),
                    last_cell.map_or(JsonValue::Null, |c| {
                        JsonValue::Int(c.n_run_insolvent as i64)
                    }),
                ),
                (
                    "thresholds_computed".to_string(),
                    JsonValue::Int(last_thr.len() as i64),
                ),
            ]);
        }
    }

    let cold_total_ms = cold_load_ms + cold_compute_ms;
    let total_wall_ms = t_cold_total.elapsed().as_secs_f64() * 1_000.0;

    let median_compute_ms = median_f64(warm_runs_ms.clone()).unwrap_or(cold_compute_ms);
    let thread_speedup_x = if median_compute_ms > 0.0 {
        single_thread_ms / median_compute_ms
    } else {
        1.0
    };
    let min_compute_ms = warm_runs_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_compute_ms = warm_runs_ms
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mean_compute_ms = warm_runs_ms.iter().sum::<f64>() / (warm_runs_ms.len() as f64);
    let median_end_to_end_ms = cold_load_ms + median_compute_ms;
    let throughput_rows_per_sec = if median_compute_ms > 0.0 {
        (n_rows_bench as f64) / (median_compute_ms / 1_000.0)
    } else {
        0.0
    };

    let payload = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("bench".to_string()),
        ),
        (
            "input_path".to_string(),
            JsonValue::String(input_str.to_string()),
        ),
        (
            "input_kind".to_string(),
            JsonValue::String(kind.as_str().to_string()),
        ),
        ("runs".to_string(), JsonValue::Int(runs as i64)),
        ("threads".to_string(), JsonValue::Int(eff_threads as i64)),
        ("cold_load_ms".to_string(), JsonValue::Float(cold_load_ms)),
        (
            "cold_compute_ms".to_string(),
            JsonValue::Float(cold_compute_ms),
        ),
        ("cold_total_ms".to_string(), JsonValue::Float(cold_total_ms)),
        (
            "warm_compute_runs_ms".to_string(),
            JsonValue::Array(warm_runs_ms.into_iter().map(JsonValue::Float).collect()),
        ),
        ("median_ms".to_string(), JsonValue::Float(median_compute_ms)),
        (
            "scale_ms_median".to_string(),
            JsonValue::Float(median_compute_ms),
        ),
        (
            "median_compute_ms".to_string(),
            JsonValue::Float(median_compute_ms),
        ),
        (
            "median_end_to_end_ms".to_string(),
            JsonValue::Float(median_end_to_end_ms),
        ),
        (
            "min_compute_ms".to_string(),
            JsonValue::Float(min_compute_ms),
        ),
        (
            "max_compute_ms".to_string(),
            JsonValue::Float(max_compute_ms),
        ),
        (
            "mean_compute_ms".to_string(),
            JsonValue::Float(mean_compute_ms),
        ),
        (
            "threads_scaling".to_string(),
            JsonValue::Object(vec![
                (
                    "single_thread_ms".to_string(),
                    JsonValue::Float(single_thread_ms),
                ),
                (
                    "multi_thread_ms".to_string(),
                    JsonValue::Float(median_compute_ms),
                ),
                ("threads".to_string(), JsonValue::Int(eff_threads as i64)),
                ("speedup_x".to_string(), JsonValue::Float(thread_speedup_x)),
            ]),
        ),
        (
            "throughput_rows_per_sec".to_string(),
            JsonValue::Float(throughput_rows_per_sec),
        ),
        ("total_wall_ms".to_string(), JsonValue::Float(total_wall_ms)),
        ("key_estimates".to_string(), key_estimates),
    ]);

    emit_json(&payload, output_path, true)
}

fn run_demo_cmd(args: &[String]) -> Result<(), String> {
    let threads = parse_threads(args)?;
    let output_path = find_flag_value(args, "--output");
    let t_start = Instant::now();

    // 1. DSS (2017/2021) synthetic unbalanced panel (200 banks x 40 quarters, 5% dropout).
    let dgp = SyntheticDssDgp {
        n_banks: 200,
        n_quarters: 40,
        beta_hike: 0.42,
        beta_cut: 0.58,
        gamma_hike_hhi: -0.25,
        gamma_cut_hhi: -0.10,
        theta_hhi: -0.002,
        sigma_bank_fe: 0.005,
        sigma_time_fe: 0.0,
        sigma_eps: 0.0015,
        dropout_prob: 0.05,
        seed: 2026_0310,
    };
    let panel = generate_dss_panel(&dgp).map_err(|e| e.to_string())?;
    let twfe_cfg = TwfeConfig {
        num_threads: threads,
        ..TwfeConfig::default()
    };

    let t_dss = Instant::now();
    let res_bank = estimate_dss(
        &panel,
        &DssConfig {
            spec: DssModelSpec::AsymmetricBankFe,
            twfe: twfe_cfg.clone(),
            vcov: ClusterVcovConfig::stata_reghdfe(),
            ..DssConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;

    let res_twfe = estimate_dss(
        &panel,
        &DssConfig {
            spec: DssModelSpec::AsymmetricTwoWayFe,
            twfe: twfe_cfg,
            vcov: ClusterVcovConfig::stata_reghdfe(),
            ..DssConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let dss_ms = t_dss.elapsed().as_secs_f64() * 1_000.0;

    // 2. JMPS (2023) synthetic 1,000-bank stress test across rate shocks and uninsured run shares.
    let banks = generate_jmps_banks(&SyntheticJmpsConfig {
        n_banks: 1_000,
        seed: 2026_0311,
    })
    .map_err(|e| e.to_string())?;
    let jmps_cfg = JmpsConfig {
        fire_sale_haircut: 0.05,
        num_threads: threads,
        ..JmpsConfig::default()
    };
    let shocks = [0.01, 0.02, 0.03, 0.04];
    let run_fracs = [0.0, 0.5, 1.0];

    let t_jmps = Instant::now();
    let grid = simulate_solvency_grid(&banks, &shocks, &run_fracs, &jmps_cfg)
        .map_err(|e| e.to_string())?;
    let thresholds =
        compute_system_solvency_thresholds(&banks, &jmps_cfg).map_err(|e| e.to_string())?;
    let jmps_ms = t_jmps.elapsed().as_secs_f64() * 1_000.0;
    let total_ms = t_start.elapsed().as_secs_f64() * 1_000.0;

    println!("=============================================================================");
    println!(
        "depositbeta-rs v{} — Pure Base Rust Banking Econometrics & Solvency Demo",
        env!("CARGO_PKG_VERSION")
    );
    println!(
        "Threads: {} | Total wall-clock: {:.2} ms (DSS: {:.2} ms, JMPS: {:.2} ms)",
        effective_threads(threads),
        total_ms,
        dss_ms,
        jmps_ms
    );
    println!("=============================================================================");
    println!();
    println!(
        "1. DSS (2017/2021) Asymmetric Deposit-Channel Pass-Through (N={} obs, {} banks x {} quarters)",
        res_bank.n_obs, res_bank.n_banks, res_bank.n_quarters
    );
    println!(
        "   True DGP: beta_hike={:.3}, beta_cut={:.3}, gamma_hike_hhi={:.3}, gamma_cut_hhi={:.3}",
        dgp.beta_hike, dgp.beta_cut, dgp.gamma_hike_hhi, dgp.gamma_cut_hhi
    );
    println!("   [Asymmetric Bank FE + Bank & Quarter Two-Way Cluster SEs (reghdfe)]");
    println!(
        "   {:<26} {:>10} {:>10} {:>9} {:>10}",
        "Parameter", "Estimate", "Std.Err.", "t-stat", "p-value"
    );
    for c in &res_bank.coefficients {
        println!(
            "   {:<26} {:>10.5} {:>10.5} {:>9.2} {:>10.4e}",
            c.name, c.estimate, c.std_error, c.t_stat, c.p_value
        );
    }
    if let Some(w) = &res_bank.baseline_symmetry_test {
        println!(
            "   Wald Symmetry Test ({}): F = {:.2}, p = {:.4e}",
            w.label, w.f_stat, w.p_value_f
        );
    }
    println!(
        "   [Bank + Quarter TWFE (Kaczmarz-CG, max_orth_res={:.2e}, iters={})]",
        res_twfe.projection.max_orthogonality_residual, res_twfe.projection.max_iterations_used
    );
    for c in &res_twfe.coefficients {
        println!(
            "   {:<26} {:>10.5} {:>10.5} {:>9.2} {:>10.4e}",
            c.name, c.estimate, c.std_error, c.t_stat, c.p_value
        );
    }

    println!();
    println!(
        "2. JMPS (2023) Mark-to-Market Loss & Uninsured-Deposit Run Solvency (N={} banks, 5% fire-sale haircut)",
        banks.len()
    );
    println!(
        "   {:>8} {:>8} {:>14} {:>12} {:>12} {:>12} {:>14}",
        "Shock",
        "Run %",
        "MTM Loss ($M)",
        "MTM Insolv",
        "Run Insolv",
        "Run Asset%",
        "FDIC Gap ($M)"
    );
    for cell in &grid.cells {
        println!(
            "   {:>+6.0}bp {:>7.0}% {:>14.1} {:>12} {:>12} {:>11.2}% {:>14.1}",
            cell.rate_shock_bps,
            cell.run_fraction * 100.0,
            cell.total_mtm_loss / 1_000.0,
            cell.n_mtm_insolvent,
            cell.n_run_insolvent,
            cell.run_insolvent_asset_share * 100.0,
            cell.total_insured_shortfall / 1_000.0
        );
    }
    let mtm_med = median_f64(
        thresholds
            .iter()
            .filter_map(|t| t.critical_shock_mtm_equity)
            .collect(),
    );
    let r50_med = median_f64(
        thresholds
            .iter()
            .filter_map(|t| t.critical_shock_run_50pct)
            .collect(),
    );
    let r100_med = median_f64(
        thresholds
            .iter()
            .filter_map(|t| t.critical_shock_run_100pct)
            .collect(),
    );
    println!(
        "   Median Critical Parallel Shocks: MTM Equity = {:.0} bps | 50% Run = {:.0} bps | 100% Run = {:.0} bps",
        mtm_med.unwrap_or(0.0) * 10_000.0,
        r50_med.unwrap_or(0.0) * 10_000.0,
        r100_med.unwrap_or(0.0) * 10_000.0,
    );

    if let Some(p) = output_path {
        let payload = JsonValue::Object(vec![
            ("command".to_string(), JsonValue::String("demo".to_string())),
            (
                "threads".to_string(),
                JsonValue::Int(effective_threads(threads) as i64),
            ),
            ("dss_ms".to_string(), JsonValue::Float(dss_ms)),
            ("jmps_ms".to_string(), JsonValue::Float(jmps_ms)),
            ("elapsed_ms".to_string(), JsonValue::Float(total_ms)),
            (
                "dss_bank_fe".to_string(),
                dss_result_to_json(&res_bank, false),
            ),
            ("dss_twfe".to_string(), dss_result_to_json(&res_twfe, false)),
            ("jmps_grid".to_string(), jmps_grid_to_json(&grid)),
            (
                "jmps_thresholds".to_string(),
                thresholds_summary_to_json(&thresholds, 10),
            ),
        ]);
        emit_json(&payload, Some(p), false)?;
    }

    Ok(())
}

fn print_info_json() {
    let dss_cfg = DssConfig::default();
    let jmps_cfg = JmpsConfig::default();
    let payload = JsonValue::Object(vec![
        (
            "crate".to_string(),
            JsonValue::String("depositbeta-cli".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(env!("CARGO_PKG_VERSION").to_string()),
        ),
        (
            "available_threads".to_string(),
            JsonValue::Int(effective_threads(0) as i64),
        ),
        (
            "dss_default_tol".to_string(),
            JsonValue::Float(dss_cfg.twfe.tolerance),
        ),
        (
            "jmps_default_root_tol".to_string(),
            JsonValue::Float(jmps_cfg.root_tolerance),
        ),
    ]);
    println!("{}", payload.to_json_pretty());
}

fn run_dss_cmd(args: &[String]) -> Result<(), String> {
    let mut dgp = SyntheticDssDgp::default();
    if let Some(v) = find_flag_value(args, "--n-banks") {
        dgp.n_banks = v
            .parse::<usize>()
            .map_err(|_| format!("invalid --n-banks value `{v}`"))?;
    }
    if let Some(v) = find_flag_value(args, "--n-quarters") {
        dgp.n_quarters = v
            .parse::<usize>()
            .map_err(|_| format!("invalid --n-quarters value `{v}`"))?;
    }
    if let Some(v) = find_flag_value(args, "--seed") {
        dgp.seed = v
            .parse::<u64>()
            .map_err(|_| format!("invalid --seed value `{v}`"))?;
    }
    if let Some(v) = find_flag_value(args, "--dropout") {
        dgp.dropout_prob = v
            .parse::<f64>()
            .map_err(|_| format!("invalid --dropout value `{v}`"))?;
    }

    let mut cfg = DssConfig::default();
    cfg.twfe.num_threads = parse_threads(args)?;
    if let Some(spec) = find_flag_value(args, "--spec") {
        cfg.spec = parse_spec(spec)?;
    }
    if let Some(vcov) = find_flag_value(args, "--vcov") {
        cfg.vcov = parse_vcov(vcov)?;
    }
    if has_flag(args, "--ap") {
        cfg.twfe.algorithm = ProjectionAlgorithm::AlternatingProjections;
    }

    let panel = generate_dss_panel(&dgp).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let res = estimate_dss(&panel, &cfg).map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let mut fields = match dss_result_to_json(&res, false) {
        JsonValue::Object(v) => v,
        _ => Vec::new(),
    };
    fields.push(("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)));
    emit_json(
        &JsonValue::Object(fields),
        find_flag_value(args, "--output"),
        true,
    )
}

fn run_jmps_cmd(args: &[String]) -> Result<(), String> {
    let mut scfg = SyntheticJmpsConfig {
        n_banks: 500,
        ..SyntheticJmpsConfig::default()
    };
    if let Some(v) = find_flag_value(args, "--n-banks") {
        scfg.n_banks = v
            .parse::<usize>()
            .map_err(|_| format!("invalid --n-banks value `{v}`"))?;
    }
    if let Some(v) = find_flag_value(args, "--seed") {
        scfg.seed = v
            .parse::<u64>()
            .map_err(|_| format!("invalid --seed value `{v}`"))?;
    }

    let mut cfg = JmpsConfig {
        num_threads: parse_threads(args)?,
        senior_secured_wholesale: has_flag(args, "--senior-wholesale"),
        ..JmpsConfig::default()
    };
    if let Some(p) = find_flag_value(args, "--pricing") {
        cfg.pricing_model = parse_pricing(p)?;
    }
    if let Some(h) = find_flag_value(args, "--haircut") {
        cfg.fire_sale_haircut = h
            .parse::<f64>()
            .map_err(|_| format!("invalid --haircut `{h}`"))?;
    }

    let shocks = parse_shocks_bps(args, &[0.01, 0.02, 0.03, 0.04])?;
    let runs = parse_runs_grid(args, &[0.0, 0.5, 1.0], true)?;

    let banks = generate_jmps_banks(&scfg).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let grid = simulate_solvency_grid(&banks, &shocks, &runs, &cfg).map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let payload = JsonValue::Object(vec![
        ("n_banks".to_string(), JsonValue::Int(banks.len() as i64)),
        ("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)),
        ("cells".to_string(), jmps_grid_to_json(&grid)),
    ]);
    emit_json(&payload, find_flag_value(args, "--output"), true)
}

fn run_hhi_cmd(args: &[String]) -> Result<(), String> {
    let sod_path = find_flag_value(args, "--sod")
        .ok_or_else(|| "missing required `--sod <PATH>` argument".to_string())?;
    let scale = match find_flag_value(args, "--scale").unwrap_or("unit") {
        "unit" => HhiScale::Unit,
        "doj" => HhiScale::Doj10000,
        other => return Err(format!("unknown --scale `{other}` (expected unit|doj)")),
    };
    let t0 = Instant::now();
    let rows = load_sod_hhi_csv(Path::new(sod_path)).map_err(|e| e.to_string())?;
    let state_hhi = compute_state_hhi_from_sod(&rows, scale).map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let mut entries: Vec<((String, u32), f64)> = state_hhi.into_iter().collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let items: Vec<JsonValue> = entries
        .into_iter()
        .map(|((st, yr), val)| {
            JsonValue::Object(vec![
                ("state".to_string(), JsonValue::String(st)),
                ("year".to_string(), JsonValue::Int(i64::from(yr))),
                ("hhi".to_string(), JsonValue::Float(val)),
            ])
        })
        .collect();

    let payload = JsonValue::Object(vec![
        ("n_sod_rows".to_string(), JsonValue::Int(rows.len() as i64)),
        (
            "n_state_years".to_string(),
            JsonValue::Int(items.len() as i64),
        ),
        ("elapsed_ms".to_string(), JsonValue::Float(elapsed_ms)),
        ("state_hhi".to_string(), JsonValue::Array(items)),
    ]);
    emit_json(&payload, find_flag_value(args, "--output"), true)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return ExitCode::SUCCESS;
    };

    let rest = &args[1..];
    let result = match cmd {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" => {
            println!("depositbeta {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "info" => {
            print_info_json();
            Ok(())
        }
        "estimate" => run_estimate_cmd(rest),
        "parity" => run_parity_cmd(rest),
        "bench" => run_bench_cmd(rest),
        "demo" => run_demo_cmd(rest),
        "dss" => run_dss_cmd(rest),
        "jmps" => run_jmps_cmd(rest),
        "hhi" => run_hhi_cmd(rest),
        other => Err(format!(
            "unknown command `{other}`; run `depositbeta --help` for usage"
        )),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
