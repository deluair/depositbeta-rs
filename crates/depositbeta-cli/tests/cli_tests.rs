//! End-to-end CLI integration tests for `depositbeta-cli`.
//!
//! Tests `demo`, `estimate`, `parity`, `bench`, utility commands (`dss`, `jmps`, `hhi`, `info`),
//! and non-zero exit codes on invalid arguments.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

use depositbeta_core::io::{write_dss_panel_csv, write_jmps_banks_csv};
use depositbeta_core::synth::{
    generate_dss_panel, generate_jmps_banks, SyntheticDssDgp, SyntheticJmpsConfig,
};

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_depositbeta")
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(bin_path())
        .args(args)
        .output()
        .expect("failed to execute depositbeta binary")
}

fn temp_dir_for_test(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "depositbeta_cli_test_{name}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn cli_help_version_and_info_succeed() {
    let out_help = run_cli(&["--help"]);
    assert!(out_help.status.success());
    let help_str = String::from_utf8_lossy(&out_help.stdout);
    assert!(help_str.contains("estimate"));
    assert!(help_str.contains("parity"));
    assert!(help_str.contains("bench"));
    assert!(help_str.contains("demo"));

    let out_ver = run_cli(&["--version"]);
    assert!(out_ver.status.success());
    assert!(String::from_utf8_lossy(&out_ver.stdout).contains("depositbeta"));

    let out_info = run_cli(&["info"]);
    assert!(out_info.status.success());
    let info_str = String::from_utf8_lossy(&out_info.stdout);
    assert!(info_str.contains("\"crate\": \"depositbeta-cli\""));
    assert!(info_str.contains("\"dss_default_tol\""));
}

#[test]
fn cli_demo_command_outputs_summary_and_json() {
    let dir = temp_dir_for_test("demo");
    let out_json = dir.join("demo.json");
    let out_json_str = out_json.to_string_lossy().to_string();

    let out = run_cli(&["demo", "--threads", "2", "--output", &out_json_str]);
    assert!(
        out.status.success(),
        "demo failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("DSS (2017/2021)"));
    assert!(stdout.contains("JMPS (2023)"));
    assert!(stdout.contains("Wald Symmetry Test"));

    let json_text = fs::read_to_string(&out_json).expect("read demo.json");
    assert!(json_text.contains("\"command\": \"demo\""));
    assert!(json_text.contains("\"dss_bank_fe\""));
    assert!(json_text.contains("\"dss_twfe\""));
    assert!(json_text.contains("\"jmps_grid\""));
    assert!(json_text.contains("\"jmps_thresholds\""));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_estimate_on_dss_and_jmps_csvs() {
    let dir = temp_dir_for_test("estimate");
    let dss_csv = dir.join("dss_panel.csv");
    let jmps_csv = dir.join("jmps_banks.csv");
    let est_dss_json = dir.join("est_dss.json");
    let est_jmps_json = dir.join("est_jmps.json");

    let panel = generate_dss_panel(&SyntheticDssDgp {
        n_banks: 30,
        n_quarters: 20,
        dropout_prob: 0.05,
        sigma_eps: 0.0005,
        seed: 4242,
        ..SyntheticDssDgp::default()
    })
    .expect("generate panel");
    write_dss_panel_csv(&dss_csv, &panel).expect("write dss csv");

    let banks = generate_jmps_banks(&SyntheticJmpsConfig {
        n_banks: 60,
        seed: 4243,
    })
    .expect("generate banks");
    write_jmps_banks_csv(&jmps_csv, &banks).expect("write jmps csv");

    let dss_s = dss_csv.to_string_lossy().to_string();
    let jmps_s = jmps_csv.to_string_lossy().to_string();
    let est_dss_s = est_dss_json.to_string_lossy().to_string();
    let est_jmps_s = est_jmps_json.to_string_lossy().to_string();

    // Estimate DSS + companion JMPS.
    let out1 = run_cli(&[
        "estimate",
        "--input",
        &dss_s,
        "--jmps-input",
        &jmps_s,
        "--spec",
        "asym-twfe",
        "--vcov",
        "fixest",
        "--threads",
        "2",
        "--output",
        &est_dss_s,
    ]);
    assert!(
        out1.status.success(),
        "estimate dss failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let json1 = fs::read_to_string(&est_dss_json).expect("read est_dss.json");
    assert!(json1.contains("\"command\": \"estimate\""));
    assert!(json1.contains("\"input_kind\": \"dss_panel\""));
    assert!(json1.contains("\"elapsed_ms\""));
    assert!(json1.contains("\"jmps\""));
    assert!(json1.contains("\"delta_r_hike_x_hhi_lag0\""));

    // Estimate JMPS directly.
    let out2 = run_cli(&[
        "estimate",
        "--input",
        &jmps_s,
        "--pricing",
        "zero-coupon",
        "--haircut",
        "0.1",
        "--shocks-bps",
        "100,200,300",
        "--run-fractions",
        "0.0,0.5,1.0",
        "--threads",
        "2",
        "--output",
        &est_jmps_s,
    ]);
    assert!(
        out2.status.success(),
        "estimate jmps failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let json2 = fs::read_to_string(&est_jmps_json).expect("read est_jmps.json");
    assert!(json2.contains("\"input_kind\": \"jmps_banks\""));
    assert!(json2.contains("\"n_banks\": 60"));
    assert!(json2.contains("\"grid_cells\""));
    assert!(json2.contains("\"thresholds\""));

    // Verify --vcov-matrix and --quiet on DSS, and --senior-wholesale on JMPS.
    let quiet_dss_json = dir.join("quiet_dss.json");
    let quiet_dss_s = quiet_dss_json.to_string_lossy().to_string();
    let out3 = run_cli(&[
        "estimate",
        "--input",
        &dss_s,
        "--spec",
        "asym-twfe",
        "--vcov",
        "reghdfe",
        "--vcov-matrix",
        "--quiet",
        "--threads",
        "2",
        "--output",
        &quiet_dss_s,
    ]);
    assert!(
        out3.status.success(),
        "estimate --vcov-matrix --quiet failed: {}",
        String::from_utf8_lossy(&out3.stderr)
    );
    assert!(
        out3.stdout.is_empty(),
        "expected empty stdout with --quiet --output"
    );
    let json3 = fs::read_to_string(&quiet_dss_json).expect("read quiet_dss.json");
    assert!(json3.contains("\"matrix\""));

    let out4 = run_cli(&[
        "estimate",
        "--input",
        &jmps_s,
        "--pricing",
        "convexity",
        "--haircut",
        "0.10",
        "--senior-wholesale",
        "--threads",
        "2",
    ]);
    assert!(
        out4.status.success(),
        "estimate --senior-wholesale failed: {}",
        String::from_utf8_lossy(&out4.stderr)
    );
    assert!(String::from_utf8_lossy(&out4.stdout).contains("\"grid_cells\""));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_parity_and_bench_commands() {
    let dir = temp_dir_for_test("parity_bench");
    let dss_csv = dir.join("dss_panel.csv");
    let jmps_csv = dir.join("jmps_banks.csv");
    let parity_json = dir.join("parity.json");
    let bench_dss_json = dir.join("bench_dss.json");
    let bench_jmps_json = dir.join("bench_jmps.json");

    let panel = generate_dss_panel(&SyntheticDssDgp {
        n_banks: 25,
        n_quarters: 16,
        dropout_prob: 0.05,
        seed: 5151,
        ..SyntheticDssDgp::default()
    })
    .expect("generate panel");
    write_dss_panel_csv(&dss_csv, &panel).expect("write dss csv");

    let banks = generate_jmps_banks(&SyntheticJmpsConfig {
        n_banks: 40,
        seed: 5152,
    })
    .expect("generate banks");
    write_jmps_banks_csv(&jmps_csv, &banks).expect("write jmps csv");

    let dss_s = dss_csv.to_string_lossy().to_string();
    let jmps_s = jmps_csv.to_string_lossy().to_string();
    let parity_s = parity_json.to_string_lossy().to_string();
    let bench_dss_s = bench_dss_json.to_string_lossy().to_string();
    let bench_jmps_s = bench_jmps_json.to_string_lossy().to_string();

    let out_p = run_cli(&[
        "parity",
        "--input",
        &dss_s,
        "--jmps-input",
        &jmps_s,
        "--threads",
        "2",
        "--output",
        &parity_s,
    ]);
    assert!(
        out_p.status.success(),
        "parity failed: {}",
        String::from_utf8_lossy(&out_p.stderr)
    );
    assert!(String::from_utf8_lossy(&out_p.stdout).contains("\"status\":\"ok\""));
    let p_text = fs::read_to_string(&parity_json).expect("read parity.json");
    assert!(p_text.contains("\"asym_bank_reghdfe\""));
    assert!(p_text.contains("\"asym_twfe_fixest\""));
    assert!(p_text.contains("\"cg_vs_ap_max_coef_diff\""));
    assert!(p_text.contains("\"exact_zero_coupon\""));
    assert!(p_text.contains("\"exact_par_coupon\""));

    let out_bd = run_cli(&[
        "bench",
        "--input",
        &dss_s,
        "--runs",
        "2",
        "--threads",
        "2",
        "--output",
        &bench_dss_s,
    ]);
    assert!(
        out_bd.status.success(),
        "bench dss failed: {}",
        String::from_utf8_lossy(&out_bd.stderr)
    );
    let bd_text = fs::read_to_string(&bench_dss_json).expect("read bench_dss.json");
    assert!(bd_text.contains("\"command\": \"bench\""));
    assert!(bd_text.contains("\"scale_ms_median\""));
    assert!(bd_text.contains("\"threads_scaling\""));
    assert!(bd_text.contains("\"single_thread_ms\""));
    assert!(bd_text.contains("\"multi_thread_ms\""));
    assert!(bd_text.contains("\"median_compute_ms\""));
    assert!(bd_text.contains("\"throughput_rows_per_sec\""));

    let out_bj = run_cli(&[
        "bench",
        "--input",
        &jmps_s,
        "--runs",
        "2",
        "--threads",
        "2",
        "--output",
        &bench_jmps_s,
    ]);
    assert!(
        out_bj.status.success(),
        "bench jmps failed: {}",
        String::from_utf8_lossy(&out_bj.stderr)
    );
    let bj_text = fs::read_to_string(&bench_jmps_json).expect("read bench_jmps.json");
    assert!(bj_text.contains("\"input_kind\": \"jmps_banks\""));
    assert!(bj_text.contains("\"max_shock_mtm_loss\""));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_utility_commands_dss_jmps_and_hhi() {
    let out_dss = run_cli(&[
        "dss",
        "--n-banks",
        "20",
        "--n-quarters",
        "12",
        "--spec",
        "sym-twfe",
        "--threads",
        "2",
    ]);
    assert!(out_dss.status.success());
    assert!(String::from_utf8_lossy(&out_dss.stdout).contains("\"spec\": \"sym-twfe\""));

    let out_jmps = run_cli(&[
        "jmps",
        "--n-banks",
        "30",
        "--pricing",
        "convexity",
        "--haircut",
        "0.05",
        "--threads",
        "2",
    ]);
    assert!(out_jmps.status.success());
    assert!(String::from_utf8_lossy(&out_jmps.stdout).contains("\"n_banks\": 30"));

    let real_dir = std::env::var("REAL_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp/rust-econ-fleet/real_data"));
    let sod_path = real_dir.join("fdic_sod_hhi_real.csv");
    if sod_path.exists() {
        let sod_s = sod_path.to_string_lossy().to_string();
        let out_hhi = run_cli(&["hhi", "--sod", &sod_s, "--scale", "unit"]);
        assert!(out_hhi.status.success());
        assert!(String::from_utf8_lossy(&out_hhi.stdout).contains("\"state_hhi\""));
    }
}

#[test]
fn cli_invalid_arguments_return_nonzero_exit_codes() {
    let dir = temp_dir_for_test("invalid");
    let bad_csv = dir.join("bad_schema.csv");
    fs::write(&bad_csv, "col_a,col_b\n1,2\n").expect("write bad csv");
    let bad_csv_s = bad_csv.to_string_lossy().to_string();

    let invalid_cases: Vec<Vec<&str>> = vec![
        vec!["unknown-subcommand"],
        vec!["estimate"],
        vec!["estimate", "--input", "/nonexistent/path/missing.csv"],
        vec!["estimate", "--input", &bad_csv_s],
        vec!["estimate", "--input", &bad_csv_s, "--threads", "not_a_num"],
        vec!["estimate", "--input", &bad_csv_s, "--lags", "abc"],
        vec!["parity"],
        vec!["bench"],
        vec!["bench", "--input", &bad_csv_s, "--runs", "0"],
        vec!["dss", "--spec", "bad-spec"],
        vec!["dss", "--vcov", "bad-vcov"],
        vec!["jmps", "--pricing", "bad-pricing"],
        vec!["jmps", "--haircut", "not-a-float"],
        vec!["hhi"],
        vec!["hhi", "--sod", &bad_csv_s, "--scale", "bad-scale"],
    ];

    for args in invalid_cases {
        let out = run_cli(&args);
        assert!(
            !out.status.success(),
            "expected non-zero exit for args: {args:?}, got success with stdout={}",
            String::from_utf8_lossy(&out.stdout)
        );
        assert!(
            !out.stderr.is_empty(),
            "expected error message on stderr for args: {args:?}"
        );
    }

    // Also test invalid --spec / --vcov / --pricing on a valid DSS/JMPS CSV.
    let valid_dss = dir.join("valid_dss.csv");
    let panel = generate_dss_panel(&SyntheticDssDgp {
        n_banks: 8,
        n_quarters: 6,
        seed: 7,
        ..SyntheticDssDgp::default()
    })
    .expect("generate panel");
    write_dss_panel_csv(&valid_dss, &panel).expect("write valid dss");
    let valid_dss_s = valid_dss.to_string_lossy().to_string();

    for args in [
        vec!["estimate", "--input", &valid_dss_s, "--spec", "nope"],
        vec!["estimate", "--input", &valid_dss_s, "--vcov", "nope"],
    ] {
        let out = run_cli(&args);
        assert!(!out.status.success(), "expected failure for {args:?}");
    }

    let _ = fs::remove_dir_all(&dir);
}
