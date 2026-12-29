//! Deterministic synthetic data-generating processes (DGPs) for DSS deposit-channel
//! parity testing ($N = 5{,}000$), large-scale benchmarking ($N = 4{,}500 \times 40 = 180{,}000$),
//! and JMPS bank balance-sheet stress-testing.

use crate::dss::{split_rate_change, DepositPanel, DepositPanelObs};
use crate::error::{DepositbetaError, Result};
use crate::jmps::{AociRegime, AssetBucket, AssetClass, BankBalanceSheet};
use crate::rng::Rng;

/// Ground-truth parameters for generating a synthetic DSS bank–quarter panel with known
/// asymmetric hike/cut pass-through, HHI market-power interactions, and bank+quarter shocks.
#[derive(Debug, Clone)]
pub struct SyntheticDssDgp {
    /// Number of banks $N_I$.
    pub n_banks: usize,
    /// Number of quarters $N_T$.
    pub n_quarters: usize,
    /// True baseline hike pass-through $\beta^+$.
    pub beta_hike: f64,
    /// True baseline cut pass-through $\beta^-$.
    pub beta_cut: f64,
    /// True HHI interaction during hikes $\gamma^+$ (typically negative).
    pub gamma_hike_hhi: f64,
    /// True HHI interaction during cuts $\gamma^-$.
    pub gamma_cut_hhi: f64,
    /// True main effect of HHI $\theta$.
    pub theta_hhi: f64,
    /// Standard deviation of bank fixed effects $\alpha_i$.
    pub sigma_bank_fe: f64,
    /// Standard deviation of quarter macro shocks $\lambda_t$.
    pub sigma_time_fe: f64,
    /// Standard deviation of bank–quarter idiosyncratic noise $\varepsilon_{it}$.
    pub sigma_eps: f64,
    /// Missing-observation dropout probability (in `[0, 0.5)`) to test unbalanced panels.
    pub dropout_prob: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for SyntheticDssDgp {
    fn default() -> Self {
        Self {
            n_banks: 125,
            n_quarters: 40,
            beta_hike: 0.42,
            beta_cut: 0.58,
            gamma_hike_hhi: -0.25,
            gamma_cut_hhi: -0.10,
            theta_hhi: -0.002,
            sigma_bank_fe: 0.005,
            sigma_time_fe: 0.003,
            sigma_eps: 0.0025,
            dropout_prob: 0.0,
            seed: 2026_0001,
        }
    }
}

/// Configuration for generating realistic synthetic US commercial bank balance sheets
/// modeled on Q1 2022 FDIC Call Report distributions (JMPS 2023).
#[derive(Debug, Clone)]
pub struct SyntheticJmpsConfig {
    /// Number of banks to generate (e.g., `4_500`).
    pub n_banks: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for SyntheticJmpsConfig {
    fn default() -> Self {
        Self {
            n_banks: 4_500,
            seed: 2026_0002,
        }
    }
}

/// Generates a deterministic synthetic [`DepositPanel`] following `dgp`.
pub fn generate_dss_panel(dgp: &SyntheticDssDgp) -> Result<DepositPanel> {
    if dgp.n_banks < 2 {
        return Err(DepositbetaError::InvalidParameter {
            name: "n_banks",
            message: format!("expected n_banks >= 2, got {}", dgp.n_banks),
        });
    }
    if dgp.n_quarters < 2 {
        return Err(DepositbetaError::InvalidParameter {
            name: "n_quarters",
            message: format!("expected n_quarters >= 2, got {}", dgp.n_quarters),
        });
    }
    if !dgp.dropout_prob.is_finite() || !(0.0..0.5).contains(&dgp.dropout_prob) {
        return Err(DepositbetaError::InvalidParameter {
            name: "dropout_prob",
            message: format!(
                "expected finite dropout_prob in [0, 0.5), got {}",
                dgp.dropout_prob
            ),
        });
    }
    if !dgp.sigma_bank_fe.is_finite()
        || dgp.sigma_bank_fe < 0.0
        || !dgp.sigma_time_fe.is_finite()
        || dgp.sigma_time_fe < 0.0
        || !dgp.sigma_eps.is_finite()
        || dgp.sigma_eps < 0.0
    {
        return Err(DepositbetaError::InvalidParameter {
            name: "sigma",
            message: "all standard deviation parameters must be finite and >= 0".to_string(),
        });
    }

    let mut rng = Rng::seed_from_u64(dgp.seed);

    // Policy rate cycle with 3 pre-sample quarters so distributed lags up to L=3 are populated.
    let pre_lags = 3usize;
    let total_t = dgp.n_quarters + pre_lags;
    let mut delta_rates = Vec::with_capacity(total_t);
    for t in 0..total_t {
        // Periodic hike/cut monetary policy cycle (~12-quarter half-cycle) + small noise.
        let phase = (t as f64) * std::f64::consts::TAU / 16.0;
        let base = 0.0055 * phase.sin();
        let noise = 0.0012 * rng.standard_normal();
        let dr = (base + noise).clamp(-0.015, 0.015);
        delta_rates.push(dr);
    }

    let time_fe: Vec<f64> = (0..dgp.n_quarters)
        .map(|_| dgp.sigma_time_fe * rng.standard_normal())
        .collect();

    let bank_fe: Vec<f64> = (0..dgp.n_banks)
        .map(|_| dgp.sigma_bank_fe * rng.standard_normal())
        .collect();
    let bank_hhi_base: Vec<f64> = (0..dgp.n_banks).map(|_| rng.uniform(0.08, 0.55)).collect();
    let bank_size: Vec<f64> = (0..dgp.n_banks)
        .map(|_| (12.0 + 1.4 * rng.standard_normal()).exp())
        .collect();

    let mut observations = Vec::with_capacity(dgp.n_banks * dgp.n_quarters);
    let base_quarter_id: i32 = 2015 * 4; // 2015Q1

    for i in 0..dgp.n_banks {
        let bank_id = 100_000 + (i as u64);
        for (t, &t_fe) in time_fe.iter().enumerate() {
            if dgp.dropout_prob > 0.0 && rng.next_f64() < dgp.dropout_prob {
                continue;
            }
            let rt_idx = t + pre_lags;
            let dr = delta_rates[rt_idx];
            let lags = vec![
                delta_rates[rt_idx - 1],
                delta_rates[rt_idx - 2],
                delta_rates[rt_idx - 3],
            ];
            let hhi = (bank_hhi_base[i] + 0.025 * rng.standard_normal()).clamp(0.04, 0.95);
            let (dr_pos, dr_neg) = split_rate_change(dr);
            let eps = dgp.sigma_eps * rng.standard_normal();

            let outcome = bank_fe[i]
                + t_fe
                + dgp.beta_hike * dr_pos
                + dgp.beta_cut * dr_neg
                + dgp.gamma_hike_hhi * (dr_pos * hhi)
                + dgp.gamma_cut_hhi * (dr_neg * hhi)
                + dgp.theta_hhi * hhi
                + eps;

            observations.push(DepositPanelObs {
                bank_id,
                quarter_id: base_quarter_id + (t as i32),
                outcome,
                delta_rate: dr,
                lagged_delta_rates: lags,
                bank_hhi: hhi,
                weight: Some(bank_size[i]),
                controls: Vec::new(),
            });
        }
    }

    Ok(DepositPanel {
        observations,
        control_names: Vec::new(),
    })
}

/// Generates a deterministic synthetic cross-section of bank balance sheets for JMPS stress testing.
///
/// Every generated bank satisfies the exact balance-sheet identity
/// $A_i = D_i^I + D_i^U + W_i^{\text{sec}} + W_i^{\text{unsec}} + E_i$ and spans community,
/// regional, and Category I/II banks calibrated to Q1 2022 FDIC Call Report stylized facts.
pub fn generate_jmps_banks(config: &SyntheticJmpsConfig) -> Result<Vec<BankBalanceSheet>> {
    if config.n_banks == 0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "n_banks",
            message: "expected n_banks >= 1".to_string(),
        });
    }

    let mut rng = Rng::seed_from_u64(config.seed);
    let mut banks = Vec::with_capacity(config.n_banks);

    for i in 0..config.n_banks {
        // Log-normal total assets in thousands USD (median ~$400M, right tail >$700B).
        let log_assets = 12.9 + 1.65 * rng.standard_normal();
        let total_assets = log_assets.exp().clamp(50_000.0, 2_500_000_000.0);

        // ~3% of banks are high-duration / high-uninsured regional profiles (SVB/Signature-like tail).
        let high_fragility = rng.next_f64() < 0.03;

        let cash_share = if high_fragility {
            rng.uniform(0.03, 0.07)
        } else {
            rng.uniform(0.05, 0.16)
        };
        let htm_tsy_share = if high_fragility {
            rng.uniform(0.10, 0.18)
        } else {
            rng.uniform(0.02, 0.10)
        };
        let htm_rmbs_share = if high_fragility {
            rng.uniform(0.18, 0.30)
        } else {
            rng.uniform(0.02, 0.12)
        };
        let afs_tsy_share = rng.uniform(0.04, 0.12);
        let afs_rmbs_share = rng.uniform(0.04, 0.12);
        let re_loan_share = if high_fragility {
            rng.uniform(0.15, 0.25)
        } else {
            rng.uniform(0.28, 0.44)
        };
        let other_loan_share = rng.uniform(0.10, 0.22);

        let sum_active = cash_share
            + htm_tsy_share
            + htm_rmbs_share
            + afs_tsy_share
            + afs_rmbs_share
            + re_loan_share
            + other_loan_share;
        let norm = if sum_active > 0.96 {
            0.96 / sum_active
        } else {
            1.0
        };
        let other_asset_share = (1.0 - sum_active * norm).max(0.0);

        let cash_and_reserves = total_assets * (cash_share * norm);
        let buckets = vec![
            AssetBucket {
                asset_class: AssetClass::HtmTreasury,
                book_value: total_assets * (htm_tsy_share * norm),
                modified_duration: rng.uniform(4.8, 7.5),
                convexity: rng.uniform(28.0, 62.0),
                maturity_years: rng.uniform(5.5, 9.5),
                baseline_yield: rng.uniform(0.015, 0.024),
            },
            AssetBucket {
                asset_class: AssetClass::HtmRmbs,
                book_value: total_assets * (htm_rmbs_share * norm),
                modified_duration: rng.uniform(5.5, 8.2),
                convexity: rng.uniform(-35.0, -8.0), // Negative convexity from prepayment extension.
                maturity_years: rng.uniform(7.0, 12.0),
                baseline_yield: rng.uniform(0.018, 0.028),
            },
            AssetBucket {
                asset_class: AssetClass::AfsTreasury,
                book_value: total_assets * (afs_tsy_share * norm),
                modified_duration: rng.uniform(2.8, 5.2),
                convexity: rng.uniform(10.0, 32.0),
                maturity_years: rng.uniform(3.2, 6.0),
                baseline_yield: rng.uniform(0.014, 0.023),
            },
            AssetBucket {
                asset_class: AssetClass::AfsRmbs,
                book_value: total_assets * (afs_rmbs_share * norm),
                modified_duration: rng.uniform(4.0, 6.5),
                convexity: rng.uniform(-25.0, -5.0),
                maturity_years: rng.uniform(5.0, 9.0),
                baseline_yield: rng.uniform(0.018, 0.027),
            },
            AssetBucket {
                asset_class: AssetClass::RealEstateLoans,
                book_value: total_assets * (re_loan_share * norm),
                modified_duration: rng.uniform(3.8, 6.2),
                convexity: rng.uniform(12.0, 35.0),
                maturity_years: rng.uniform(5.0, 8.5),
                baseline_yield: rng.uniform(0.032, 0.045),
            },
            AssetBucket {
                asset_class: AssetClass::OtherLoans,
                book_value: total_assets * (other_loan_share * norm),
                modified_duration: rng.uniform(0.8, 2.2),
                convexity: rng.uniform(1.0, 6.0),
                maturity_years: rng.uniform(1.0, 2.8),
                baseline_yield: rng.uniform(0.040, 0.060),
            },
            AssetBucket {
                asset_class: AssetClass::OtherAssets,
                book_value: total_assets * other_asset_share,
                modified_duration: 0.0,
                convexity: 0.0,
                maturity_years: 0.0,
                baseline_yield: 0.0,
            },
        ];

        // Exact liability + equity decomposition summing to total_assets.
        let equity_share = if high_fragility {
            rng.uniform(0.065, 0.085)
        } else {
            rng.uniform(0.080, 0.125)
        };
        let book_equity = total_assets * equity_share;
        let total_liab = total_assets - book_equity;

        let deposit_frac_of_liab = rng.uniform(0.82, 0.94);
        let total_deposits = total_liab * deposit_frac_of_liab;
        let non_dep_liab = total_liab - total_deposits;

        let uninsured_share_of_dep = if high_fragility {
            rng.uniform(0.72, 0.90)
        } else {
            rng.uniform(0.18, 0.58)
        };
        let uninsured_deposits = total_deposits * uninsured_share_of_dep;
        let insured_deposits = total_deposits - uninsured_deposits;

        let secured_share = rng.uniform(0.40, 0.75);
        let secured_wholesale = non_dep_liab * secured_share;
        let unsecured_other_liabilities = non_dep_liab - secured_wholesale;

        // Category I/II banks (> $700B assets) include AFS AOCI in CET1.
        let aoci_regime = if total_assets >= 700_000_000.0 {
            AociRegime::IncludedInCapital
        } else {
            AociRegime::OptOut
        };
        let deposit_beta = Some(rng.uniform(0.20, 0.55));

        banks.push(BankBalanceSheet {
            bank_id: 200_000 + (i as u64),
            bank_name: format!("SYNTHETIC_BANK_{:05}", i + 1),
            cash_and_reserves,
            asset_buckets: buckets,
            insured_deposits,
            uninsured_deposits,
            secured_wholesale,
            unsecured_other_liabilities,
            book_equity,
            cet1_capital: Some(book_equity * 0.95),
            aoci_regime,
            deposit_beta,
        });
    }

    Ok(banks)
}
