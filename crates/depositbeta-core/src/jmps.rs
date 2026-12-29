//! Jiang, Matvos, Piskorski & Seru (2023, NBER WP 31048 / 2024 JF) HTM/AFS/Loan
//! duration-convexity mark-to-market loss estimator and uninsured-deposit run
//! solvency threshold simulator across parallel and non-parallel rate-shock grids.

use std::thread;

use crate::error::{DepositbetaError, Result};
use crate::linalg::NeumaierSum;

/// Accounting and asset-class classification of a balance-sheet bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetClass {
    /// Cash, Federal Reserve balances, and overnight liquid reserves ($D = 0$).
    Cash,
    /// Held-to-Maturity (HTM) US Treasury and agency debt securities.
    HtmTreasury,
    /// Held-to-Maturity (HTM) agency RMBS / MBS securities (may exhibit negative convexity).
    HtmRmbs,
    /// Other Held-to-Maturity (HTM) fixed-income securities.
    HtmOther,
    /// Available-for-Sale (AFS) US Treasury and agency debt securities.
    AfsTreasury,
    /// Available-for-Sale (AFS) agency RMBS / MBS securities.
    AfsRmbs,
    /// Other Available-for-Sale (AFS) fixed-income securities.
    AfsOther,
    /// Real estate / residential & commercial mortgage loans.
    RealEstateLoans,
    /// Commercial & industrial (C&I), consumer, and other loans.
    OtherLoans,
    /// Non-rate-sensitive or residual balance-sheet assets.
    OtherAssets,
}

impl AssetClass {
    /// Returns `true` if this asset class is Held-to-Maturity (HTM).
    #[inline]
    pub const fn is_htm(self) -> bool {
        matches!(self, Self::HtmTreasury | Self::HtmRmbs | Self::HtmOther)
    }

    /// Returns `true` if this asset class is Available-for-Sale (AFS).
    #[inline]
    pub const fn is_afs(self) -> bool {
        matches!(self, Self::AfsTreasury | Self::AfsRmbs | Self::AfsOther)
    }

    /// Returns `true` if this asset class is a loan portfolio.
    #[inline]
    pub const fn is_loan(self) -> bool {
        matches!(self, Self::RealEstateLoans | Self::OtherLoans)
    }
}

/// Regulatory treatment of Accumulated Other Comprehensive Income (AOCI) in CET1 capital.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AociRegime {
    /// Non-Category I/II banks opting out of AOCI filter: unrealized AFS losses are excluded from CET1.
    OptOut,
    /// Category I/II banks ($> \$700\text{B}$ assets or internationally active): AFS losses hit CET1 immediately.
    IncludedInCapital,
}

/// Asset repricing kernel for computing mark-to-market value changes under rate shocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PricingModel {
    /// First-order modified duration: $L_k = A_k \min(1, D_k \Delta r_k)$.
    ModifiedDuration,
    /// Second-order duration + convexity: $L_k = A_k \min(1, D_k \Delta r_k - \frac{1}{2} C_k \Delta r_k^2)$.
    DurationConvexity {
        /// Clamp positive convexity past stationary point $\Delta r > D_k / C_k$ to guarantee monotonicity.
        enforce_monotone_convexity: bool,
    },
    /// Exact discrete zero-coupon discounting: $V_k = A_k ((1 + y_0) / (1 + y_0 + \Delta r))^{T_k}$.
    ExactZeroCoupon,
    /// Exact semiannual par-coupon bond repricing at maturity $T_k$ and coupon $c_k = y_{0,k}$.
    ExactParCoupon,
}

/// Single duration/maturity asset bucket on a bank's balance sheet.
#[derive(Debug, Clone)]
pub struct AssetBucket {
    /// Asset and accounting classification (HTM, AFS, Loans, Cash, etc.).
    pub asset_class: AssetClass,
    /// Carrying / book value $A_{i,k} \ge 0$ (in thousands USD or consistent currency unit).
    pub book_value: f64,
    /// Modified duration $D_k \ge 0$ (years).
    pub modified_duration: f64,
    /// Convexity $C_k$ (years$^2$; may be negative for callable agency RMBS/MBS).
    pub convexity: f64,
    /// Effective Macaulay / stated maturity $T_k \ge 0$ (years, used for exact bond pricing and curve interpolation).
    pub maturity_years: f64,
    /// Baseline par/book yield $y_{0,k} \ge 0$ (decimal, e.g., `0.025` for 2.5%).
    pub baseline_yield: f64,
}

/// Complete bank balance sheet input for JMPS (2023) MTM and run solvency simulation.
#[derive(Debug, Clone)]
pub struct BankBalanceSheet {
    /// Bank identifier (e.g., RSSD ID).
    pub bank_id: u64,
    /// Optional bank name.
    pub bank_name: String,
    /// Cash and central bank reserves $C_i \ge 0$ (available at zero fire-sale haircut).
    pub cash_and_reserves: f64,
    /// Interest-rate-sensitive asset buckets (HTM, AFS, Loans, Other).
    /// Total book assets $A_i = C_i + \sum_k A_{i,k}$.
    pub asset_buckets: Vec<AssetBucket>,
    /// FDIC-insured domestic deposits $D_i^I \ge 0$.
    pub insured_deposits: f64,
    /// Uninsured deposits $D_i^U \ge 0$.
    pub uninsured_deposits: f64,
    /// Collateralized senior wholesale funding $W_i^{\text{sec}} \ge 0$ (FHLB advances, repos).
    pub secured_wholesale: f64,
    /// Other unsecured or subordinated liabilities $W_i^{\text{unsec}} \ge 0$.
    pub unsecured_other_liabilities: f64,
    /// GAAP book equity $E_i$.
    pub book_equity: f64,
    /// Optional regulatory CET1 / Tier 1 capital $K_i^{\text{CET1}}$.
    pub cet1_capital: Option<f64>,
    /// Bank's regulatory AOCI regime (`OptOut` vs `IncludedInCapital`).
    pub aoci_regime: AociRegime,
    /// Optional bank-specific deposit expense beta $\beta_i^{\text{exp}} \in [0, 1]$ from DSS estimation.
    pub deposit_beta: Option<f64>,
}

impl BankBalanceSheet {
    /// Returns total book assets $A_i = C_i + \sum_k A_{i,k}$.
    pub fn total_assets(&self) -> f64 {
        let mut acc = NeumaierSum::new();
        acc.add(self.cash_and_reserves);
        for b in &self.asset_buckets {
            acc.add(b.book_value);
        }
        acc.total()
    }

    /// Returns total deposits $D_i = D_i^I + D_i^U$.
    #[inline]
    pub fn total_deposits(&self) -> f64 {
        self.insured_deposits + self.uninsured_deposits
    }

    /// Returns uninsured deposit share $D_i^U / A_i$, or `0.0` if $A_i \le 0$.
    #[inline]
    pub fn uninsured_to_assets(&self) -> f64 {
        let a = self.total_assets();
        if a > 0.0 {
            self.uninsured_deposits / a
        } else {
            0.0
        }
    }
}

/// Interest-rate shock specification (parallel or non-parallel piecewise-linear curve shift).
#[derive(Debug, Clone)]
pub enum RateShock {
    /// Uniform parallel shift $\Delta r$ in decimal units (e.g., `0.02` = +200 bps).
    Parallel(f64),
    /// Non-parallel yield-curve shift defined by sorted `(maturity_years, delta_r_decimal)` knots
    /// with flat extrapolation outside the knot range and linear interpolation between knots.
    CurveShift(Vec<(f64, f64)>),
}

/// Optional DSS (2021) / DSSW (2023) deposit franchise offset configuration inside JMPS run solvency.
#[derive(Debug, Clone, Copy)]
pub struct FranchiseOffsetConfig {
    /// Weight $\omega_{\text{DF}} \in [0, 1]$ applied to non-running deposit franchise value (`0.0` = pure JMPS baseline).
    pub weight: f64,
    /// Effective discount horizon multiplier $T_{\text{eff}}$ (years).
    pub effective_horizon: f64,
    /// Fallback deposit beta used when `BankBalanceSheet::deposit_beta` is `None`.
    pub default_deposit_beta: f64,
}

impl Default for FranchiseOffsetConfig {
    fn default() -> Self {
        Self {
            weight: 0.0,
            effective_horizon: 8.0,
            default_deposit_beta: 0.35,
        }
    }
}

/// Configuration for JMPS (2023) MTM valuation and uninsured-deposit run solvency evaluation.
#[derive(Debug, Clone, Copy)]
pub struct JmpsConfig {
    /// Asset repricing kernel.
    pub pricing_model: PricingModel,
    /// Fire-sale liquidation discount $\phi \in [0, 1)$ applied to non-cash assets liquidated to meet runs (`0.0` = JMPS baseline).
    pub fire_sale_haircut: f64,
    /// If `true`, deduct collateralized wholesale funding $W_i^{\text{sec}}$ ahead of insured deposits ($\psi = 1$);
    /// if `false`, match pure JMPS Eq. (2) baseline ($\psi = 0$).
    pub senior_secured_wholesale: bool,
    /// Optional DSS deposit franchise value offset (`weight = 0.0` by default).
    pub franchise_offset: FranchiseOffsetConfig,
    /// Upper rate-shock search bound $\Delta r_{\max}$ for critical solvency threshold root-finding (default `0.25` = +2,500 bps).
    pub max_critical_shock: f64,
    /// Convergence tolerance for Brent–Newton solvency root-finding (default `1e-12`).
    pub root_tolerance: f64,
    /// Worker thread count for `std::thread::scope` bank parallelism (`0` = auto).
    pub num_threads: usize,
}

impl Default for JmpsConfig {
    fn default() -> Self {
        Self {
            pricing_model: PricingModel::DurationConvexity {
                enforce_monotone_convexity: true,
            },
            fire_sale_haircut: 0.0,
            senior_secured_wholesale: false,
            franchise_offset: FranchiseOffsetConfig::default(),
            max_critical_shock: 0.25,
            root_tolerance: 1e-12,
            num_threads: 0,
        }
    }
}

/// Per-bank mark-to-market valuation breakdown under a single interest-rate shock.
#[derive(Debug, Clone)]
pub struct BankMtmResult {
    /// Bank identifier.
    pub bank_id: u64,
    /// Pre-shock total book assets $A_i$.
    pub book_assets: f64,
    /// Mark-to-market loss on HTM securities $L_i^{\text{HTM}}$.
    pub htm_loss: f64,
    /// Mark-to-market loss on AFS securities $L_i^{\text{AFS}}$.
    pub afs_loss: f64,
    /// Mark-to-market loss on loans $L_i^{\text{Loan}}$.
    pub loan_loss: f64,
    /// Mark-to-market loss on other rate-sensitive assets $L_i^{\text{Other}}$.
    pub other_loss: f64,
    /// Total mark-to-market asset loss $L_i^{\text{total}}$.
    pub total_mtm_loss: f64,
    /// Loss unrecognized in regulatory CET1 capital given `aoci_regime`.
    pub unrecognized_cet1_loss: f64,
    /// Marked-to-market total assets $\tilde{A}_i = \max(0, A_i - L_i^{\text{total}})$.
    pub mtm_assets: f64,
    /// Marked-to-market economic equity $\tilde{E}_i = E_i - L_i^{\text{total}}$.
    pub mtm_equity: f64,
    /// Marked-to-market equity-to-asset ratio $\tilde{E}_i / \tilde{A}_i$.
    pub mtm_equity_ratio: f64,
    /// `true` if $\tilde{E}_i + V_i^{\text{DF}}(\Delta r, 0) < 0$ (unconditional MTM insolvency).
    pub mtm_insolvent: bool,
}

/// Per-bank run solvency evaluation at a specific $(\Delta r, s)$ pair.
#[derive(Debug, Clone)]
pub struct BankRunSolvencyResult {
    /// Bank identifier.
    pub bank_id: u64,
    /// Underlying MTM valuation result.
    pub mtm: BankMtmResult,
    /// Evaluated uninsured withdrawal fraction $s \in [0, 1]$.
    pub run_fraction: f64,
    /// Deadweight fire-sale loss incurred $\text{FS}_i(s; \phi)$.
    pub fire_sale_loss: f64,
    /// Optional deposit franchise offset $V_i^{\text{DF}}(\Delta r, s)$.
    pub franchise_value_offset: f64,
    /// Remaining assets available to cover insured deposits $R_i(\Delta r, s)$.
    pub remaining_assets_for_insured: f64,
    /// Insured Deposit Coverage Ratio $\text{IDCR}_i(\Delta r, s) = R_i / D_i^I$.
    pub insured_coverage_ratio: f64,
    /// FDIC Deposit Insurance Fund shortfall $\max(0, D_i^I - R_i)$.
    pub insured_deposit_shortfall: f64,
    /// Recovery rate $\rho_i^{\text{stay}} \in [0, 1]$ for non-running uninsured depositors.
    pub staying_uninsured_recovery: f64,
    /// `true` if $R_i(\Delta r, s) < D_i^I$ (insured-deposit impaired / run-insolvent).
    pub run_insolvent: bool,
    /// `true` if $\rho_i^{\text{stay}} < 1$ (self-fulfilling run is incentive-compatible).
    pub run_incentive_compatible: bool,
    /// Exact closed-form critical uninsured withdrawal fraction $s_i^*(\Delta r) \in [0, 1]$,
    /// or `None` if insured deposits remain safe even at $s = 1.0$.
    pub critical_run_fraction: Option<f64>,
}

/// Per-bank solvency boundary summary across rate shocks.
#[derive(Debug, Clone)]
pub struct BankSolvencyThresholds {
    /// Bank identifier.
    pub bank_id: u64,
    /// Parallel rate shock $\Delta r_i^{\text{MTM}}$ where $\tilde{E}_i(\Delta r) = 0$ (`None` if solvent up to $\Delta r_{\max}$).
    pub critical_shock_mtm_equity: Option<f64>,
    /// Parallel rate shock $\Delta r_i^*(0.50)$ triggering insured insolvency at a 50% uninsured run.
    pub critical_shock_run_50pct: Option<f64>,
    /// Parallel rate shock $\Delta r_i^*(1.00)$ triggering insured insolvency at a 100% uninsured run.
    pub critical_shock_run_100pct: Option<f64>,
}

/// Aggregate banking-system solvency summary at a single `(rate_shock, run_fraction)` grid cell.
#[derive(Debug, Clone)]
pub struct GridCellSummary {
    /// Parallel rate shock $\Delta r$ in decimal units (e.g., `0.02` = +200 bps).
    pub rate_shock_decimal: f64,
    /// Rate shock expressed in basis points ($10{,}000 \cdot \Delta r$).
    pub rate_shock_bps: f64,
    /// Uninsured deposit run fraction $s \in [0, 1]$.
    pub run_fraction: f64,
    /// Total number of simulated banks $N_B$.
    pub n_banks: usize,
    /// Aggregate pre-shock book assets $\sum_i A_i$.
    pub total_book_assets: f64,
    /// Aggregate MTM loss $\sum_i L_i^{\text{total}}$.
    pub total_mtm_loss: f64,
    /// Aggregate HTM securities MTM loss $\sum_i L_i^{\text{HTM}}$.
    pub total_htm_loss: f64,
    /// Aggregate AFS securities MTM loss $\sum_i L_i^{\text{AFS}}$.
    pub total_afs_loss: f64,
    /// Aggregate loan portfolio MTM loss $\sum_i L_i^{\text{Loan}}$.
    pub total_loan_loss: f64,
    /// Aggregate unrecognized CET1 MTM loss $\sum_i L_i^{\text{unrec}}$.
    pub total_unrecognized_loss: f64,
    /// Count of unconditionally MTM-equity insolvent banks ($\tilde{E}_i < 0$).
    pub n_mtm_insolvent: usize,
    /// Share of system book assets held by MTM-equity insolvent banks.
    pub mtm_insolvent_asset_share: f64,
    /// Count of run-insolvent banks ($\text{IDCR}_i(\Delta r, s) < 1$).
    pub n_run_insolvent: usize,
    /// Share of system book assets held by run-insolvent banks.
    pub run_insolvent_asset_share: f64,
    /// Aggregate FDIC insured deposit shortfall $\sum_i \max(0, D_i^I - R_i)$.
    pub total_insured_shortfall: f64,
    /// Aggregate uninsured deposits at run-insolvent banks.
    pub uninsured_deposits_at_insolvent_banks: f64,
    /// Asset-weighted system MTM equity ratio $\sum_i \tilde{E}_i / \sum_i \tilde{A}_i$.
    pub system_mtm_equity_ratio: f64,
}

/// Complete output of a 2D rate-shock $\times$ run-fraction banking-system stress simulation.
#[derive(Debug, Clone)]
pub struct SolvencyGridResult {
    /// Rate-shock grid points evaluated (in decimal units).
    pub rate_shocks: Vec<f64>,
    /// Uninsured run-fraction grid points evaluated ($s \in [0, 1]$).
    pub run_fractions: Vec<f64>,
    /// Flattened row-major grid summaries (`rate_shocks.len() * run_fractions.len()`).
    pub cells: Vec<GridCellSummary>,
}

fn validate_config(config: &JmpsConfig) -> Result<()> {
    if !config.fire_sale_haircut.is_finite() || !(0.0..1.0).contains(&config.fire_sale_haircut) {
        return Err(DepositbetaError::InvalidParameter {
            name: "fire_sale_haircut",
            message: format!(
                "expected finite haircut in [0, 1), got {}",
                config.fire_sale_haircut
            ),
        });
    }
    let fo = config.franchise_offset;
    if !fo.weight.is_finite() || !(0.0..=1.0).contains(&fo.weight) {
        return Err(DepositbetaError::InvalidParameter {
            name: "franchise_offset.weight",
            message: format!("expected finite weight in [0, 1], got {}", fo.weight),
        });
    }
    if !fo.effective_horizon.is_finite() || fo.effective_horizon < 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "franchise_offset.effective_horizon",
            message: format!(
                "expected finite effective_horizon >= 0, got {}",
                fo.effective_horizon
            ),
        });
    }
    if !fo.default_deposit_beta.is_finite() || !(0.0..=1.0).contains(&fo.default_deposit_beta) {
        return Err(DepositbetaError::InvalidParameter {
            name: "franchise_offset.default_deposit_beta",
            message: format!(
                "expected finite default_deposit_beta in [0, 1], got {}",
                fo.default_deposit_beta
            ),
        });
    }
    if !config.max_critical_shock.is_finite() || config.max_critical_shock <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "max_critical_shock",
            message: format!(
                "expected finite max_critical_shock > 0, got {}",
                config.max_critical_shock
            ),
        });
    }
    if !config.root_tolerance.is_finite() || config.root_tolerance <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "root_tolerance",
            message: format!(
                "expected finite root_tolerance > 0, got {}",
                config.root_tolerance
            ),
        });
    }
    Ok(())
}

fn validate_bank(bank: &BankBalanceSheet) -> Result<()> {
    let check_nonneg = |v: f64, name: &'static str| -> Result<()> {
        if !v.is_finite() || v < 0.0 {
            return Err(DepositbetaError::InvalidParameter {
                name,
                message: format!(
                    "expected finite value >= 0 for bank {}, got {v}",
                    bank.bank_id
                ),
            });
        }
        Ok(())
    };
    check_nonneg(bank.cash_and_reserves, "cash_and_reserves")?;
    check_nonneg(bank.insured_deposits, "insured_deposits")?;
    check_nonneg(bank.uninsured_deposits, "uninsured_deposits")?;
    check_nonneg(bank.secured_wholesale, "secured_wholesale")?;
    check_nonneg(
        bank.unsecured_other_liabilities,
        "unsecured_other_liabilities",
    )?;
    if !bank.book_equity.is_finite() {
        return Err(DepositbetaError::NonFiniteValue {
            field: "book_equity",
            index: 0,
        });
    }
    if let Some(cet1) = bank.cet1_capital {
        if !cet1.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "cet1_capital",
                index: 0,
            });
        }
    }
    if let Some(beta) = bank.deposit_beta {
        if !beta.is_finite() || !(0.0..=1.0).contains(&beta) {
            return Err(DepositbetaError::InvalidParameter {
                name: "deposit_beta",
                message: format!("expected finite deposit_beta in [0, 1], got {beta}"),
            });
        }
    }
    for (idx, b) in bank.asset_buckets.iter().enumerate() {
        if !b.book_value.is_finite() || b.book_value < 0.0 {
            return Err(DepositbetaError::InvalidParameter {
                name: "asset_buckets.book_value",
                message: format!("invalid book_value {} at bucket {idx}", b.book_value),
            });
        }
        if !b.modified_duration.is_finite() || b.modified_duration < 0.0 {
            return Err(DepositbetaError::InvalidParameter {
                name: "asset_buckets.modified_duration",
                message: format!(
                    "invalid modified_duration {} at bucket {idx}",
                    b.modified_duration
                ),
            });
        }
        if !b.convexity.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "asset_buckets.convexity",
                index: idx,
            });
        }
        if !b.maturity_years.is_finite() || b.maturity_years < 0.0 {
            return Err(DepositbetaError::InvalidParameter {
                name: "asset_buckets.maturity_years",
                message: format!(
                    "invalid maturity_years {} at bucket {idx}",
                    b.maturity_years
                ),
            });
        }
        if !b.baseline_yield.is_finite() || b.baseline_yield < 0.0 {
            return Err(DepositbetaError::InvalidParameter {
                name: "asset_buckets.baseline_yield",
                message: format!(
                    "invalid baseline_yield {} at bucket {idx}",
                    b.baseline_yield
                ),
            });
        }
    }
    Ok(())
}

fn validate_shock(shock: &RateShock) -> Result<()> {
    match shock {
        RateShock::Parallel(dr) => {
            if !dr.is_finite() {
                return Err(DepositbetaError::NonFiniteValue {
                    field: "RateShock::Parallel",
                    index: 0,
                });
            }
        }
        RateShock::CurveShift(knots) => {
            if knots.is_empty() {
                return Err(DepositbetaError::EmptyInput {
                    context: "jmps::RateShock::CurveShift",
                });
            }
            for (i, &(mat, dr)) in knots.iter().enumerate() {
                if !mat.is_finite() || mat < 0.0 || !dr.is_finite() {
                    return Err(DepositbetaError::InvalidParameter {
                        name: "CurveShift",
                        message: format!("invalid curve knot ({mat}, {dr}) at index {i}"),
                    });
                }
                if i > 0 && mat <= knots[i - 1].0 {
                    return Err(DepositbetaError::InvalidParameter {
                        name: "CurveShift",
                        message: format!(
                            "curve knots must have strictly increasing maturities at index {i}"
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Evaluates the interpolated rate shock $\Delta r(\tau)$ at maturity `maturity_years`.
fn shock_at_maturity(shock: &RateShock, maturity_years: f64) -> f64 {
    match shock {
        RateShock::Parallel(dr) => *dr,
        RateShock::CurveShift(knots) => {
            if knots.len() == 1 || maturity_years <= knots[0].0 {
                return knots[0].1;
            }
            let last = knots[knots.len() - 1];
            if maturity_years >= last.0 {
                return last.1;
            }
            for w in knots.windows(2) {
                let (m0, r0) = w[0];
                let (m1, r1) = w[1];
                if maturity_years >= m0 && maturity_years <= m1 {
                    let frac = (maturity_years - m0) / (m1 - m0);
                    return r0 + frac * (r1 - r0);
                }
            }
            last.1
        }
    }
}

/// Evaluates `(loss, d_loss / d_dr)` for a single asset bucket under rate shock `dr`.
fn bucket_loss_and_deriv(bucket: &AssetBucket, dr: f64, model: PricingModel) -> Result<(f64, f64)> {
    if bucket.asset_class == AssetClass::Cash || bucket.book_value == 0.0 {
        return Ok((0.0, 0.0));
    }
    let a = bucket.book_value;
    match model {
        PricingModel::ModifiedDuration => {
            let u = bucket.modified_duration * dr;
            if u >= 1.0 {
                Ok((a, 0.0))
            } else {
                Ok((a * u, a * bucket.modified_duration))
            }
        }
        PricingModel::DurationConvexity {
            enforce_monotone_convexity,
        } => {
            let d = bucket.modified_duration;
            let c = bucket.convexity;
            let clamped = enforce_monotone_convexity && c > 0.0 && dr > 0.0 && dr > d / c;
            let dr_eff = if clamped { d / c } else { dr };
            let u = d * dr_eff - 0.5 * c * dr_eff * dr_eff;
            if u >= 1.0 {
                Ok((a, 0.0))
            } else {
                let deriv = if clamped { 0.0 } else { a * (d - c * dr_eff) };
                Ok((a * u, deriv))
            }
        }
        PricingModel::ExactZeroCoupon => {
            let y0 = bucket.baseline_yield;
            let t = bucket.maturity_years;
            if t == 0.0 {
                return Ok((0.0, 0.0));
            }
            let denom = 1.0 + y0 + dr;
            if denom <= 0.0 {
                return Err(DepositbetaError::NumericalInstability {
                    context: "jmps::ExactZeroCoupon",
                    detail: format!("non-positive discount denominator 1 + y0 + dr = {denom:.3e}"),
                });
            }
            let log_ratio = (dr / (1.0 + y0)).ln_1p();
            let one_minus_p = -(-t * log_ratio).exp_m1();
            let p = (-t * log_ratio).exp();
            let loss = a * one_minus_p;
            let deriv = a * (t / denom) * p;
            Ok((loss, deriv))
        }
        PricingModel::ExactParCoupon => {
            let c_rate = bucket.baseline_yield;
            let t = bucket.maturity_years;
            if t == 0.0 {
                return Ok((0.0, 0.0));
            }
            let n = 2.0 * t;
            let y = c_rate + dr;
            let z = 1.0 + 0.5 * y;
            if z <= 0.0 {
                return Err(DepositbetaError::NumericalInstability {
                    context: "jmps::ExactParCoupon",
                    detail: format!("non-positive semiannual discount factor 1 + y/2 = {z:.3e}"),
                });
            }
            if y.abs() <= 1e-10 {
                let one_minus_p = -0.5 * n * c_rate;
                // Smooth derivative at y -> 0: dP/dy = -n/2 * (1 + (n + 1) * c / 4).
                let dp_dy = -0.5 * n * (1.0 + 0.25 * (n + 1.0) * c_rate);
                Ok((a * one_minus_p, -a * dp_dy))
            } else {
                let neg_n_ln_z = -n * (0.5 * y).ln_1p();
                let one_minus_z_neg_n = -neg_n_ln_z.exp_m1();
                // Exact cancellation-free identity: 1 - P(y0 + dr) = (dr / y) * (1 - z^{-n}).
                let one_minus_p = (dr / y) * one_minus_z_neg_n;
                let dp_dy = if y.abs() <= 1e-5 {
                    // Two-term exact Taylor expansion avoids O(1/y^2) cancellation near y = 0.
                    let d1 = -0.5 * n * (1.0 + 0.25 * (n + 1.0) * c_rate);
                    let d2 = 0.25 * n * (n + 1.0) * (1.0 + ((n + 2.0) / 6.0) * c_rate);
                    d1 + d2 * y
                } else {
                    let z_neg_n = neg_n_ln_z.exp();
                    let z_neg_np1 = z_neg_n / z;
                    -(c_rate / (y * y)) * one_minus_z_neg_n
                        + 0.5 * n * z_neg_np1 * (c_rate / y - 1.0)
                };
                Ok((a * one_minus_p, -a * dp_dy))
            }
        }
    }
}

/// Computes deposit franchise scalar multiplier $f(\Delta r)$ and its derivative $\partial f / \partial \Delta r$.
#[inline]
fn franchise_factor_and_deriv(
    bank: &BankBalanceSheet,
    dr_short: f64,
    config: &JmpsConfig,
) -> (f64, f64) {
    let fo = config.franchise_offset;
    if fo.weight == 0.0 || fo.effective_horizon == 0.0 {
        return (0.0, 0.0);
    }
    let beta_i = bank.deposit_beta.unwrap_or(fo.default_deposit_beta);
    let slope = fo.weight * (1.0 - beta_i) * fo.effective_horizon;
    if slope > 0.0 && dr_short > 0.0 {
        (slope * dr_short, slope)
    } else {
        (0.0, 0.0)
    }
}

/// Core MTM evaluation assuming `bank`, `shock`, and `config` have already been validated,
/// reusing precomputed `book_assets`.
fn evaluate_bank_mtm_with_assets(
    bank: &BankBalanceSheet,
    book_assets: f64,
    shock: &RateShock,
    config: &JmpsConfig,
) -> Result<BankMtmResult> {
    let mut htm = NeumaierSum::new();
    let mut afs = NeumaierSum::new();
    let mut loans = NeumaierSum::new();
    let mut other = NeumaierSum::new();

    for bucket in &bank.asset_buckets {
        let dr = shock_at_maturity(shock, bucket.maturity_years);
        let (loss, _) = bucket_loss_and_deriv(bucket, dr, config.pricing_model)?;
        if bucket.asset_class.is_htm() {
            htm.add(loss);
        } else if bucket.asset_class.is_afs() {
            afs.add(loss);
        } else if bucket.asset_class.is_loan() {
            loans.add(loss);
        } else if bucket.asset_class != AssetClass::Cash {
            other.add(loss);
        }
    }

    let htm_loss = htm.total();
    let afs_loss = afs.total();
    let loan_loss = loans.total();
    let other_loss = other.total();
    let total_mtm_loss = htm_loss + afs_loss + loan_loss + other_loss;

    let unrecognized_cet1_loss = match bank.aoci_regime {
        AociRegime::OptOut => total_mtm_loss,
        AociRegime::IncludedInCapital => htm_loss + loan_loss + other_loss,
    };

    let mtm_assets = (book_assets - total_mtm_loss).max(0.0);
    let mtm_equity = bank.book_equity - total_mtm_loss;
    let mtm_equity_ratio = if mtm_assets > 0.0 {
        mtm_equity / mtm_assets
    } else if mtm_equity < 0.0 {
        f64::NEG_INFINITY
    } else {
        0.0
    };

    let dr_short = shock_at_maturity(shock, 0.25);
    let (f_df, _) = franchise_factor_and_deriv(bank, dr_short, config);
    let df_s0 = f_df * (bank.insured_deposits + bank.uninsured_deposits);
    let mtm_insolvent = (mtm_equity + df_s0) < 0.0;

    Ok(BankMtmResult {
        bank_id: bank.bank_id,
        book_assets,
        htm_loss,
        afs_loss,
        loan_loss,
        other_loss,
        total_mtm_loss,
        unrecognized_cet1_loss,
        mtm_assets,
        mtm_equity,
        mtm_equity_ratio,
        mtm_insolvent,
    })
}

/// Core MTM evaluation assuming `bank`, `shock`, and `config` have already been validated.
fn evaluate_bank_mtm_unchecked(
    bank: &BankBalanceSheet,
    shock: &RateShock,
    config: &JmpsConfig,
) -> Result<BankMtmResult> {
    evaluate_bank_mtm_with_assets(bank, bank.total_assets(), shock, config)
}

/// Computes mark-to-market losses and equity ratios for a single bank under `shock`.
pub fn evaluate_bank_mtm(
    bank: &BankBalanceSheet,
    shock: &RateShock,
    config: &JmpsConfig,
) -> Result<BankMtmResult> {
    validate_config(config)?;
    validate_bank(bank)?;
    validate_shock(shock)?;
    evaluate_bank_mtm_unchecked(bank, shock, config)
}

/// Core run-solvency evaluation reusing an already-computed [`BankMtmResult`].
fn evaluate_run_from_mtm(
    bank: &BankBalanceSheet,
    mtm: BankMtmResult,
    dr_short: f64,
    run_fraction: f64,
    config: &JmpsConfig,
) -> BankRunSolvencyResult {
    let phi = config.fire_sale_haircut;
    let withdraw = run_fraction * bank.uninsured_deposits;
    let cash_shortfall = (withdraw - bank.cash_and_reserves).max(0.0);
    let fire_sale_loss = if phi > 0.0 {
        (phi / (1.0 - phi)) * cash_shortfall
    } else {
        0.0
    };

    let (f_df, _) = franchise_factor_and_deriv(bank, dr_short, config);
    let staying_deposits = bank.insured_deposits + (1.0 - run_fraction) * bank.uninsured_deposits;
    let franchise_value_offset = f_df * staying_deposits;

    let senior_w = if config.senior_secured_wholesale {
        bank.secured_wholesale
    } else {
        0.0
    };

    let remaining_assets_for_insured =
        mtm.mtm_assets + franchise_value_offset - senior_w - withdraw - fire_sale_loss;

    let insured_coverage_ratio = if bank.insured_deposits > 0.0 {
        remaining_assets_for_insured / bank.insured_deposits
    } else if remaining_assets_for_insured >= 0.0 {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    };

    let insured_deposit_shortfall = (bank.insured_deposits - remaining_assets_for_insured).max(0.0);
    let run_insolvent = remaining_assets_for_insured < bank.insured_deposits;

    let staying_uninsured_recovery = if run_fraction < 1.0 && bank.uninsured_deposits > 0.0 {
        let stay_u = (1.0 - run_fraction) * bank.uninsured_deposits;
        ((remaining_assets_for_insured - bank.insured_deposits).max(0.0) / stay_u).clamp(0.0, 1.0)
    } else if run_insolvent {
        0.0
    } else {
        1.0
    };
    let run_incentive_compatible = staying_uninsured_recovery < 1.0;

    // Exact closed-form critical run fraction s_i^*(Delta r) (MATH_SPEC Sections 6.5 & 7.2).
    let b0 = mtm.mtm_assets + f_df * (bank.insured_deposits + bank.uninsured_deposits)
        - senior_w
        - bank.insured_deposits;
    let critical_run_fraction = if b0 < 0.0 {
        Some(0.0)
    } else if bank.uninsured_deposits <= 0.0 {
        None
    } else if b0 == 0.0 {
        Some(0.0)
    } else {
        let b_cash = b0 - (1.0 + f_df) * bank.cash_and_reserves;
        let s_star = if b_cash <= 0.0 {
            b0 / ((1.0 + f_df) * bank.uninsured_deposits)
        } else {
            let fire_ratio = phi / (1.0 - phi);
            (b0 + fire_ratio * bank.cash_and_reserves)
                / ((1.0 / (1.0 - phi) + f_df) * bank.uninsured_deposits)
        };
        if s_star > 1.0 {
            None
        } else {
            Some(s_star.clamp(0.0, 1.0))
        }
    };

    BankRunSolvencyResult {
        bank_id: bank.bank_id,
        mtm,
        run_fraction,
        fire_sale_loss,
        franchise_value_offset,
        remaining_assets_for_insured,
        insured_coverage_ratio,
        insured_deposit_shortfall,
        staying_uninsured_recovery,
        run_insolvent,
        run_incentive_compatible,
        critical_run_fraction,
    }
}

/// Evaluates uninsured-deposit run solvency, IDCR, FDIC shortfall, and closed-form
/// critical run fraction $s_i^*(\Delta r)$ for a single bank.
pub fn evaluate_bank_run_solvency(
    bank: &BankBalanceSheet,
    shock: &RateShock,
    run_fraction: f64,
    config: &JmpsConfig,
) -> Result<BankRunSolvencyResult> {
    if !run_fraction.is_finite() || !(0.0..=1.0).contains(&run_fraction) {
        return Err(DepositbetaError::InvalidParameter {
            name: "run_fraction",
            message: format!("expected finite run_fraction in [0, 1], got {run_fraction}"),
        });
    }
    let mtm = evaluate_bank_mtm(bank, shock, config)?;
    let dr_short = shock_at_maturity(shock, 0.25);
    Ok(evaluate_run_from_mtm(
        bank,
        mtm,
        dr_short,
        run_fraction,
        config,
    ))
}

/// Safeguarded Newton–Brent root finder for a solvency margin $g(\Delta r)$ on $[0, \Delta r_{\max}]$.
///
/// When `monotone_guaranteed` is `false` (e.g., raw unmonotonized convexity polynomials or
/// positive deposit-franchise offsets where $g$ can bend upward at extreme shocks), probes
/// an interior grid to bracket the smallest positive insolvency root before solving.
fn solve_critical_shock<F>(
    mut eval_g_and_dg: F,
    dr_max: f64,
    x_tol: f64,
    scale: f64,
    monotone_guaranteed: bool,
) -> Result<Option<f64>>
where
    F: FnMut(f64) -> Result<(f64, f64)>,
{
    let f_tol = x_tol * if scale > 0.0 { scale } else { 1.0 };
    let (g0, _) = eval_g_and_dg(0.0)?;
    if !g0.is_finite() {
        return Err(DepositbetaError::NonFiniteValue {
            field: "solve_critical_shock::g(0)",
            index: 0,
        });
    }
    if g0 <= 0.0 {
        return Ok(Some(0.0));
    }

    let mut a = 0.0;
    let mut ga = g0;
    let mut b = dr_max;
    let (mut gb, _) = eval_g_and_dg(dr_max)?;
    if !gb.is_finite() {
        return Err(DepositbetaError::NonFiniteValue {
            field: "solve_critical_shock::g(dr_max)",
            index: 0,
        });
    }

    if !monotone_guaranteed {
        // Scan interior points in ascending order to catch the first insolvency crossing
        // even if g(dr) bends back above zero at dr_max.
        const PROBE_STEPS: usize = 64;
        let mut found_bracket = false;
        let mut prev_r = 0.0;
        let mut prev_g = g0;
        for step in 1..PROBE_STEPS {
            let r = dr_max * (step as f64) / (PROBE_STEPS as f64);
            let (gr, _) = eval_g_and_dg(r)?;
            if !gr.is_finite() {
                return Err(DepositbetaError::NonFiniteValue {
                    field: "solve_critical_shock::g(probe)",
                    index: step,
                });
            }
            if gr <= 0.0 {
                a = prev_r;
                ga = prev_g;
                b = r;
                gb = gr;
                found_bracket = true;
                break;
            }
            prev_r = r;
            prev_g = gr;
        }
        if !found_bracket {
            if gb > 0.0 {
                return Ok(None);
            }
            a = prev_r;
            ga = prev_g;
        }
    } else if gb > 0.0 {
        return Ok(None);
    }

    if gb.abs() <= f_tol && (b - a) <= x_tol {
        return Ok(Some(b));
    }
    if gb == 0.0 {
        return Ok(Some(b));
    }

    let mut x = 0.5 * (a + b);
    let mut dx_old = b - a;
    let mut dx = dx_old;
    let (mut gx, mut dgx) = eval_g_and_dg(x)?;
    if !gx.is_finite() {
        return Err(DepositbetaError::NonFiniteValue {
            field: "solve_critical_shock::g(x0)",
            index: 0,
        });
    }

    const MAX_ITER: usize = 200;
    for iter in 0..MAX_ITER {
        if gx == 0.0 {
            return Ok(Some(x));
        }
        if gx > 0.0 {
            a = x;
            ga = gx;
        } else {
            b = x;
            gb = gx;
        }
        if (b - a) <= x_tol && gx.abs() <= f_tol {
            return Ok(Some(x));
        }
        let ulp_floor = 4.0 * f64::EPSILON * b.abs().max(1.0);
        if (b - a) <= (x_tol * 0.5).max(ulp_floor) {
            return Ok(Some(0.5 * (a + b)));
        }

        // Attempt safeguarded Newton step when derivative is negative and step stays inside (a, b) with fast contraction.
        let use_bisect = if dgx >= 0.0 || !dgx.is_finite() {
            true
        } else {
            let out_of_bounds = ((x - b) * dgx - gx) * ((x - a) * dgx - gx) >= 0.0;
            let too_slow = (2.0 * gx).abs() > (dx_old * dgx).abs();
            out_of_bounds || too_slow
        };

        if use_bisect {
            dx_old = dx;
            dx = 0.5 * (b - a);
            x = a + dx;
        } else {
            dx_old = dx;
            let step = gx / dgx;
            let cand = x - step;
            if cand > a && cand < b {
                dx = step;
                x = cand;
            } else {
                // Secant fallback inside bracket, else bisection.
                let sec = if (gb - ga).abs() > 0.0 {
                    a - ga * (b - a) / (gb - ga)
                } else {
                    0.5 * (a + b)
                };
                x = if sec > a && sec < b {
                    sec
                } else {
                    0.5 * (a + b)
                };
                dx = b - a;
            }
        }

        let (next_g, next_dg) = eval_g_and_dg(x)?;
        if !next_g.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "solve_critical_shock::g(x)",
                index: iter,
            });
        }
        gx = next_g;
        dgx = next_dg;
    }

    Err(DepositbetaError::ConvergenceFailure {
        algorithm: "jmps::solve_critical_shock",
        iterations: MAX_ITER,
        residual: gx.abs(),
        tolerance: f_tol,
    })
}

/// Evaluates `(total_loss, d_total_loss / d_dr)` for a bank under a parallel shock `dr`.
fn bank_parallel_loss_and_deriv(
    bank: &BankBalanceSheet,
    dr: f64,
    model: PricingModel,
) -> Result<(f64, f64)> {
    let mut loss_acc = NeumaierSum::new();
    let mut deriv_acc = NeumaierSum::new();
    for bucket in &bank.asset_buckets {
        let (l, dl) = bucket_loss_and_deriv(bucket, dr, model)?;
        loss_acc.add(l);
        deriv_acc.add(dl);
    }
    Ok((loss_acc.total(), deriv_acc.total()))
}

/// Internal unchecked per-bank critical shock threshold solver.
fn compute_bank_solvency_thresholds_unchecked(
    bank: &BankBalanceSheet,
    config: &JmpsConfig,
) -> Result<BankSolvencyThresholds> {
    let book_assets = bank.total_assets();
    let scale = book_assets.max(1.0);
    let total_dep = bank.insured_deposits + bank.uninsured_deposits;
    let senior_w = if config.senior_secured_wholesale {
        bank.secured_wholesale
    } else {
        0.0
    };
    let phi = config.fire_sale_haircut;
    let monotone_guaranteed = !matches!(
        config.pricing_model,
        PricingModel::DurationConvexity {
            enforce_monotone_convexity: false
        }
    ) && config.franchise_offset.weight == 0.0;

    let critical_shock_mtm_equity = solve_critical_shock(
        |dr| {
            let (loss, d_loss) = bank_parallel_loss_and_deriv(bank, dr, config.pricing_model)?;
            let (f_df, df_dr) = franchise_factor_and_deriv(bank, dr, config);
            let g = bank.book_equity - loss + f_df * total_dep;
            let dg = -d_loss + df_dr * total_dep;
            Ok((g, dg))
        },
        config.max_critical_shock,
        config.root_tolerance,
        scale,
        monotone_guaranteed,
    )?;

    let solve_for_run = |s: f64| -> Result<Option<f64>> {
        let withdraw = s * bank.uninsured_deposits;
        let cash_shortfall = (withdraw - bank.cash_and_reserves).max(0.0);
        let fire_sale = if phi > 0.0 {
            (phi / (1.0 - phi)) * cash_shortfall
        } else {
            0.0
        };
        let stay_dep = bank.insured_deposits + (1.0 - s) * bank.uninsured_deposits;
        let fixed_claims = senior_w + withdraw + fire_sale + bank.insured_deposits;

        solve_critical_shock(
            |dr| {
                let (loss, d_loss) = bank_parallel_loss_and_deriv(bank, dr, config.pricing_model)?;
                let (f_df, df_dr) = franchise_factor_and_deriv(bank, dr, config);
                let mtm_assets = (book_assets - loss).max(0.0);
                let d_mtm_assets = if book_assets - loss > 0.0 {
                    -d_loss
                } else {
                    0.0
                };
                let g = mtm_assets + f_df * stay_dep - fixed_claims;
                let dg = d_mtm_assets + df_dr * stay_dep;
                Ok((g, dg))
            },
            config.max_critical_shock,
            config.root_tolerance,
            scale,
            monotone_guaranteed,
        )
    };

    let critical_shock_run_50pct = solve_for_run(0.50)?;
    let critical_shock_run_100pct = solve_for_run(1.00)?;

    Ok(BankSolvencyThresholds {
        bank_id: bank.bank_id,
        critical_shock_mtm_equity,
        critical_shock_run_50pct,
        critical_shock_run_100pct,
    })
}

/// Internal unchecked per-bank critical shock threshold solver over contiguous SoA buckets.
fn compute_bank_solvency_thresholds_flat(
    bank: &BankBalanceSheet,
    flat: &FlatBankBuckets,
    b_local: usize,
    config: &JmpsConfig,
) -> Result<BankSolvencyThresholds> {
    let start = flat.offsets[b_local];
    let end = flat.offsets[b_local + 1];
    let mut assets_acc = NeumaierSum::new();
    assets_acc.add(bank.cash_and_reserves);
    for &bv in &flat.book_value[start..end] {
        assets_acc.add(bv);
    }
    let book_assets = assets_acc.total();
    let scale = book_assets.max(1.0);
    let total_dep = bank.insured_deposits + bank.uninsured_deposits;
    let senior_w = if config.senior_secured_wholesale {
        bank.secured_wholesale
    } else {
        0.0
    };
    let phi = config.fire_sale_haircut;
    let monotone_guaranteed = !matches!(
        config.pricing_model,
        PricingModel::DurationConvexity {
            enforce_monotone_convexity: false
        }
    ) && config.franchise_offset.weight == 0.0;

    let critical_shock_mtm_equity = solve_critical_shock(
        |dr| {
            let (loss, d_loss) =
                flat.eval_parallel_loss_and_deriv(b_local, dr, config.pricing_model)?;
            let (f_df, df_dr) = franchise_factor_and_deriv(bank, dr, config);
            let g = bank.book_equity - loss + f_df * total_dep;
            let dg = -d_loss + df_dr * total_dep;
            Ok((g, dg))
        },
        config.max_critical_shock,
        config.root_tolerance,
        scale,
        monotone_guaranteed,
    )?;

    let solve_for_run = |s: f64| -> Result<Option<f64>> {
        let withdraw = s * bank.uninsured_deposits;
        let cash_shortfall = (withdraw - bank.cash_and_reserves).max(0.0);
        let fire_sale = if phi > 0.0 {
            (phi / (1.0 - phi)) * cash_shortfall
        } else {
            0.0
        };
        let stay_dep = bank.insured_deposits + (1.0 - s) * bank.uninsured_deposits;
        let fixed_claims = senior_w + withdraw + fire_sale + bank.insured_deposits;

        solve_critical_shock(
            |dr| {
                let (loss, d_loss) =
                    flat.eval_parallel_loss_and_deriv(b_local, dr, config.pricing_model)?;
                let (f_df, df_dr) = franchise_factor_and_deriv(bank, dr, config);
                let mtm_assets = (book_assets - loss).max(0.0);
                let d_mtm_assets = if book_assets - loss > 0.0 {
                    -d_loss
                } else {
                    0.0
                };
                let g = mtm_assets + f_df * stay_dep - fixed_claims;
                let dg = d_mtm_assets + df_dr * stay_dep;
                Ok((g, dg))
            },
            config.max_critical_shock,
            config.root_tolerance,
            scale,
            monotone_guaranteed,
        )
    };

    let critical_shock_run_50pct = solve_for_run(0.50)?;
    let critical_shock_run_100pct = solve_for_run(1.00)?;

    Ok(BankSolvencyThresholds {
        bank_id: bank.bank_id,
        critical_shock_mtm_equity,
        critical_shock_run_50pct,
        critical_shock_run_100pct,
    })
}

/// Computes exact parallel critical rate-shock thresholds ($\Delta r_i^{\text{MTM}}$,
/// $\Delta r_i^*(0.50)$, $\Delta r_i^*(1.00)$) for a single bank via safeguarded Brent–Newton root-finding.
pub fn compute_bank_solvency_thresholds(
    bank: &BankBalanceSheet,
    config: &JmpsConfig,
) -> Result<BankSolvencyThresholds> {
    validate_config(config)?;
    validate_bank(bank)?;
    compute_bank_solvency_thresholds_unchecked(bank, config)
}

/// Computes exact parallel critical rate-shock thresholds across an entire banking system
/// in parallel via `std::thread::scope` over contiguous flat SoA bucket arrays.
pub fn compute_system_solvency_thresholds(
    banks: &[BankBalanceSheet],
    config: &JmpsConfig,
) -> Result<Vec<BankSolvencyThresholds>> {
    if banks.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "jmps::compute_system_solvency_thresholds",
        });
    }
    validate_config(config)?;
    for bank in banks {
        validate_bank(bank)?;
    }

    let n_banks = banks.len();
    let avail = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    let n_threads = if config.num_threads == 0 {
        avail.min(n_banks).max(1)
    } else {
        config.num_threads.min(n_banks).max(1)
    };

    if n_threads <= 1 {
        let flat = FlatBankBuckets::from_banks(banks);
        let mut out = Vec::with_capacity(n_banks);
        for (b_local, bank) in banks.iter().enumerate() {
            out.push(compute_bank_solvency_thresholds_flat(
                bank, &flat, b_local, config,
            )?);
        }
        return Ok(out);
    }

    let chunk_size = n_banks.div_ceil(n_threads);
    let mut shard_out: Vec<Option<Result<Vec<BankSolvencyThresholds>>>> =
        (0..n_threads).map(|_| None).collect();

    thread::scope(|scope| {
        let mut handles = Vec::new();
        for (t_idx, slot) in shard_out.iter_mut().enumerate() {
            let start = t_idx * chunk_size;
            if start >= n_banks {
                break;
            }
            let end = (start + chunk_size).min(n_banks);
            let slice = &banks[start..end];
            handles.push(scope.spawn(move || {
                let flat = FlatBankBuckets::from_banks(slice);
                let mut local = Vec::with_capacity(slice.len());
                for (b_local, bank) in slice.iter().enumerate() {
                    match compute_bank_solvency_thresholds_flat(bank, &flat, b_local, config) {
                        Ok(t) => local.push(t),
                        Err(e) => {
                            *slot = Some(Err(e));
                            return;
                        }
                    }
                }
                *slot = Some(Ok(local));
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    let mut out = Vec::with_capacity(n_banks);
    for slot in shard_out.into_iter().flatten() {
        out.extend(slot?);
    }
    Ok(out)
}

/// Per-shock MTM accumulator (invariant across run fractions `s`, updated once per `(bank, r_idx)`).
#[derive(Clone, Default)]
struct ShockMtmAccumulator {
    total_book_assets: NeumaierSum,
    total_mtm_loss: NeumaierSum,
    total_htm_loss: NeumaierSum,
    total_afs_loss: NeumaierSum,
    total_loan_loss: NeumaierSum,
    total_unrecognized_loss: NeumaierSum,
    n_mtm_insolvent: usize,
    mtm_insolvent_assets: NeumaierSum,
    total_mtm_equity: NeumaierSum,
    total_mtm_assets: NeumaierSum,
}

impl ShockMtmAccumulator {
    fn merge_from(&mut self, other: &Self) {
        self.total_book_assets.add(other.total_book_assets.total());
        self.total_mtm_loss.add(other.total_mtm_loss.total());
        self.total_htm_loss.add(other.total_htm_loss.total());
        self.total_afs_loss.add(other.total_afs_loss.total());
        self.total_loan_loss.add(other.total_loan_loss.total());
        self.total_unrecognized_loss
            .add(other.total_unrecognized_loss.total());
        self.n_mtm_insolvent += other.n_mtm_insolvent;
        self.mtm_insolvent_assets
            .add(other.mtm_insolvent_assets.total());
        self.total_mtm_equity.add(other.total_mtm_equity.total());
        self.total_mtm_assets.add(other.total_mtm_assets.total());
    }
}

/// Per-(shock, run_fraction) accumulator tracking only run-dependent solvency outcomes.
#[derive(Clone, Default)]
struct RunCellAccumulator {
    n_run_insolvent: usize,
    run_insolvent_assets: NeumaierSum,
    total_insured_shortfall: NeumaierSum,
    uninsured_at_insolvent: NeumaierSum,
}

impl RunCellAccumulator {
    fn merge_from(&mut self, other: &Self) {
        self.n_run_insolvent += other.n_run_insolvent;
        self.run_insolvent_assets
            .add(other.run_insolvent_assets.total());
        self.total_insured_shortfall
            .add(other.total_insured_shortfall.total());
        self.uninsured_at_insolvent
            .add(other.uninsured_at_insolvent.total());
    }
}

/// Flat Struct-of-Arrays bucket buffer eliminating per-bank `Vec<AssetBucket>` pointer chasing
/// inside multi-shock grid simulations.
struct FlatBankBuckets {
    offsets: Vec<usize>,
    book_value: Vec<f64>,
    modified_duration: Vec<f64>,
    convexity: Vec<f64>,
    maturity_years: Vec<f64>,
    baseline_yield: Vec<f64>,
    /// `0=Cash, 1=HTM, 2=AFS, 3=Loan, 4=Other`.
    class_tag: Vec<u8>,
}

impl FlatBankBuckets {
    fn from_banks(banks: &[BankBalanceSheet]) -> Self {
        let total_buckets: usize = banks.iter().map(|b| b.asset_buckets.len()).sum();
        let mut offsets = Vec::with_capacity(banks.len() + 1);
        let mut book_value = Vec::with_capacity(total_buckets);
        let mut modified_duration = Vec::with_capacity(total_buckets);
        let mut convexity = Vec::with_capacity(total_buckets);
        let mut maturity_years = Vec::with_capacity(total_buckets);
        let mut baseline_yield = Vec::with_capacity(total_buckets);
        let mut class_tag = Vec::with_capacity(total_buckets);

        offsets.push(0);
        for bank in banks {
            for b in &bank.asset_buckets {
                let tag = if b.asset_class == AssetClass::Cash {
                    0u8
                } else if b.asset_class.is_htm() {
                    1u8
                } else if b.asset_class.is_afs() {
                    2u8
                } else if b.asset_class.is_loan() {
                    3u8
                } else {
                    4u8
                };
                book_value.push(b.book_value);
                modified_duration.push(b.modified_duration);
                convexity.push(b.convexity);
                maturity_years.push(b.maturity_years);
                baseline_yield.push(b.baseline_yield);
                class_tag.push(tag);
            }
            offsets.push(book_value.len());
        }

        Self {
            offsets,
            book_value,
            modified_duration,
            convexity,
            maturity_years,
            baseline_yield,
            class_tag,
        }
    }

    /// Evaluates `(htm_loss, afs_loss, loan_loss, other_loss)` for bank `bank_local_idx`
    /// under parallel shock `dr` with `PricingModel` hoisted outside the bucket loop.
    #[inline]
    fn eval_parallel_losses(
        &self,
        bank_local_idx: usize,
        dr: f64,
        model: PricingModel,
    ) -> Result<(f64, f64, f64, f64)> {
        let start = self.offsets[bank_local_idx];
        let end = self.offsets[bank_local_idx + 1];
        let mut htm = NeumaierSum::new();
        let mut afs = NeumaierSum::new();
        let mut loans = NeumaierSum::new();
        let mut other = NeumaierSum::new();

        match model {
            PricingModel::ModifiedDuration => {
                for idx in start..end {
                    let tag = self.class_tag[idx];
                    let a = self.book_value[idx];
                    if tag == 0 || a == 0.0 {
                        continue;
                    }
                    let u = self.modified_duration[idx] * dr;
                    let loss = if u >= 1.0 { a } else { a * u };
                    match tag {
                        1 => htm.add(loss),
                        2 => afs.add(loss),
                        3 => loans.add(loss),
                        _ => other.add(loss),
                    }
                }
            }
            PricingModel::DurationConvexity {
                enforce_monotone_convexity: true,
            } => {
                let half_dr2 = 0.5 * dr * dr;
                for idx in start..end {
                    let tag = self.class_tag[idx];
                    let a = self.book_value[idx];
                    if tag == 0 || a == 0.0 {
                        continue;
                    }
                    let d = self.modified_duration[idx];
                    let c = self.convexity[idx];
                    let u = if c > 0.0 && dr > 0.0 && dr > d / c {
                        let dr_eff = d / c;
                        d * dr_eff - 0.5 * c * dr_eff * dr_eff
                    } else {
                        d * dr - c * half_dr2
                    };
                    let loss = if u >= 1.0 { a } else { a * u };
                    match tag {
                        1 => htm.add(loss),
                        2 => afs.add(loss),
                        3 => loans.add(loss),
                        _ => other.add(loss),
                    }
                }
            }
            PricingModel::DurationConvexity {
                enforce_monotone_convexity: false,
            } => {
                let half_dr2 = 0.5 * dr * dr;
                for idx in start..end {
                    let tag = self.class_tag[idx];
                    let a = self.book_value[idx];
                    if tag == 0 || a == 0.0 {
                        continue;
                    }
                    let d = self.modified_duration[idx];
                    let c = self.convexity[idx];
                    let u = d * dr - c * half_dr2;
                    let loss = if u >= 1.0 { a } else { a * u };
                    match tag {
                        1 => htm.add(loss),
                        2 => afs.add(loss),
                        3 => loans.add(loss),
                        _ => other.add(loss),
                    }
                }
            }
            PricingModel::ExactZeroCoupon => {
                for idx in start..end {
                    let tag = self.class_tag[idx];
                    let a = self.book_value[idx];
                    let t = self.maturity_years[idx];
                    if tag == 0 || a == 0.0 || t == 0.0 {
                        continue;
                    }
                    let y0 = self.baseline_yield[idx];
                    let denom = 1.0 + y0 + dr;
                    if denom <= 0.0 {
                        return Err(DepositbetaError::NumericalInstability {
                            context: "jmps::ExactZeroCoupon",
                            detail: format!(
                                "non-positive discount denominator 1 + y0 + dr = {denom:.3e}"
                            ),
                        });
                    }
                    let one_minus_p = -(-t * (dr / (1.0 + y0)).ln_1p()).exp_m1();
                    let loss = a * one_minus_p;
                    match tag {
                        1 => htm.add(loss),
                        2 => afs.add(loss),
                        3 => loans.add(loss),
                        _ => other.add(loss),
                    }
                }
            }
            PricingModel::ExactParCoupon => {
                for idx in start..end {
                    let tag = self.class_tag[idx];
                    let a = self.book_value[idx];
                    let t = self.maturity_years[idx];
                    if tag == 0 || a == 0.0 || t == 0.0 {
                        continue;
                    }
                    let c_rate = self.baseline_yield[idx];
                    let n = 2.0 * t;
                    let y = c_rate + dr;
                    let z = 1.0 + 0.5 * y;
                    if z <= 0.0 {
                        return Err(DepositbetaError::NumericalInstability {
                            context: "jmps::ExactParCoupon",
                            detail: format!(
                                "non-positive semiannual discount factor 1 + y/2 = {z:.3e}"
                            ),
                        });
                    }
                    let one_minus_p = if y.abs() <= 1e-10 {
                        -0.5 * n * c_rate
                    } else {
                        let neg_n_ln_z = -n * (0.5 * y).ln_1p();
                        let one_minus_z_neg_n = -neg_n_ln_z.exp_m1();
                        (dr / y) * one_minus_z_neg_n
                    };
                    let loss = a * one_minus_p;
                    match tag {
                        1 => htm.add(loss),
                        2 => afs.add(loss),
                        3 => loans.add(loss),
                        _ => other.add(loss),
                    }
                }
            }
        }

        Ok((htm.total(), afs.total(), loans.total(), other.total()))
    }

    /// Evaluates `(total_loss, d_total_loss / d_dr)` for bank `bank_local_idx` under
    /// parallel shock `dr` with `PricingModel` hoisted outside the bucket loop.
    #[inline]
    fn eval_parallel_loss_and_deriv(
        &self,
        bank_local_idx: usize,
        dr: f64,
        model: PricingModel,
    ) -> Result<(f64, f64)> {
        let start = self.offsets[bank_local_idx];
        let end = self.offsets[bank_local_idx + 1];
        let mut loss_acc = NeumaierSum::new();
        let mut deriv_acc = NeumaierSum::new();

        match model {
            PricingModel::ModifiedDuration => {
                for idx in start..end {
                    let tag = self.class_tag[idx];
                    let a = self.book_value[idx];
                    if tag == 0 || a == 0.0 {
                        continue;
                    }
                    let d = self.modified_duration[idx];
                    let u = d * dr;
                    if u >= 1.0 {
                        loss_acc.add(a);
                    } else {
                        loss_acc.add(a * u);
                        deriv_acc.add(a * d);
                    }
                }
            }
            PricingModel::DurationConvexity {
                enforce_monotone_convexity: true,
            } => {
                let half_dr2 = 0.5 * dr * dr;
                for idx in start..end {
                    let tag = self.class_tag[idx];
                    let a = self.book_value[idx];
                    if tag == 0 || a == 0.0 {
                        continue;
                    }
                    let d = self.modified_duration[idx];
                    let c = self.convexity[idx];
                    let clamped = c > 0.0 && dr > 0.0 && dr > d / c;
                    let dr_eff = if clamped { d / c } else { dr };
                    let u = if clamped {
                        d * dr_eff - 0.5 * c * dr_eff * dr_eff
                    } else {
                        d * dr - c * half_dr2
                    };
                    if u >= 1.0 {
                        loss_acc.add(a);
                    } else {
                        loss_acc.add(a * u);
                        if !clamped {
                            deriv_acc.add(a * (d - c * dr_eff));
                        }
                    }
                }
            }
            PricingModel::DurationConvexity {
                enforce_monotone_convexity: false,
            } => {
                let half_dr2 = 0.5 * dr * dr;
                for idx in start..end {
                    let tag = self.class_tag[idx];
                    let a = self.book_value[idx];
                    if tag == 0 || a == 0.0 {
                        continue;
                    }
                    let d = self.modified_duration[idx];
                    let c = self.convexity[idx];
                    let u = d * dr - c * half_dr2;
                    if u >= 1.0 {
                        loss_acc.add(a);
                    } else {
                        loss_acc.add(a * u);
                        deriv_acc.add(a * (d - c * dr));
                    }
                }
            }
            PricingModel::ExactZeroCoupon => {
                for idx in start..end {
                    let tag = self.class_tag[idx];
                    let a = self.book_value[idx];
                    let t = self.maturity_years[idx];
                    if tag == 0 || a == 0.0 || t == 0.0 {
                        continue;
                    }
                    let y0 = self.baseline_yield[idx];
                    let denom = 1.0 + y0 + dr;
                    if denom <= 0.0 {
                        return Err(DepositbetaError::NumericalInstability {
                            context: "jmps::ExactZeroCoupon",
                            detail: format!(
                                "non-positive discount denominator 1 + y0 + dr = {denom:.3e}"
                            ),
                        });
                    }
                    let x = -t * (dr / (1.0 + y0)).ln_1p();
                    let one_minus_p = -x.exp_m1();
                    let p = x.exp();
                    loss_acc.add(a * one_minus_p);
                    deriv_acc.add(a * (t / denom) * p);
                }
            }
            PricingModel::ExactParCoupon => {
                for idx in start..end {
                    let tag = self.class_tag[idx];
                    let a = self.book_value[idx];
                    let t = self.maturity_years[idx];
                    if tag == 0 || a == 0.0 || t == 0.0 {
                        continue;
                    }
                    let c_rate = self.baseline_yield[idx];
                    let n = 2.0 * t;
                    let y = c_rate + dr;
                    let z = 1.0 + 0.5 * y;
                    if z <= 0.0 {
                        return Err(DepositbetaError::NumericalInstability {
                            context: "jmps::ExactParCoupon",
                            detail: format!(
                                "non-positive semiannual discount factor 1 + y/2 = {z:.3e}"
                            ),
                        });
                    }
                    if y.abs() <= 1e-10 {
                        let one_minus_p = -0.5 * n * c_rate;
                        let dp_dy = -0.5 * n * (1.0 + 0.25 * (n + 1.0) * c_rate);
                        loss_acc.add(a * one_minus_p);
                        deriv_acc.add(-a * dp_dy);
                    } else {
                        let neg_n_ln_z = -n * (0.5 * y).ln_1p();
                        let one_minus_z_neg_n = -neg_n_ln_z.exp_m1();
                        let one_minus_p = (dr / y) * one_minus_z_neg_n;
                        let dp_dy = if y.abs() <= 1e-5 {
                            let d1 = -0.5 * n * (1.0 + 0.25 * (n + 1.0) * c_rate);
                            let d2 = 0.25 * n * (n + 1.0) * (1.0 + ((n + 2.0) / 6.0) * c_rate);
                            d1 + d2 * y
                        } else {
                            let z_neg_n = neg_n_ln_z.exp();
                            let z_neg_np1 = z_neg_n / z;
                            -(c_rate / (y * y)) * one_minus_z_neg_n
                                + 0.5 * n * z_neg_np1 * (c_rate / y - 1.0)
                        };
                        loss_acc.add(a * one_minus_p);
                        deriv_acc.add(-a * dp_dy);
                    }
                }
            }
        }
        Ok((loss_acc.total(), deriv_acc.total()))
    }
}

/// Simulates the entire banking system across a 2D grid of parallel rate shocks
/// `rate_shocks_decimal` and uninsured run fractions `run_fractions`, parallelized
/// across banks via `std::thread::scope` over contiguous flat SoA bucket arrays.
pub fn simulate_solvency_grid(
    banks: &[BankBalanceSheet],
    rate_shocks_decimal: &[f64],
    run_fractions: &[f64],
    config: &JmpsConfig,
) -> Result<SolvencyGridResult> {
    if banks.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "jmps::simulate_solvency_grid (banks)",
        });
    }
    if rate_shocks_decimal.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "jmps::simulate_solvency_grid (rate_shocks)",
        });
    }
    if run_fractions.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "jmps::simulate_solvency_grid (run_fractions)",
        });
    }
    validate_config(config)?;
    for (idx, &dr) in rate_shocks_decimal.iter().enumerate() {
        if !dr.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "rate_shocks_decimal",
                index: idx,
            });
        }
    }
    for (idx, &s) in run_fractions.iter().enumerate() {
        if !s.is_finite() || !(0.0..=1.0).contains(&s) {
            return Err(DepositbetaError::InvalidParameter {
                name: "run_fractions",
                message: format!("run_fraction at index {idx} must be in [0, 1], got {s}"),
            });
        }
    }
    for bank in banks {
        validate_bank(bank)?;
    }

    let n_banks = banks.len();
    let m_r = rate_shocks_decimal.len();
    let m_s = run_fractions.len();
    let n_cells = m_r * m_s;

    let avail = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    let n_threads = if config.num_threads == 0 {
        avail.min(n_banks).max(1)
    } else {
        config.num_threads.min(n_banks).max(1)
    };

    let phi = config.fire_sale_haircut;
    let fire_ratio = if phi > 0.0 { phi / (1.0 - phi) } else { 0.0 };
    let pricing_model = config.pricing_model;
    let fo = config.franchise_offset;
    let has_franchise = fo.weight > 0.0 && fo.effective_horizon > 0.0;

    type ShardGrid = (Vec<ShockMtmAccumulator>, Vec<RunCellAccumulator>);

    let run_shard = |shard: &[BankBalanceSheet]| -> Result<ShardGrid> {
        let flat = FlatBankBuckets::from_banks(shard);
        let mut shock_accs = vec![ShockMtmAccumulator::default(); m_r];
        let mut run_accs = vec![RunCellAccumulator::default(); n_cells];

        for (b_local, bank) in shard.iter().enumerate() {
            let start = flat.offsets[b_local];
            let end = flat.offsets[b_local + 1];
            let mut assets_acc = NeumaierSum::new();
            assets_acc.add(bank.cash_and_reserves);
            for &bv in &flat.book_value[start..end] {
                assets_acc.add(bv);
            }
            let book_assets = assets_acc.total();
            let senior_w = if config.senior_secured_wholesale {
                bank.secured_wholesale
            } else {
                0.0
            };
            let total_dep = bank.insured_deposits + bank.uninsured_deposits;
            let df_slope = if has_franchise {
                let beta_i = bank.deposit_beta.unwrap_or(fo.default_deposit_beta);
                (fo.weight * (1.0 - beta_i) * fo.effective_horizon).max(0.0)
            } else {
                0.0
            };

            for (r_idx, &dr) in rate_shocks_decimal.iter().enumerate() {
                let (htm_loss, afs_loss, loan_loss, other_loss) =
                    flat.eval_parallel_losses(b_local, dr, pricing_model)?;
                let total_mtm_loss = htm_loss + afs_loss + loan_loss + other_loss;
                let unrecognized_cet1_loss = match bank.aoci_regime {
                    AociRegime::OptOut => total_mtm_loss,
                    AociRegime::IncludedInCapital => htm_loss + loan_loss + other_loss,
                };
                let mtm_assets = (book_assets - total_mtm_loss).max(0.0);
                let mtm_equity = bank.book_equity - total_mtm_loss;
                let f_df = if df_slope > 0.0 && dr > 0.0 {
                    df_slope * dr
                } else {
                    0.0
                };
                let mtm_insolvent = (mtm_equity + f_df * total_dep) < 0.0;

                // Update run-invariant MTM totals ONCE per (bank, rate_shock).
                let sacc = &mut shock_accs[r_idx];
                sacc.total_book_assets.add(book_assets);
                sacc.total_mtm_loss.add(total_mtm_loss);
                sacc.total_htm_loss.add(htm_loss);
                sacc.total_afs_loss.add(afs_loss);
                sacc.total_loan_loss.add(loan_loss);
                sacc.total_unrecognized_loss.add(unrecognized_cet1_loss);
                if mtm_insolvent {
                    sacc.n_mtm_insolvent += 1;
                    sacc.mtm_insolvent_assets.add(book_assets);
                }
                sacc.total_mtm_equity.add(mtm_equity);
                sacc.total_mtm_assets.add(mtm_assets);

                let base_avail = mtm_assets - senior_w;
                let row_off = r_idx * m_s;
                for (s_idx, &s) in run_fractions.iter().enumerate() {
                    let withdraw = s * bank.uninsured_deposits;
                    let cash_shortfall = (withdraw - bank.cash_and_reserves).max(0.0);
                    let fire_sale_loss = fire_ratio * cash_shortfall;
                    let staying_deposits = total_dep - withdraw;
                    let remaining_assets_for_insured =
                        base_avail + f_df * staying_deposits - withdraw - fire_sale_loss;
                    if remaining_assets_for_insured < bank.insured_deposits {
                        let cell = &mut run_accs[row_off + s_idx];
                        cell.n_run_insolvent += 1;
                        cell.run_insolvent_assets.add(book_assets);
                        cell.uninsured_at_insolvent.add(bank.uninsured_deposits);
                        cell.total_insured_shortfall
                            .add(bank.insured_deposits - remaining_assets_for_insured);
                    }
                }
            }
        }
        Ok((shock_accs, run_accs))
    };

    let (merged_shocks, merged_runs) = if n_threads <= 1 {
        run_shard(banks)?
    } else {
        let chunk_size = n_banks.div_ceil(n_threads);
        let mut shard_results: Vec<Option<Result<ShardGrid>>> =
            (0..n_threads).map(|_| None).collect();
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for (t_idx, slot) in shard_results.iter_mut().enumerate() {
                let start = t_idx * chunk_size;
                if start >= n_banks {
                    break;
                }
                let end = (start + chunk_size).min(n_banks);
                let slice = &banks[start..end];
                handles.push(scope.spawn(move || {
                    *slot = Some(run_shard(slice));
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });

        let mut total_shocks = vec![ShockMtmAccumulator::default(); m_r];
        let mut total_runs = vec![RunCellAccumulator::default(); n_cells];
        for slot in shard_results.into_iter().flatten() {
            let (p_shocks, p_runs) = slot?;
            for (dst, src) in total_shocks.iter_mut().zip(p_shocks.iter()) {
                dst.merge_from(src);
            }
            for (dst, src) in total_runs.iter_mut().zip(p_runs.iter()) {
                dst.merge_from(src);
            }
        }
        (total_shocks, total_runs)
    };

    let mut cells = Vec::with_capacity(n_cells);
    for (r_idx, &dr) in rate_shocks_decimal.iter().enumerate() {
        let sacc = &merged_shocks[r_idx];
        let total_book_assets = sacc.total_book_assets.total();
        let mtm_insolvent_asset_share = if total_book_assets > 0.0 {
            sacc.mtm_insolvent_assets.total() / total_book_assets
        } else {
            0.0
        };
        let tot_mtm_assets = sacc.total_mtm_assets.total();
        let system_mtm_equity_ratio = if tot_mtm_assets > 0.0 {
            sacc.total_mtm_equity.total() / tot_mtm_assets
        } else {
            0.0
        };
        let total_mtm_loss = sacc.total_mtm_loss.total();
        let total_htm_loss = sacc.total_htm_loss.total();
        let total_afs_loss = sacc.total_afs_loss.total();
        let total_loan_loss = sacc.total_loan_loss.total();
        let total_unrecognized_loss = sacc.total_unrecognized_loss.total();
        let n_mtm_insolvent = sacc.n_mtm_insolvent;

        for (s_idx, &s) in run_fractions.iter().enumerate() {
            let racc = &merged_runs[r_idx * m_s + s_idx];
            let run_insolvent_asset_share = if total_book_assets > 0.0 {
                racc.run_insolvent_assets.total() / total_book_assets
            } else {
                0.0
            };

            cells.push(GridCellSummary {
                rate_shock_decimal: dr,
                rate_shock_bps: dr * 10_000.0,
                run_fraction: s,
                n_banks,
                total_book_assets,
                total_mtm_loss,
                total_htm_loss,
                total_afs_loss,
                total_loan_loss,
                total_unrecognized_loss,
                n_mtm_insolvent,
                mtm_insolvent_asset_share,
                n_run_insolvent: racc.n_run_insolvent,
                run_insolvent_asset_share,
                total_insured_shortfall: racc.total_insured_shortfall.total(),
                uninsured_deposits_at_insolvent_banks: racc.uninsured_at_insolvent.total(),
                system_mtm_equity_ratio,
            });
        }
    }

    Ok(SolvencyGridResult {
        rate_shocks: rate_shocks_decimal.to_vec(),
        run_fractions: run_fractions.to_vec(),
        cells,
    })
}
