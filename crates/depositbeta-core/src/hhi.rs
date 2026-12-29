//! Deposit market concentration (Herfindahl–Hirschman Index) computation from
//! branch-level and county-level FDIC Summary of Deposits (SOD) records.
//!
//! Implements the county-level HHI and deposit-weighted bank-level HHI exposure
//! definitions from Drechsler, Savov & Schnabl (2017, QJE, Section II).

use std::collections::HashMap;

use crate::error::{DepositbetaError, Result};
use crate::io::SodMarketRow;
use crate::linalg::NeumaierSum;

/// Scale convention for Herfindahl–Hirschman Index values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HhiScale {
    /// Unit-normalized scale in `(0, 1]` (DSS 2017 regression convention).
    Unit,
    /// DOJ/FTC basis-point scale in `(0, 10_000]` (raw FDIC SOD convention).
    Doj10000,
}

/// Branch-level deposit record for computing exact county and bank HHI.
#[derive(Debug, Clone)]
pub struct BranchDepositRecord {
    /// Bank identifier (e.g., RSSD ID).
    pub bank_id: u64,
    /// Geographic market identifier (e.g., 5-digit county FIPS code).
    pub market_id: String,
    /// Survey year (June 30 SOD reporting year).
    pub year: u32,
    /// Branch-level deposits (in thousands USD or consistent positive currency unit).
    pub deposits: f64,
}

/// Computed HHI concentration summary for a single `(market_id, year)` cell.
#[derive(Debug, Clone)]
pub struct MarketHhi {
    /// Geographic market identifier (county FIPS or MSA code).
    pub market_id: String,
    /// Reporting year.
    pub year: u32,
    /// Number of distinct depository institutions with positive deposits in the market.
    pub n_institutions: usize,
    /// Total deposits across all institutions in the market.
    pub total_deposits: f64,
    /// Normalized HHI in `(0, 1]`.
    pub hhi_unit: f64,
    /// DOJ/FTC-scaled HHI in `(0, 10_000]`.
    pub hhi_doj: f64,
}

/// Computed deposit-weighted bank-level HHI exposure for a single `(bank_id, year)` cell.
#[derive(Debug, Clone)]
pub struct BankHhi {
    /// Bank identifier (RSSD ID).
    pub bank_id: u64,
    /// Reporting year.
    pub year: u32,
    /// Number of distinct county/geographic markets where the bank holds deposits.
    pub n_markets: usize,
    /// Total bank deposits summed across markets.
    pub total_deposits: f64,
    /// Deposit-weighted average county HHI in `(0, 1]`: $\sum_c \omega_{i,c,t} \text{CountyHHI}_{c,t}$.
    pub bank_hhi_unit: f64,
    /// Deposit-weighted average county HHI on the DOJ `(0, 10_000]` scale.
    pub bank_hhi_doj: f64,
}

/// Converts an HHI value from DOJ `[0, 10_000]` scale to normalized `[0, 1]` scale.
#[inline]
pub fn doj_to_unit(hhi_doj: f64) -> Result<f64> {
    if !hhi_doj.is_finite() || !(0.0..=10_000.0).contains(&hhi_doj) {
        return Err(DepositbetaError::InvalidParameter {
            name: "hhi_doj",
            message: format!("expected finite HHI in [0, 10000], got {hhi_doj}"),
        });
    }
    Ok(hhi_doj / 10_000.0)
}

/// Converts an HHI value from normalized `[0, 1]` scale to DOJ `[0, 10_000]` scale.
#[inline]
pub fn unit_to_doj(hhi_unit: f64) -> Result<f64> {
    if !hhi_unit.is_finite() || !(0.0..=1.0).contains(&hhi_unit) {
        return Err(DepositbetaError::InvalidParameter {
            name: "hhi_unit",
            message: format!("expected finite HHI in [0, 1], got {hhi_unit}"),
        });
    }
    Ok(hhi_unit * 10_000.0)
}

fn validate_branch_records(records: &[BranchDepositRecord], context: &'static str) -> Result<()> {
    if records.is_empty() {
        return Err(DepositbetaError::EmptyInput { context });
    }
    for (idx, rec) in records.iter().enumerate() {
        if !rec.deposits.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "BranchDepositRecord::deposits",
                index: idx,
            });
        }
        if rec.deposits < 0.0 {
            return Err(DepositbetaError::InvalidParameter {
                name: "deposits",
                message: format!("negative branch deposits {} at index {idx}", rec.deposits),
            });
        }
        if rec.market_id.trim().is_empty() {
            return Err(DepositbetaError::InvalidParameter {
                name: "market_id",
                message: format!("empty market_id at index {idx}"),
            });
        }
    }
    Ok(())
}

/// Computes county/market HHI for every `(market_id, year)` pair from branch deposit records.
///
/// Multiple branches belonging to the same `(bank_id, market_id, year)` are aggregated
/// before squaring market shares, matching FDIC SOD and DSS (2017, QJE).
/// Results are returned sorted deterministically by `(year, market_id)`.
pub fn compute_market_hhi(records: &[BranchDepositRecord]) -> Result<Vec<MarketHhi>> {
    validate_branch_records(records, "hhi::compute_market_hhi")?;

    // Aggregate deposits per (year, market_id) -> bank_id -> NeumaierSum without cloning market Strings.
    let mut market_banks: HashMap<(u32, &str), HashMap<u64, NeumaierSum>> = HashMap::new();
    for rec in records {
        if rec.deposits == 0.0 {
            continue;
        }
        market_banks
            .entry((rec.year, rec.market_id.as_str()))
            .or_default()
            .entry(rec.bank_id)
            .or_default()
            .add(rec.deposits);
    }

    let mut out = Vec::with_capacity(market_banks.len());
    let mut positive_banks = Vec::new();
    for ((year, market_id), banks) in market_banks {
        let mut total_acc = NeumaierSum::new();
        positive_banks.clear();
        for (_, dep_sum) in banks {
            let d = dep_sum.total();
            if d > 0.0 {
                total_acc.add(d);
                positive_banks.push(d);
            }
        }
        let total_deposits = total_acc.total();
        if total_deposits <= 0.0 {
            continue;
        }

        let inv_total = 1.0 / total_deposits;
        let mut hhi_acc = NeumaierSum::new();
        for &d in &positive_banks {
            let share = d * inv_total;
            hhi_acc.add(share * share);
        }
        let hhi_unit = hhi_acc.total().clamp(0.0, 1.0);
        out.push(MarketHhi {
            market_id: market_id.to_string(),
            year,
            n_institutions: positive_banks.len(),
            total_deposits,
            hhi_unit,
            hhi_doj: hhi_unit * 10_000.0,
        });
    }

    out.sort_by(|a, b| {
        a.year
            .cmp(&b.year)
            .then_with(|| a.market_id.cmp(&b.market_id))
    });
    Ok(out)
}

/// Computes deposit-weighted bank-level HHI exposure (DSS 2017 Eq. 2) for every
/// `(bank_id, year)` pair from branch deposit records.
///
/// Results are returned sorted deterministically by `(year, bank_id)`.
pub fn compute_bank_hhi(records: &[BranchDepositRecord]) -> Result<Vec<BankHhi>> {
    validate_branch_records(records, "hhi::compute_bank_hhi")?;

    let market_hhis = compute_market_hhi(records)?;
    let mut market_hhi_map: HashMap<(u32, &str), f64> = HashMap::with_capacity(market_hhis.len());
    for mh in &market_hhis {
        market_hhi_map.insert((mh.year, mh.market_id.as_str()), mh.hhi_unit);
    }

    // Aggregate bank deposits per (year, bank_id) -> market_id -> NeumaierSum.
    let mut bank_markets: HashMap<(u32, u64), HashMap<&str, NeumaierSum>> = HashMap::new();
    for rec in records {
        if rec.deposits == 0.0 {
            continue;
        }
        bank_markets
            .entry((rec.year, rec.bank_id))
            .or_default()
            .entry(rec.market_id.as_str())
            .or_default()
            .add(rec.deposits);
    }

    let mut out = Vec::with_capacity(bank_markets.len());
    for ((year, bank_id), markets) in bank_markets {
        let mut total_acc = NeumaierSum::new();
        let mut weighted_hhi_acc = NeumaierSum::new();
        let mut n_markets = 0usize;

        for (market_id, dep_sum) in markets {
            let d = dep_sum.total();
            if d > 0.0 {
                if let Some(&m_hhi) = market_hhi_map.get(&(year, market_id)) {
                    total_acc.add(d);
                    weighted_hhi_acc.add(d * m_hhi);
                    n_markets += 1;
                }
            }
        }
        let total_deposits = total_acc.total();
        if total_deposits <= 0.0 || n_markets == 0 {
            continue;
        }
        let bank_hhi_unit = (weighted_hhi_acc.total() / total_deposits).clamp(0.0, 1.0);
        out.push(BankHhi {
            bank_id,
            year,
            n_markets,
            total_deposits,
            bank_hhi_unit,
            bank_hhi_doj: bank_hhi_unit * 10_000.0,
        });
    }

    out.sort_by(|a, b| a.year.cmp(&b.year).then_with(|| a.bank_id.cmp(&b.bank_id)));
    Ok(out)
}

/// Computes deposit-weighted state-level HHI proxies from county-level FDIC SOD rows,
/// keyed by `(state, year)` and returned in the requested [`HhiScale`].
///
/// Uses rows with `geo_level == "county"` and positive market deposits. If a `(state, year)`
/// has no county rows but does have a `"state"` row, falls back to the state-level row.
pub fn compute_state_hhi_from_sod(
    rows: &[SodMarketRow],
    scale: HhiScale,
) -> Result<HashMap<(String, u32), f64>> {
    if rows.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "hhi::compute_state_hhi_from_sod",
        });
    }

    let mut county_acc: HashMap<(String, u32), (NeumaierSum, NeumaierSum)> = HashMap::new();
    let mut state_fallback: HashMap<(String, u32), f64> = HashMap::new();

    for (idx, row) in rows.iter().enumerate() {
        if !row.total_deposits_thousands_usd.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "SodMarketRow::total_deposits_thousands_usd",
                index: idx,
            });
        }
        if row.total_deposits_thousands_usd < 0.0 {
            return Err(DepositbetaError::InvalidParameter {
                name: "total_deposits_thousands_usd",
                message: format!(
                    "negative SOD deposits {} at index {idx}",
                    row.total_deposits_thousands_usd
                ),
            });
        }
        if !row.hhi_doj.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "SodMarketRow::hhi_doj",
                index: idx,
            });
        }
        let hhi_unit = doj_to_unit(row.hhi_doj)?;
        let key = (row.state.clone(), row.year);
        if row.geo_level.eq_ignore_ascii_case("county") {
            if row.total_deposits_thousands_usd > 0.0 {
                let entry = county_acc
                    .entry(key)
                    .or_insert_with(|| (NeumaierSum::new(), NeumaierSum::new()));
                entry.0.add(row.total_deposits_thousands_usd * hhi_unit);
                entry.1.add(row.total_deposits_thousands_usd);
            }
        } else if row.geo_level.eq_ignore_ascii_case("state")
            && row.total_deposits_thousands_usd > 0.0
        {
            state_fallback.insert(key, hhi_unit);
        }
    }

    let mut out = HashMap::with_capacity(county_acc.len().max(state_fallback.len()));
    for (key, (num, den)) in county_acc {
        let total_dep = den.total();
        if total_dep > 0.0 {
            let hhi_unit = (num.total() / total_dep).clamp(0.0, 1.0);
            let value = match scale {
                HhiScale::Unit => hhi_unit,
                HhiScale::Doj10000 => hhi_unit * 10_000.0,
            };
            out.insert(key, value);
        }
    }

    for (key, hhi_unit) in state_fallback {
        out.entry(key).or_insert_with(|| match scale {
            HhiScale::Unit => hhi_unit,
            HhiScale::Doj10000 => hhi_unit * 10_000.0,
        });
    }

    Ok(out)
}
