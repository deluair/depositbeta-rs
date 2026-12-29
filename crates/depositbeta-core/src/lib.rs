//! `depositbeta-core`: Pure Base Rust econometric and banking fragility engine.
//!
//! Implements two flagship empirical banking frameworks with **zero external dependencies**
//! and strict IEEE-754 `f64` numerical stability:
//!
//! 1. **Drechsler, Savov & Schnabl (2017, QJE; 2021, JF)** deposit-channel pass-through
//!    estimator ([`dss`], [`twfe`], [`cluster`], [`hhi`]):
//!    - High-dimensional bank + quarter two-way fixed effects via alternating projections
//!      and Symmetric Kaczmarz Conjugate Gradient (`std::thread::scope` column parallelism),
//!    - Iterative singleton pruning and exact bipartite connected-component DOF rank,
//!    - Asymmetric rate-hike vs rate-cut betas with distributed lags and Wald symmetry tests,
//!    - Branch/county and deposit-weighted bank HHI market-power interactions,
//!    - Cameron–Gelbach–Miller (2011) / Thompson (2011) bank + quarter two-way cluster
//!      standard errors with exact `reghdfe` and `fixest` small-sample corrections and
//!      parallel Wild Cluster Bootstrap.
//!
//! 2. **Jiang, Matvos, Piskorski & Seru (2023, NBER/JF)** balance-sheet mark-to-market
//!    valuation and uninsured-deposit run solvency simulator ([`jmps`]):
//!    - HTM, AFS, and loan bucket repricing via modified duration, duration + convexity,
//!      exact zero-coupon, and exact par-coupon bond models across parallel and non-parallel
//!      rate-shock grids,
//!    - Category I/II vs AOCI opt-out regulatory capital treatment,
//!    - Insured Deposit Coverage Ratio (IDCR), FDIC DIF shortfall, fire-sale liquidation
//!      haircuts, optional DSS deposit franchise value offset, exact closed-form critical run
//!      fractions $s_i^*(\Delta r)$, and Brent–Newton critical rate shocks $\Delta r_i^*(s)$.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod cluster;
pub mod dss;
pub mod error;
pub mod hhi;
pub mod io;
pub mod jmps;
pub mod linalg;
pub mod rng;
pub mod synth;
pub mod twfe;

pub use cluster::{
    ClusterAdjustment, ClusterVcovConfig, ClusterVcovResult, DofAdjustment, VcovType,
    WaldTestResult, WildBootstrapConfig, WildBootstrapResult, WildBootstrapWeights,
};
pub use dss::{
    BankExpenseBeta, CoeffEstimate, DepositPanel, DepositPanelObs, DssConfig, DssEstimationResult,
    DssModelSpec, PassThroughAtHhi,
};
pub use error::{DepositbetaError, Result};
pub use hhi::{BankHhi, BranchDepositRecord, HhiScale, MarketHhi};
pub use io::{CallReportRow, CsvTable, JsonValue, SodMarketRow};
pub use jmps::{
    compute_system_solvency_thresholds, AociRegime, AssetBucket, AssetClass, BankBalanceSheet,
    BankMtmResult, BankRunSolvencyResult, BankSolvencyThresholds, FranchiseOffsetConfig,
    GridCellSummary, JmpsConfig, PricingModel, RateShock, SolvencyGridResult,
};
pub use linalg::{Matrix, NeumaierSum, QrOlsSolution, QrWorkspace, SymmetricEigen, WelfordStats};
pub use rng::Rng;
pub use synth::{SyntheticDssDgp, SyntheticJmpsConfig};
pub use twfe::{
    DemeanedSystem, FixedEffectMode, PanelIndex, ProjectionAlgorithm, ProjectionDiagnostics,
    RecoveredFixedEffects, TwfeConfig,
};
