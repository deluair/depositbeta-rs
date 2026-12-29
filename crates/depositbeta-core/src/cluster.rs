//! Two-way cluster-robust covariance estimation (Cameron, Gelbach & Miller 2011;
//! Thompson 2011), exact finite-sample degrees-of-freedom adjustments matching
//! `reghdfe` and `fixest`, Wald linear hypothesis tests, and parallel Wild Cluster Bootstrap.

use std::collections::HashMap;
use std::thread;

use crate::error::{DepositbetaError, Result};
use crate::linalg::{
    axpy_unrolled4, chi_square_upper_pvalue, dot_unrolled4, f_distribution_upper_pvalue,
    invert_spd, norm_sq_unrolled4, symmetric_eigen_jacobi, weighted_dot_unrolled4,
    weighted_norm_sq_unrolled4, Matrix, NeumaierSum,
};
use crate::rng::Rng;
use crate::twfe::{FixedEffectMode, PanelIndex, ProjectionWorkspace, TwfeConfig};

/// Variance–covariance estimator type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VcovType {
    /// Classical homoskedastic OLS covariance $\hat{\sigma}^2 B$.
    Homoskedastic,
    /// Eicker–Huber–White heteroskedasticity-robust (HC1) covariance.
    Hc1,
    /// One-way cluster-robust covariance clustered by bank $i$.
    ClusterBank,
    /// One-way cluster-robust covariance clustered by quarter/time $t$.
    ClusterTime,
    /// Two-way cluster-robust covariance clustered by bank $i$ and quarter $t$:
    /// $\widehat{V}_{\text{TW}} = \widehat{V}_I + \widehat{V}_T - \widehat{V}_{I \cap T}$.
    TwoWayBankAndTime,
}

/// Residual degrees-of-freedom denominator convention for $q_{\text{dof}} = \frac{N - 1}{N - K_{\text{eff}}}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DofAdjustment {
    /// Exclude fixed effects nested inside a cluster dimension (`reghdfe` and `fixest` default `fixef.K = "nested"`).
    Nested,
    /// Penalize all absorbed fixed effects: $K_{\text{eff}} = K + K_{\text{FE}}$ (`fixest` `fixef.K = "full"`).
    Full,
    /// Asymptotic ($q_{\text{dof}} = 1$).
    None,
}

/// Cluster-count small-sample multiplier convention $(c_I, c_T, c_{I \cap T})$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterAdjustment {
    /// Per-dimension multiplier $G_d / (G_d - 1)$ for each term (`reghdfe` default; `fixest` `cluster.df = "conventional"`).
    Conventional,
    /// Shared minimum-cluster multiplier $G_{\min} / (G_{\min} - 1)$ across all terms (`fixest` default `cluster.df = "min"`).
    MinCluster,
    /// Asymptotic ($c_I = c_T = c_{I \cap T} = 1$).
    None,
}

/// Complete finite-sample adjustment and PSD correction specification for cluster VCOV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterVcovConfig {
    /// Covariance estimator structure.
    pub vcov_type: VcovType,
    /// Residual DOF correction factor $q_{\text{dof}}$.
    pub dof_adjustment: DofAdjustment,
    /// Cluster-count small-sample scaling $(c_I, c_T, c_{I \cap T})$.
    pub cluster_adjustment: ClusterAdjustment,
    /// Apply Cameron–Gelbach–Miller PSD spectral truncation when $\lambda_{\min}(\widehat{V}_{\text{TW}}) < 0$.
    pub psd_correction: bool,
}

impl ClusterVcovConfig {
    /// Exact Stata `reghdfe` two-way cluster convention (`vce(cluster bank quarter)`).
    pub const fn stata_reghdfe() -> Self {
        Self {
            vcov_type: VcovType::TwoWayBankAndTime,
            dof_adjustment: DofAdjustment::Nested,
            cluster_adjustment: ClusterAdjustment::Conventional,
            psd_correction: true,
        }
    }

    /// Exact R `fixest` default two-way cluster convention (`vcov = ~bank + quarter`).
    pub const fn fixest_default() -> Self {
        Self {
            vcov_type: VcovType::TwoWayBankAndTime,
            dof_adjustment: DofAdjustment::Nested,
            cluster_adjustment: ClusterAdjustment::MinCluster,
            psd_correction: true,
        }
    }

    /// Asymptotic Cameron–Gelbach–Miller two-way covariance without finite-sample multipliers.
    pub const fn asymptotic_twoway() -> Self {
        Self {
            vcov_type: VcovType::TwoWayBankAndTime,
            dof_adjustment: DofAdjustment::None,
            cluster_adjustment: ClusterAdjustment::None,
            psd_correction: true,
        }
    }
}

impl Default for ClusterVcovConfig {
    fn default() -> Self {
        Self::stata_reghdfe()
    }
}

/// Output of cluster-robust variance–covariance estimation.
#[derive(Debug, Clone)]
pub struct ClusterVcovResult {
    /// Final $K \times K$ variance–covariance matrix (post-PSD projection if applied).
    pub vcov: Matrix,
    /// Standard errors $\sqrt{\widehat{V}_{jj}}$ for each parameter $j \in 0..K$.
    pub std_errors: Vec<f64>,
    /// Number of distinct bank clusters $G_I$.
    pub n_bank_clusters: usize,
    /// Number of distinct quarter clusters $G_T$.
    pub n_time_clusters: usize,
    /// Number of distinct bank–quarter intersection clusters $G_{I \cap T}$.
    pub n_intersection_clusters: usize,
    /// Student-$t$ / $F$ denominator degrees of freedom $\nu$ used for inference.
    pub inference_df: f64,
    /// Residual small-sample scaling factor $q_{\text{dof}}$ applied.
    pub dof_multiplier: f64,
    /// Minimum eigenvalue of raw $\widehat{V}_{\text{TW}}$ before optional PSD projection.
    pub min_eigenvalue_raw: f64,
    /// `true` if any negative eigenvalue was clamped to zero during PSD projection.
    pub psd_projected: bool,
}

/// Output of a linear Wald hypothesis test $H_0: R \beta = q$.
#[derive(Debug, Clone)]
pub struct WaldTestResult {
    /// Human-readable hypothesis label (e.g., `"H0: sum(beta_hike) = sum(beta_cut)"`).
    pub label: String,
    /// Number of independent linear restrictions $m$.
    pub num_restrictions: usize,
    /// Denominator degrees of freedom $\nu$.
    pub denom_df: f64,
    /// Scalar linear contrast $R \hat{\beta} - q$ when $m = 1$ (else `None`).
    pub contrast_value: Option<f64>,
    /// Standard error of scalar contrast $\sqrt{R \widehat{V} R^\top}$ when $m = 1$ (else `None`).
    pub contrast_se: Option<f64>,
    /// Chi-square Wald statistic $W = (R\hat{\beta} - q)^\top (R \widehat{V} R^\top)^{-1} (R\hat{\beta} - q)$.
    pub wald_chi2: f64,
    /// $F$-statistic $F = W / m$.
    pub f_stat: f64,
    /// Exact $F_{m, \nu}$ $p$-value.
    pub p_value_f: f64,
    /// Asymptotic $\chi^2_m$ $p$-value.
    pub p_value_chi2: f64,
}

/// Wild cluster bootstrap weight distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WildBootstrapWeights {
    /// Rademacher weights $\{-1, +1\}$ with probability $1/2$ each.
    Rademacher,
    /// Webb (2023) 6-point distribution recommended when $G < 12$.
    Webb6,
}

/// Configuration for restricted Wild Cluster Bootstrap inference.
#[derive(Debug, Clone, Copy)]
pub struct WildBootstrapConfig {
    /// Number of bootstrap replications $B_{\text{boot}}$ (e.g., `999`).
    pub n_boot: usize,
    /// Weight distribution along the smaller cluster dimension.
    pub weight_dist: WildBootstrapWeights,
    /// Deterministic 64-bit PRNG seed.
    pub seed: u64,
    /// Number of worker threads (`0` = auto).
    pub num_threads: usize,
}

impl Default for WildBootstrapConfig {
    fn default() -> Self {
        Self {
            n_boot: 999,
            weight_dist: WildBootstrapWeights::Rademacher,
            seed: 2026_0310,
            num_threads: 0,
        }
    }
}

/// Output of restricted Wild Cluster Bootstrap hypothesis testing.
#[derive(Debug, Clone)]
pub struct WildBootstrapResult {
    /// Observed test statistic on the sample ($|t_{\text{obs}}|$ or $W_{\text{obs}}$).
    pub observed_stat: f64,
    /// Equal-tail bootstrap $p$-value $(1 + \#\{S^{*(b)} \ge S_{\text{obs}}\}) / (B + 1)$.
    pub p_value: f64,
    /// Number of bootstrap replications completed.
    pub n_boot: usize,
    /// Cluster dimension bootstrapped (`"time"` or `"bank"`).
    pub bootstrapped_dimension: &'static str,
}

const OBS_MEAT_BLOCK: usize = 1024;

/// Reusable scratch buffers for zero-allocation cluster and HC1 meat matrix computation
/// and bootstrap covariance/Wald evaluation.
#[derive(Default)]
struct ClusterMeatWorkspace {
    scores: Vec<NeumaierSum>,
    scores_2: Vec<NeumaierSum>,
    it_accs: Vec<NeumaierSum>,
    u_col: Vec<f64>,
    s_block: Vec<f64>,
    rhs_t_buf: Vec<f64>,
    bm_buf: Option<Matrix>,
    vcov_buf: Option<Matrix>,
    vc_buf: Vec<f64>,
    wald_r_beta: Vec<f64>,
    wald_diff: Vec<f64>,
    wald_rv: Option<Matrix>,
    wald_rvr: Option<Matrix>,
}

/// Accumulates a symmetric $K \times K$ outer-product meat matrix $\sum_g u_g u_g^\top$
/// from cluster-summed score vectors using Neumaier compensated summation and
/// column-major 4x-unrolled inner products.
fn meat_from_cluster_scores_ws(
    cluster_ids: &[usize],
    n_clusters: usize,
    x_data: &[f64],
    residuals: &[f64],
    weights: Option<&[f64]>,
    k: usize,
    ws: &mut ClusterMeatWorkspace,
) -> Matrix {
    let n = residuals.len();
    let total = n_clusters * k;
    ws.scores.resize(total, NeumaierSum::new());
    ws.scores.fill(NeumaierSum::new());

    match weights {
        Some(w) => {
            for i in 0..n {
                let g_off = cluster_ids[i] * k;
                let row_off = i * k;
                let we = w[i] * residuals[i];
                for j in 0..k {
                    ws.scores[g_off + j].add(we * x_data[row_off + j]);
                }
            }
        }
        None => {
            for (i, &e) in residuals.iter().enumerate() {
                let g_off = cluster_ids[i] * k;
                let row_off = i * k;
                for j in 0..k {
                    ws.scores[g_off + j].add(e * x_data[row_off + j]);
                }
            }
        }
    }

    // Transpose cluster scores into column-major [j * n_clusters + g] for 4x SIMD dot products.
    ws.u_col.resize(total, 0.0);
    for g in 0..n_clusters {
        let g_off = g * k;
        for j in 0..k {
            ws.u_col[j * n_clusters + g] = ws.scores[g_off + j].total();
        }
    }

    let mut meat = Matrix::zeros(k, k);
    let m_slice = meat.as_mut_slice();
    for a in 0..k {
        let col_a = &ws.u_col[a * n_clusters..(a + 1) * n_clusters];
        for b in a..k {
            let col_b = &ws.u_col[b * n_clusters..(b + 1) * n_clusters];
            let val = dot_unrolled4(col_a, col_b);
            m_slice[a * k + b] = val;
            m_slice[b * k + a] = val;
        }
    }
    meat
}

/// Computes observation-level outer-product meat $\sum_n s_n s_n^\top$ (for HC1 or 1-obs-per-cell
/// intersections) in single-pass L1-resident blocks of 1,024 rows with 4x-unrolled SIMD dot products.
fn meat_observation_level_ws(
    x_data: &[f64],
    residuals: &[f64],
    weights: Option<&[f64]>,
    k: usize,
    ws: &mut ClusterMeatWorkspace,
) -> Matrix {
    let n = residuals.len();
    ws.s_block.resize(k * OBS_MEAT_BLOCK, 0.0);
    ws.it_accs.resize(k * k, NeumaierSum::new());
    ws.it_accs.fill(NeumaierSum::new());

    let mut start = 0usize;
    while start < n {
        let blk_len = (n - start).min(OBS_MEAT_BLOCK);
        match weights {
            Some(w) => {
                for local_i in 0..blk_len {
                    let i = start + local_i;
                    let we = w[i] * residuals[i];
                    let row_off = i * k;
                    for j in 0..k {
                        ws.s_block[j * blk_len + local_i] = we * x_data[row_off + j];
                    }
                }
            }
            None => {
                for local_i in 0..blk_len {
                    let i = start + local_i;
                    let e = residuals[i];
                    let row_off = i * k;
                    for j in 0..k {
                        ws.s_block[j * blk_len + local_i] = e * x_data[row_off + j];
                    }
                }
            }
        }

        for a in 0..k {
            let sa = &ws.s_block[a * blk_len..(a + 1) * blk_len];
            for b in a..k {
                let sb = &ws.s_block[b * blk_len..(b + 1) * blk_len];
                ws.it_accs[a * k + b].add(dot_unrolled4(sa, sb));
            }
        }
        start += blk_len;
    }

    let mut meat = Matrix::zeros(k, k);
    let m_slice = meat.as_mut_slice();
    for a in 0..k {
        for b in a..k {
            let val = ws.it_accs[a * k + b].total();
            m_slice[a * k + b] = val;
            m_slice[b * k + a] = val;
        }
    }
    meat
}

/// Fused single-pass two-way cluster meat computation $c_I \Omega_I + c_T \Omega_T - c_{I\cap T} \Omega_{I\cap T}$
/// when `(bank, time)` cells are 1-to-1 with observations ($G_{I\cap T} = N$).
///
/// Cuts memory traffic over `x_data` and `residuals` by 3x while preserving exact IEEE-754 summation order.
#[allow(clippy::too_many_arguments)]
fn meat_twoway_fused_one_to_one_ws(
    bank_idx: &[usize],
    g_i: usize,
    time_idx: &[usize],
    g_t: usize,
    x_data: &[f64],
    residuals: &[f64],
    weights: Option<&[f64]>,
    k: usize,
    coeffs: (f64, f64, f64),
    ws: &mut ClusterMeatWorkspace,
) -> Matrix {
    let n = residuals.len();
    let (c_i, c_t, c_it) = coeffs;

    ws.scores.resize(g_i * k, NeumaierSum::new());
    ws.scores.fill(NeumaierSum::new());
    ws.scores_2.resize(g_t * k, NeumaierSum::new());
    ws.scores_2.fill(NeumaierSum::new());
    ws.s_block.resize(k * OBS_MEAT_BLOCK, 0.0);
    ws.it_accs.resize(k * k, NeumaierSum::new());
    ws.it_accs.fill(NeumaierSum::new());

    let mut start = 0usize;
    while start < n {
        let blk_len = (n - start).min(OBS_MEAT_BLOCK);
        match weights {
            Some(w) => {
                for local_i in 0..blk_len {
                    let i = start + local_i;
                    let we = w[i] * residuals[i];
                    let row_off = i * k;
                    let b_off = bank_idx[i] * k;
                    let t_off = time_idx[i] * k;
                    for j in 0..k {
                        let s = we * x_data[row_off + j];
                        ws.scores[b_off + j].add(s);
                        ws.scores_2[t_off + j].add(s);
                        ws.s_block[j * blk_len + local_i] = s;
                    }
                }
            }
            None => {
                for local_i in 0..blk_len {
                    let i = start + local_i;
                    let e = residuals[i];
                    let row_off = i * k;
                    let b_off = bank_idx[i] * k;
                    let t_off = time_idx[i] * k;
                    for j in 0..k {
                        let s = e * x_data[row_off + j];
                        ws.scores[b_off + j].add(s);
                        ws.scores_2[t_off + j].add(s);
                        ws.s_block[j * blk_len + local_i] = s;
                    }
                }
            }
        }

        for a in 0..k {
            let sa = &ws.s_block[a * blk_len..(a + 1) * blk_len];
            for b in a..k {
                let sb = &ws.s_block[b * blk_len..(b + 1) * blk_len];
                ws.it_accs[a * k + b].add(dot_unrolled4(sa, sb));
            }
        }
        start += blk_len;
    }

    let mut meat = Matrix::zeros(k, k);
    let m_slice = meat.as_mut_slice();

    // Bank cluster outer product (column-major 4x SIMD dot).
    ws.u_col.resize(g_i * k, 0.0);
    for g in 0..g_i {
        let g_off = g * k;
        for j in 0..k {
            ws.u_col[j * g_i + g] = ws.scores[g_off + j].total();
        }
    }
    for a in 0..k {
        let col_a = &ws.u_col[a * g_i..(a + 1) * g_i];
        for b in a..k {
            let col_b = &ws.u_col[b * g_i..(b + 1) * g_i];
            m_slice[a * k + b] = c_i * dot_unrolled4(col_a, col_b);
        }
    }

    // Time cluster outer product + intersection outer product combination.
    ws.u_col.resize(g_t * k, 0.0);
    for g in 0..g_t {
        let g_off = g * k;
        for j in 0..k {
            ws.u_col[j * g_t + g] = ws.scores_2[g_off + j].total();
        }
    }
    for a in 0..k {
        let col_a = &ws.u_col[a * g_t..(a + 1) * g_t];
        for b in a..k {
            let col_b = &ws.u_col[b * g_t..(b + 1) * g_t];
            let mt_val = dot_unrolled4(col_a, col_b);
            let mit_val = ws.it_accs[a * k + b].total();
            let combined = m_slice[a * k + b] + c_t * mt_val - c_it * mit_val;
            m_slice[a * k + b] = combined;
            m_slice[b * k + a] = combined;
        }
    }

    meat
}

/// Evaluates sandwich product `scale * bread * meat * bread` reusing `ws.rhs_t_buf`,
/// `ws.bm_buf`, and `ws.vcov_buf` with zero heap allocations on warm calls.
fn sandwich_with_ws<'a>(
    bread: &Matrix,
    meat: &Matrix,
    scale: f64,
    ws: &'a mut ClusterMeatWorkspace,
) -> Result<&'a mut Matrix> {
    let k = bread.rows();
    ws.rhs_t_buf.resize(k * k, 0.0);
    let need_init = match &ws.bm_buf {
        Some(m) => m.rows() != k || m.cols() != k,
        None => true,
    };
    if need_init {
        ws.bm_buf = Some(Matrix::zeros(k, k));
        ws.vcov_buf = Some(Matrix::zeros(k, k));
    }
    let bm = ws
        .bm_buf
        .as_mut()
        .ok_or(DepositbetaError::NumericalInstability {
            context: "cluster::sandwich_with_ws",
            detail: "missing bm_buf".to_string(),
        })?;
    let v = ws
        .vcov_buf
        .as_mut()
        .ok_or(DepositbetaError::NumericalInstability {
            context: "cluster::sandwich_with_ws",
            detail: "missing vcov_buf".to_string(),
        })?;
    bread.matmul_into(meat, &mut ws.rhs_t_buf, bm)?;
    bm.matmul_into(bread, &mut ws.rhs_t_buf, v)?;
    if (scale - 1.0).abs() > 0.0 {
        for val in v.as_mut_slice() {
            *val *= scale;
        }
    }
    Ok(v)
}

/// Builds dense intersection cluster indices `(bank_idx, time_idx) -> 0..G_IT`.
///
/// Fast path: scans an L1-resident bitset (`grid_cells / 64` words = 22.5 KiB at $N = 180{,}000$)
/// to verify 1-to-1 `(bank, time)` uniqueness without allocating `it_ids` when $G_{I\cap T} = N$.
fn build_intersection_clusters(index: &PanelIndex) -> (Vec<usize>, usize, bool) {
    let n = index.bank_idx.len();
    let g_i = index.unique_bank_ids.len();
    let g_t = index.unique_time_ids.len();
    let grid_cells = g_i.saturating_mul(g_t);

    if grid_cells > 0 && grid_cells <= 4_000_000 && n <= grid_cells {
        let mut seen_bits = vec![0u64; grid_cells.div_ceil(64)];
        let mut all_unique = true;
        for (&b, &t) in index.bank_idx.iter().zip(index.time_idx.iter()) {
            let cell = b * g_t + t;
            let word = cell >> 6;
            let mask = 1u64 << (cell & 63);
            if (seen_bits[word] & mask) != 0 {
                all_unique = false;
                break;
            }
            seen_bits[word] |= mask;
        }
        if all_unique {
            return (Vec::new(), n, true);
        }
    }

    if grid_cells > 0 && grid_cells <= 4_000_000 && n < (u32::MAX as usize) {
        let mut table = vec![u32::MAX; grid_cells];
        let mut ids = Vec::with_capacity(n);
        let mut g_it = 0usize;
        for (&b, &t) in index.bank_idx.iter().zip(index.time_idx.iter()) {
            let cell = b * g_t + t;
            let entry = table[cell];
            if entry == u32::MAX {
                table[cell] = g_it as u32;
                ids.push(g_it);
                g_it += 1;
            } else {
                ids.push(entry as usize);
            }
        }
        return (ids, g_it, g_it == n);
    }

    let mut map: HashMap<(usize, usize), usize> = HashMap::with_capacity(n);
    let mut ids = Vec::with_capacity(n);
    for (&b, &t) in index.bank_idx.iter().zip(index.time_idx.iter()) {
        let next_id = map.len();
        let id = *map.entry((b, t)).or_insert(next_id);
        ids.push(id);
    }
    let g_it = map.len();
    (ids, g_it, g_it == n)
}

/// Computes unnested absorbed fixed-effect DOF under `DofAdjustment::Nested`.
fn unnested_fe_dof(index: &PanelIndex, fe_mode: FixedEffectMode, vcov_type: VcovType) -> usize {
    let n_banks = index.unique_bank_ids.len();
    let n_times = index.unique_time_ids.len();
    let c = index.connected_components;
    match vcov_type {
        VcovType::Homoskedastic | VcovType::Hc1 => index.absorbed_dof,
        VcovType::TwoWayBankAndTime => match fe_mode {
            FixedEffectMode::PooledIntercept => 1,
            FixedEffectMode::BankOnly
            | FixedEffectMode::TimeOnly
            | FixedEffectMode::BankAndTime => 0,
        },
        VcovType::ClusterBank => match fe_mode {
            FixedEffectMode::PooledIntercept => 1,
            FixedEffectMode::BankOnly => 0,
            FixedEffectMode::TimeOnly => n_times,
            FixedEffectMode::BankAndTime => n_times.saturating_sub(c),
        },
        VcovType::ClusterTime => match fe_mode {
            FixedEffectMode::PooledIntercept => 1,
            FixedEffectMode::TimeOnly => 0,
            FixedEffectMode::BankOnly => n_banks,
            FixedEffectMode::BankAndTime => n_banks.saturating_sub(c),
        },
    }
}

/// Symmetrizes a square matrix in place: $A \leftarrow \frac{1}{2}(A + A^\top)$.
fn symmetrize(m: &mut Matrix) {
    let k = m.rows();
    let data = m.as_mut_slice();
    for i in 0..k {
        for j in (i + 1)..k {
            let avg = 0.5 * (data[i * k + j] + data[j * k + i]);
            data[i * k + j] = avg;
            data[j * k + i] = avg;
        }
    }
}

/// Computes one-way, two-way, HC1, or homoskedastic covariance matrices directly from
/// contiguous column-major regressor slices `x_cols` (avoiding row-major transposes)
/// with optional `std::thread::scope` row-sharded parallelism for large panels ($N \ge 32{,}768$).
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_cluster_vcov_col_slices(
    x_cols: &[&[f64]],
    residuals: &[f64],
    bread: &Matrix,
    weights: Option<&[f64]>,
    index: &PanelIndex,
    fe_mode: FixedEffectMode,
    config: &ClusterVcovConfig,
    num_threads: usize,
) -> Result<ClusterVcovResult> {
    let k = x_cols.len();
    let n = residuals.len();
    if n == 0 || k == 0 {
        return Err(DepositbetaError::EmptyInput {
            context: "cluster::compute_cluster_vcov_col_slices",
        });
    }
    for col in x_cols {
        if col.len() != n {
            return Err(DepositbetaError::DimensionMismatch {
                expected: n,
                actual: col.len(),
                context: "cluster::compute_cluster_vcov_col_slices (x_cols)",
            });
        }
    }
    if bread.rows() != k || bread.cols() != k {
        return Err(DepositbetaError::DimensionMismatch {
            expected: k,
            actual: bread.rows(),
            context: "cluster::compute_cluster_vcov_col_slices (bread)",
        });
    }
    if index.kept_indices.len() != n {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n,
            actual: index.kept_indices.len(),
            context: "cluster::compute_cluster_vcov_col_slices (index)",
        });
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(DepositbetaError::DimensionMismatch {
                expected: n,
                actual: w.len(),
                context: "cluster::compute_cluster_vcov_col_slices (weights)",
            });
        }
        for (i, &wi) in w.iter().enumerate() {
            if !wi.is_finite() {
                return Err(DepositbetaError::NonFiniteValue {
                    field: "weights",
                    index: i,
                });
            }
            if wi <= 0.0 {
                return Err(DepositbetaError::InvalidParameter {
                    name: "weights",
                    message: format!("weight at index {i} must be strictly positive, got {wi}"),
                });
            }
        }
    }
    for (idx, &v) in bread.as_slice().iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "bread",
                index: idx,
            });
        }
    }
    for (i, &e) in residuals.iter().enumerate() {
        if !e.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "residuals",
                index: i,
            });
        }
    }

    let (it_ids, g_it, it_one_to_one) = build_intersection_clusters(index);
    let g_i = index.unique_bank_ids.len();
    let g_t = index.unique_time_ids.len();
    let k_fe = index.absorbed_dof;
    let k_unnested = unnested_fe_dof(index, fe_mode, config.vcov_type);

    let (dof_multiplier, inference_df) = match config.vcov_type {
        VcovType::Homoskedastic => {
            if n <= k + k_fe {
                return Err(DepositbetaError::InsufficientDegreesOfFreedom {
                    n_obs: n,
                    n_params: k,
                    n_fe: k_fe,
                    detail: "N <= K + K_FE for homoskedastic variance".to_string(),
                });
            }
            let df = (n - k - k_fe) as f64;
            let q = match config.dof_adjustment {
                DofAdjustment::None => 1.0 / (n as f64),
                DofAdjustment::Nested | DofAdjustment::Full => 1.0 / df,
            };
            (q, df)
        }
        VcovType::Hc1 => {
            if n <= k + k_fe {
                return Err(DepositbetaError::InsufficientDegreesOfFreedom {
                    n_obs: n,
                    n_params: k,
                    n_fe: k_fe,
                    detail: "N <= K + K_FE for HC1 variance".to_string(),
                });
            }
            let df = (n - k - k_fe) as f64;
            let q = match config.dof_adjustment {
                DofAdjustment::None => 1.0,
                DofAdjustment::Nested | DofAdjustment::Full => (n as f64) / df,
            };
            (q, df)
        }
        VcovType::ClusterBank | VcovType::ClusterTime | VcovType::TwoWayBankAndTime => {
            let q = match config.dof_adjustment {
                DofAdjustment::None => 1.0,
                DofAdjustment::Nested => {
                    if n <= k + k_unnested {
                        return Err(DepositbetaError::InsufficientDegreesOfFreedom {
                            n_obs: n,
                            n_params: k,
                            n_fe: k_unnested,
                            detail: "N <= K + K_unnested for cluster DOF adjustment".to_string(),
                        });
                    }
                    ((n - 1) as f64) / ((n - k - k_unnested) as f64)
                }
                DofAdjustment::Full => {
                    if n <= k + k_fe {
                        return Err(DepositbetaError::InsufficientDegreesOfFreedom {
                            n_obs: n,
                            n_params: k,
                            n_fe: k_fe,
                            detail: "N <= K + K_FE for full cluster DOF adjustment".to_string(),
                        });
                    }
                    ((n - 1) as f64) / ((n - k - k_fe) as f64)
                }
            };
            let nu = match config.vcov_type {
                VcovType::ClusterBank => {
                    if g_i <= 1 {
                        return Err(DepositbetaError::InsufficientDegreesOfFreedom {
                            n_obs: n,
                            n_params: k,
                            n_fe: k_fe,
                            detail: format!("bank cluster count G_I={g_i} <= 1"),
                        });
                    }
                    (g_i - 1) as f64
                }
                VcovType::ClusterTime => {
                    if g_t <= 1 {
                        return Err(DepositbetaError::InsufficientDegreesOfFreedom {
                            n_obs: n,
                            n_params: k,
                            n_fe: k_fe,
                            detail: format!("time cluster count G_T={g_t} <= 1"),
                        });
                    }
                    (g_t - 1) as f64
                }
                VcovType::TwoWayBankAndTime => {
                    if g_i <= 1 || g_t <= 1 || g_it <= 1 {
                        return Err(DepositbetaError::InsufficientDegreesOfFreedom {
                            n_obs: n,
                            n_params: k,
                            n_fe: k_fe,
                            detail: format!(
                                "two-way clustering requires G_I>1, G_T>1, G_IT>1 (got {g_i}, {g_t}, {g_it})"
                            ),
                        });
                    }
                    (g_i.min(g_t) - 1) as f64
                }
                VcovType::Homoskedastic | VcovType::Hc1 => (n - k - k_fe) as f64,
            };
            (q, nu)
        }
    };

    let avail = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    let eff_threads = if n < 32_768 {
        1
    } else if num_threads == 0 {
        avail.clamp(1, 8)
    } else {
        num_threads.clamp(1, 8)
    };

    let mut meat_ws = ClusterMeatWorkspace::default();
    let raw_vcov: &mut Matrix = match config.vcov_type {
        VcovType::Homoskedastic => {
            let rss = match weights {
                Some(w) => weighted_norm_sq_unrolled4(residuals, w),
                None => norm_sq_unrolled4(residuals),
            };
            let sigma2 = rss * dof_multiplier;
            let need_init = match &meat_ws.vcov_buf {
                Some(m) => m.rows() != k || m.cols() != k,
                None => true,
            };
            if need_init {
                meat_ws.vcov_buf = Some(Matrix::zeros(k, k));
            }
            let v = meat_ws
                .vcov_buf
                .as_mut()
                .ok_or(DepositbetaError::NumericalInstability {
                    context: "cluster::compute_cluster_vcov_col_slices",
                    detail: "missing vcov_buf".to_string(),
                })?;
            for (dst, &b_val) in v.as_mut_slice().iter_mut().zip(bread.as_slice().iter()) {
                *dst = sigma2 * b_val;
            }
            v
        }
        VcovType::Hc1 => {
            let meat = meat_observation_level_col_slices(x_cols, residuals, weights, eff_threads);
            sandwich_with_ws(bread, &meat, dof_multiplier, &mut meat_ws)?
        }
        VcovType::ClusterBank => {
            let c_i = match config.cluster_adjustment {
                ClusterAdjustment::Conventional | ClusterAdjustment::MinCluster => {
                    (g_i as f64) / ((g_i - 1) as f64)
                }
                ClusterAdjustment::None => 1.0,
            };
            let meat = meat_from_cluster_col_slices(
                &index.bank_idx,
                g_i,
                x_cols,
                residuals,
                weights,
                eff_threads,
            );
            sandwich_with_ws(bread, &meat, dof_multiplier * c_i, &mut meat_ws)?
        }
        VcovType::ClusterTime => {
            let c_t = match config.cluster_adjustment {
                ClusterAdjustment::Conventional | ClusterAdjustment::MinCluster => {
                    (g_t as f64) / ((g_t - 1) as f64)
                }
                ClusterAdjustment::None => 1.0,
            };
            let meat = meat_from_cluster_col_slices(
                &index.time_idx,
                g_t,
                x_cols,
                residuals,
                weights,
                eff_threads,
            );
            sandwich_with_ws(bread, &meat, dof_multiplier * c_t, &mut meat_ws)?
        }
        VcovType::TwoWayBankAndTime => {
            let (c_i, c_t, c_it) = match config.cluster_adjustment {
                ClusterAdjustment::Conventional => (
                    (g_i as f64) / ((g_i - 1) as f64),
                    (g_t as f64) / ((g_t - 1) as f64),
                    (g_it as f64) / ((g_it - 1) as f64),
                ),
                ClusterAdjustment::MinCluster => {
                    let g_min = g_i.min(g_t) as f64;
                    let c = g_min / (g_min - 1.0);
                    (c, c, c)
                }
                ClusterAdjustment::None => (1.0, 1.0, 1.0),
            };

            let meat = if it_one_to_one {
                meat_twoway_fused_one_to_one_col_slices(
                    &index.bank_idx,
                    g_i,
                    &index.time_idx,
                    g_t,
                    x_cols,
                    residuals,
                    weights,
                    (c_i, c_t, c_it),
                    eff_threads,
                )
            } else {
                let meat_i = meat_from_cluster_col_slices(
                    &index.bank_idx,
                    g_i,
                    x_cols,
                    residuals,
                    weights,
                    eff_threads,
                );
                let meat_t = meat_from_cluster_col_slices(
                    &index.time_idx,
                    g_t,
                    x_cols,
                    residuals,
                    weights,
                    eff_threads,
                );
                let meat_it = meat_from_cluster_col_slices(
                    &it_ids,
                    g_it,
                    x_cols,
                    residuals,
                    weights,
                    eff_threads,
                );
                let mut m = Matrix::zeros(k, k);
                let m_slice = m.as_mut_slice();
                let mi = meat_i.as_slice();
                let mt = meat_t.as_slice();
                let mit = meat_it.as_slice();
                for idx in 0..(k * k) {
                    m_slice[idx] = c_i * mi[idx] + c_t * mt[idx] - c_it * mit[idx];
                }
                m
            };
            sandwich_with_ws(bread, &meat, dof_multiplier, &mut meat_ws)?
        }
    };

    finalize_vcov_result(
        raw_vcov,
        k,
        g_i,
        g_t,
        g_it,
        inference_df,
        dof_multiplier,
        config.psd_correction,
    )
}

fn meat_observation_level_col_slices(
    x_cols: &[&[f64]],
    residuals: &[f64],
    weights: Option<&[f64]>,
    n_threads: usize,
) -> Matrix {
    let k = x_cols.len();
    let n = residuals.len();

    let run_range = |start: usize, end: usize| -> Vec<NeumaierSum> {
        let mut s_block = vec![0.0; k * OBS_MEAT_BLOCK];
        let mut accs = vec![NeumaierSum::new(); k * k];
        let mut pos = start;
        while pos < end {
            let blk = (end - pos).min(OBS_MEAT_BLOCK);
            for (j, col) in x_cols.iter().enumerate() {
                let dst = &mut s_block[j * blk..(j + 1) * blk];
                let x_sl = &col[pos..pos + blk];
                let r_sl = &residuals[pos..pos + blk];
                match weights {
                    Some(w) => {
                        let w_sl = &w[pos..pos + blk];
                        for i in 0..blk {
                            dst[i] = w_sl[i] * r_sl[i] * x_sl[i];
                        }
                    }
                    None => {
                        for i in 0..blk {
                            dst[i] = r_sl[i] * x_sl[i];
                        }
                    }
                }
            }
            for a in 0..k {
                let sa = &s_block[a * blk..(a + 1) * blk];
                for b in a..k {
                    let sb = &s_block[b * blk..(b + 1) * blk];
                    accs[a * k + b].add(dot_unrolled4(sa, sb));
                }
            }
            pos += blk;
        }
        accs
    };

    let merged = if n_threads <= 1 {
        run_range(0, n)
    } else {
        let chunk = n.div_ceil(n_threads);
        let mut partials: Vec<Vec<NeumaierSum>> = vec![Vec::new(); n_threads];
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for (t_idx, dst) in partials.iter_mut().enumerate() {
                let s = t_idx * chunk;
                if s >= n {
                    break;
                }
                let e = (s + chunk).min(n);
                handles.push(scope.spawn(move || {
                    *dst = run_range(s, e);
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });
        let mut total = vec![NeumaierSum::new(); k * k];
        for p in partials {
            if p.is_empty() {
                continue;
            }
            for (dst, src) in total.iter_mut().zip(p.iter()) {
                dst.add(src.total());
            }
        }
        total
    };

    let mut meat = Matrix::zeros(k, k);
    let m_slice = meat.as_mut_slice();
    for a in 0..k {
        for b in a..k {
            let val = merged[a * k + b].total();
            m_slice[a * k + b] = val;
            m_slice[b * k + a] = val;
        }
    }
    meat
}

fn meat_from_cluster_col_slices(
    cluster_ids: &[usize],
    n_clusters: usize,
    x_cols: &[&[f64]],
    residuals: &[f64],
    weights: Option<&[f64]>,
    n_threads: usize,
) -> Matrix {
    let k = x_cols.len();
    let n = residuals.len();

    let run_range = |start: usize, end: usize| -> Vec<NeumaierSum> {
        let mut scores = vec![NeumaierSum::new(); k * n_clusters];
        for (j, col) in x_cols.iter().enumerate() {
            let sc_j = &mut scores[j * n_clusters..(j + 1) * n_clusters];
            let x_sl = &col[start..end];
            let r_sl = &residuals[start..end];
            let c_sl = &cluster_ids[start..end];
            match weights {
                Some(w) => {
                    let w_sl = &w[start..end];
                    for (((&g, &xv), &rv), &wv) in c_sl
                        .iter()
                        .zip(x_sl.iter())
                        .zip(r_sl.iter())
                        .zip(w_sl.iter())
                    {
                        sc_j[g].add(wv * rv * xv);
                    }
                }
                None => {
                    for ((&g, &xv), &rv) in c_sl.iter().zip(x_sl.iter()).zip(r_sl.iter()) {
                        sc_j[g].add(rv * xv);
                    }
                }
            }
        }
        scores
    };

    let total_scores = if n_threads <= 1 {
        run_range(0, n)
    } else {
        let chunk = n.div_ceil(n_threads);
        let mut partials: Vec<Vec<NeumaierSum>> = vec![Vec::new(); n_threads];
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for (t_idx, dst) in partials.iter_mut().enumerate() {
                let s = t_idx * chunk;
                if s >= n {
                    break;
                }
                let e = (s + chunk).min(n);
                handles.push(scope.spawn(move || {
                    *dst = run_range(s, e);
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });
        let mut merged = vec![NeumaierSum::new(); k * n_clusters];
        for p in partials {
            if p.is_empty() {
                continue;
            }
            for (dst, src) in merged.iter_mut().zip(p.iter()) {
                dst.add(src.total());
            }
        }
        merged
    };

    let u_col: Vec<f64> = total_scores.iter().map(NeumaierSum::total).collect();
    let mut meat = Matrix::zeros(k, k);
    let m_slice = meat.as_mut_slice();
    for a in 0..k {
        let col_a = &u_col[a * n_clusters..(a + 1) * n_clusters];
        for b in a..k {
            let col_b = &u_col[b * n_clusters..(b + 1) * n_clusters];
            let val = dot_unrolled4(col_a, col_b);
            m_slice[a * k + b] = val;
            m_slice[b * k + a] = val;
        }
    }
    meat
}

#[allow(clippy::too_many_arguments)]
fn meat_twoway_fused_one_to_one_col_slices(
    bank_idx: &[usize],
    g_i: usize,
    time_idx: &[usize],
    g_t: usize,
    x_cols: &[&[f64]],
    residuals: &[f64],
    weights: Option<&[f64]>,
    coeffs: (f64, f64, f64),
    n_threads: usize,
) -> Matrix {
    let k = x_cols.len();
    let n = residuals.len();
    let (c_i, c_t, c_it) = coeffs;

    type TwowayShard = (Vec<NeumaierSum>, Vec<NeumaierSum>, Vec<NeumaierSum>);

    let run_range = |start: usize, end: usize| -> TwowayShard {
        let mut bank_sc = vec![NeumaierSum::new(); k * g_i];
        let mut time_sc = vec![NeumaierSum::new(); k * g_t];
        let mut s_block = vec![0.0; k * OBS_MEAT_BLOCK];
        let mut wr_block = vec![0.0; OBS_MEAT_BLOCK];
        let mut b_u32 = vec![0u32; OBS_MEAT_BLOCK];
        let mut t_u32 = vec![0u32; OBS_MEAT_BLOCK];
        let mut it_accs = vec![NeumaierSum::new(); k * k];

        let mut pos = start;
        while pos < end {
            let blk = (end - pos).min(OBS_MEAT_BLOCK);
            let b_sl = &bank_idx[pos..pos + blk];
            let t_sl = &time_idx[pos..pos + blk];
            let r_sl = &residuals[pos..pos + blk];
            match weights {
                Some(w) => {
                    let w_sl = &w[pos..pos + blk];
                    for i in 0..blk {
                        wr_block[i] = w_sl[i] * r_sl[i];
                        b_u32[i] = b_sl[i] as u32;
                        t_u32[i] = t_sl[i] as u32;
                    }
                }
                None => {
                    wr_block[..blk].copy_from_slice(r_sl);
                    for i in 0..blk {
                        b_u32[i] = b_sl[i] as u32;
                        t_u32[i] = t_sl[i] as u32;
                    }
                }
            }
            let wr_sl = &wr_block[..blk];
            let bu_sl = &b_u32[..blk];
            let tu_sl = &t_u32[..blk];
            for (j, col) in x_cols.iter().enumerate() {
                let x_sl = &col[pos..pos + blk];
                let dst = &mut s_block[j * blk..(j + 1) * blk];
                let bs_j = &mut bank_sc[j * g_i..(j + 1) * g_i];
                let ts_j = &mut time_sc[j * g_t..(j + 1) * g_t];
                for i in 0..blk {
                    let s = wr_sl[i] * x_sl[i];
                    dst[i] = s;
                    bs_j[bu_sl[i] as usize].add(s);
                    ts_j[tu_sl[i] as usize].add(s);
                }
            }
            for a in 0..k {
                let sa = &s_block[a * blk..(a + 1) * blk];
                for b in a..k {
                    let sb = &s_block[b * blk..(b + 1) * blk];
                    it_accs[a * k + b].add(dot_unrolled4(sa, sb));
                }
            }
            pos += blk;
        }
        (bank_sc, time_sc, it_accs)
    };

    let (bank_sc, time_sc, it_accs) = if n_threads <= 1 {
        run_range(0, n)
    } else {
        let chunk = n.div_ceil(n_threads);
        let mut partials: Vec<Option<TwowayShard>> = (0..n_threads).map(|_| None).collect();
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for (t_idx, slot) in partials.iter_mut().enumerate() {
                let s = t_idx * chunk;
                if s >= n {
                    break;
                }
                let e = (s + chunk).min(n);
                handles.push(scope.spawn(move || {
                    *slot = Some(run_range(s, e));
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });
        let mut b_tot = vec![NeumaierSum::new(); k * g_i];
        let mut t_tot = vec![NeumaierSum::new(); k * g_t];
        let mut it_tot = vec![NeumaierSum::new(); k * k];
        for (bs, ts, its) in partials.into_iter().flatten() {
            for (d, s) in b_tot.iter_mut().zip(bs.iter()) {
                d.add(s.total());
            }
            for (d, s) in t_tot.iter_mut().zip(ts.iter()) {
                d.add(s.total());
            }
            for (d, s) in it_tot.iter_mut().zip(its.iter()) {
                d.add(s.total());
            }
        }
        (b_tot, t_tot, it_tot)
    };

    let u_bank: Vec<f64> = bank_sc.iter().map(NeumaierSum::total).collect();
    let u_time: Vec<f64> = time_sc.iter().map(NeumaierSum::total).collect();
    let mut meat = Matrix::zeros(k, k);
    let m_slice = meat.as_mut_slice();
    for a in 0..k {
        let ba = &u_bank[a * g_i..(a + 1) * g_i];
        let ta = &u_time[a * g_t..(a + 1) * g_t];
        for b in a..k {
            let bb = &u_bank[b * g_i..(b + 1) * g_i];
            let tb = &u_time[b * g_t..(b + 1) * g_t];
            let combined = c_i * dot_unrolled4(ba, bb) + c_t * dot_unrolled4(ta, tb)
                - c_it * it_accs[a * k + b].total();
            m_slice[a * k + b] = combined;
            m_slice[b * k + a] = combined;
        }
    }
    meat
}

#[allow(clippy::too_many_arguments)]
fn finalize_vcov_result(
    raw_vcov: &mut Matrix,
    k: usize,
    g_i: usize,
    g_t: usize,
    g_it: usize,
    inference_df: f64,
    dof_multiplier: f64,
    psd_correction: bool,
) -> Result<ClusterVcovResult> {
    symmetrize(raw_vcov);

    let eig = symmetric_eigen_jacobi(raw_vcov, 1e-15, 100)?;
    let min_eigenvalue_raw = eig
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);

    let (vcov, psd_projected) = if psd_correction && min_eigenvalue_raw < 0.0 {
        let q = eig.eigenvectors.as_slice();
        let mut proj = Matrix::zeros(k, k);
        let p_slice = proj.as_mut_slice();
        for i in 0..k {
            for j in i..k {
                let mut acc = NeumaierSum::new();
                for m in 0..k {
                    let lam = eig.eigenvalues[m].max(0.0);
                    if lam > 0.0 {
                        acc.add(q[i * k + m] * lam * q[j * k + m]);
                    }
                }
                let val = acc.total();
                p_slice[i * k + j] = val;
                p_slice[j * k + i] = val;
            }
        }
        (proj, true)
    } else {
        (raw_vcov.clone(), false)
    };

    let mut std_errors = Vec::with_capacity(k);
    for j in 0..k {
        let diag = vcov.get(j, j).unwrap_or(0.0);
        std_errors.push(diag.max(0.0).sqrt());
    }

    Ok(ClusterVcovResult {
        vcov,
        std_errors,
        n_bank_clusters: g_i,
        n_time_clusters: g_t,
        n_intersection_clusters: g_it,
        inference_df,
        dof_multiplier,
        min_eigenvalue_raw,
        psd_projected,
    })
}

/// Computes one-way, two-way, HC1, or homoskedastic covariance matrices from demeaned
/// regressors $\tilde{X}$, residuals $\hat{e}$, bread matrix $B = (\tilde{X}^\top W \tilde{X})^{-1}$,
/// and panel cluster membership.
pub fn compute_cluster_vcov(
    x_tilde: &Matrix,
    residuals: &[f64],
    bread: &Matrix,
    weights: Option<&[f64]>,
    index: &PanelIndex,
    fe_mode: FixedEffectMode,
    config: &ClusterVcovConfig,
) -> Result<ClusterVcovResult> {
    for (idx, &v) in x_tilde.as_slice().iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "x_tilde",
                index: idx,
            });
        }
    }
    let (it_ids, g_it, it_one_to_one) = build_intersection_clusters(index);
    let mut meat_ws = ClusterMeatWorkspace::default();
    compute_cluster_vcov_with_ws(
        x_tilde,
        residuals,
        bread,
        weights,
        index,
        (&it_ids, g_it, it_one_to_one),
        fe_mode,
        config,
        &mut meat_ws,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_cluster_vcov_with_ws(
    x_tilde: &Matrix,
    residuals: &[f64],
    bread: &Matrix,
    weights: Option<&[f64]>,
    index: &PanelIndex,
    intersection: (&[usize], usize, bool),
    fe_mode: FixedEffectMode,
    config: &ClusterVcovConfig,
    meat_ws: &mut ClusterMeatWorkspace,
) -> Result<ClusterVcovResult> {
    let n = x_tilde.rows();
    let k = x_tilde.cols();
    if n == 0 || k == 0 {
        return Err(DepositbetaError::EmptyInput {
            context: "cluster::compute_cluster_vcov",
        });
    }
    if residuals.len() != n {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n,
            actual: residuals.len(),
            context: "cluster::compute_cluster_vcov (residuals)",
        });
    }
    if bread.rows() != k || bread.cols() != k {
        return Err(DepositbetaError::DimensionMismatch {
            expected: k,
            actual: bread.rows(),
            context: "cluster::compute_cluster_vcov (bread)",
        });
    }
    if index.kept_indices.len() != n {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n,
            actual: index.kept_indices.len(),
            context: "cluster::compute_cluster_vcov (index)",
        });
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(DepositbetaError::DimensionMismatch {
                expected: n,
                actual: w.len(),
                context: "cluster::compute_cluster_vcov (weights)",
            });
        }
        for (i, &wi) in w.iter().enumerate() {
            if !wi.is_finite() {
                return Err(DepositbetaError::NonFiniteValue {
                    field: "weights",
                    index: i,
                });
            }
            if wi <= 0.0 {
                return Err(DepositbetaError::InvalidParameter {
                    name: "weights",
                    message: format!("weight at index {i} must be strictly positive, got {wi}"),
                });
            }
        }
    }
    for (idx, &v) in bread.as_slice().iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "bread",
                index: idx,
            });
        }
    }
    for (i, &e) in residuals.iter().enumerate() {
        if !e.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "residuals",
                index: i,
            });
        }
    }

    let g_i = index.unique_bank_ids.len();
    let g_t = index.unique_time_ids.len();
    let (it_ids, g_it, it_one_to_one) = intersection;
    let k_fe = index.absorbed_dof;
    let k_unnested = unnested_fe_dof(index, fe_mode, config.vcov_type);

    // Residual DOF factor q_dof and inference degrees of freedom nu.
    let (dof_multiplier, inference_df) = match config.vcov_type {
        VcovType::Homoskedastic => {
            if n <= k + k_fe {
                return Err(DepositbetaError::InsufficientDegreesOfFreedom {
                    n_obs: n,
                    n_params: k,
                    n_fe: k_fe,
                    detail: "N <= K + K_FE for homoskedastic variance".to_string(),
                });
            }
            let df = (n - k - k_fe) as f64;
            let q = match config.dof_adjustment {
                DofAdjustment::None => 1.0 / (n as f64),
                DofAdjustment::Nested | DofAdjustment::Full => 1.0 / df,
            };
            (q, df)
        }
        VcovType::Hc1 => {
            if n <= k + k_fe {
                return Err(DepositbetaError::InsufficientDegreesOfFreedom {
                    n_obs: n,
                    n_params: k,
                    n_fe: k_fe,
                    detail: "N <= K + K_FE for HC1 variance".to_string(),
                });
            }
            let df = (n - k - k_fe) as f64;
            let q = match config.dof_adjustment {
                DofAdjustment::None => 1.0,
                DofAdjustment::Nested | DofAdjustment::Full => (n as f64) / df,
            };
            (q, df)
        }
        VcovType::ClusterBank | VcovType::ClusterTime | VcovType::TwoWayBankAndTime => {
            let q = match config.dof_adjustment {
                DofAdjustment::None => 1.0,
                DofAdjustment::Nested => {
                    if n <= k + k_unnested {
                        return Err(DepositbetaError::InsufficientDegreesOfFreedom {
                            n_obs: n,
                            n_params: k,
                            n_fe: k_unnested,
                            detail: "N <= K + K_unnested for cluster DOF adjustment".to_string(),
                        });
                    }
                    ((n - 1) as f64) / ((n - k - k_unnested) as f64)
                }
                DofAdjustment::Full => {
                    if n <= k + k_fe {
                        return Err(DepositbetaError::InsufficientDegreesOfFreedom {
                            n_obs: n,
                            n_params: k,
                            n_fe: k_fe,
                            detail: "N <= K + K_FE for full cluster DOF adjustment".to_string(),
                        });
                    }
                    ((n - 1) as f64) / ((n - k - k_fe) as f64)
                }
            };

            let nu = match config.vcov_type {
                VcovType::ClusterBank => {
                    if g_i <= 1 {
                        return Err(DepositbetaError::InsufficientDegreesOfFreedom {
                            n_obs: n,
                            n_params: k,
                            n_fe: k_fe,
                            detail: format!("bank cluster count G_I={g_i} <= 1"),
                        });
                    }
                    (g_i - 1) as f64
                }
                VcovType::ClusterTime => {
                    if g_t <= 1 {
                        return Err(DepositbetaError::InsufficientDegreesOfFreedom {
                            n_obs: n,
                            n_params: k,
                            n_fe: k_fe,
                            detail: format!("time cluster count G_T={g_t} <= 1"),
                        });
                    }
                    (g_t - 1) as f64
                }
                VcovType::TwoWayBankAndTime => {
                    if g_i <= 1 || g_t <= 1 || g_it <= 1 {
                        return Err(DepositbetaError::InsufficientDegreesOfFreedom {
                            n_obs: n,
                            n_params: k,
                            n_fe: k_fe,
                            detail: format!(
                                "two-way clustering requires G_I>1, G_T>1, G_IT>1 (got {g_i}, {g_t}, {g_it})"
                            ),
                        });
                    }
                    (g_i.min(g_t) - 1) as f64
                }
                VcovType::Homoskedastic | VcovType::Hc1 => (n - k - k_fe) as f64,
            };
            (q, nu)
        }
    };

    let x_data = x_tilde.as_slice();
    let raw_vcov: &mut Matrix = match config.vcov_type {
        VcovType::Homoskedastic => {
            let rss = match weights {
                Some(w) => weighted_norm_sq_unrolled4(residuals, w),
                None => norm_sq_unrolled4(residuals),
            };
            let sigma2 = rss * dof_multiplier;
            let need_init = match &meat_ws.vcov_buf {
                Some(m) => m.rows() != k || m.cols() != k,
                None => true,
            };
            if need_init {
                meat_ws.vcov_buf = Some(Matrix::zeros(k, k));
            }
            let v = meat_ws
                .vcov_buf
                .as_mut()
                .ok_or(DepositbetaError::NumericalInstability {
                    context: "cluster::compute_cluster_vcov_with_ws",
                    detail: "missing vcov_buf".to_string(),
                })?;
            for (dst, &b_val) in v.as_mut_slice().iter_mut().zip(bread.as_slice().iter()) {
                *dst = sigma2 * b_val;
            }
            v
        }
        VcovType::Hc1 => {
            let meat = meat_observation_level_ws(x_data, residuals, weights, k, meat_ws);
            sandwich_with_ws(bread, &meat, dof_multiplier, meat_ws)?
        }
        VcovType::ClusterBank => {
            let c_i = match config.cluster_adjustment {
                ClusterAdjustment::Conventional | ClusterAdjustment::MinCluster => {
                    (g_i as f64) / ((g_i - 1) as f64)
                }
                ClusterAdjustment::None => 1.0,
            };
            let meat = meat_from_cluster_scores_ws(
                &index.bank_idx,
                g_i,
                x_data,
                residuals,
                weights,
                k,
                meat_ws,
            );
            sandwich_with_ws(bread, &meat, dof_multiplier * c_i, meat_ws)?
        }
        VcovType::ClusterTime => {
            let c_t = match config.cluster_adjustment {
                ClusterAdjustment::Conventional | ClusterAdjustment::MinCluster => {
                    (g_t as f64) / ((g_t - 1) as f64)
                }
                ClusterAdjustment::None => 1.0,
            };
            let meat = meat_from_cluster_scores_ws(
                &index.time_idx,
                g_t,
                x_data,
                residuals,
                weights,
                k,
                meat_ws,
            );
            sandwich_with_ws(bread, &meat, dof_multiplier * c_t, meat_ws)?
        }
        VcovType::TwoWayBankAndTime => {
            let (c_i, c_t, c_it) = match config.cluster_adjustment {
                ClusterAdjustment::Conventional => (
                    (g_i as f64) / ((g_i - 1) as f64),
                    (g_t as f64) / ((g_t - 1) as f64),
                    (g_it as f64) / ((g_it - 1) as f64),
                ),
                ClusterAdjustment::MinCluster => {
                    let g_min = g_i.min(g_t) as f64;
                    let c = g_min / (g_min - 1.0);
                    (c, c, c)
                }
                ClusterAdjustment::None => (1.0, 1.0, 1.0),
            };

            let meat = if it_one_to_one {
                meat_twoway_fused_one_to_one_ws(
                    &index.bank_idx,
                    g_i,
                    &index.time_idx,
                    g_t,
                    x_data,
                    residuals,
                    weights,
                    k,
                    (c_i, c_t, c_it),
                    meat_ws,
                )
            } else {
                let meat_i = meat_from_cluster_scores_ws(
                    &index.bank_idx,
                    g_i,
                    x_data,
                    residuals,
                    weights,
                    k,
                    meat_ws,
                );
                let meat_t = meat_from_cluster_scores_ws(
                    &index.time_idx,
                    g_t,
                    x_data,
                    residuals,
                    weights,
                    k,
                    meat_ws,
                );
                let meat_it = meat_from_cluster_scores_ws(
                    it_ids, g_it, x_data, residuals, weights, k, meat_ws,
                );

                let mut m = Matrix::zeros(k, k);
                let m_slice = m.as_mut_slice();
                let mi = meat_i.as_slice();
                let mt = meat_t.as_slice();
                let mit = meat_it.as_slice();
                for idx in 0..(k * k) {
                    m_slice[idx] = c_i * mi[idx] + c_t * mt[idx] - c_it * mit[idx];
                }
                m
            };

            sandwich_with_ws(bread, &meat, dof_multiplier, meat_ws)?
        }
    };

    finalize_vcov_result(
        raw_vcov,
        k,
        g_i,
        g_t,
        g_it,
        inference_df,
        dof_multiplier,
        config.psd_correction,
    )
}

/// Evaluates the Wald test for linear restriction $H_0: R \beta = q$.
pub fn wald_test(
    label: impl Into<String>,
    beta: &[f64],
    vcov: &Matrix,
    r_matrix: &Matrix,
    q_vec: &[f64],
    denom_df: f64,
) -> Result<WaldTestResult> {
    let k = beta.len();
    let m = r_matrix.rows();
    if k == 0 || m == 0 {
        return Err(DepositbetaError::EmptyInput {
            context: "cluster::wald_test",
        });
    }
    if r_matrix.cols() != k {
        return Err(DepositbetaError::DimensionMismatch {
            expected: k,
            actual: r_matrix.cols(),
            context: "cluster::wald_test (R cols)",
        });
    }
    if q_vec.len() != m {
        return Err(DepositbetaError::DimensionMismatch {
            expected: m,
            actual: q_vec.len(),
            context: "cluster::wald_test (q_vec)",
        });
    }
    if vcov.rows() != k || vcov.cols() != k {
        return Err(DepositbetaError::DimensionMismatch {
            expected: k,
            actual: vcov.rows(),
            context: "cluster::wald_test (vcov)",
        });
    }
    if !denom_df.is_finite() || denom_df <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "denom_df",
            message: format!("expected finite denom_df > 0, got {denom_df}"),
        });
    }
    for (idx, &v) in beta.iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "beta",
                index: idx,
            });
        }
    }
    for (idx, &v) in q_vec.iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "q_vec",
                index: idx,
            });
        }
    }
    for (idx, &v) in r_matrix.as_slice().iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "r_matrix",
                index: idx,
            });
        }
    }
    for (idx, &v) in vcov.as_slice().iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "vcov",
                index: idx,
            });
        }
    }

    let r_beta = r_matrix.matvec(beta)?;
    let diff: Vec<f64> = r_beta
        .iter()
        .zip(q_vec.iter())
        .map(|(&a, &b)| a - b)
        .collect();

    let rv = r_matrix.matmul(vcov)?;
    let rt = r_matrix.transpose();
    let mut rvr = rv.matmul(&rt)?;
    symmetrize(&mut rvr);

    let rvr_inv = invert_spd(&rvr).map_err(|_| DepositbetaError::RankDeficient {
        rank: 0,
        expected_rank: m,
        context: "cluster::wald_test (R V R^T singular or non-PD)",
    })?;
    let middle = rvr_inv.matvec(&diff)?;
    let mut wald_acc = NeumaierSum::new();
    for (&d, &z) in diff.iter().zip(middle.iter()) {
        wald_acc.add(d * z);
    }
    let wald_raw = wald_acc.total();
    if !wald_raw.is_finite() {
        return Err(DepositbetaError::NumericalInstability {
            context: "cluster::wald_test",
            detail: format!("non-finite Wald statistic: {wald_raw}"),
        });
    }
    let wald_chi2 = wald_raw.max(0.0);
    let f_stat = wald_chi2 / (m as f64);

    let p_value_f = f_distribution_upper_pvalue(f_stat, m as f64, denom_df)?;
    let p_value_chi2 = chi_square_upper_pvalue(wald_chi2, m as f64)?;

    let (contrast_value, contrast_se) = if m == 1 {
        let var_c = rvr.get(0, 0).unwrap_or(0.0).max(0.0);
        (Some(diff[0]), Some(var_c.sqrt()))
    } else {
        (None, None)
    };

    Ok(WaldTestResult {
        label: label.into(),
        num_restrictions: m,
        denom_df,
        contrast_value,
        contrast_se,
        wald_chi2,
        f_stat,
        p_value_f,
        p_value_chi2,
    })
}

/// Zero-allocation Wald $\chi^2$ test statistic evaluation for inner bootstrap loops
/// (avoids `String` allocation and unused $F$/$\chi^2$ continued-fraction $p$-values).
fn wald_chi2_only_ws(
    beta: &[f64],
    vcov: &Matrix,
    r_matrix: &Matrix,
    rt_matrix: &Matrix,
    q_vec: &[f64],
    ws: &mut ClusterMeatWorkspace,
) -> Result<f64> {
    let k = beta.len();
    let m = r_matrix.rows();
    if m == 1 {
        let r_row = r_matrix.as_slice();
        let diff0 = dot_unrolled4(r_row, beta) - q_vec[0];
        ws.vc_buf.resize(k, 0.0);
        vcov.matvec_into(r_row, &mut ws.vc_buf)?;
        let var0 = dot_unrolled4(r_row, &ws.vc_buf);
        if !var0.is_finite() || var0 <= 0.0 {
            return Err(DepositbetaError::RankDeficient {
                rank: 0,
                expected_rank: 1,
                context: "cluster::wald_chi2_only_ws (scalar variance <= 0)",
            });
        }
        return Ok((diff0 * diff0 / var0).max(0.0));
    }

    ws.wald_r_beta.resize(m, 0.0);
    r_matrix.matvec_into(beta, &mut ws.wald_r_beta)?;
    ws.wald_diff.resize(m, 0.0);
    for ((dst, &rb), &qv) in ws
        .wald_diff
        .iter_mut()
        .zip(ws.wald_r_beta.iter())
        .zip(q_vec.iter())
    {
        *dst = rb - qv;
    }

    let need_rv = match &ws.wald_rv {
        Some(rv) => rv.rows() != m || rv.cols() != k,
        None => true,
    };
    if need_rv {
        ws.wald_rv = Some(Matrix::zeros(m, k));
        ws.wald_rvr = Some(Matrix::zeros(m, m));
    }
    ws.rhs_t_buf.resize(k * k.max(m), 0.0);
    let rv = ws
        .wald_rv
        .as_mut()
        .ok_or(DepositbetaError::NumericalInstability {
            context: "cluster::wald_chi2_only_ws",
            detail: "missing wald_rv".to_string(),
        })?;
    r_matrix.matmul_into(vcov, &mut ws.rhs_t_buf[..k * k], rv)?;
    let rvr = ws
        .wald_rvr
        .as_mut()
        .ok_or(DepositbetaError::NumericalInstability {
            context: "cluster::wald_chi2_only_ws",
            detail: "missing wald_rvr".to_string(),
        })?;
    rv.matmul_into(rt_matrix, &mut ws.rhs_t_buf[..m * k], rvr)?;
    symmetrize(rvr);

    let rvr_inv = invert_spd(rvr).map_err(|_| DepositbetaError::RankDeficient {
        rank: 0,
        expected_rank: m,
        context: "cluster::wald_chi2_only_ws (R V R^T singular or non-PD)",
    })?;
    ws.wald_r_beta.fill(0.0);
    rvr_inv.matvec_into(&ws.wald_diff, &mut ws.wald_r_beta)?;
    let mut wald_acc = NeumaierSum::new();
    for (&d, &z) in ws.wald_diff.iter().zip(ws.wald_r_beta.iter()) {
        wald_acc.add(d * z);
    }
    let wald_raw = wald_acc.total();
    if !wald_raw.is_finite() {
        return Err(DepositbetaError::NumericalInstability {
            context: "cluster::wald_chi2_only_ws",
            detail: format!("non-finite Wald statistic: {wald_raw}"),
        });
    }
    Ok(wald_raw.max(0.0))
}

/// Runs a parallel restricted Wild Cluster Bootstrap for linear hypothesis $H_0: R \beta = q$
/// along the smaller cluster dimension (typically quarters $G_T$).
#[allow(clippy::too_many_arguments)]
pub fn wild_cluster_bootstrap(
    x_tilde: &Matrix,
    y_tilde: &[f64],
    beta: &[f64],
    bread: &Matrix,
    weights: Option<&[f64]>,
    index: &PanelIndex,
    fe_mode: FixedEffectMode,
    vcov_config: &ClusterVcovConfig,
    r_matrix: &Matrix,
    q_vec: &[f64],
    boot_config: &WildBootstrapConfig,
) -> Result<WildBootstrapResult> {
    let n = x_tilde.rows();
    let k = x_tilde.cols();
    let m = r_matrix.rows();
    if n == 0 || k == 0 || m == 0 {
        return Err(DepositbetaError::EmptyInput {
            context: "cluster::wild_cluster_bootstrap",
        });
    }
    if boot_config.n_boot == 0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "n_boot",
            message: "expected n_boot >= 1".to_string(),
        });
    }
    if y_tilde.len() != n {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n,
            actual: y_tilde.len(),
            context: "cluster::wild_cluster_bootstrap (y_tilde)",
        });
    }
    if beta.len() != k {
        return Err(DepositbetaError::DimensionMismatch {
            expected: k,
            actual: beta.len(),
            context: "cluster::wild_cluster_bootstrap (beta)",
        });
    }
    if r_matrix.cols() != k {
        return Err(DepositbetaError::DimensionMismatch {
            expected: k,
            actual: r_matrix.cols(),
            context: "cluster::wild_cluster_bootstrap (r_matrix)",
        });
    }
    if q_vec.len() != m {
        return Err(DepositbetaError::DimensionMismatch {
            expected: m,
            actual: q_vec.len(),
            context: "cluster::wild_cluster_bootstrap (q_vec)",
        });
    }

    // Unrestricted residuals and observed test statistic.
    let xb = x_tilde.matvec(beta)?;
    let resid_unrestricted: Vec<f64> = y_tilde
        .iter()
        .zip(xb.iter())
        .map(|(&y, &f)| y - f)
        .collect();
    let obs_vcov = compute_cluster_vcov(
        x_tilde,
        &resid_unrestricted,
        bread,
        weights,
        index,
        fe_mode,
        vcov_config,
    )?;
    let obs_wald = wald_test(
        "WCB",
        beta,
        &obs_vcov.vcov,
        r_matrix,
        q_vec,
        obs_vcov.inference_df,
    )?;
    let observed_stat = if m == 1 {
        obs_wald.wald_chi2.sqrt()
    } else {
        obs_wald.wald_chi2
    };

    // Restricted coefficients under H0: beta_0 = beta - B R^T (R B R^T)^{-1} (R beta - q).
    let rb = r_matrix.matvec(beta)?;
    let diff: Vec<f64> = rb.iter().zip(q_vec.iter()).map(|(&a, &b)| a - b).collect();
    let rt = r_matrix.transpose();
    let brt = bread.matmul(&rt)?;
    let rbrt = r_matrix.matmul(&brt)?;
    let rbrt_inv = invert_spd(&rbrt)?;
    let adj = brt.matmul(&rbrt_inv)?.matvec(&diff)?;
    let beta_0: Vec<f64> = beta.iter().zip(adj.iter()).map(|(&b, &a)| b - a).collect();

    let xb0 = x_tilde.matvec(&beta_0)?;
    let e_0: Vec<f64> = y_tilde
        .iter()
        .zip(xb0.iter())
        .map(|(&y, &f)| y - f)
        .collect();

    // Bootstrap along the active cluster dimension (or smaller dimension under two-way clustering).
    let n_banks = index.unique_bank_ids.len();
    let n_times = index.unique_time_ids.len();
    let (boot_dim, cluster_ids, n_clusters) = match vcov_config.vcov_type {
        VcovType::ClusterBank => ("bank", &index.bank_idx, n_banks),
        VcovType::ClusterTime => ("time", &index.time_idx, n_times),
        _ => {
            if n_times <= n_banks {
                ("time", &index.time_idx, n_times)
            } else {
                ("bank", &index.bank_idx, n_banks)
            }
        }
    };

    let proj_cfg = TwfeConfig {
        mode: fe_mode,
        tolerance: 1e-10,
        max_iterations: 1_000,
        drop_singletons: false,
        num_threads: 1,
        ..TwfeConfig::default()
    };

    let base_rng = Rng::seed_from_u64(boot_config.seed);
    let avail = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    let n_threads = if boot_config.num_threads == 0 {
        avail.min(boot_config.n_boot).max(1)
    } else {
        boot_config.num_threads.min(boot_config.n_boot).max(1)
    };

    let n_boot = boot_config.n_boot;
    let weight_dist = boot_config.weight_dist;
    let x_data = x_tilde.as_slice();
    let chunk_size = n_boot.div_ceil(n_threads);

    // Precompute flat column-major X_tilde [j * n + i] and intersection clusters once across all threads.
    let mut x_cols_flat = vec![0.0; k * n];
    for i in 0..n {
        let row_off = i * k;
        for j in 0..k {
            x_cols_flat[j * n + i] = x_data[row_off + j];
        }
    }
    let (it_ids, g_it, it_one_to_one) = build_intersection_clusters(index);

    let mut chunk_counts = vec![(0usize, 0usize); n_threads]; // (exceed, completed)

    thread::scope(|scope| {
        let mut handles = Vec::new();
        for (t_idx, slot) in chunk_counts.iter_mut().enumerate() {
            let start = t_idx * chunk_size;
            if start >= n_boot {
                break;
            }
            let end = (start + chunk_size).min(n_boot);
            let rng_ref = &base_rng;
            let e0_ref = &e_0;
            let b0_ref = &beta_0;
            let p_cfg = &proj_cfg;
            let x_cols_ref = &x_cols_flat;
            let it_ids_ref = it_ids.as_slice();
            let rt_ref = &rt;
            handles.push(scope.spawn(move || {
                let mut local_exceed = 0usize;
                let mut local_done = 0usize;
                let mut proj_ws = ProjectionWorkspace::new(index, weights);
                let mut meat_ws = ClusterMeatWorkspace::default();
                let mut cluster_w = vec![0.0; n_clusters];
                let mut u_star = vec![0.0; n];
                let mut u_proj = vec![0.0; n];
                let mut resid_star = vec![0.0; n];
                let mut xt_w_u = vec![0.0; k];
                let mut delta_b = vec![0.0; k];
                let mut beta_star = vec![0.0; k];

                for b_draw in start..end {
                    let mut rng = rng_ref.split_stream((b_draw as u64).wrapping_add(1));
                    for w_slot in &mut cluster_w {
                        *w_slot = match weight_dist {
                            WildBootstrapWeights::Rademacher => rng.rademacher(),
                            WildBootstrapWeights::Webb6 => rng.webb6(),
                        };
                    }

                    for i in 0..n {
                        u_star[i] = cluster_w[cluster_ids[i]] * e0_ref[i];
                    }

                    // Re-project u^* onto col(D)^perp in-place using reusable ProjectionWorkspace.
                    if proj_ws
                        .project_into(index, &u_star, &mut u_proj, weights, p_cfg)
                        .is_err()
                    {
                        continue;
                    }

                    // Compute X_tilde^T W u_proj via 4x-unrolled contiguous dot products.
                    for j in 0..k {
                        let x_col = &x_cols_ref[j * n..(j + 1) * n];
                        xt_w_u[j] = match weights {
                            Some(w) => weighted_dot_unrolled4(x_col, &u_proj, w),
                            None => dot_unrolled4(x_col, &u_proj),
                        };
                    }

                    if bread.matvec_into(&xt_w_u, &mut delta_b).is_err() {
                        continue;
                    }
                    for j in 0..k {
                        beta_star[j] = b0_ref[j] + delta_b[j];
                    }

                    // Bootstrap residuals: e^* = u_proj - sum_j delta_b[j] * X_col_j (4x unrolled AXPY).
                    resid_star.copy_from_slice(&u_proj);
                    for (j, &db_j) in delta_b.iter().enumerate() {
                        let x_col = &x_cols_ref[j * n..(j + 1) * n];
                        axpy_unrolled4(&mut resid_star, -db_j, x_col);
                    }

                    let Ok(v_star) = compute_cluster_vcov_with_ws(
                        x_tilde,
                        &resid_star,
                        bread,
                        weights,
                        index,
                        (it_ids_ref, g_it, it_one_to_one),
                        fe_mode,
                        vcov_config,
                        &mut meat_ws,
                    ) else {
                        continue;
                    };

                    if let Ok(w_chi2) = wald_chi2_only_ws(
                        &beta_star,
                        &v_star.vcov,
                        r_matrix,
                        rt_ref,
                        q_vec,
                        &mut meat_ws,
                    ) {
                        let stat_star = if m == 1 { w_chi2.sqrt() } else { w_chi2 };
                        local_done += 1;
                        if stat_star >= observed_stat {
                            local_exceed += 1;
                        }
                    }
                }
                *slot = (local_exceed, local_done);
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    let total_exceed: usize = chunk_counts.iter().map(|&(e, _)| e).sum();
    let total_done: usize = chunk_counts.iter().map(|&(_, d)| d).sum();
    if total_done == 0 {
        return Err(DepositbetaError::NumericalInstability {
            context: "cluster::wild_cluster_bootstrap",
            detail: "no valid bootstrap replications completed".to_string(),
        });
    }

    let p_value = ((1 + total_exceed) as f64) / ((total_done + 1) as f64);

    Ok(WildBootstrapResult {
        observed_stat,
        p_value,
        n_boot: total_done,
        bootstrapped_dimension: boot_dim,
    })
}
