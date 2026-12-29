//! High-dimensional two-way fixed effects (TWFE) projection engine via
//! alternating projections (Gauss–Seidel MAP and Symmetric Kaczmarz Conjugate Gradient),
//! iterative singleton pruning (Correia 2015), and exact bipartite connected-component
//! degrees-of-freedom computation (Abowd, Creecy & Kramarz 2002).

use std::collections::HashMap;
use std::thread;

use crate::error::{DepositbetaError, Result};
use crate::linalg::{
    dot_unrolled4, norm_sq_unrolled4, sum_unrolled4, weighted_dot_unrolled4,
    weighted_norm_sq_unrolled4, Matrix, NeumaierSum,
};

/// Fixed-effect absorption structure for panel estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixedEffectMode {
    /// Pooled regression with a single global intercept ($K_{\text{FE}} = 1$).
    PooledIntercept,
    /// One-way bank fixed effects $\alpha_i$ ($K_{\text{FE}} = N_I$).
    BankOnly,
    /// One-way quarter/time fixed effects $\lambda_t$ ($K_{\text{FE}} = N_T$).
    TimeOnly,
    /// Full bank + quarter two-way fixed effects $\alpha_i + \lambda_t$ ($K_{\text{FE}} = N_I + N_T - C$).
    BankAndTime,
}

/// Numerical solver used to project columns onto $\operatorname{col}(D_I, D_T)^\perp$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionAlgorithm {
    /// Plain Gauss–Seidel Method of Alternating Projections: $v^{(m+1)} = M_T M_I v^{(m)}$.
    AlternatingProjections,
    /// Symmetric Kaczmarz operator $L = I - M_I M_T M_I$ accelerated by Conjugate Gradient (default).
    SymmetricKaczmarzCg,
}

/// Configuration for the TWFE demeaning engine.
#[derive(Debug, Clone)]
pub struct TwfeConfig {
    /// Fixed-effect absorption mode.
    pub mode: FixedEffectMode,
    /// Projection solver algorithm.
    pub algorithm: ProjectionAlgorithm,
    /// Group-mean orthogonality stopping tolerance $\varepsilon_{\text{tol}}$ (default `1e-12`).
    pub tolerance: f64,
    /// Maximum iterations per column before returning `ConvergenceFailure` (default `2_000`).
    pub max_iterations: usize,
    /// Iteratively drop singleton bank or quarter observations ($n_i = 1$ or $n_t = 1$) prior to estimation.
    pub drop_singletons: bool,
    /// Relative norm threshold $\|\tilde{x}_j\|_W / \|x_j\|_W$ below which a regressor is flagged collinear with FEs.
    pub collinearity_tol: f64,
    /// Number of worker threads for `std::thread::scope` column parallelism (`0` = auto).
    pub num_threads: usize,
}

impl Default for TwfeConfig {
    fn default() -> Self {
        Self {
            mode: FixedEffectMode::BankAndTime,
            algorithm: ProjectionAlgorithm::SymmetricKaczmarzCg,
            tolerance: 1e-12,
            max_iterations: 2_000,
            drop_singletons: true,
            collinearity_tol: 1e-10,
            num_threads: 0,
        }
    }
}

/// Compact zero-indexed panel mapping after optional iterative singleton pruning.
#[derive(Debug, Clone)]
pub struct PanelIndex {
    /// Original observation indices retained after singleton pruning.
    pub kept_indices: Vec<usize>,
    /// Number of observations dropped as singletons.
    pub dropped_singletons: usize,
    /// Dense bank index `0..n_banks` for each retained observation.
    pub bank_idx: Vec<usize>,
    /// Dense time/quarter index `0..n_times` for each retained observation.
    pub time_idx: Vec<usize>,
    /// Sorted unique raw bank IDs corresponding to `0..n_banks`.
    pub unique_bank_ids: Vec<u64>,
    /// Sorted unique raw time/quarter IDs corresponding to `0..n_times`.
    pub unique_time_ids: Vec<i32>,
    /// Number of bipartite connected components $C$ in the bank–quarter graph.
    pub connected_components: usize,
    /// Exact absorbed fixed-effect degrees of freedom $K_{\text{FE}} = \operatorname{rank}(D)$.
    pub absorbed_dof: usize,
}

/// Convergence and collinearity diagnostics produced by TWFE projection.
#[derive(Debug, Clone)]
pub struct ProjectionDiagnostics {
    /// Maximum iterations taken across all projected columns ($y$ and $X$).
    pub max_iterations_used: usize,
    /// Total iterations summed across all projected columns.
    pub total_iterations: usize,
    /// Worst final group-mean orthogonality residual $\max(\|P_I \tilde{v}\|_\infty, \|P_T \tilde{v}\|_\infty)$.
    pub max_orthogonality_residual: f64,
    /// Relative residual norms $\|\tilde{x}_j\|_W / \|x_j\|_W$ for each regressor column $j$.
    pub relative_column_norms: Vec<f64>,
    /// Zero-based indices of columns detected as collinear with the absorbed fixed effects.
    pub collinear_columns: Vec<usize>,
}

/// Demeaned outcome vector $\tilde{y}$ and regressor matrix $\tilde{X}$ together with panel metadata.
#[derive(Debug, Clone)]
pub struct DemeanedSystem {
    /// Retained panel index and exact FE rank metadata.
    pub index: PanelIndex,
    /// Demeaned outcome vector $\tilde{y} \in \mathbb{R}^N$.
    pub y_tilde: Vec<f64>,
    /// Demeaned design matrix $\tilde{X} \in \mathbb{R}^{N \times K}$.
    pub x_tilde: Matrix,
    /// Retained strictly positive analytic weights (if WLS was requested).
    pub weights: Option<Vec<f64>>,
    /// Solver convergence and collinearity diagnostics.
    pub diagnostics: ProjectionDiagnostics,
}

/// Recovered fixed effects $(\hat{\alpha}_i, \hat{\lambda}_t)$ normalized per connected component.
#[derive(Debug, Clone)]
pub struct RecoveredFixedEffects {
    /// Bank fixed effects $\hat{\alpha}_i$ aligned with `PanelIndex::unique_bank_ids`.
    pub bank_effects: Vec<f64>,
    /// Time fixed effects $\hat{\lambda}_t$ aligned with `PanelIndex::unique_time_ids`.
    pub time_effects: Vec<f64>,
    /// Number of iterations used in post-estimation recovery.
    pub iterations: usize,
    /// Maximum change at convergence.
    pub final_delta: f64,
}

/// Disjoint-set (Union-Find) with path compression and union by rank.
struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] = self.rank[ra].saturating_add(1);
        }
    }
}

/// Builds a compact [`PanelIndex`], optionally pruning singleton banks and quarters
/// iteratively, and computes exact connected components and absorbed FE rank.
pub fn build_panel_index(
    bank_ids: &[u64],
    time_ids: &[i32],
    mode: FixedEffectMode,
    drop_singletons: bool,
) -> Result<PanelIndex> {
    let n_raw = bank_ids.len();
    if n_raw == 0 {
        return Err(DepositbetaError::EmptyInput {
            context: "twfe::build_panel_index",
        });
    }
    if time_ids.len() != n_raw {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n_raw,
            actual: time_ids.len(),
            context: "twfe::build_panel_index (time_ids)",
        });
    }

    let mut raw_banks = Vec::with_capacity(n_raw.min(8_192));
    let mut prev_b: Option<u64> = None;
    for &b in bank_ids {
        if prev_b != Some(b) {
            raw_banks.push(b);
            prev_b = Some(b);
        }
    }
    raw_banks.sort_unstable();
    raw_banks.dedup();

    let mut raw_times = Vec::with_capacity(n_raw.min(256));
    let mut prev_t: Option<i32> = None;
    for &t in time_ids {
        if prev_t != Some(t) {
            raw_times.push(t);
            prev_t = Some(t);
        }
    }
    raw_times.sort_unstable();
    raw_times.dedup();

    let mut raw_b_idx = Vec::with_capacity(n_raw);
    let mut raw_t_idx = Vec::with_capacity(n_raw);
    let mut cached_b: Option<(u64, usize)> = None;
    let mut cached_t: Option<(i32, usize)> = None;
    for i in 0..n_raw {
        let bid = bank_ids[i];
        let b = match cached_b {
            Some((prev_id, prev_idx)) if prev_id == bid => prev_idx,
            _ => {
                let idx = raw_banks.binary_search(&bid).map_err(|_| {
                    DepositbetaError::NumericalInstability {
                        context: "twfe::build_panel_index",
                        detail: "raw bank binary_search failed".to_string(),
                    }
                })?;
                cached_b = Some((bid, idx));
                idx
            }
        };
        let tid = time_ids[i];
        let t = match cached_t {
            Some((prev_id, prev_idx)) if prev_id == tid => prev_idx,
            _ => {
                let idx = raw_times.binary_search(&tid).map_err(|_| {
                    DepositbetaError::NumericalInstability {
                        context: "twfe::build_panel_index",
                        detail: "raw time binary_search failed".to_string(),
                    }
                })?;
                cached_t = Some((tid, idx));
                idx
            }
        };
        raw_b_idx.push(b);
        raw_t_idx.push(t);
    }

    let mut active = vec![true; n_raw];
    if drop_singletons && mode != FixedEffectMode::PooledIntercept {
        let check_bank = matches!(
            mode,
            FixedEffectMode::BankOnly | FixedEffectMode::BankAndTime
        );
        let check_time = matches!(
            mode,
            FixedEffectMode::TimeOnly | FixedEffectMode::BankAndTime
        );

        let mut bank_counts = vec![0u32; raw_banks.len()];
        let mut time_counts = vec![0u32; raw_times.len()];

        loop {
            if check_bank {
                bank_counts.fill(0);
            }
            if check_time {
                time_counts.fill(0);
            }
            for i in 0..n_raw {
                if !active[i] {
                    continue;
                }
                if check_bank {
                    bank_counts[raw_b_idx[i]] += 1;
                }
                if check_time {
                    time_counts[raw_t_idx[i]] += 1;
                }
            }

            let mut dropped_this_pass = 0usize;
            for i in 0..n_raw {
                if !active[i] {
                    continue;
                }
                let bank_single = check_bank && bank_counts[raw_b_idx[i]] < 2;
                let time_single = check_time && time_counts[raw_t_idx[i]] < 2;
                if bank_single || time_single {
                    active[i] = false;
                    dropped_this_pass += 1;
                }
            }
            if dropped_this_pass == 0 {
                break;
            }
        }
    }

    let kept_indices: Vec<usize> = (0..n_raw).filter(|&i| active[i]).collect();
    let dropped_singletons = n_raw - kept_indices.len();
    if kept_indices.is_empty() {
        return Err(DepositbetaError::InsufficientDegreesOfFreedom {
            n_obs: 0,
            n_params: 0,
            n_fe: 0,
            detail: "all observations were dropped as singletons".to_string(),
        });
    }

    let (unique_bank_ids, unique_time_ids, bank_idx, time_idx) = if dropped_singletons == 0 {
        (raw_banks, raw_times, raw_b_idx, raw_t_idx)
    } else {
        let mut bank_remap = vec![usize::MAX; raw_banks.len()];
        let mut unique_bank_ids = Vec::with_capacity(raw_banks.len());
        let mut bank_used = vec![false; raw_banks.len()];
        let mut time_used = vec![false; raw_times.len()];
        for &orig in &kept_indices {
            bank_used[raw_b_idx[orig]] = true;
            time_used[raw_t_idx[orig]] = true;
        }
        for (raw_i, &used) in bank_used.iter().enumerate() {
            if used {
                bank_remap[raw_i] = unique_bank_ids.len();
                unique_bank_ids.push(raw_banks[raw_i]);
            }
        }
        let mut time_remap = vec![usize::MAX; raw_times.len()];
        let mut unique_time_ids = Vec::with_capacity(raw_times.len());
        for (raw_i, &used) in time_used.iter().enumerate() {
            if used {
                time_remap[raw_i] = unique_time_ids.len();
                unique_time_ids.push(raw_times[raw_i]);
            }
        }

        let n_kept = kept_indices.len();
        let mut bank_idx = Vec::with_capacity(n_kept);
        let mut time_idx = Vec::with_capacity(n_kept);
        for &orig in &kept_indices {
            bank_idx.push(bank_remap[raw_b_idx[orig]]);
            time_idx.push(time_remap[raw_t_idx[orig]]);
        }
        (unique_bank_ids, unique_time_ids, bank_idx, time_idx)
    };

    let n_banks = unique_bank_ids.len();
    let n_times = unique_time_ids.len();

    // Compute exact connected components C of the bipartite bank-time graph.
    let mut uf = UnionFind::new(n_banks + n_times);
    for (&b, &t) in bank_idx.iter().zip(time_idx.iter()) {
        uf.union(b, n_banks + t);
    }
    let mut seen_root = vec![false; n_banks + n_times];
    let mut connected_components = 0usize;
    for node in 0..(n_banks + n_times) {
        let root = uf.find(node);
        if !seen_root[root] {
            seen_root[root] = true;
            connected_components += 1;
        }
    }

    let absorbed_dof = match mode {
        FixedEffectMode::PooledIntercept => 1,
        FixedEffectMode::BankOnly => n_banks,
        FixedEffectMode::TimeOnly => n_times,
        FixedEffectMode::BankAndTime => n_banks + n_times - connected_components,
    };

    Ok(PanelIndex {
        kept_indices,
        dropped_singletons,
        bank_idx,
        time_idx,
        unique_bank_ids,
        unique_time_ids,
        connected_components,
        absorbed_dof,
    })
}

/// Precomputed per-group inverse total weights and compact `u32` group indices
/// for high-bandwidth L2-resident Neumaier group demeaning.
struct GroupBuffers {
    b_idx_u32: Vec<u32>,
    t_idx_u32: Vec<u32>,
    /// Scale-normalized copy of weights when raw weights fall outside `[1e-80, 1e80]`,
    /// guaranteeing overflow/underflow immunity in weighted inner products and group sums.
    scaled_weights: Option<Vec<f64>>,
    inv_bank_w: Vec<f64>,
    inv_time_w: Vec<f64>,
    inv_total_w: f64,
    bank_sums: Vec<NeumaierSum>,
    time_sums: Vec<NeumaierSum>,
    bank_means: Vec<f64>,
    time_means: Vec<f64>,
}

impl GroupBuffers {
    fn new(index: &PanelIndex, weights: Option<&[f64]>) -> Self {
        let n_banks = index.unique_bank_ids.len();
        let n_times = index.unique_time_ids.len();

        let scaled_weights = weights.and_then(|w| {
            let max_w = w.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
            if max_w > 0.0 && !(1e-80..=1e80).contains(&max_w) {
                let inv_max = 1.0 / max_w;
                Some(w.iter().map(|&x| x * inv_max).collect::<Vec<f64>>())
            } else {
                None
            }
        });
        let eff_weights = scaled_weights.as_deref().or(weights);

        let mut bank_w = vec![NeumaierSum::new(); n_banks];
        let mut time_w = vec![NeumaierSum::new(); n_times];
        let mut total_w = NeumaierSum::new();

        match eff_weights {
            Some(w) => {
                for ((&b, &t), &wi) in index
                    .bank_idx
                    .iter()
                    .zip(index.time_idx.iter())
                    .zip(w.iter())
                {
                    bank_w[b].add(wi);
                    time_w[t].add(wi);
                    total_w.add(wi);
                }
            }
            None => {
                for (&b, &t) in index.bank_idx.iter().zip(index.time_idx.iter()) {
                    bank_w[b].add(1.0);
                    time_w[t].add(1.0);
                    total_w.add(1.0);
                }
            }
        }

        let inv_bank_w = bank_w
            .iter()
            .map(|s| {
                let t = s.total();
                if t > 0.0 {
                    1.0 / t
                } else {
                    0.0
                }
            })
            .collect();
        let inv_time_w = time_w
            .iter()
            .map(|s| {
                let t = s.total();
                if t > 0.0 {
                    1.0 / t
                } else {
                    0.0
                }
            })
            .collect();
        let tot = total_w.total();
        let inv_total_w = if tot > 0.0 { 1.0 / tot } else { 0.0 };

        let b_idx_u32: Vec<u32> = index.bank_idx.iter().map(|&b| b as u32).collect();
        let t_idx_u32: Vec<u32> = index.time_idx.iter().map(|&t| t as u32).collect();

        Self {
            b_idx_u32,
            t_idx_u32,
            scaled_weights,
            inv_bank_w,
            inv_time_w,
            inv_total_w,
            bank_sums: vec![NeumaierSum::new(); n_banks],
            time_sums: vec![NeumaierSum::new(); n_times],
            bank_means: vec![0.0; n_banks],
            time_means: vec![0.0; n_times],
        }
    }

    fn apply_m_global(&self, v: &mut [f64], weights: Option<&[f64]>) {
        let weighted_total = match weights {
            Some(w) => dot_unrolled4(w, v),
            None => sum_unrolled4(v),
        };
        let mean = weighted_total * self.inv_total_w;
        let mut vc = v.chunks_exact_mut(4);
        for chunk in &mut vc {
            chunk[0] -= mean;
            chunk[1] -= mean;
            chunk[2] -= mean;
            chunk[3] -= mean;
        }
        for vi in vc.into_remainder() {
            *vi -= mean;
        }
    }

    fn apply_m_bank(&mut self, v: &mut [f64], weights: Option<&[f64]>) {
        self.bank_sums.fill(NeumaierSum::new());
        match weights {
            Some(w) => {
                for ((&b, &vi), &wi) in self.b_idx_u32.iter().zip(v.iter()).zip(w.iter()) {
                    self.bank_sums[b as usize].add(wi * vi);
                }
            }
            None => {
                for (&b, &vi) in self.b_idx_u32.iter().zip(v.iter()) {
                    self.bank_sums[b as usize].add(vi);
                }
            }
        }
        for ((dst, sum), &inv_w) in self
            .bank_means
            .iter_mut()
            .zip(self.bank_sums.iter())
            .zip(self.inv_bank_w.iter())
        {
            *dst = sum.total() * inv_w;
        }
        for (&b, vi) in self.b_idx_u32.iter().zip(v.iter_mut()) {
            *vi -= self.bank_means[b as usize];
        }
    }

    fn apply_m_time(&mut self, v: &mut [f64], weights: Option<&[f64]>) {
        self.time_sums.fill(NeumaierSum::new());
        match weights {
            Some(w) => {
                for ((&t, &vi), &wi) in self.t_idx_u32.iter().zip(v.iter()).zip(w.iter()) {
                    self.time_sums[t as usize].add(wi * vi);
                }
            }
            None => {
                for (&t, &vi) in self.t_idx_u32.iter().zip(v.iter()) {
                    self.time_sums[t as usize].add(vi);
                }
            }
        }
        for ((dst, sum), &inv_w) in self
            .time_means
            .iter_mut()
            .zip(self.time_sums.iter())
            .zip(self.inv_time_w.iter())
        {
            *dst = sum.total() * inv_w;
        }
        for (&t, vi) in self.t_idx_u32.iter().zip(v.iter_mut()) {
            *vi -= self.time_means[t as usize];
        }
    }

    /// Computes $\max(\|P_I v\|_\infty, \|P_T v\|_\infty)$ (restricted to active FE dimensions)
    /// using a single fused pass over `v` in two-way FE mode.
    fn max_group_mean_residual(
        &mut self,
        v: &[f64],
        weights: Option<&[f64]>,
        mode: FixedEffectMode,
    ) -> f64 {
        let mut max_res = 0.0_f64;
        match mode {
            FixedEffectMode::PooledIntercept => {
                let weighted_total = match weights {
                    Some(w) => dot_unrolled4(w, v),
                    None => sum_unrolled4(v),
                };
                let m = (weighted_total * self.inv_total_w).abs();
                max_res = if m.is_finite() { m } else { f64::INFINITY };
            }
            FixedEffectMode::BankOnly => {
                self.bank_sums.fill(NeumaierSum::new());
                match weights {
                    Some(w) => {
                        for ((&b, &vi), &wi) in self.b_idx_u32.iter().zip(v.iter()).zip(w.iter()) {
                            self.bank_sums[b as usize].add(wi * vi);
                        }
                    }
                    None => {
                        for (&b, &vi) in self.b_idx_u32.iter().zip(v.iter()) {
                            self.bank_sums[b as usize].add(vi);
                        }
                    }
                }
                for (s, &inv_w) in self.bank_sums.iter().zip(self.inv_bank_w.iter()) {
                    let m = (s.total() * inv_w).abs();
                    if !m.is_finite() {
                        return f64::INFINITY;
                    }
                    if m > max_res {
                        max_res = m;
                    }
                }
            }
            FixedEffectMode::TimeOnly => {
                self.time_sums.fill(NeumaierSum::new());
                match weights {
                    Some(w) => {
                        for ((&t, &vi), &wi) in self.t_idx_u32.iter().zip(v.iter()).zip(w.iter()) {
                            self.time_sums[t as usize].add(wi * vi);
                        }
                    }
                    None => {
                        for (&t, &vi) in self.t_idx_u32.iter().zip(v.iter()) {
                            self.time_sums[t as usize].add(vi);
                        }
                    }
                }
                for (s, &inv_w) in self.time_sums.iter().zip(self.inv_time_w.iter()) {
                    let m = (s.total() * inv_w).abs();
                    if !m.is_finite() {
                        return f64::INFINITY;
                    }
                    if m > max_res {
                        max_res = m;
                    }
                }
            }
            FixedEffectMode::BankAndTime => {
                self.bank_sums.fill(NeumaierSum::new());
                self.time_sums.fill(NeumaierSum::new());
                match weights {
                    Some(w) => {
                        for (((&b, &t), &vi), &wi) in self
                            .b_idx_u32
                            .iter()
                            .zip(self.t_idx_u32.iter())
                            .zip(v.iter())
                            .zip(w.iter())
                        {
                            let wv = wi * vi;
                            self.bank_sums[b as usize].add(wv);
                            self.time_sums[t as usize].add(wv);
                        }
                    }
                    None => {
                        for ((&b, &t), &vi) in self
                            .b_idx_u32
                            .iter()
                            .zip(self.t_idx_u32.iter())
                            .zip(v.iter())
                        {
                            self.bank_sums[b as usize].add(vi);
                            self.time_sums[t as usize].add(vi);
                        }
                    }
                }
                for (s, &inv_w) in self.bank_sums.iter().zip(self.inv_bank_w.iter()) {
                    let m = (s.total() * inv_w).abs();
                    if !m.is_finite() {
                        return f64::INFINITY;
                    }
                    if m > max_res {
                        max_res = m;
                    }
                }
                for (s, &inv_w) in self.time_sums.iter().zip(self.inv_time_w.iter()) {
                    let m = (s.total() * inv_w).abs();
                    if !m.is_finite() {
                        return f64::INFINITY;
                    }
                    if m > max_res {
                        max_res = m;
                    }
                }
            }
        }

        max_res
    }

    /// Pre-computes bank group means into `self.bank_means` (used to seed fused AP iterations).
    fn compute_bank_means(&mut self, v: &[f64], weights: Option<&[f64]>) {
        self.bank_sums.fill(NeumaierSum::new());
        match weights {
            Some(w) => {
                for ((&b, &vi), &wi) in self.b_idx_u32.iter().zip(v.iter()).zip(w.iter()) {
                    self.bank_sums[b as usize].add(wi * vi);
                }
            }
            None => {
                for (&b, &vi) in self.b_idx_u32.iter().zip(v.iter()) {
                    self.bank_sums[b as usize].add(vi);
                }
            }
        }
        for ((dst, sum), &inv_w) in self
            .bank_means
            .iter_mut()
            .zip(self.bank_sums.iter())
            .zip(self.inv_bank_w.iter())
        {
            *dst = sum.total() * inv_w;
        }
    }

    /// Executes one fused Gauss–Seidel alternating-projection iteration ($v \leftarrow M_T M_I v$)
    /// in two streaming passes (instead of five) while refreshing `self.bank_means` for the next
    /// iteration and returning $\max_b |(P_I v)_b|$.
    fn apply_fused_ap_step(&mut self, v: &mut [f64], weights: Option<&[f64]>) -> f64 {
        // Pass 1: subtract bank means and accumulate time sums simultaneously.
        self.time_sums.fill(NeumaierSum::new());
        match weights {
            Some(w) => {
                for (((&b, &t), vi), &wi) in self
                    .b_idx_u32
                    .iter()
                    .zip(self.t_idx_u32.iter())
                    .zip(v.iter_mut())
                    .zip(w.iter())
                {
                    *vi -= self.bank_means[b as usize];
                    self.time_sums[t as usize].add(wi * *vi);
                }
            }
            None => {
                for ((&b, &t), vi) in self
                    .b_idx_u32
                    .iter()
                    .zip(self.t_idx_u32.iter())
                    .zip(v.iter_mut())
                {
                    *vi -= self.bank_means[b as usize];
                    self.time_sums[t as usize].add(*vi);
                }
            }
        }
        for ((dst, sum), &inv_w) in self
            .time_means
            .iter_mut()
            .zip(self.time_sums.iter())
            .zip(self.inv_time_w.iter())
        {
            *dst = sum.total() * inv_w;
        }

        // Pass 2: subtract time means and accumulate next bank means + infinity-norm residual.
        self.bank_sums.fill(NeumaierSum::new());
        match weights {
            Some(w) => {
                for (((&b, &t), vi), &wi) in self
                    .b_idx_u32
                    .iter()
                    .zip(self.t_idx_u32.iter())
                    .zip(v.iter_mut())
                    .zip(w.iter())
                {
                    *vi -= self.time_means[t as usize];
                    self.bank_sums[b as usize].add(wi * *vi);
                }
            }
            None => {
                for ((&b, &t), vi) in self
                    .b_idx_u32
                    .iter()
                    .zip(self.t_idx_u32.iter())
                    .zip(v.iter_mut())
                {
                    *vi -= self.time_means[t as usize];
                    self.bank_sums[b as usize].add(*vi);
                }
            }
        }
        let mut max_bank_res = 0.0_f64;
        for ((dst, sum), &inv_w) in self
            .bank_means
            .iter_mut()
            .zip(self.bank_sums.iter())
            .zip(self.inv_bank_w.iter())
        {
            let m = sum.total() * inv_w;
            *dst = m;
            let am = m.abs();
            if !am.is_finite() {
                return f64::INFINITY;
            }
            if am > max_bank_res {
                max_bank_res = am;
            }
        }
        max_bank_res
    }

    /// Computes combined group components `(bank_means, time_means)` for the exact symmetric
    /// Kaczmarz operator $L p = p - M_I M_T M_I p = (P_I p - P_I P_T M_I p) + P_T M_I p$
    /// without touching any $N$-element scratch buffer.
    fn compute_kaczmarz_components(&mut self, p: &[f64], weights: Option<&[f64]>) {
        // 1. m_b1 = P_I p
        self.compute_bank_means(p, weights);

        // 2. m_t = P_T (p - m_b1)
        self.time_sums.fill(NeumaierSum::new());
        match weights {
            Some(w) => {
                for (((&b, &t), &pi), &wi) in self
                    .b_idx_u32
                    .iter()
                    .zip(self.t_idx_u32.iter())
                    .zip(p.iter())
                    .zip(w.iter())
                {
                    self.time_sums[t as usize].add(wi * (pi - self.bank_means[b as usize]));
                }
            }
            None => {
                for ((&b, &t), &pi) in self
                    .b_idx_u32
                    .iter()
                    .zip(self.t_idx_u32.iter())
                    .zip(p.iter())
                {
                    self.time_sums[t as usize].add(pi - self.bank_means[b as usize]);
                }
            }
        }
        for ((dst, sum), &inv_w) in self
            .time_means
            .iter_mut()
            .zip(self.time_sums.iter())
            .zip(self.inv_time_w.iter())
        {
            *dst = sum.total() * inv_w;
        }

        // 3. m_b2 = P_I m_t (reads only u32 indices + L1-resident time_means, not p!)
        self.bank_sums.fill(NeumaierSum::new());
        match weights {
            Some(w) => {
                for ((&b, &t), &wi) in self
                    .b_idx_u32
                    .iter()
                    .zip(self.t_idx_u32.iter())
                    .zip(w.iter())
                {
                    self.bank_sums[b as usize].add(wi * self.time_means[t as usize]);
                }
            }
            None => {
                for (&b, &t) in self.b_idx_u32.iter().zip(self.t_idx_u32.iter()) {
                    self.bank_sums[b as usize].add(self.time_means[t as usize]);
                }
            }
        }
        for ((dst, sum), &inv_w) in self
            .bank_means
            .iter_mut()
            .zip(self.bank_sums.iter())
            .zip(self.inv_bank_w.iter())
        {
            *dst -= sum.total() * inv_w;
        }
    }

    /// Evaluates symmetric Kaczmarz operator $q = L p = p - M_I M_T M_I p$.
    fn apply_kaczmarz_l(&mut self, p: &[f64], out: &mut [f64], weights: Option<&[f64]>) {
        self.compute_kaczmarz_components(p, weights);
        for ((&b, &t), dst) in self
            .b_idx_u32
            .iter()
            .zip(self.t_idx_u32.iter())
            .zip(out.iter_mut())
        {
            *dst = self.bank_means[b as usize] + self.time_means[t as usize];
        }
    }

    /// Evaluates symmetric Kaczmarz operator $q = L p = p - M_I M_T M_I p$ and fuses the
    /// block-compensated 4x-unrolled inner product $\langle p, q \rangle_W$ into the write pass.
    fn apply_kaczmarz_l_and_dot(
        &mut self,
        p: &[f64],
        out: &mut [f64],
        weights: Option<&[f64]>,
    ) -> f64 {
        const BLK: usize = 256;
        self.compute_kaczmarz_components(p, weights);

        let n = out.len();
        let b_means = &self.bank_means;
        let t_means = &self.time_means;
        let mut outer = NeumaierSum::new();

        match weights {
            Some(w) => {
                let mut start = 0usize;
                while start < n {
                    let end = (start + BLK).min(n);
                    let mut bc = self.b_idx_u32[start..end].chunks_exact(4);
                    let mut tc = self.t_idx_u32[start..end].chunks_exact(4);
                    let mut pc = p[start..end].chunks_exact(4);
                    let mut oc = out[start..end].chunks_exact_mut(4);
                    let mut wc = w[start..end].chunks_exact(4);
                    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                    for ((((bs, ts), ps), os), ws) in (&mut bc)
                        .zip(&mut tc)
                        .zip(&mut pc)
                        .zip(&mut oc)
                        .zip(&mut wc)
                    {
                        let q0 = b_means[bs[0] as usize] + t_means[ts[0] as usize];
                        let q1 = b_means[bs[1] as usize] + t_means[ts[1] as usize];
                        let q2 = b_means[bs[2] as usize] + t_means[ts[2] as usize];
                        let q3 = b_means[bs[3] as usize] + t_means[ts[3] as usize];
                        os[0] = q0;
                        os[1] = q1;
                        os[2] = q2;
                        os[3] = q3;
                        s0 += ws[0] * ps[0] * q0;
                        s1 += ws[1] * ps[1] * q1;
                        s2 += ws[2] * ps[2] * q2;
                        s3 += ws[3] * ps[3] * q3;
                    }
                    let mut blk_sum = (s0 + s1) + (s2 + s3);
                    for ((((&b, &t), &pv), ov), &wv) in bc
                        .remainder()
                        .iter()
                        .zip(tc.remainder().iter())
                        .zip(pc.remainder().iter())
                        .zip(oc.into_remainder().iter_mut())
                        .zip(wc.remainder().iter())
                    {
                        let qv = b_means[b as usize] + t_means[t as usize];
                        *ov = qv;
                        blk_sum += wv * pv * qv;
                    }
                    outer.add(blk_sum);
                    start = end;
                }
            }
            None => {
                let mut start = 0usize;
                while start < n {
                    let end = (start + BLK).min(n);
                    let mut bc = self.b_idx_u32[start..end].chunks_exact(4);
                    let mut tc = self.t_idx_u32[start..end].chunks_exact(4);
                    let mut pc = p[start..end].chunks_exact(4);
                    let mut oc = out[start..end].chunks_exact_mut(4);
                    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                    for (((bs, ts), ps), os) in (&mut bc).zip(&mut tc).zip(&mut pc).zip(&mut oc) {
                        let q0 = b_means[bs[0] as usize] + t_means[ts[0] as usize];
                        let q1 = b_means[bs[1] as usize] + t_means[ts[1] as usize];
                        let q2 = b_means[bs[2] as usize] + t_means[ts[2] as usize];
                        let q3 = b_means[bs[3] as usize] + t_means[ts[3] as usize];
                        os[0] = q0;
                        os[1] = q1;
                        os[2] = q2;
                        os[3] = q3;
                        s0 += ps[0] * q0;
                        s1 += ps[1] * q1;
                        s2 += ps[2] * q2;
                        s3 += ps[3] * q3;
                    }
                    let mut blk_sum = (s0 + s1) + (s2 + s3);
                    for (((&b, &t), &pv), ov) in bc
                        .remainder()
                        .iter()
                        .zip(tc.remainder().iter())
                        .zip(pc.remainder().iter())
                        .zip(oc.into_remainder().iter_mut())
                    {
                        let qv = b_means[b as usize] + t_means[t as usize];
                        *ov = qv;
                        blk_sum += pv * qv;
                    }
                    outer.add(blk_sum);
                    start = end;
                }
            }
        }
        outer.total()
    }
}

#[inline]
fn weighted_inner(a: &[f64], b: &[f64], weights: Option<&[f64]>) -> f64 {
    match weights {
        Some(w) => weighted_dot_unrolled4(a, b, w),
        None => dot_unrolled4(a, b),
    }
}

#[inline]
fn weighted_norm(v: &[f64], weights: Option<&[f64]>) -> f64 {
    let nsq = match weights {
        Some(w) => weighted_norm_sq_unrolled4(v, w),
        None => norm_sq_unrolled4(v),
    };
    nsq.max(0.0).sqrt()
}

fn validate_twfe_config(config: &TwfeConfig) -> Result<()> {
    if !config.tolerance.is_finite() || config.tolerance <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "tolerance",
            message: format!("expected finite tolerance > 0, got {}", config.tolerance),
        });
    }
    if config.max_iterations == 0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "max_iterations",
            message: "expected max_iterations >= 1".to_string(),
        });
    }
    if !config.collinearity_tol.is_finite() || config.collinearity_tol < 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "collinearity_tol",
            message: format!(
                "expected finite collinearity_tol >= 0, got {}",
                config.collinearity_tol
            ),
        });
    }
    Ok(())
}

fn validate_weights(
    weights: Option<&[f64]>,
    expected_len: usize,
    context: &'static str,
) -> Result<()> {
    if let Some(w) = weights {
        if w.len() != expected_len {
            return Err(DepositbetaError::DimensionMismatch {
                expected: expected_len,
                actual: w.len(),
                context,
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
    Ok(())
}

/// Reusable zero-allocation projection workspace holding group weights and
/// Symmetric Kaczmarz Conjugate Gradient vector buffers across repeated column or bootstrap projections.
pub struct ProjectionWorkspace {
    buf: GroupBuffers,
    x_cg: Vec<f64>,
    r_cg: Vec<f64>,
    p_cg: Vec<f64>,
    q_cg: Vec<f64>,
}

impl ProjectionWorkspace {
    /// Creates a pre-allocated projection workspace for `index` and `weights`.
    pub fn new(index: &PanelIndex, weights: Option<&[f64]>) -> Self {
        let n = index.kept_indices.len();
        Self {
            buf: GroupBuffers::new(index, weights),
            x_cg: vec![0.0; n],
            r_cg: vec![0.0; n],
            p_cg: vec![0.0; n],
            q_cg: vec![0.0; n],
        }
    }

    /// Projects `v` onto $\operatorname{col}(D)^\perp$ in-place into pre-allocated `v_tilde`
    /// with zero heap allocations on normal scales, normalizing extreme scales (`|v| < 1e-80`
    /// or `|v| > 1e80`) transparently to eliminate overflow/underflow in CG inner products.
    /// Returns `(iterations_used, max_group_mean_residual)`.
    pub fn project_into(
        &mut self,
        index: &PanelIndex,
        v: &[f64],
        v_tilde: &mut [f64],
        weights: Option<&[f64]>,
        config: &TwfeConfig,
    ) -> Result<(usize, f64)> {
        validate_twfe_config(config)?;
        let expected_n = self.buf.b_idx_u32.len();
        if index.kept_indices.len() != expected_n {
            return Err(DepositbetaError::DimensionMismatch {
                expected: expected_n,
                actual: index.kept_indices.len(),
                context: "twfe::ProjectionWorkspace::project_into (index)",
            });
        }
        let n = v.len();
        if n != expected_n {
            return Err(DepositbetaError::DimensionMismatch {
                expected: expected_n,
                actual: n,
                context: "twfe::ProjectionWorkspace::project_into (v)",
            });
        }
        if v_tilde.len() != expected_n {
            return Err(DepositbetaError::DimensionMismatch {
                expected: expected_n,
                actual: v_tilde.len(),
                context: "twfe::ProjectionWorkspace::project_into (v_tilde)",
            });
        }
        validate_weights(
            weights,
            expected_n,
            "twfe::ProjectionWorkspace::project_into (weights)",
        )?;
        let mut v_inf = 0.0_f64;
        for (idx, &x) in v.iter().enumerate() {
            if !x.is_finite() {
                return Err(DepositbetaError::NonFiniteValue {
                    field: "v",
                    index: idx,
                });
            }
            let ax = x.abs();
            if ax > v_inf {
                v_inf = ax;
            }
        }
        if v_inf == 0.0 {
            v_tilde.fill(0.0);
            return Ok((0, 0.0));
        }

        // Normalize extreme vector magnitudes so inner products <r, r>_W never overflow or underflow.
        let (v_owned, v_scale): (Option<Vec<f64>>, f64) = if !(1e-80..=1e80).contains(&v_inf) {
            let inv = 1.0 / v_inf;
            (Some(v.iter().map(|&x| x * inv).collect()), v_inf)
        } else {
            (None, 1.0)
        };
        let v_work: &[f64] = v_owned.as_deref().unwrap_or(v);
        let work_inf = if v_owned.is_some() { 1.0 } else { v_inf };
        let scaled_w_owned = self.buf.scaled_weights.clone();
        let eff_weights: Option<&[f64]> = scaled_w_owned.as_deref().or(weights);

        v_tilde.copy_from_slice(v_work);

        match config.mode {
            FixedEffectMode::PooledIntercept => {
                self.buf.apply_m_global(v_tilde, eff_weights);
                let res = self
                    .buf
                    .max_group_mean_residual(v_tilde, eff_weights, config.mode);
                if v_scale != 1.0 {
                    for x in v_tilde.iter_mut() {
                        *x *= v_scale;
                    }
                }
                return Ok((1, res * v_scale));
            }
            FixedEffectMode::BankOnly => {
                self.buf.apply_m_bank(v_tilde, eff_weights);
                let res = self
                    .buf
                    .max_group_mean_residual(v_tilde, eff_weights, config.mode);
                if v_scale != 1.0 {
                    for x in v_tilde.iter_mut() {
                        *x *= v_scale;
                    }
                }
                return Ok((1, res * v_scale));
            }
            FixedEffectMode::TimeOnly => {
                self.buf.apply_m_time(v_tilde, eff_weights);
                let res = self
                    .buf
                    .max_group_mean_residual(v_tilde, eff_weights, config.mode);
                if v_scale != 1.0 {
                    for x in v_tilde.iter_mut() {
                        *x *= v_scale;
                    }
                }
                return Ok((1, res * v_scale));
            }
            FixedEffectMode::BankAndTime => {}
        }

        let target = config.tolerance * work_inf;

        let result = match config.algorithm {
            ProjectionAlgorithm::AlternatingProjections => {
                self.buf.compute_bank_means(v_tilde, eff_weights);
                let mut last_res = f64::INFINITY;
                let mut done = None;
                for iter in 1..=config.max_iterations {
                    let bank_res = self.buf.apply_fused_ap_step(v_tilde, eff_weights);
                    last_res = bank_res;
                    if !bank_res.is_finite() {
                        return Err(DepositbetaError::NumericalInstability {
                            context: "twfe::AlternatingProjections",
                            detail: format!("non-finite AP residual at iteration {iter}"),
                        });
                    }
                    if bank_res <= target {
                        let exact_res =
                            self.buf
                                .max_group_mean_residual(v_tilde, eff_weights, config.mode);
                        last_res = exact_res;
                        if exact_res <= target {
                            done = Some((iter, exact_res));
                            break;
                        }
                    }
                }
                match done {
                    Some(pair) => Ok(pair),
                    None => Err(DepositbetaError::ConvergenceFailure {
                        algorithm: "twfe::AlternatingProjections",
                        iterations: config.max_iterations,
                        residual: last_res * v_scale,
                        tolerance: target * v_scale,
                    }),
                }
            }
            ProjectionAlgorithm::SymmetricKaczmarzCg => {
                if self.x_cg.len() != n {
                    self.x_cg.resize(n, 0.0);
                    self.r_cg.resize(n, 0.0);
                    self.p_cg.resize(n, 0.0);
                    self.q_cg.resize(n, 0.0);
                }

                let init_res = self
                    .buf
                    .max_group_mean_residual(v_tilde, eff_weights, config.mode);
                if init_res <= target {
                    Ok((0, init_res))
                } else {
                    self.x_cg.fill(0.0);
                    // r^(0) = L v = v - M_I M_T M_I v.
                    self.buf
                        .apply_kaczmarz_l(v_work, &mut self.r_cg, eff_weights);
                    self.p_cg.copy_from_slice(&self.r_cg);
                    let mut r_r = weighted_inner(&self.r_cg, &self.r_cg, eff_weights);
                    let r_r_init = r_r;
                    let mut last_res = init_res;
                    let mut done = None;

                    for iter in 1..=config.max_iterations {
                        if !r_r.is_finite() {
                            return Err(DepositbetaError::NumericalInstability {
                                context: "twfe::SymmetricKaczmarzCg",
                                detail: format!("non-finite CG residual norm at iteration {iter}"),
                            });
                        }
                        if r_r <= 0.0 {
                            last_res =
                                self.buf
                                    .max_group_mean_residual(v_tilde, eff_weights, config.mode);
                            if last_res <= target {
                                done = Some((iter - 1, last_res));
                                break;
                            }
                            self.buf
                                .apply_kaczmarz_l(v_tilde, &mut self.r_cg, eff_weights);
                            self.p_cg.copy_from_slice(&self.r_cg);
                            r_r = weighted_inner(&self.r_cg, &self.r_cg, eff_weights);
                            if r_r <= 0.0 {
                                self.buf.apply_m_bank(v_tilde, eff_weights);
                                self.buf.apply_m_time(v_tilde, eff_weights);
                                last_res = self.buf.max_group_mean_residual(
                                    v_tilde,
                                    eff_weights,
                                    config.mode,
                                );
                                if last_res <= target {
                                    done = Some((iter, last_res));
                                    break;
                                }
                                return Err(DepositbetaError::ConvergenceFailure {
                                    algorithm: "twfe::SymmetricKaczmarzCg",
                                    iterations: iter,
                                    residual: last_res * v_scale,
                                    tolerance: target * v_scale,
                                });
                            }
                        }

                        let p_q = self.buf.apply_kaczmarz_l_and_dot(
                            &self.p_cg,
                            &mut self.q_cg,
                            eff_weights,
                        );
                        if !p_q.is_finite() {
                            return Err(DepositbetaError::NumericalInstability {
                                context: "twfe::SymmetricKaczmarzCg",
                                detail: format!("non-finite CG curvature at iteration {iter}"),
                            });
                        }
                        if p_q <= 1e-30 * r_r {
                            last_res =
                                self.buf
                                    .max_group_mean_residual(v_tilde, eff_weights, config.mode);
                            if last_res <= target {
                                done = Some((iter, last_res));
                                break;
                            }
                            self.buf
                                .apply_kaczmarz_l(v_tilde, &mut self.r_cg, eff_weights);
                            self.p_cg.copy_from_slice(&self.r_cg);
                            r_r = weighted_inner(&self.r_cg, &self.r_cg, eff_weights);
                            continue;
                        }

                        let alpha = r_r / p_q;
                        if !alpha.is_finite() {
                            return Err(DepositbetaError::NumericalInstability {
                                context: "twfe::SymmetricKaczmarzCg",
                                detail: format!("non-finite CG step size at iteration {iter}"),
                            });
                        }
                        // 4x-unrolled fused CG state update + block-compensated r_r_new reduction.
                        let r_r_new = {
                            const BLK: usize = 256;
                            let mut outer = NeumaierSum::new();
                            match eff_weights {
                                Some(w) => {
                                    let mut start = 0usize;
                                    while start < n {
                                        let end = (start + BLK).min(n);
                                        let mut xc = self.x_cg[start..end].chunks_exact_mut(4);
                                        let mut rc = self.r_cg[start..end].chunks_exact_mut(4);
                                        let mut vtc = v_tilde[start..end].chunks_exact_mut(4);
                                        let mut pc = self.p_cg[start..end].chunks_exact(4);
                                        let mut qc = self.q_cg[start..end].chunks_exact(4);
                                        let mut vc = v_work[start..end].chunks_exact(4);
                                        let mut wc = w[start..end].chunks_exact(4);
                                        let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                                        for ((((((xs, rs), vts), ps), qs), vs), ws) in (&mut xc)
                                            .zip(&mut rc)
                                            .zip(&mut vtc)
                                            .zip(&mut pc)
                                            .zip(&mut qc)
                                            .zip(&mut vc)
                                            .zip(&mut wc)
                                        {
                                            xs[0] += alpha * ps[0];
                                            xs[1] += alpha * ps[1];
                                            xs[2] += alpha * ps[2];
                                            xs[3] += alpha * ps[3];

                                            let r0 = rs[0] - alpha * qs[0];
                                            let r1 = rs[1] - alpha * qs[1];
                                            let r2 = rs[2] - alpha * qs[2];
                                            let r3 = rs[3] - alpha * qs[3];
                                            rs[0] = r0;
                                            rs[1] = r1;
                                            rs[2] = r2;
                                            rs[3] = r3;

                                            vts[0] = vs[0] - xs[0];
                                            vts[1] = vs[1] - xs[1];
                                            vts[2] = vs[2] - xs[2];
                                            vts[3] = vs[3] - xs[3];

                                            s0 += ws[0] * r0 * r0;
                                            s1 += ws[1] * r1 * r1;
                                            s2 += ws[2] * r2 * r2;
                                            s3 += ws[3] * r3 * r3;
                                        }
                                        let mut blk_sum = (s0 + s1) + (s2 + s3);
                                        for ((((((xv, rv), vtv), &pv), &qv), &vv), &wv) in xc
                                            .into_remainder()
                                            .iter_mut()
                                            .zip(rc.into_remainder().iter_mut())
                                            .zip(vtc.into_remainder().iter_mut())
                                            .zip(pc.remainder().iter())
                                            .zip(qc.remainder().iter())
                                            .zip(vc.remainder().iter())
                                            .zip(wc.remainder().iter())
                                        {
                                            *xv += alpha * pv;
                                            let r_new = *rv - alpha * qv;
                                            *rv = r_new;
                                            *vtv = vv - *xv;
                                            blk_sum += wv * r_new * r_new;
                                        }
                                        outer.add(blk_sum);
                                        start = end;
                                    }
                                }
                                None => {
                                    let mut start = 0usize;
                                    while start < n {
                                        let end = (start + BLK).min(n);
                                        let mut xc = self.x_cg[start..end].chunks_exact_mut(4);
                                        let mut rc = self.r_cg[start..end].chunks_exact_mut(4);
                                        let mut vtc = v_tilde[start..end].chunks_exact_mut(4);
                                        let mut pc = self.p_cg[start..end].chunks_exact(4);
                                        let mut qc = self.q_cg[start..end].chunks_exact(4);
                                        let mut vc = v_work[start..end].chunks_exact(4);
                                        let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                                        for (((((xs, rs), vts), ps), qs), vs) in (&mut xc)
                                            .zip(&mut rc)
                                            .zip(&mut vtc)
                                            .zip(&mut pc)
                                            .zip(&mut qc)
                                            .zip(&mut vc)
                                        {
                                            xs[0] += alpha * ps[0];
                                            xs[1] += alpha * ps[1];
                                            xs[2] += alpha * ps[2];
                                            xs[3] += alpha * ps[3];

                                            let r0 = rs[0] - alpha * qs[0];
                                            let r1 = rs[1] - alpha * qs[1];
                                            let r2 = rs[2] - alpha * qs[2];
                                            let r3 = rs[3] - alpha * qs[3];
                                            rs[0] = r0;
                                            rs[1] = r1;
                                            rs[2] = r2;
                                            rs[3] = r3;

                                            vts[0] = vs[0] - xs[0];
                                            vts[1] = vs[1] - xs[1];
                                            vts[2] = vs[2] - xs[2];
                                            vts[3] = vs[3] - xs[3];

                                            s0 += r0 * r0;
                                            s1 += r1 * r1;
                                            s2 += r2 * r2;
                                            s3 += r3 * r3;
                                        }
                                        let mut blk_sum = (s0 + s1) + (s2 + s3);
                                        for (((((xv, rv), vtv), &pv), &qv), &vv) in xc
                                            .into_remainder()
                                            .iter_mut()
                                            .zip(rc.into_remainder().iter_mut())
                                            .zip(vtc.into_remainder().iter_mut())
                                            .zip(pc.remainder().iter())
                                            .zip(qc.remainder().iter())
                                            .zip(vc.remainder().iter())
                                        {
                                            *xv += alpha * pv;
                                            let r_new = *rv - alpha * qv;
                                            *rv = r_new;
                                            *vtv = vv - *xv;
                                            blk_sum += r_new * r_new;
                                        }
                                        outer.add(blk_sum);
                                        start = end;
                                    }
                                }
                            }
                            outer.total()
                        };

                        last_res =
                            self.buf
                                .max_group_mean_residual(v_tilde, eff_weights, config.mode);
                        if !last_res.is_finite() || !r_r_new.is_finite() {
                            return Err(DepositbetaError::NumericalInstability {
                                context: "twfe::SymmetricKaczmarzCg",
                                detail: format!("non-finite CG iterate at iteration {iter}"),
                            });
                        }
                        if last_res <= target {
                            done = Some((iter, last_res));
                            break;
                        }

                        if r_r_new <= 1e-30 * r_r_init {
                            self.buf
                                .apply_kaczmarz_l(v_tilde, &mut self.r_cg, eff_weights);
                            self.p_cg.copy_from_slice(&self.r_cg);
                            r_r = weighted_inner(&self.r_cg, &self.r_cg, eff_weights);
                            if r_r <= 0.0 {
                                self.buf.apply_m_bank(v_tilde, eff_weights);
                                self.buf.apply_m_time(v_tilde, eff_weights);
                                for i in 0..n {
                                    self.x_cg[i] = v_work[i] - v_tilde[i];
                                }
                                last_res = self.buf.max_group_mean_residual(
                                    v_tilde,
                                    eff_weights,
                                    config.mode,
                                );
                                if last_res <= target {
                                    done = Some((iter, last_res));
                                    break;
                                }
                            }
                        } else {
                            let beta = r_r_new / r_r;
                            let mut pc = self.p_cg.chunks_exact_mut(4);
                            let mut rc = self.r_cg.chunks_exact(4);
                            for (ps, rs) in (&mut pc).zip(&mut rc) {
                                ps[0] = rs[0] + beta * ps[0];
                                ps[1] = rs[1] + beta * ps[1];
                                ps[2] = rs[2] + beta * ps[2];
                                ps[3] = rs[3] + beta * ps[3];
                            }
                            for (pv, &rv) in
                                pc.into_remainder().iter_mut().zip(rc.remainder().iter())
                            {
                                *pv = rv + beta * *pv;
                            }
                            r_r = r_r_new;
                        }
                    }

                    match done {
                        Some(pair) => Ok(pair),
                        None => Err(DepositbetaError::ConvergenceFailure {
                            algorithm: "twfe::SymmetricKaczmarzCg",
                            iterations: config.max_iterations,
                            residual: last_res * v_scale,
                            tolerance: target * v_scale,
                        }),
                    }
                }
            }
        }?;

        if v_scale != 1.0 {
            for x in v_tilde.iter_mut() {
                *x *= v_scale;
            }
        }
        Ok((result.0, result.1 * v_scale))
    }
}

/// Projects a single vector `v` onto $\operatorname{col}(D)^\perp$ for a prebuilt [`PanelIndex`].
///
/// Returns `(projected_vec, iterations_used, max_group_mean_residual)`.
pub fn project_vector(
    index: &PanelIndex,
    v: &[f64],
    weights: Option<&[f64]>,
    config: &TwfeConfig,
) -> Result<(Vec<f64>, usize, f64)> {
    validate_twfe_config(config)?;
    let n = index.kept_indices.len();
    if v.len() != n {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n,
            actual: v.len(),
            context: "twfe::project_vector (v)",
        });
    }
    for (idx, &val) in v.iter().enumerate() {
        if !val.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "v",
                index: idx,
            });
        }
    }
    validate_weights(weights, n, "twfe::project_vector (weights)")?;

    let mut ws = ProjectionWorkspace::new(index, weights);
    let mut out = vec![0.0; n];
    let (iters, res) = ws.project_into(index, v, &mut out, weights, config)?;
    Ok((out, iters, res))
}

/// Internal flat column-major demeaned result avoiding redundant row/column transpositions.
pub(crate) struct FlatDemeanedColumns {
    pub index: PanelIndex,
    /// Flat column-major projected buffer `[(k + 1) * n_kept]`: col 0 = `y_tilde`, cols `1..=k` = `X_tilde`.
    pub proj_cols_flat: Vec<f64>,
    pub weights: Option<Vec<f64>>,
    pub diagnostics: ProjectionDiagnostics,
}

/// Projects a pre-extracted flat column-major buffer `[y_kept | x_col_0 | ... | x_col_{k-1}]`
/// onto $\operatorname{col}(D)^\perp$ across `std::thread::scope` worker threads.
pub(crate) fn demean_flat_columns(
    index: PanelIndex,
    raw_cols_flat: &[f64],
    k: usize,
    kept_weights: Option<Vec<f64>>,
    config: &TwfeConfig,
) -> Result<FlatDemeanedColumns> {
    validate_twfe_config(config)?;
    let n_kept = index.kept_indices.len();
    let total_cols = k + 1;
    let w_ref = kept_weights.as_deref();

    let orig_norms: Vec<f64> = (0..k)
        .map(|j| weighted_norm(&raw_cols_flat[(j + 1) * n_kept..(j + 2) * n_kept], w_ref))
        .collect();

    let avail = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    let n_threads = if config.num_threads == 0 {
        avail.min(total_cols).max(1)
    } else {
        config.num_threads.min(total_cols).max(1)
    };

    let mut proj_cols_flat = vec![0.0; total_cols * n_kept];
    let mut col_stats: Vec<Option<Result<(usize, f64)>>> = (0..total_cols).map(|_| None).collect();

    if n_threads <= 1 {
        let mut ws = ProjectionWorkspace::new(&index, w_ref);
        for col_idx in 0..total_cols {
            let in_slice = &raw_cols_flat[col_idx * n_kept..(col_idx + 1) * n_kept];
            let out_slice = &mut proj_cols_flat[col_idx * n_kept..(col_idx + 1) * n_kept];
            col_stats[col_idx] = Some(ws.project_into(&index, in_slice, out_slice, w_ref, config));
        }
    } else {
        let chunk_cols = total_cols.div_ceil(n_threads);
        let chunk_elems = chunk_cols * n_kept;
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for ((chunk_idx, out_chunk), stat_chunk) in proj_cols_flat
                .chunks_mut(chunk_elems)
                .enumerate()
                .zip(col_stats.chunks_mut(chunk_cols))
            {
                let start_col = chunk_idx * chunk_cols;
                let n_local_cols = stat_chunk.len();
                let in_chunk =
                    &raw_cols_flat[start_col * n_kept..(start_col + n_local_cols) * n_kept];
                let idx_ref = &index;
                let cfg_ref = config;
                handles.push(scope.spawn(move || {
                    let mut ws = ProjectionWorkspace::new(idx_ref, w_ref);
                    for local_c in 0..n_local_cols {
                        let in_col = &in_chunk[local_c * n_kept..(local_c + 1) * n_kept];
                        let out_col = &mut out_chunk[local_c * n_kept..(local_c + 1) * n_kept];
                        stat_chunk[local_c] =
                            Some(ws.project_into(idx_ref, in_col, out_col, w_ref, cfg_ref));
                    }
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });
    }

    let mut max_iterations_used = 0usize;
    let mut total_iterations = 0usize;
    let mut max_orthogonality_residual = 0.0_f64;

    for slot in col_stats {
        let (iters, orth_res) = slot.ok_or_else(|| DepositbetaError::NumericalInstability {
            context: "twfe::demean_flat_columns",
            detail: "missing projected column result from worker thread".to_string(),
        })??;
        if iters > max_iterations_used {
            max_iterations_used = iters;
        }
        total_iterations += iters;
        if orth_res > max_orthogonality_residual {
            max_orthogonality_residual = orth_res;
        }
    }

    let mut relative_column_norms = Vec::with_capacity(k);
    let mut collinear_columns = Vec::new();
    for (j, &orig) in orig_norms.iter().enumerate() {
        let proj = weighted_norm(&proj_cols_flat[(j + 1) * n_kept..(j + 2) * n_kept], w_ref);
        let rel = if orig > 0.0 { proj / orig } else { 0.0 };
        relative_column_norms.push(rel);
        if rel <= config.collinearity_tol {
            collinear_columns.push(j);
        }
    }

    Ok(FlatDemeanedColumns {
        index,
        proj_cols_flat,
        weights: kept_weights,
        diagnostics: ProjectionDiagnostics {
            max_iterations_used,
            total_iterations,
            max_orthogonality_residual,
            relative_column_norms,
            collinear_columns,
        },
    })
}

/// Projects outcome vector `y` and regressor matrix `x` onto $\operatorname{col}(D)^\perp$
/// using contiguous flat column-major buffers and `std::thread::scope` parallelism.
pub fn demean_system(
    bank_ids: &[u64],
    time_ids: &[i32],
    y: &[f64],
    x: &Matrix,
    weights: Option<&[f64]>,
    config: &TwfeConfig,
) -> Result<DemeanedSystem> {
    validate_twfe_config(config)?;
    let n_raw = y.len();
    if n_raw == 0 || x.cols() == 0 {
        return Err(DepositbetaError::EmptyInput {
            context: "twfe::demean_system",
        });
    }
    if bank_ids.len() != n_raw {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n_raw,
            actual: bank_ids.len(),
            context: "twfe::demean_system (bank_ids)",
        });
    }
    if time_ids.len() != n_raw {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n_raw,
            actual: time_ids.len(),
            context: "twfe::demean_system (time_ids)",
        });
    }
    if x.rows() != n_raw {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n_raw,
            actual: x.rows(),
            context: "twfe::demean_system (x.rows)",
        });
    }
    for (i, &yi) in y.iter().enumerate() {
        if !yi.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "y",
                index: i,
            });
        }
    }
    let x_data = x.as_slice();
    for (idx, &v) in x_data.iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "x",
                index: idx,
            });
        }
    }
    validate_weights(weights, n_raw, "twfe::demean_system (weights)")?;

    let index = build_panel_index(bank_ids, time_ids, config.mode, config.drop_singletons)?;
    let n_kept = index.kept_indices.len();
    let k = x.cols();
    let total_cols = k + 1;

    // Extract retained rows into a single contiguous flat column-major buffer (64-row strips).
    let mut raw_cols_flat = vec![0.0; total_cols * n_kept];
    const ROW_STRIP: usize = 64;
    let mut i0 = 0usize;
    while i0 < n_kept {
        let i_end = (i0 + ROW_STRIP).min(n_kept);
        for row_i in i0..i_end {
            let orig = index.kept_indices[row_i];
            raw_cols_flat[row_i] = y[orig];
            let x_off = orig * k;
            for j in 0..k {
                raw_cols_flat[(j + 1) * n_kept + row_i] = x_data[x_off + j];
            }
        }
        i0 += ROW_STRIP;
    }

    let kept_weights: Option<Vec<f64>> =
        weights.map(|w| index.kept_indices.iter().map(|&orig| w[orig]).collect());

    let flat = demean_flat_columns(index, &raw_cols_flat, k, kept_weights, config)?;
    let y_tilde = flat.proj_cols_flat[0..n_kept].to_vec();

    // Transpose flat projected X columns directly into row-major Matrix (64-row cache strips).
    let mut x_tilde_data = vec![0.0; n_kept * k];
    let mut r0 = 0usize;
    while r0 < n_kept {
        let r_end = (r0 + ROW_STRIP).min(n_kept);
        for j in 0..k {
            let src_col = &flat.proj_cols_flat[(j + 1) * n_kept..(j + 2) * n_kept];
            for i in r0..r_end {
                x_tilde_data[i * k + j] = src_col[i];
            }
        }
        r0 += ROW_STRIP;
    }
    let x_tilde = Matrix::from_vec(n_kept, k, x_tilde_data)?;

    Ok(DemeanedSystem {
        index: flat.index,
        y_tilde,
        x_tilde,
        weights: flat.weights,
        diagnostics: flat.diagnostics,
    })
}

/// Recovers bank fixed effects $\hat{\alpha}_i$ and quarter fixed effects $\hat{\lambda}_t$
/// from fitted composite residuals $f = (y - X\hat{\beta}) - \hat{e}$.
pub fn recover_fixed_effects(
    index: &PanelIndex,
    composite_fe: &[f64],
    weights: Option<&[f64]>,
    mode: FixedEffectMode,
    tol: f64,
    max_iter: usize,
) -> Result<RecoveredFixedEffects> {
    let n = index.kept_indices.len();
    if composite_fe.len() != n {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n,
            actual: composite_fe.len(),
            context: "twfe::recover_fixed_effects",
        });
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "tol",
            message: format!("expected finite tol > 0, got {tol}"),
        });
    }
    if max_iter == 0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "max_iter",
            message: "expected max_iter >= 1".to_string(),
        });
    }
    for (i, &v) in composite_fe.iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "composite_fe",
                index: i,
            });
        }
    }
    validate_weights(weights, n, "twfe::recover_fixed_effects (weights)")?;

    let n_banks = index.unique_bank_ids.len();
    let n_times = index.unique_time_ids.len();
    let buf = GroupBuffers::new(index, weights);
    let eff_weights = buf.scaled_weights.as_deref().or(weights);

    match mode {
        FixedEffectMode::PooledIntercept => {
            let mut acc = NeumaierSum::new();
            match eff_weights {
                Some(w) => {
                    for (&f, &wi) in composite_fe.iter().zip(w.iter()) {
                        acc.add(wi * f);
                    }
                }
                None => {
                    for &f in composite_fe {
                        acc.add(f);
                    }
                }
            }
            let mean = acc.total() * buf.inv_total_w;
            return Ok(RecoveredFixedEffects {
                bank_effects: vec![mean; n_banks],
                time_effects: vec![0.0; n_times],
                iterations: 1,
                final_delta: 0.0,
            });
        }
        FixedEffectMode::BankOnly => {
            let mut sums = vec![NeumaierSum::new(); n_banks];
            match eff_weights {
                Some(w) => {
                    for ((&b, &f), &wi) in
                        index.bank_idx.iter().zip(composite_fe.iter()).zip(w.iter())
                    {
                        sums[b].add(wi * f);
                    }
                }
                None => {
                    for (&b, &f) in index.bank_idx.iter().zip(composite_fe.iter()) {
                        sums[b].add(f);
                    }
                }
            }
            let bank_effects = sums
                .iter()
                .enumerate()
                .map(|(b, s)| s.total() * buf.inv_bank_w[b])
                .collect();
            return Ok(RecoveredFixedEffects {
                bank_effects,
                time_effects: vec![0.0; n_times],
                iterations: 1,
                final_delta: 0.0,
            });
        }
        FixedEffectMode::TimeOnly => {
            let mut sums = vec![NeumaierSum::new(); n_times];
            match eff_weights {
                Some(w) => {
                    for ((&t, &f), &wi) in
                        index.time_idx.iter().zip(composite_fe.iter()).zip(w.iter())
                    {
                        sums[t].add(wi * f);
                    }
                }
                None => {
                    for (&t, &f) in index.time_idx.iter().zip(composite_fe.iter()) {
                        sums[t].add(f);
                    }
                }
            }
            let time_effects = sums
                .iter()
                .enumerate()
                .map(|(t, s)| s.total() * buf.inv_time_w[t])
                .collect();
            return Ok(RecoveredFixedEffects {
                bank_effects: vec![0.0; n_banks],
                time_effects,
                iterations: 1,
                final_delta: 0.0,
            });
        }
        FixedEffectMode::BankAndTime => {}
    }

    // Identify connected component anchors (smallest time_idx per component).
    let mut uf = UnionFind::new(n_banks + n_times);
    for (&b, &t) in index.bank_idx.iter().zip(index.time_idx.iter()) {
        uf.union(b, n_banks + t);
    }
    let mut root_to_comp: HashMap<usize, usize> = HashMap::new();
    let mut bank_comp = vec![0usize; n_banks];
    let mut time_comp = vec![0usize; n_times];
    let mut comp_anchor_time: Vec<usize> = Vec::new();

    for (t, tc) in time_comp.iter_mut().enumerate() {
        let root = uf.find(n_banks + t);
        let c = *root_to_comp.entry(root).or_insert_with(|| {
            let id = comp_anchor_time.len();
            comp_anchor_time.push(t);
            id
        });
        *tc = c;
        if t < comp_anchor_time[c] {
            comp_anchor_time[c] = t;
        }
    }
    for (b, bc) in bank_comp.iter_mut().enumerate() {
        let root = uf.find(b);
        *bc = root_to_comp.get(&root).copied().unwrap_or(0);
    }

    let mut alpha = vec![0.0; n_banks];
    let mut lambda = vec![0.0; n_times];
    let fe_inf = composite_fe
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if fe_inf == 0.0 {
        return Ok(RecoveredFixedEffects {
            bank_effects: alpha,
            time_effects: lambda,
            iterations: 0,
            final_delta: 0.0,
        });
    }
    let eff_tol = tol * fe_inf;
    let mut prev_alpha = vec![0.0; n_banks];
    let mut prev_lambda = vec![0.0; n_times];
    let mut shifts = vec![0.0; comp_anchor_time.len()];
    let mut bank_sums = vec![NeumaierSum::new(); n_banks];
    let mut time_sums = vec![NeumaierSum::new(); n_times];
    let mut last_delta = f64::INFINITY;

    for iter in 1..=max_iter {
        prev_alpha.copy_from_slice(&alpha);
        prev_lambda.copy_from_slice(&lambda);

        for s in &mut bank_sums {
            *s = NeumaierSum::new();
        }
        match eff_weights {
            Some(w) => {
                for (((&b, &t), &f), &wi) in index
                    .bank_idx
                    .iter()
                    .zip(index.time_idx.iter())
                    .zip(composite_fe.iter())
                    .zip(w.iter())
                {
                    bank_sums[b].add(wi * (f - lambda[t]));
                }
            }
            None => {
                for ((&b, &t), &f) in index
                    .bank_idx
                    .iter()
                    .zip(index.time_idx.iter())
                    .zip(composite_fe.iter())
                {
                    bank_sums[b].add(f - lambda[t]);
                }
            }
        }
        for b in 0..n_banks {
            alpha[b] = bank_sums[b].total() * buf.inv_bank_w[b];
        }

        for s in &mut time_sums {
            *s = NeumaierSum::new();
        }
        match eff_weights {
            Some(w) => {
                for (((&b, &t), &f), &wi) in index
                    .bank_idx
                    .iter()
                    .zip(index.time_idx.iter())
                    .zip(composite_fe.iter())
                    .zip(w.iter())
                {
                    time_sums[t].add(wi * (f - alpha[b]));
                }
            }
            None => {
                for ((&b, &t), &f) in index
                    .bank_idx
                    .iter()
                    .zip(index.time_idx.iter())
                    .zip(composite_fe.iter())
                {
                    time_sums[t].add(f - alpha[b]);
                }
            }
        }
        for t in 0..n_times {
            lambda[t] = time_sums[t].total() * buf.inv_time_w[t];
        }

        // Impose normalization lambda[t_0(c)] = 0 per connected component c (zero heap alloc).
        for (dst, &t0) in shifts.iter_mut().zip(comp_anchor_time.iter()) {
            *dst = lambda[t0];
        }
        for t in 0..n_times {
            lambda[t] -= shifts[time_comp[t]];
        }
        for b in 0..n_banks {
            alpha[b] += shifts[bank_comp[b]];
        }

        let mut delta = 0.0_f64;
        for b in 0..n_banks {
            let d = (alpha[b] - prev_alpha[b]).abs();
            if !d.is_finite() {
                return Err(DepositbetaError::NumericalInstability {
                    context: "twfe::recover_fixed_effects",
                    detail: format!("non-finite bank FE update at iteration {iter}"),
                });
            }
            if d > delta {
                delta = d;
            }
        }
        for t in 0..n_times {
            let d = (lambda[t] - prev_lambda[t]).abs();
            if !d.is_finite() {
                return Err(DepositbetaError::NumericalInstability {
                    context: "twfe::recover_fixed_effects",
                    detail: format!("non-finite time FE update at iteration {iter}"),
                });
            }
            if d > delta {
                delta = d;
            }
        }
        last_delta = delta;
        if delta <= eff_tol {
            return Ok(RecoveredFixedEffects {
                bank_effects: alpha,
                time_effects: lambda,
                iterations: iter,
                final_delta: delta,
            });
        }
    }

    Err(DepositbetaError::ConvergenceFailure {
        algorithm: "twfe::recover_fixed_effects",
        iterations: max_iter,
        residual: last_delta,
        tolerance: eff_tol,
    })
}
