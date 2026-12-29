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

    // Fast single-pass bank mapping when bank_ids are sorted in contiguous runs (no sort/dedup/bsearch).
    let sorted_bank_fast = {
        let mut ok = true;
        let mut raw_banks_fast = Vec::with_capacity(n_raw.min(8_192));
        let mut b_idx_fast = Vec::with_capacity(n_raw);
        let mut last_b = bank_ids[0];
        raw_banks_fast.push(last_b);
        b_idx_fast.push(0usize);
        let mut cur_idx = 0usize;
        for &bid in &bank_ids[1..] {
            if bid == last_b {
                b_idx_fast.push(cur_idx);
            } else if bid > last_b {
                last_b = bid;
                cur_idx += 1;
                raw_banks_fast.push(bid);
                b_idx_fast.push(cur_idx);
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            Some((raw_banks_fast, b_idx_fast))
        } else {
            None
        }
    };

    let (raw_banks, raw_b_idx_pre) = match sorted_bank_fast {
        Some((rb, bi)) => (rb, Some(bi)),
        None => {
            let mut rb = Vec::with_capacity(n_raw.min(8_192));
            let mut prev_b: Option<u64> = None;
            for &b in bank_ids {
                if prev_b != Some(b) {
                    rb.push(b);
                    prev_b = Some(b);
                }
            }
            rb.sort_unstable();
            rb.dedup();
            (rb, None)
        }
    };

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

    // Direct fast lookup for compact time spans; fallback to binary search.
    let min_t = raw_times[0];
    let max_t = raw_times[raw_times.len() - 1];
    let t_span = (i64::from(max_t) - i64::from(min_t)) as usize;
    let time_lut = if t_span < 8_192 {
        let mut lut = vec![usize::MAX; t_span + 1];
        for (idx, &tid) in raw_times.iter().enumerate() {
            lut[(i64::from(tid) - i64::from(min_t)) as usize] = idx;
        }
        Some(lut)
    } else {
        None
    };

    let raw_b_idx = match raw_b_idx_pre {
        Some(bi) => bi,
        None => {
            let mut bi = Vec::with_capacity(n_raw);
            let mut cached_b: Option<(u64, usize)> = None;
            for &bid in bank_ids {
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
                bi.push(b);
            }
            bi
        }
    };

    let mut raw_t_idx = Vec::with_capacity(n_raw);
    match &time_lut {
        Some(lut) => {
            for &tid in time_ids {
                raw_t_idx.push(lut[(i64::from(tid) - i64::from(min_t)) as usize]);
            }
        }
        None => {
            let mut cached_t: Option<(i32, usize)> = None;
            for &tid in time_ids {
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
                raw_t_idx.push(t);
            }
        }
    }

    let (kept_indices, dropped_singletons) =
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
            if check_bank {
                for &b in &raw_b_idx {
                    bank_counts[b] += 1;
                }
            }
            if check_time {
                for &t in &raw_t_idx {
                    time_counts[t] += 1;
                }
            }
            let has_bank_single = check_bank && bank_counts.iter().any(|&c| c < 2);
            let has_time_single = check_time && time_counts.iter().any(|&c| c < 2);

            if !has_bank_single && !has_time_single {
                ((0..n_raw).collect::<Vec<usize>>(), 0usize)
            } else {
                let mut active = vec![true; n_raw];
                let mut first_pass = true;
                loop {
                    if !first_pass {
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
                    }
                    first_pass = false;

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
                let kept: Vec<usize> = (0..n_raw).filter(|&i| active[i]).collect();
                let dropped = n_raw - kept.len();
                (kept, dropped)
            }
        } else {
            ((0..n_raw).collect::<Vec<usize>>(), 0usize)
        };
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
    // Fast bitmask closure when n_times <= 64 avoids 180,000 Union-Find calls.
    let connected_components = if n_times <= 64 && n_banks > 0 {
        let all_t_mask = if n_times == 64 {
            u64::MAX
        } else {
            (1u64 << n_times) - 1
        };
        let mut bank_masks = vec![0u64; n_banks];
        for (&b, &t) in bank_idx.iter().zip(time_idx.iter()) {
            bank_masks[b] |= 1u64 << t;
        }
        let mut reach = bank_masks[0];
        if reach != all_t_mask {
            for _ in 0..n_times {
                let prev = reach;
                for &m in &bank_masks {
                    if (m & reach) != 0 {
                        reach |= m;
                    }
                }
                if reach == all_t_mask || reach == prev {
                    break;
                }
            }
        }
        if reach == all_t_mask && bank_masks.iter().all(|&m| m != 0) {
            1
        } else {
            let mut uf = UnionFind::new(n_banks + n_times);
            for (b, &m_init) in bank_masks.iter().enumerate() {
                let mut m = m_init;
                while m != 0 {
                    let t = m.trailing_zeros() as usize;
                    m &= m - 1;
                    uf.union(b, n_banks + t);
                }
            }
            let mut seen_root = vec![false; n_banks + n_times];
            let mut comps = 0usize;
            for node in 0..(n_banks + n_times) {
                let root = uf.find(node);
                if !seen_root[root] {
                    seen_root[root] = true;
                    comps += 1;
                }
            }
            comps
        }
    } else {
        let mut uf = UnionFind::new(n_banks + n_times);
        for (&b, &t) in bank_idx.iter().zip(time_idx.iter()) {
            uf.union(b, n_banks + t);
        }
        let mut seen_root = vec![false; n_banks + n_times];
        let mut comps = 0usize;
        for node in 0..(n_banks + n_times) {
            let root = uf.find(node);
            if !seen_root[root] {
                seen_root[root] = true;
                comps += 1;
            }
        }
        comps
    };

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
    scaled_weights: Option<Vec<f64>>,
    x_cg: Vec<f64>,
    r_cg: Vec<f64>,
    p_cg: Vec<f64>,
    q_cg: Vec<f64>,
}

impl ProjectionWorkspace {
    /// Creates a pre-allocated projection workspace for `index` and `weights`.
    pub fn new(index: &PanelIndex, weights: Option<&[f64]>) -> Self {
        let n = index.kept_indices.len();
        let mut buf = GroupBuffers::new(index, weights);
        let scaled_weights = buf.scaled_weights.take();
        Self {
            buf,
            scaled_weights,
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
        let eff_weights: Option<&[f64]> = self.scaled_weights.as_deref().or(weights);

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

/// Attempts an exact dense Schur-complement TWFE projection on all `total_cols = k + 1` columns
/// simultaneously when `min(G_I, G_T) <= 512` and scales/weights are well-behaved.
///
/// Fuses finite-checking, infinity norms, original column norms, group sums, and residual checks
/// into 2 parallel passes over the data with ZERO `PanelIndex` cloning.
///
/// Returns `Ok(Some((proj_cols_flat, diagnostics)))` if every column passes `config.tolerance * v_inf`,
/// or `Ok(None)` to fall back cleanly to `SymmetricKaczmarzCg`.
fn try_schur_demean_flat_columns(
    index: &PanelIndex,
    raw_cols_flat: &[f64],
    k: usize,
    kept_weights: Option<&[f64]>,
    config: &TwfeConfig,
    n_threads: usize,
) -> Result<Option<(Vec<f64>, ProjectionDiagnostics)>> {
    const MAX_SCHUR_DIM: usize = 512;
    let n = index.kept_indices.len();
    let g_i = index.unique_bank_ids.len();
    let g_t = index.unique_time_ids.len();
    let total_cols = k + 1;

    let small_is_time = g_t <= g_i;
    let (g_s, g_l) = if small_is_time {
        (g_t, g_i)
    } else {
        (g_i, g_t)
    };
    if g_s == 0 || g_l == 0 || g_s > MAX_SCHUR_DIM {
        return Ok(None);
    }

    // Guard against extreme weight scales (fall back to CG's rescaled GroupBuffers).
    if let Some(w) = kept_weights {
        let max_w = w.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
        if max_w > 0.0 && !(1e-80..=1e80).contains(&max_w) {
            return Ok(None);
        }
    }

    let (small_idx, large_idx): (&[usize], &[usize]) = if small_is_time {
        (&index.time_idx, &index.bank_idx)
    } else {
        (&index.bank_idx, &index.time_idx)
    };

    // Fast path: unweighted 1-to-1 panel with g_s <= 64 uses a single u64 bitmask per large node
    // and the exact complement (missing-quarter) identity, cutting S/rhs/alpha build by ~100x.
    let use_bitmask_dense =
        kept_weights.is_none() && g_s <= 64 && n.saturating_mul(2) > g_l.saturating_mul(g_s);

    let mut v_infs = vec![0.0_f64; total_cols];
    let mut orig_norms = vec![0.0_f64; k];
    let mut non_finite_err: Option<(usize, usize)> = None;

    let (large_sums_all, small_sums_all, s_full, small_w, large_inv_w, masks_opt, csr_opt) =
        if use_bitmask_dense {
            let all_mask = if g_s == 64 {
                u64::MAX
            } else {
                (1u64 << g_s) - 1
            };
            let mut masks = vec![0u64; g_l];
            let mut all_unique = true;
            for (&l, &s) in large_idx.iter().zip(small_idx.iter()) {
                let bit = 1u64 << s;
                if (masks[l] & bit) != 0 {
                    all_unique = false;
                    break;
                }
                masks[l] |= bit;
            }
            if !all_unique {
                for (col_idx, v_inf_slot) in v_infs.iter_mut().enumerate() {
                    let col = &raw_cols_flat[col_idx * n..(col_idx + 1) * n];
                    let mut v_inf = 0.0_f64;
                    for (row_i, &x) in col.iter().enumerate() {
                        if !x.is_finite() {
                            return Err(DepositbetaError::NonFiniteValue {
                                field: "raw_cols_flat",
                                index: col_idx * n + row_i,
                            });
                        }
                        let ax = x.abs();
                        if ax > v_inf {
                            v_inf = ax;
                        }
                    }
                    if v_inf > 0.0 && !(1e-80..=1e80).contains(&v_inf) {
                        return Ok(None);
                    }
                    *v_inf_slot = v_inf;
                }
                for (j, slot) in orig_norms.iter_mut().enumerate() {
                    *slot = weighted_norm(&raw_cols_flat[(j + 1) * n..(j + 2) * n], kept_weights);
                }
                let (ls, ss, sf, sw, liw, csr) = build_schur_general(
                    large_idx,
                    small_idx,
                    g_l,
                    g_s,
                    raw_cols_flat,
                    total_cols,
                    n,
                    kept_weights,
                    n_threads,
                );
                (ls, ss, sf, sw, liw, None, Some(csr))
            } else {
                // Fused Pass 1: validate finiteness, compute v_inf, orig_norm, large_sums, small_sums
                // across columns in parallel (ZERO cross-thread merge!).
                let mut large_sums = vec![0.0_f64; total_cols * g_l];
                let mut small_sums = vec![0.0_f64; total_cols * g_s];
                let mut col_meta = vec![(0.0_f64, 0.0_f64, None::<usize>); total_cols];

                let sum_one_col = |col_in: &[f64],
                                   l_out: &mut [f64],
                                   s_out: &mut [f64]|
                 -> (f64, f64, Option<usize>) {
                    let mut l_acc = vec![NeumaierSum::new(); g_l];
                    let mut s_acc = vec![NeumaierSum::new(); g_s];
                    let mut nsq_outer = NeumaierSum::new();
                    let mut v_inf = 0.0_f64;
                    let mut pos = 0usize;
                    while pos < n {
                        let end = (pos + 256).min(n);
                        let mut blk_sq = 0.0_f64;
                        for i in pos..end {
                            let v = col_in[i];
                            if !v.is_finite() {
                                return (f64::INFINITY, 0.0, Some(i));
                            }
                            let av = v.abs();
                            if av > v_inf {
                                v_inf = av;
                            }
                            blk_sq += v * v;
                            l_acc[large_idx[i]].add(v);
                            s_acc[small_idx[i]].add(v);
                        }
                        nsq_outer.add(blk_sq);
                        pos = end;
                    }
                    for (dst, acc) in l_out.iter_mut().zip(l_acc.iter()) {
                        *dst = acc.total();
                    }
                    for (dst, acc) in s_out.iter_mut().zip(s_acc.iter()) {
                        *dst = acc.total();
                    }
                    (v_inf, nsq_outer.total().max(0.0).sqrt(), None)
                };

                if n_threads <= 1 {
                    for j in 0..total_cols {
                        col_meta[j] = sum_one_col(
                            &raw_cols_flat[j * n..(j + 1) * n],
                            &mut large_sums[j * g_l..(j + 1) * g_l],
                            &mut small_sums[j * g_s..(j + 1) * g_s],
                        );
                    }
                } else {
                    thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(total_cols);
                        for (j, ((l_sl, s_sl), meta_slot)) in large_sums
                            .chunks_mut(g_l)
                            .zip(small_sums.chunks_mut(g_s))
                            .zip(col_meta.iter_mut())
                            .enumerate()
                        {
                            let col_in = &raw_cols_flat[j * n..(j + 1) * n];
                            handles.push(scope.spawn(move || {
                                *meta_slot = sum_one_col(col_in, l_sl, s_sl);
                            }));
                        }
                        for h in handles {
                            let _ = h.join();
                        }
                    });
                }

                for (j, &(v_inf, nrm, bad_idx)) in col_meta.iter().enumerate() {
                    if let Some(row_i) = bad_idx {
                        non_finite_err = Some((j, row_i));
                        break;
                    }
                    if v_inf > 0.0 && !(1e-80..=1e80).contains(&v_inf) {
                        return Ok(None);
                    }
                    v_infs[j] = v_inf;
                    if j > 0 {
                        orig_norms[j - 1] = nrm;
                    }
                }
                if let Some((j, row_i)) = non_finite_err {
                    return Err(DepositbetaError::NonFiniteValue {
                        field: "raw_cols_flat",
                        index: j * n + row_i,
                    });
                }

                // Build exact Schur complement S = diag(small_w) - (sum_inv_wl * 11^T - 1 u^T - u 1^T + M_pair)
                // using only missing quarters per large node!
                let mut small_w = vec![0.0_f64; g_s];
                let mut large_inv_w = vec![0.0_f64; g_l];
                let mut sum_inv_wl = NeumaierSum::new();
                let mut u_acc = vec![NeumaierSum::new(); g_s];
                let mut m_pair = vec![NeumaierSum::new(); g_s * g_s];

                for (l, &m) in masks.iter().enumerate() {
                    let cnt = m.count_ones();
                    if cnt == 0 {
                        continue;
                    }
                    let inv_wl = 1.0 / (cnt as f64);
                    large_inv_w[l] = inv_wl;
                    sum_inv_wl.add(inv_wl);

                    let mut pres = m;
                    while pres != 0 {
                        let s = pres.trailing_zeros() as usize;
                        pres &= pres - 1;
                        small_w[s] += 1.0;
                    }

                    let mut miss = (!m) & all_mask;
                    while miss != 0 {
                        let s1 = miss.trailing_zeros() as usize;
                        miss &= miss - 1;
                        u_acc[s1].add(inv_wl);
                        m_pair[s1 * g_s + s1].add(inv_wl);
                        let mut miss2 = miss;
                        while miss2 != 0 {
                            let s2 = miss2.trailing_zeros() as usize;
                            miss2 &= miss2 - 1;
                            m_pair[s1 * g_s + s2].add(inv_wl);
                        }
                    }
                }

                let tot_inv = sum_inv_wl.total();
                let u: Vec<f64> = u_acc.iter().map(NeumaierSum::total).collect();
                let mut s_full = vec![0.0_f64; g_s * g_s];
                for s1 in 0..g_s {
                    for s2 in s1..g_s {
                        let gram = (tot_inv - u[s1] - u[s2]) + m_pair[s1 * g_s + s2].total();
                        let val = if s1 == s2 { small_w[s1] - gram } else { -gram };
                        s_full[s1 * g_s + s2] = val;
                        s_full[s2 * g_s + s1] = val;
                    }
                }
                (
                    large_sums,
                    small_sums,
                    s_full,
                    small_w,
                    large_inv_w,
                    Some(masks),
                    None,
                )
            }
        } else {
            for (col_idx, v_inf_slot) in v_infs.iter_mut().enumerate() {
                let col = &raw_cols_flat[col_idx * n..(col_idx + 1) * n];
                let mut v_inf = 0.0_f64;
                for (row_i, &x) in col.iter().enumerate() {
                    if !x.is_finite() {
                        return Err(DepositbetaError::NonFiniteValue {
                            field: "raw_cols_flat",
                            index: col_idx * n + row_i,
                        });
                    }
                    let ax = x.abs();
                    if ax > v_inf {
                        v_inf = ax;
                    }
                }
                if v_inf > 0.0 && !(1e-80..=1e80).contains(&v_inf) {
                    return Ok(None);
                }
                *v_inf_slot = v_inf;
            }
            for (j, slot) in orig_norms.iter_mut().enumerate() {
                *slot = weighted_norm(&raw_cols_flat[(j + 1) * n..(j + 2) * n], kept_weights);
            }
            let (ls, ss, sf, sw, liw, csr) = build_schur_general(
                large_idx,
                small_idx,
                g_l,
                g_s,
                raw_cols_flat,
                total_cols,
                n,
                kept_weights,
                n_threads,
            );
            (ls, ss, sf, sw, liw, None, Some(csr))
        };

    // Identify connected components and anchor one small node per component.
    let mut uf = UnionFind::new(g_l + g_s);
    if let Some(ref masks) = masks_opt {
        for (l, &m_init) in masks.iter().enumerate() {
            let mut m = m_init;
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                uf.union(l, g_l + s);
            }
        }
    } else if let Some(ref csr) = csr_opt {
        for l in 0..g_l {
            for idx in csr.row_ptr[l]..csr.row_ptr[l + 1] {
                uf.union(l, g_l + csr.col_s[idx]);
            }
        }
    }
    let mut seen_root = vec![false; g_l + g_s];
    let mut free_nodes = Vec::with_capacity(g_s);
    for s in 0..g_s {
        let root = uf.find(g_l + s);
        if !seen_root[root] {
            seen_root[root] = true;
        } else {
            free_nodes.push(s);
        }
    }

    let m = free_nodes.len();
    let s_red_chol = if m > 0 {
        let mut s_red_data = vec![0.0_f64; m * m];
        for (ri, &s1) in free_nodes.iter().enumerate() {
            for (ci, &s2) in free_nodes.iter().enumerate() {
                s_red_data[ri * m + ci] = s_full[s1 * g_s + s2];
            }
        }
        let s_red_mat = Matrix::from_vec(m, m, s_red_data)?;
        match crate::linalg::cholesky_decompose(&s_red_mat) {
            Ok(l_mat) => Some(l_mat),
            Err(_) => return Ok(None),
        }
    } else {
        None
    };

    // Convert large_sums to large_means, build rhs, solve for lambda, recover alpha for all columns.
    let mut alpha_all = vec![0.0_f64; total_cols * g_l];
    let mut lambda_all = vec![0.0_f64; total_cols * g_s];
    let all_mask = if g_s == 64 {
        u64::MAX
    } else {
        (1u64 << g_s) - 1
    };

    let mut l_means = vec![0.0_f64; g_l];
    let mut rhs_s = vec![0.0_f64; g_s];
    let mut rhs_red = vec![0.0_f64; m];
    let mut y_fwd = vec![0.0_f64; m];
    let mut x_sol = vec![0.0_f64; m];

    for j in 0..total_cols {
        if v_infs[j] == 0.0 {
            continue;
        }
        let l_sum_j = &large_sums_all[j * g_l..(j + 1) * g_l];
        let s_sum_j = &small_sums_all[j * g_s..(j + 1) * g_s];
        for l in 0..g_l {
            l_means[l] = l_sum_j[l] * large_inv_w[l];
        }

        if let Some(ref masks) = masks_opt {
            let mut sum_ml = NeumaierSum::new();
            let mut miss_ml = vec![NeumaierSum::new(); g_s];
            for (l, &mask) in masks.iter().enumerate() {
                let ml = l_means[l];
                sum_ml.add(ml);
                let mut miss = (!mask) & all_mask;
                while miss != 0 {
                    let s = miss.trailing_zeros() as usize;
                    miss &= miss - 1;
                    miss_ml[s].add(ml);
                }
            }
            let tot_ml = sum_ml.total();
            for s in 0..g_s {
                rhs_s[s] = s_sum_j[s] - (tot_ml - miss_ml[s].total());
            }
        } else if let Some(ref csr) = csr_opt {
            let mut sub_s = vec![NeumaierSum::new(); g_s];
            for (l, &ml) in l_means.iter().enumerate() {
                for idx in csr.row_ptr[l]..csr.row_ptr[l + 1] {
                    sub_s[csr.col_s[idx]].add(csr.weights[idx] * ml);
                }
            }
            for s in 0..g_s {
                rhs_s[s] = s_sum_j[s] - sub_s[s].total();
            }
        }

        let lam_j = &mut lambda_all[j * g_s..(j + 1) * g_s];
        if let Some(ref l_chol) = s_red_chol {
            for (ri, &s) in free_nodes.iter().enumerate() {
                rhs_red[ri] = rhs_s[s];
            }
            let l_sl = l_chol.as_slice();
            for i in 0..m {
                let s = dot_unrolled4(&l_sl[i * m..i * m + i], &y_fwd[..i]);
                y_fwd[i] = (rhs_red[i] - s) / l_sl[i * m + i];
            }
            for i in (0..m).rev() {
                let mut acc = NeumaierSum::new();
                for r in (i + 1)..m {
                    acc.add(l_sl[r * m + i] * x_sol[r]);
                }
                let xi = (y_fwd[i] - acc.total()) / l_sl[i * m + i];
                if !xi.is_finite() {
                    return Ok(None);
                }
                x_sol[i] = xi;
            }
            for (ri, &s) in free_nodes.iter().enumerate() {
                lam_j[s] = x_sol[ri];
            }
        }

        let alp_j = &mut alpha_all[j * g_l..(j + 1) * g_l];
        if let Some(ref masks) = masks_opt {
            let mut sum_lam = NeumaierSum::new();
            for &lv in lam_j.iter() {
                sum_lam.add(lv);
            }
            let tot_lam = sum_lam.total();
            for (l, &mask) in masks.iter().enumerate() {
                let mut miss_lam = NeumaierSum::new();
                let mut miss = (!mask) & all_mask;
                while miss != 0 {
                    let s = miss.trailing_zeros() as usize;
                    miss &= miss - 1;
                    miss_lam.add(lam_j[s]);
                }
                alp_j[l] = l_means[l] - large_inv_w[l] * (tot_lam - miss_lam.total());
            }
        } else if let Some(ref csr) = csr_opt {
            for l in 0..g_l {
                let mut dot = NeumaierSum::new();
                for idx in csr.row_ptr[l]..csr.row_ptr[l + 1] {
                    dot.add(csr.weights[idx] * lam_j[csr.col_s[idx]]);
                }
                alp_j[l] = l_means[l] - large_inv_w[l] * dot.total();
            }
        }
    }

    // Fused Pass 2: subtract alpha[l] + lambda[s] into proj_cols_flat, verify exact residual,
    // and compute projected column norms simultaneously (ZERO extra pass!).
    let small_inv_w: Vec<f64> = small_w
        .iter()
        .map(|&sw| if sw > 0.0 { 1.0 / sw } else { 0.0 })
        .collect();
    let mut proj_cols_flat = vec![0.0_f64; total_cols * n];
    let mut col_stats = vec![(0.0_f64, 0.0_f64); total_cols];

    let project_and_check_col = |j: usize, out_col: &mut [f64]| -> (f64, f64) {
        if v_infs[j] == 0.0 {
            out_col.fill(0.0);
            return (0.0, 0.0);
        }
        let in_col = &raw_cols_flat[j * n..(j + 1) * n];
        let alp_j = &alpha_all[j * g_l..(j + 1) * g_l];
        let lam_j = &lambda_all[j * g_s..(j + 1) * g_s];
        let mut l_res = vec![NeumaierSum::new(); g_l];
        let mut s_res = vec![NeumaierSum::new(); g_s];
        let mut nsq_outer = NeumaierSum::new();
        let mut pos = 0usize;
        match kept_weights {
            Some(w) => {
                while pos < n {
                    let end = (pos + 256).min(n);
                    let mut blk_sq = 0.0_f64;
                    for i in pos..end {
                        let l = large_idx[i];
                        let s = small_idx[i];
                        let val = in_col[i] - alp_j[l] - lam_j[s];
                        out_col[i] = val;
                        let wv = w[i] * val;
                        blk_sq += wv * val;
                        l_res[l].add(wv);
                        s_res[s].add(wv);
                    }
                    nsq_outer.add(blk_sq);
                    pos = end;
                }
            }
            None => {
                while pos < n {
                    let end = (pos + 256).min(n);
                    let mut blk_sq = 0.0_f64;
                    for i in pos..end {
                        let l = large_idx[i];
                        let s = small_idx[i];
                        let val = in_col[i] - alp_j[l] - lam_j[s];
                        out_col[i] = val;
                        blk_sq += val * val;
                        l_res[l].add(val);
                        s_res[s].add(val);
                    }
                    nsq_outer.add(blk_sq);
                    pos = end;
                }
            }
        }
        let mut max_r = 0.0_f64;
        for (acc, &iw) in l_res.iter().zip(large_inv_w.iter()) {
            let m = (acc.total() * iw).abs();
            if !m.is_finite() {
                return (f64::INFINITY, 0.0);
            }
            if m > max_r {
                max_r = m;
            }
        }
        for (acc, &iw) in s_res.iter().zip(small_inv_w.iter()) {
            let m = (acc.total() * iw).abs();
            if !m.is_finite() {
                return (f64::INFINITY, 0.0);
            }
            if m > max_r {
                max_r = m;
            }
        }
        (max_r, nsq_outer.total().max(0.0).sqrt())
    };

    if n_threads <= 1 {
        for (j, (out_col, st_slot)) in proj_cols_flat
            .chunks_mut(n)
            .zip(col_stats.iter_mut())
            .enumerate()
        {
            *st_slot = project_and_check_col(j, out_col);
        }
    } else {
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(total_cols);
            for (j, (out_col, st_slot)) in proj_cols_flat
                .chunks_mut(n)
                .zip(col_stats.iter_mut())
                .enumerate()
            {
                handles.push(scope.spawn(move || {
                    *st_slot = project_and_check_col(j, out_col);
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });
    }

    let mut max_orthogonality_residual = 0.0_f64;
    let mut total_iterations = 0usize;
    let mut max_iterations_used = 0usize;
    for j in 0..total_cols {
        if v_infs[j] == 0.0 {
            continue;
        }
        let rj = col_stats[j].0;
        if !rj.is_finite() || rj > config.tolerance * v_infs[j] {
            return Ok(None);
        }
        if rj > max_orthogonality_residual {
            max_orthogonality_residual = rj;
        }
        total_iterations += 1;
        max_iterations_used = 1;
    }

    let mut relative_column_norms = Vec::with_capacity(k);
    let mut collinear_columns = Vec::new();
    for (j, &orig) in orig_norms.iter().enumerate() {
        let proj = col_stats[j + 1].1;
        let rel = if orig > 0.0 { proj / orig } else { 0.0 };
        relative_column_norms.push(rel);
        if rel <= config.collinearity_tol {
            collinear_columns.push(j);
        }
    }

    Ok(Some((
        proj_cols_flat,
        ProjectionDiagnostics {
            max_iterations_used,
            total_iterations,
            max_orthogonality_residual,
            relative_column_norms,
            collinear_columns,
        },
    )))
}

struct LargeToSmallCsr {
    row_ptr: Vec<usize>,
    col_s: Vec<usize>,
    weights: Vec<f64>,
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn build_schur_general(
    large_idx: &[usize],
    small_idx: &[usize],
    g_l: usize,
    g_s: usize,
    raw_cols_flat: &[f64],
    total_cols: usize,
    n: usize,
    kept_weights: Option<&[f64]>,
    n_threads: usize,
) -> (
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    LargeToSmallCsr,
) {
    // Counting sort observations by large_idx and merge duplicate (large, small) weights.
    let mut counts = vec![0usize; g_l];
    for &l in large_idx {
        counts[l] += 1;
    }
    let mut offsets = vec![0usize; g_l + 1];
    for l in 0..g_l {
        offsets[l + 1] = offsets[l] + counts[l];
    }
    let mut cursor = offsets[..g_l].to_vec();
    let mut flat_sw = vec![(0usize, 0.0_f64); n];
    match kept_weights {
        Some(w) => {
            for ((&l, &s), &wi) in large_idx.iter().zip(small_idx.iter()).zip(w.iter()) {
                let p = cursor[l];
                flat_sw[p] = (s, wi);
                cursor[l] = p + 1;
            }
        }
        None => {
            for (&l, &s) in large_idx.iter().zip(small_idx.iter()) {
                let p = cursor[l];
                flat_sw[p] = (s, 1.0);
                cursor[l] = p + 1;
            }
        }
    }

    let mut row_ptr = Vec::with_capacity(g_l + 1);
    let mut col_s = Vec::with_capacity(n);
    let mut weights_csr = Vec::with_capacity(n);
    let mut large_w_acc = vec![NeumaierSum::new(); g_l];
    let mut small_w_acc = vec![NeumaierSum::new(); g_s];
    row_ptr.push(0);
    for l in 0..g_l {
        let entries = &mut flat_sw[offsets[l]..offsets[l + 1]];
        if !entries.is_empty() {
            entries.sort_unstable_by_key(|&(s, _)| s);
            let mut cur_s = entries[0].0;
            let mut acc = NeumaierSum::new();
            for &(s, wi) in entries.iter() {
                if s == cur_s {
                    acc.add(wi);
                } else {
                    let wt = acc.total();
                    if wt > 0.0 {
                        col_s.push(cur_s);
                        weights_csr.push(wt);
                        large_w_acc[l].add(wt);
                        small_w_acc[cur_s].add(wt);
                    }
                    cur_s = s;
                    acc = NeumaierSum::new();
                    acc.add(wi);
                }
            }
            let wt = acc.total();
            if wt > 0.0 {
                col_s.push(cur_s);
                weights_csr.push(wt);
                large_w_acc[l].add(wt);
                small_w_acc[cur_s].add(wt);
            }
        }
        row_ptr.push(col_s.len());
    }

    let small_w: Vec<f64> = small_w_acc.iter().map(NeumaierSum::total).collect();
    let large_inv_w: Vec<f64> = large_w_acc
        .iter()
        .map(|a| {
            let t = a.total();
            if t > 0.0 {
                1.0 / t
            } else {
                0.0
            }
        })
        .collect();

    // Assemble symmetric Schur complement S = diag(small_w) - sum_l (1/w_l) c_l c_l^T.
    let mut s_full = vec![0.0_f64; g_s * g_s];
    for (s, &sw) in small_w.iter().enumerate() {
        s_full[s * g_s + s] = sw;
    }
    for (l, &inv_wl) in large_inv_w.iter().enumerate() {
        if inv_wl == 0.0 {
            continue;
        }
        let start = row_ptr[l];
        let end = row_ptr[l + 1];
        for p in start..end {
            let sp = col_s[p];
            let coeff = weights_csr[p] * inv_wl;
            for q in p..end {
                let sq = col_s[q];
                s_full[sp * g_s + sq] -= coeff * weights_csr[q];
            }
        }
    }
    for s1 in 0..g_s {
        for s2 in (s1 + 1)..g_s {
            s_full[s2 * g_s + s1] = s_full[s1 * g_s + s2];
        }
    }

    let mut large_sums = vec![0.0_f64; total_cols * g_l];
    let mut small_sums = vec![0.0_f64; total_cols * g_s];
    let sum_one_col = |col_in: &[f64], l_out: &mut [f64], s_out: &mut [f64]| {
        let mut l_acc = vec![NeumaierSum::new(); g_l];
        let mut s_acc = vec![NeumaierSum::new(); g_s];
        match kept_weights {
            Some(w) => {
                for (((&l, &s), &v), &wi) in large_idx
                    .iter()
                    .zip(small_idx.iter())
                    .zip(col_in.iter())
                    .zip(w.iter())
                {
                    let wv = wi * v;
                    l_acc[l].add(wv);
                    s_acc[s].add(wv);
                }
            }
            None => {
                for ((&l, &s), &v) in large_idx.iter().zip(small_idx.iter()).zip(col_in.iter()) {
                    l_acc[l].add(v);
                    s_acc[s].add(v);
                }
            }
        }
        for (dst, acc) in l_out.iter_mut().zip(l_acc.iter()) {
            *dst = acc.total();
        }
        for (dst, acc) in s_out.iter_mut().zip(s_acc.iter()) {
            *dst = acc.total();
        }
    };

    if n_threads <= 1 {
        for j in 0..total_cols {
            sum_one_col(
                &raw_cols_flat[j * n..(j + 1) * n],
                &mut large_sums[j * g_l..(j + 1) * g_l],
                &mut small_sums[j * g_s..(j + 1) * g_s],
            );
        }
    } else {
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(total_cols);
            for (j, (l_sl, s_sl)) in large_sums
                .chunks_mut(g_l)
                .zip(small_sums.chunks_mut(g_s))
                .enumerate()
            {
                let col_in = &raw_cols_flat[j * n..(j + 1) * n];
                handles.push(scope.spawn(move || {
                    sum_one_col(col_in, l_sl, s_sl);
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });
    }

    (
        large_sums,
        small_sums,
        s_full,
        small_w,
        large_inv_w,
        LargeToSmallCsr {
            row_ptr,
            col_s,
            weights: weights_csr,
        },
    )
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

    let avail = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    let n_threads = if config.num_threads == 0 {
        avail.min(total_cols).max(1)
    } else {
        config.num_threads.min(total_cols).max(1)
    };

    if config.mode == FixedEffectMode::BankAndTime
        && config.algorithm == ProjectionAlgorithm::SymmetricKaczmarzCg
    {
        if let Some((proj_cols_flat, diagnostics)) =
            try_schur_demean_flat_columns(&index, raw_cols_flat, k, w_ref, config, n_threads)?
        {
            return Ok(FlatDemeanedColumns {
                index,
                proj_cols_flat,
                weights: kept_weights,
                diagnostics,
            });
        }
    }

    let orig_norms: Vec<f64> = (0..k)
        .map(|j| weighted_norm(&raw_cols_flat[(j + 1) * n_kept..(j + 2) * n_kept], w_ref))
        .collect();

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
