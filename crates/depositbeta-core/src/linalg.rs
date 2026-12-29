//! Pure-Rust dense and sparse linear algebra, compensated summation, matrix factorizations,
//! symmetric eigendecomposition, quasi-Newton optimization, safeguarded root-finding,
//! and exact statistical distribution functions.
//!
//! All algorithms operate in strict IEEE-754 `f64` with zero external dependencies.

use std::f64::consts::{LN_2, PI};

use crate::error::{DepositbetaError, Result};

/// Kahan–Babuška–Neumaier compensated accumulator for high-precision `f64` sums
/// over large banking panels ($N \ge 180{,}000$).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NeumaierSum {
    sum: f64,
    compensation: f64,
}

impl NeumaierSum {
    /// Creates a new zero-initialized compensated accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            compensation: 0.0,
        }
    }

    /// Adds a single value `x` with branchless Knuth TwoSum rounding-error compensation.
    #[inline]
    pub fn add(&mut self, x: f64) {
        let t = self.sum + x;
        let bv = t - self.sum;
        let err = (self.sum - (t - bv)) + (x - bv);
        self.sum = t;
        self.compensation += err;
    }

    /// Returns the compensated total sum.
    #[inline]
    pub fn total(&self) -> f64 {
        self.sum + self.compensation
    }
}

const SIMD_BLOCK: usize = 256;

/// Block-compensated 4x-unrolled inner product $\sum_i a_i b_i$.
///
/// Uses four independent accumulators inside L1-sized 256-element blocks so LLVM
/// emits NEON / AVX2 fused multiply-add SIMD instructions while maintaining
/// Neumaier rounding compensation across blocks on 180,000+ row banking panels.
#[inline]
pub fn dot_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    if n <= SIMD_BLOCK {
        return dot_block4(a, b);
    }
    let mut outer = NeumaierSum::new();
    for (ab, bb) in a.chunks(SIMD_BLOCK).zip(b.chunks(SIMD_BLOCK)) {
        outer.add(dot_block4(ab, bb));
    }
    outer.total()
}

#[inline]
fn dot_block4(a: &[f64], b: &[f64]) -> f64 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut ac = a.chunks_exact(4);
    let mut bc = b.chunks_exact(4);
    for (x, y) in (&mut ac).zip(&mut bc) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for (&xv, &yv) in ac.remainder().iter().zip(bc.remainder().iter()) {
        total += xv * yv;
    }
    total
}

/// Block-compensated 4x-unrolled weighted inner product $\sum_i w_i a_i b_i$.
#[inline]
pub fn weighted_dot_unrolled4(a: &[f64], b: &[f64], w: &[f64]) -> f64 {
    let n = a.len().min(b.len()).min(w.len());
    let a = &a[..n];
    let b = &b[..n];
    let w = &w[..n];
    if n <= SIMD_BLOCK {
        return weighted_dot_block4(a, b, w);
    }
    let mut outer = NeumaierSum::new();
    for ((ab, bb), wb) in a
        .chunks(SIMD_BLOCK)
        .zip(b.chunks(SIMD_BLOCK))
        .zip(w.chunks(SIMD_BLOCK))
    {
        outer.add(weighted_dot_block4(ab, bb, wb));
    }
    outer.total()
}

#[inline]
fn weighted_dot_block4(a: &[f64], b: &[f64], w: &[f64]) -> f64 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut ac = a.chunks_exact(4);
    let mut bc = b.chunks_exact(4);
    let mut wc = w.chunks_exact(4);
    for ((x, y), wt) in (&mut ac).zip(&mut bc).zip(&mut wc) {
        s0 += wt[0] * x[0] * y[0];
        s1 += wt[1] * x[1] * y[1];
        s2 += wt[2] * x[2] * y[2];
        s3 += wt[3] * x[3] * y[3];
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for ((&xv, &yv), &wv) in ac
        .remainder()
        .iter()
        .zip(bc.remainder().iter())
        .zip(wc.remainder().iter())
    {
        total += wv * xv * yv;
    }
    total
}

/// Block-compensated 4x-unrolled squared Euclidean norm $\sum_i a_i^2$.
#[inline]
pub fn norm_sq_unrolled4(a: &[f64]) -> f64 {
    if a.len() <= SIMD_BLOCK {
        return norm_sq_block4(a);
    }
    let mut outer = NeumaierSum::new();
    for ab in a.chunks(SIMD_BLOCK) {
        outer.add(norm_sq_block4(ab));
    }
    outer.total()
}

#[inline]
fn norm_sq_block4(a: &[f64]) -> f64 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut ac = a.chunks_exact(4);
    for x in &mut ac {
        s0 += x[0] * x[0];
        s1 += x[1] * x[1];
        s2 += x[2] * x[2];
        s3 += x[3] * x[3];
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for &xv in ac.remainder() {
        total += xv * xv;
    }
    total
}

/// Block-compensated 4x-unrolled weighted squared norm $\sum_i w_i a_i^2$.
#[inline]
pub fn weighted_norm_sq_unrolled4(a: &[f64], w: &[f64]) -> f64 {
    let n = a.len().min(w.len());
    let a = &a[..n];
    let w = &w[..n];
    if n <= SIMD_BLOCK {
        return weighted_norm_sq_block4(a, w);
    }
    let mut outer = NeumaierSum::new();
    for (ab, wb) in a.chunks(SIMD_BLOCK).zip(w.chunks(SIMD_BLOCK)) {
        outer.add(weighted_norm_sq_block4(ab, wb));
    }
    outer.total()
}

#[inline]
fn weighted_norm_sq_block4(a: &[f64], w: &[f64]) -> f64 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut ac = a.chunks_exact(4);
    let mut wc = w.chunks_exact(4);
    for (x, wt) in (&mut ac).zip(&mut wc) {
        s0 += wt[0] * x[0] * x[0];
        s1 += wt[1] * x[1] * x[1];
        s2 += wt[2] * x[2] * x[2];
        s3 += wt[3] * x[3] * x[3];
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for (&xv, &wv) in ac.remainder().iter().zip(wc.remainder().iter()) {
        total += wv * xv * xv;
    }
    total
}

/// Block-compensated 4x-unrolled vector sum $\sum_i a_i$.
#[inline]
pub fn sum_unrolled4(a: &[f64]) -> f64 {
    if a.len() <= SIMD_BLOCK {
        return sum_block4(a);
    }
    let mut outer = NeumaierSum::new();
    for ab in a.chunks(SIMD_BLOCK) {
        outer.add(sum_block4(ab));
    }
    outer.total()
}

#[inline]
fn sum_block4(a: &[f64]) -> f64 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut ac = a.chunks_exact(4);
    for x in &mut ac {
        s0 += x[0];
        s1 += x[1];
        s2 += x[2];
        s3 += x[3];
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for &xv in ac.remainder() {
        total += xv;
    }
    total
}

/// Vectorized 4x-unrolled AXPY update $y_i \leftarrow y_i + \alpha x_i$.
#[inline]
pub fn axpy_unrolled4(y: &mut [f64], alpha: f64, x: &[f64]) {
    let n = y.len().min(x.len());
    let mut yc = y[..n].chunks_exact_mut(4);
    let mut xc = x[..n].chunks_exact(4);
    for (ys, xs) in (&mut yc).zip(&mut xc) {
        ys[0] += alpha * xs[0];
        ys[1] += alpha * xs[1];
        ys[2] += alpha * xs[2];
        ys[3] += alpha * xs[3];
    }
    for (yv, &xv) in yc.into_remainder().iter_mut().zip(xc.remainder().iter()) {
        *yv += alpha * xv;
    }
}

/// Vectorized 4x-unrolled scaled copy $y_i \leftarrow \alpha x_i$.
#[inline]
pub fn scale_copy_unrolled4(y: &mut [f64], alpha: f64, x: &[f64]) {
    let n = y.len().min(x.len());
    let mut yc = y[..n].chunks_exact_mut(4);
    let mut xc = x[..n].chunks_exact(4);
    for (ys, xs) in (&mut yc).zip(&mut xc) {
        ys[0] = alpha * xs[0];
        ys[1] = alpha * xs[1];
        ys[2] = alpha * xs[2];
        ys[3] = alpha * xs[3];
    }
    for (yv, &xv) in yc.into_remainder().iter_mut().zip(xc.remainder().iter()) {
        *yv = alpha * xv;
    }
}

/// Vectorized 4x-unrolled vector subtraction $\text{out}_i \leftarrow a_i - b_i$.
#[inline]
pub fn sub_into_unrolled4(out: &mut [f64], a: &[f64], b: &[f64]) {
    let n = out.len().min(a.len()).min(b.len());
    let mut oc = out[..n].chunks_exact_mut(4);
    let mut ac = a[..n].chunks_exact(4);
    let mut bc = b[..n].chunks_exact(4);
    for ((os, xs), ys) in (&mut oc).zip(&mut ac).zip(&mut bc) {
        os[0] = xs[0] - ys[0];
        os[1] = xs[1] - ys[1];
        os[2] = xs[2] - ys[2];
        os[3] = xs[3] - ys[3];
    }
    for ((ov, &xv), &yv) in oc
        .into_remainder()
        .iter_mut()
        .zip(ac.remainder().iter())
        .zip(bc.remainder().iter())
    {
        *ov = xv - yv;
    }
}

/// Welford single-pass online mean, variance, and extrema accumulator.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WelfordStats {
    count: u64,
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
}

impl WelfordStats {
    /// Creates a new empty Welford accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    /// Updates online statistics with a finite observation `x`.
    #[inline]
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
        if x < self.min {
            self.min = x;
        }
        if x > self.max {
            self.max = x;
        }
    }

    /// Merges another `WelfordStats` accumulator in parallel reductions using Chan's formula.
    pub fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = *other;
            return;
        }
        let n_a = self.count as f64;
        let n_b = other.count as f64;
        let n_ab = n_a + n_b;
        let delta = other.mean - self.mean;
        self.mean += delta * (n_b / n_ab);
        self.m2 += other.m2 + delta * delta * (n_a * n_b / n_ab);
        self.count += other.count;
        if other.min < self.min {
            self.min = other.min;
        }
        if other.max > self.max {
            self.max = other.max;
        }
    }

    /// Returns the number of accumulated observations.
    #[inline]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Returns the sample mean, or `None` if empty.
    #[inline]
    pub fn mean(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean)
        }
    }

    /// Returns the unbiased sample variance ($1/(n-1)$), or `None` if $n < 2$.
    #[inline]
    pub fn sample_variance(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some(self.m2 / ((self.count - 1) as f64))
        }
    }

    /// Returns the unbiased sample standard deviation, or `None` if $n < 2$.
    #[inline]
    pub fn sample_std_dev(&self) -> Option<f64> {
        self.sample_variance().map(f64::sqrt)
    }

    /// Returns `(min, max)` if at least one value has been pushed.
    #[inline]
    pub fn extrema(&self) -> Option<(f64, f64)> {
        if self.count == 0 {
            None
        } else {
            Some((self.min, self.max))
        }
    }
}

/// Dense row-major `f64` matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Creates a `rows x cols` zero-initialized matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows.saturating_mul(cols)],
        }
    }

    /// Creates a `n x n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut mat = Self::zeros(n, n);
        for i in 0..n {
            mat.data[i * n + i] = 1.0;
        }
        mat
    }

    /// Constructs a matrix from a flat row-major vector, verifying exact length and finiteness.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows.saturating_mul(cols);
        if data.len() != expected {
            return Err(DepositbetaError::DimensionMismatch {
                expected,
                actual: data.len(),
                context: "Matrix::from_vec",
            });
        }
        for (idx, &v) in data.iter().enumerate() {
            if !v.is_finite() {
                return Err(DepositbetaError::NonFiniteValue {
                    field: "Matrix::data",
                    index: idx,
                });
            }
        }
        Ok(Self { rows, cols, data })
    }

    /// Constructs a matrix from a slice of equal-length column vectors.
    pub fn from_columns(columns: &[Vec<f64>]) -> Result<Self> {
        if columns.is_empty() {
            return Err(DepositbetaError::EmptyInput {
                context: "Matrix::from_columns",
            });
        }
        let rows = columns[0].len();
        let cols = columns.len();
        let mut data = vec![0.0; rows.saturating_mul(cols)];
        for (j, col) in columns.iter().enumerate() {
            if col.len() != rows {
                return Err(DepositbetaError::DimensionMismatch {
                    expected: rows,
                    actual: col.len(),
                    context: "Matrix::from_columns",
                });
            }
            for (i, &v) in col.iter().enumerate() {
                if !v.is_finite() {
                    return Err(DepositbetaError::NonFiniteValue {
                        field: "Matrix::column",
                        index: i,
                    });
                }
                data[i * cols + j] = v;
            }
        }
        Ok(Self { rows, cols, data })
    }

    /// Number of rows.
    #[inline]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[inline]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Immutable view of the underlying row-major storage.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Mutable view of the underlying row-major storage.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Checked element lookup at `(row, col)`.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Option<f64> {
        if row < self.rows && col < self.cols {
            self.data.get(row * self.cols + col).copied()
        } else {
            None
        }
    }

    /// Checked element mutation at `(row, col)`.
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if row >= self.rows || col >= self.cols {
            return Err(DepositbetaError::DimensionMismatch {
                expected: self.rows.saturating_mul(self.cols),
                actual: row.saturating_mul(self.cols).saturating_add(col),
                context: "Matrix::set",
            });
        }
        self.data[row * self.cols + col] = value;
        Ok(())
    }

    /// Returns the transpose $A^\top \in \mathbb{R}^{\text{cols} \times \text{rows}}$ using 32x32 cache tiling.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        let _ = self.transpose_into(&mut out.data);
        out
    }

    /// Writes the transpose $A^\top$ into a pre-allocated flat slice `out_data` of length `>= cols * rows`.
    pub fn transpose_into(&self, out_data: &mut [f64]) -> Result<()> {
        const TILE: usize = 32;
        let r = self.rows;
        let c = self.cols;
        let needed = r.saturating_mul(c);
        if out_data.len() < needed {
            return Err(DepositbetaError::DimensionMismatch {
                expected: needed,
                actual: out_data.len(),
                context: "Matrix::transpose_into",
            });
        }
        let mut i0 = 0usize;
        while i0 < r {
            let i_end = (i0 + TILE).min(r);
            let mut j0 = 0usize;
            while j0 < c {
                let j_end = (j0 + TILE).min(c);
                for i in i0..i_end {
                    let row_off = i * c;
                    for j in j0..j_end {
                        out_data[j * r + i] = self.data[row_off + j];
                    }
                }
                j0 += TILE;
            }
            i0 += TILE;
        }
        Ok(())
    }

    /// Computes matrix-matrix product $C = A B$ into pre-allocated `out` using `rhs_t_buf`
    /// (`rhs.cols() * rhs.rows()`) with zero heap allocations.
    ///
    /// Uses a cache-blocked 4x4 register-tiled microkernel (MC=64, KC=64, NC=64) when
    /// `rows >= 4 && cols >= 4 && rhs.cols >= 4 && k <= 256` for high L1/FMA utilization
    /// with zero transpose cost, and falls back to transposed 4x-unrolled block-compensated
    /// dot products for larger inner dimensions `k > 256` or skinny matrices.
    pub fn matmul_into(&self, rhs: &Self, rhs_t_buf: &mut [f64], out: &mut Self) -> Result<()> {
        if self.cols != rhs.rows {
            return Err(DepositbetaError::DimensionMismatch {
                expected: self.cols,
                actual: rhs.rows,
                context: "Matrix::matmul_into",
            });
        }
        if out.rows != self.rows || out.cols != rhs.cols {
            return Err(DepositbetaError::DimensionMismatch {
                expected: self.rows.saturating_mul(rhs.cols),
                actual: out.data.len(),
                context: "Matrix::matmul_into (out)",
            });
        }
        let m = self.rows;
        let k = self.cols;
        let n = rhs.cols;
        let needed_t = n.saturating_mul(k);
        if rhs_t_buf.len() < needed_t {
            return Err(DepositbetaError::DimensionMismatch {
                expected: needed_t,
                actual: rhs_t_buf.len(),
                context: "Matrix::matmul_into (rhs_t_buf)",
            });
        }

        if m >= 4 && n >= 4 && k <= SIMD_BLOCK {
            const MC: usize = 64;
            const KC: usize = 64;
            const NC: usize = 64;
            let a = &self.data;
            let b = &rhs.data;
            let c = &mut out.data;
            c.fill(0.0);

            let mut i0 = 0usize;
            while i0 < m {
                let i_end = (i0 + MC).min(m);
                let mut p0 = 0usize;
                while p0 < k {
                    let p_end = (p0 + KC).min(k);
                    let mut j0 = 0usize;
                    while j0 < n {
                        let j_end = (j0 + NC).min(n);

                        let mut i = i0;
                        while i + 4 <= i_end {
                            let r0 = i * k;
                            let r1 = (i + 1) * k;
                            let r2 = (i + 2) * k;
                            let r3 = (i + 3) * k;
                            let c0_off = i * n;
                            let c1_off = (i + 1) * n;
                            let c2_off = (i + 2) * n;
                            let c3_off = (i + 3) * n;

                            let mut j = j0;
                            while j + 4 <= j_end {
                                let (mut s00, mut s01, mut s02, mut s03) = (0.0, 0.0, 0.0, 0.0);
                                let (mut s10, mut s11, mut s12, mut s13) = (0.0, 0.0, 0.0, 0.0);
                                let (mut s20, mut s21, mut s22, mut s23) = (0.0, 0.0, 0.0, 0.0);
                                let (mut s30, mut s31, mut s32, mut s33) = (0.0, 0.0, 0.0, 0.0);
                                for p in p0..p_end {
                                    let b_row = &b[p * n + j..p * n + j + 4];
                                    let b0 = b_row[0];
                                    let b1 = b_row[1];
                                    let b2 = b_row[2];
                                    let b3 = b_row[3];

                                    let a0 = a[r0 + p];
                                    s00 += a0 * b0;
                                    s01 += a0 * b1;
                                    s02 += a0 * b2;
                                    s03 += a0 * b3;

                                    let a1 = a[r1 + p];
                                    s10 += a1 * b0;
                                    s11 += a1 * b1;
                                    s12 += a1 * b2;
                                    s13 += a1 * b3;

                                    let a2 = a[r2 + p];
                                    s20 += a2 * b0;
                                    s21 += a2 * b1;
                                    s22 += a2 * b2;
                                    s23 += a2 * b3;

                                    let a3 = a[r3 + p];
                                    s30 += a3 * b0;
                                    s31 += a3 * b1;
                                    s32 += a3 * b2;
                                    s33 += a3 * b3;
                                }
                                c[c0_off + j] += s00;
                                c[c0_off + j + 1] += s01;
                                c[c0_off + j + 2] += s02;
                                c[c0_off + j + 3] += s03;
                                c[c1_off + j] += s10;
                                c[c1_off + j + 1] += s11;
                                c[c1_off + j + 2] += s12;
                                c[c1_off + j + 3] += s13;
                                c[c2_off + j] += s20;
                                c[c2_off + j + 1] += s21;
                                c[c2_off + j + 2] += s22;
                                c[c2_off + j + 3] += s23;
                                c[c3_off + j] += s30;
                                c[c3_off + j + 1] += s31;
                                c[c3_off + j + 2] += s32;
                                c[c3_off + j + 3] += s33;
                                j += 4;
                            }
                            while j < j_end {
                                let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                                for p in p0..p_end {
                                    let bp = b[p * n + j];
                                    s0 += a[r0 + p] * bp;
                                    s1 += a[r1 + p] * bp;
                                    s2 += a[r2 + p] * bp;
                                    s3 += a[r3 + p] * bp;
                                }
                                c[c0_off + j] += s0;
                                c[c1_off + j] += s1;
                                c[c2_off + j] += s2;
                                c[c3_off + j] += s3;
                                j += 1;
                            }
                            i += 4;
                        }
                        while i < i_end {
                            let ri = i * k;
                            let ci = i * n;
                            for p in p0..p_end {
                                let aip = a[ri + p];
                                axpy_unrolled4(
                                    &mut c[ci + j0..ci + j_end],
                                    aip,
                                    &b[p * n + j0..p * n + j_end],
                                );
                            }
                            i += 1;
                        }
                        j0 += NC;
                    }
                    p0 += KC;
                }
                i0 += MC;
            }
            return Ok(());
        }

        rhs.transpose_into(&mut rhs_t_buf[..needed_t])?;
        for i in 0..m {
            let a_row = &self.data[i * k..(i + 1) * k];
            let out_off = i * n;
            for j in 0..n {
                let b_col = &rhs_t_buf[j * k..(j + 1) * k];
                out.data[out_off + j] = dot_unrolled4(a_row, b_col);
            }
        }
        Ok(())
    }

    /// Computes matrix-matrix product $C = A B$ using cache-contiguous transposed rows
    /// and 4x-unrolled block-compensated inner products.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(DepositbetaError::DimensionMismatch {
                expected: self.cols,
                actual: rhs.rows,
                context: "Matrix::matmul",
            });
        }
        let mut rhs_t_buf = vec![0.0; rhs.cols.saturating_mul(rhs.rows)];
        let mut out = Self::zeros(self.rows, rhs.cols);
        self.matmul_into(rhs, &mut rhs_t_buf, &mut out)?;
        Ok(out)
    }

    /// Computes matrix-vector product $y = A x$ into a pre-allocated slice `out` (zero heap allocations).
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if self.cols != x.len() {
            return Err(DepositbetaError::DimensionMismatch {
                expected: self.cols,
                actual: x.len(),
                context: "Matrix::matvec_into (x)",
            });
        }
        if self.rows != out.len() {
            return Err(DepositbetaError::DimensionMismatch {
                expected: self.rows,
                actual: out.len(),
                context: "Matrix::matvec_into (out)",
            });
        }
        let k = self.cols;
        for (i, slot) in out.iter_mut().enumerate() {
            let row_offset = i * k;
            *slot = dot_unrolled4(&self.data[row_offset..row_offset + k], x);
        }
        Ok(())
    }

    /// Computes matrix-vector product $y = A x$ with 4x-unrolled block-compensated summation.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.rows];
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }
}

/// Compressed Sparse Row (CSR) matrix for high-dimensional fixed-effect incidence operators
/// and sparse panel linear algebra.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    rows: usize,
    cols: usize,
    row_ptr: Vec<usize>,
    col_ind: Vec<usize>,
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Constructs a CSR matrix from `(row, col, value)` triplets using a flat counting-sort
    /// partition (no nested `Vec<Vec<_>>`), summing duplicate entries with Neumaier compensation.
    pub fn from_triplets(
        rows: usize,
        cols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> Result<Self> {
        let mut row_counts = vec![0usize; rows];
        for (idx, &(r, c, v)) in triplets.iter().enumerate() {
            if !v.is_finite() {
                return Err(DepositbetaError::NonFiniteValue {
                    field: "CsrMatrix::triplets",
                    index: idx,
                });
            }
            if r >= rows || c >= cols {
                return Err(DepositbetaError::DimensionMismatch {
                    expected: rows.saturating_mul(cols),
                    actual: r.saturating_mul(cols).saturating_add(c),
                    context: "CsrMatrix::from_triplets",
                });
            }
            row_counts[r] += 1;
        }

        let mut offsets = vec![0usize; rows + 1];
        for r in 0..rows {
            offsets[r + 1] = offsets[r] + row_counts[r];
        }
        let mut cursor = offsets.clone();
        let mut flat_entries = vec![(0usize, 0.0_f64); triplets.len()];
        for &(r, c, v) in triplets {
            let pos = cursor[r];
            flat_entries[pos] = (c, v);
            cursor[r] = pos + 1;
        }

        let mut row_ptr = Vec::with_capacity(rows + 1);
        let mut col_ind = Vec::with_capacity(triplets.len());
        let mut values = Vec::with_capacity(triplets.len());
        row_ptr.push(0);

        for r in 0..rows {
            let entries = &mut flat_entries[offsets[r]..offsets[r + 1]];
            if !entries.is_empty() {
                entries.sort_unstable_by_key(|&(c, _)| c);
                let mut cur_col = entries[0].0;
                let mut acc = NeumaierSum::new();
                for &(c, v) in entries.iter() {
                    if c == cur_col {
                        acc.add(v);
                    } else {
                        let tot = acc.total();
                        if tot != 0.0 {
                            col_ind.push(cur_col);
                            values.push(tot);
                        }
                        cur_col = c;
                        acc = NeumaierSum::new();
                        acc.add(v);
                    }
                }
                let tot = acc.total();
                if tot != 0.0 {
                    col_ind.push(cur_col);
                    values.push(tot);
                }
            }
            row_ptr.push(col_ind.len());
        }

        Ok(Self {
            rows,
            cols,
            row_ptr,
            col_ind,
            values,
        })
    }

    /// Number of rows.
    #[inline]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[inline]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Number of stored non-zero entries.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Sparse matrix-vector product $y = A x$ with Neumaier compensation.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.cols {
            return Err(DepositbetaError::DimensionMismatch {
                expected: self.cols,
                actual: x.len(),
                context: "CsrMatrix::matvec",
            });
        }
        let mut y = vec![0.0; self.rows];
        for (r, slot) in y.iter_mut().enumerate() {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            let mut acc = NeumaierSum::new();
            for idx in start..end {
                acc.add(self.values[idx] * x[self.col_ind[idx]]);
            }
            *slot = acc.total();
        }
        Ok(y)
    }

    /// Sparse transpose matrix-vector product $y = A^\top x$ with Neumaier compensation.
    pub fn matvec_transpose(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.rows {
            return Err(DepositbetaError::DimensionMismatch {
                expected: self.rows,
                actual: x.len(),
                context: "CsrMatrix::matvec_transpose",
            });
        }
        let mut accs = vec![NeumaierSum::new(); self.cols];
        for (r, &xr) in x.iter().enumerate() {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            for idx in start..end {
                accs[self.col_ind[idx]].add(self.values[idx] * xr);
            }
        }
        Ok(accs.iter().map(NeumaierSum::total).collect())
    }
}

/// Output of pivoted Householder QR least-squares estimation:
/// solves $\min_\beta \|W^{1/2}(y - X\beta)\|_2$ and recovers $(X^\top W X)^{-1}$.
#[derive(Debug, Clone)]
pub struct QrOlsSolution {
    /// Estimated slope vector $\hat{\beta} \in \mathbb{R}^K$.
    pub coefficients: Vec<f64>,
    /// Symmetric inverse Gram (bread) matrix $B = (X^\top W X)^{-1} \in \mathbb{R}^{K \times K}$.
    pub bread: Matrix,
    /// Detected numerical rank of $W^{1/2} X$.
    pub rank: usize,
    /// Estimated condition number $\kappa_2(R) \approx |R_{\max}| / |R_{\min}|$.
    pub condition_estimate: f64,
}

/// Output of symmetric Jacobi eigendecomposition $A = Q \Lambda Q^\top$.
#[derive(Debug, Clone)]
pub struct SymmetricEigen {
    /// Eigenvalues sorted in descending algebraic order.
    pub eigenvalues: Vec<f64>,
    /// Orthogonal eigenvector matrix $Q$ (columns correspond to `eigenvalues`).
    pub eigenvectors: Matrix,
    /// Jacobi sweeps executed.
    pub sweeps: usize,
}

/// Reusable flat contiguous buffers for column-pivoted Householder QR least-squares solves.
///
/// Eliminates inner-loop allocations when solving thousands of regressions (e.g., bank-by-bank
/// DSS 2021 expense betas or Monte Carlo / bootstrap replications).
#[derive(Debug, Clone, Default)]
pub struct QrWorkspace {
    col_buf: Vec<f64>,
    rhs_buf: Vec<f64>,
    v_buf: Vec<f64>,
    perm: Vec<usize>,
    col_scales: Vec<f64>,
    r_mat: Vec<f64>,
    r_inv: Vec<f64>,
    z_buf: Vec<f64>,
}

impl QrWorkspace {
    /// Creates an empty reusable QR workspace.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a QR workspace pre-allocated for up to `max_rows` observations and `max_cols` regressors.
    pub fn with_capacity(max_rows: usize, max_cols: usize) -> Self {
        Self {
            col_buf: Vec::with_capacity(max_rows.saturating_mul(max_cols)),
            rhs_buf: Vec::with_capacity(max_rows),
            v_buf: Vec::with_capacity(max_rows),
            perm: Vec::with_capacity(max_cols),
            col_scales: Vec::with_capacity(max_cols),
            r_mat: Vec::with_capacity(max_cols.saturating_mul(max_cols)),
            r_inv: Vec::with_capacity(max_cols.saturating_mul(max_cols)),
            z_buf: Vec::with_capacity(max_cols),
        }
    }
}

/// Solves a dense weighted/unweighted least-squares system on a flat row-major slice
/// `x_data` (`rows * cols`) with **zero heap allocations**, writing $\hat{\beta}$ into
/// `out_coeffs` (`cols`) and $(X^\top W X)^{-1}$ into `out_bread` (`cols * cols`).
///
/// Returns `(rank, condition_estimate)`.
#[allow(clippy::too_many_arguments)]
pub fn qr_ols_solve_raw_into(
    rows: usize,
    cols: usize,
    x_data: &[f64],
    y: &[f64],
    weights: Option<&[f64]>,
    rank_tol: f64,
    ws: &mut QrWorkspace,
    out_coeffs: &mut [f64],
    out_bread: &mut [f64],
) -> Result<(usize, f64)> {
    let n = rows;
    let k = cols;
    if n == 0 || k == 0 {
        return Err(DepositbetaError::EmptyInput {
            context: "linalg::qr_ols_solve",
        });
    }
    if x_data.len() != n.saturating_mul(k) {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n.saturating_mul(k),
            actual: x_data.len(),
            context: "linalg::qr_ols_solve (x_data)",
        });
    }
    if y.len() != n {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n,
            actual: y.len(),
            context: "linalg::qr_ols_solve (y)",
        });
    }
    if out_coeffs.len() != k {
        return Err(DepositbetaError::DimensionMismatch {
            expected: k,
            actual: out_coeffs.len(),
            context: "linalg::qr_ols_solve (out_coeffs)",
        });
    }
    if out_bread.len() != k.saturating_mul(k) {
        return Err(DepositbetaError::DimensionMismatch {
            expected: k.saturating_mul(k),
            actual: out_bread.len(),
            context: "linalg::qr_ols_solve (out_bread)",
        });
    }
    if !rank_tol.is_finite() || rank_tol < 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "rank_tol",
            message: format!("expected finite rank_tol >= 0, got {rank_tol}"),
        });
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(DepositbetaError::DimensionMismatch {
                expected: n,
                actual: w.len(),
                context: "linalg::qr_ols_solve (weights)",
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
    for (i, &yi) in y.iter().enumerate() {
        if !yi.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "y",
                index: i,
            });
        }
    }
    for (idx, &v) in x_data.iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "x",
                index: idx,
            });
        }
    }
    if n < k {
        return Err(DepositbetaError::RankDeficient {
            rank: n,
            expected_rank: k,
            context: "linalg::qr_ols_solve",
        });
    }

    // Build flat column-major W^{1/2} X (size k * n) and W^{1/2} y (size n) using 64-row strips.
    ws.col_buf.resize(k * n, 0.0);
    ws.rhs_buf.resize(n, 0.0);

    const ROW_STRIP: usize = 64;
    match weights {
        Some(w) => {
            let mut i0 = 0usize;
            while i0 < n {
                let i_end = (i0 + ROW_STRIP).min(n);
                for i in i0..i_end {
                    let sw = w[i].sqrt();
                    ws.rhs_buf[i] = sw * y[i];
                    let row_off = i * k;
                    for j in 0..k {
                        ws.col_buf[j * n + i] = sw * x_data[row_off + j];
                    }
                }
                i0 += ROW_STRIP;
            }
        }
        None => {
            ws.rhs_buf.copy_from_slice(y);
            let mut i0 = 0usize;
            while i0 < n {
                let i_end = (i0 + ROW_STRIP).min(n);
                for i in i0..i_end {
                    let row_off = i * k;
                    for j in 0..k {
                        ws.col_buf[j * n + i] = x_data[row_off + j];
                    }
                }
                i0 += ROW_STRIP;
            }
        }
    }

    qr_ols_solve_prepared(n, k, rank_tol, ws, out_coeffs, out_bread)
}

/// Solves a dense weighted/unweighted least-squares system directly from contiguous
/// column-major regressor slices `x_cols` (each of length `rows`) without an intermediate
/// row-major transpose copy.
#[allow(clippy::too_many_arguments)]
pub fn qr_ols_solve_col_slices_into(
    rows: usize,
    x_cols: &[&[f64]],
    y: &[f64],
    weights: Option<&[f64]>,
    rank_tol: f64,
    ws: &mut QrWorkspace,
    out_coeffs: &mut [f64],
    out_bread: &mut [f64],
) -> Result<(usize, f64)> {
    let n = rows;
    let k = x_cols.len();
    if n == 0 || k == 0 {
        return Err(DepositbetaError::EmptyInput {
            context: "linalg::qr_ols_solve_col_slices_into",
        });
    }
    if y.len() != n {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n,
            actual: y.len(),
            context: "linalg::qr_ols_solve_col_slices_into (y)",
        });
    }
    if out_coeffs.len() != k {
        return Err(DepositbetaError::DimensionMismatch {
            expected: k,
            actual: out_coeffs.len(),
            context: "linalg::qr_ols_solve_col_slices_into (out_coeffs)",
        });
    }
    if out_bread.len() != k.saturating_mul(k) {
        return Err(DepositbetaError::DimensionMismatch {
            expected: k.saturating_mul(k),
            actual: out_bread.len(),
            context: "linalg::qr_ols_solve_col_slices_into (out_bread)",
        });
    }
    if !rank_tol.is_finite() || rank_tol < 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "rank_tol",
            message: format!("expected finite rank_tol >= 0, got {rank_tol}"),
        });
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(DepositbetaError::DimensionMismatch {
                expected: n,
                actual: w.len(),
                context: "linalg::qr_ols_solve_col_slices_into (weights)",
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
    for (j, col) in x_cols.iter().enumerate() {
        if col.len() != n {
            return Err(DepositbetaError::DimensionMismatch {
                expected: n,
                actual: col.len(),
                context: format_col_ctx(j),
            });
        }
    }
    if n < k {
        return Err(DepositbetaError::RankDeficient {
            rank: n,
            expected_rank: k,
            context: "linalg::qr_ols_solve_col_slices_into",
        });
    }

    // Fast path: equilibrated normal-equation Cholesky (G = D X^T W X D) when well-conditioned
    // (kappa(Z) <= 100 => kappa^2 * eps <= 1e-12), avoiding 11+ MB of Householder reflector copies.
    if k <= 64 && n >= 1_024 && (rank_tol == 0.0 || rank_tol <= 1e-10) {
        if let Some(res) =
            try_equilibrated_cholesky_ols(n, k, x_cols, y, weights, out_coeffs, out_bread)?
        {
            return Ok(res);
        }
    }

    ws.col_buf.resize(k * n, 0.0);
    ws.rhs_buf.resize(n, 0.0);
    ws.col_scales.clear();
    ws.col_scales.resize(k, 1.0);
    let mut max_abs_cols = vec![0.0_f64; k];
    let mut precomputed_norm_sq = vec![0.0_f64; k];

    match weights {
        Some(w) => {
            // Reuse v_buf to store sqrt(w) once across all columns.
            ws.v_buf.resize(n, 0.0);
            for i in 0..n {
                let yi = y[i];
                if !yi.is_finite() {
                    return Err(DepositbetaError::NonFiniteValue {
                        field: "y",
                        index: i,
                    });
                }
                let sw = w[i].sqrt();
                ws.v_buf[i] = sw;
                ws.rhs_buf[i] = sw * yi;
            }
            for (j, col) in x_cols.iter().enumerate() {
                let dst = &mut ws.col_buf[j * n..(j + 1) * n];
                let mut outer_nsq = NeumaierSum::new();
                let mut max_abs = 0.0_f64;
                let mut start = 0usize;
                while start < n {
                    let end = (start + SIMD_BLOCK).min(n);
                    let mut dc = dst[start..end].chunks_exact_mut(4);
                    let mut cc = col[start..end].chunks_exact(4);
                    let mut wc = ws.v_buf[start..end].chunks_exact(4);
                    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                    for ((d, c), s) in (&mut dc).zip(&mut cc).zip(&mut wc) {
                        let v0 = s[0] * c[0];
                        let v1 = s[1] * c[1];
                        let v2 = s[2] * c[2];
                        let v3 = s[3] * c[3];
                        d[0] = v0;
                        d[1] = v1;
                        d[2] = v2;
                        d[3] = v3;
                        max_abs = max_abs
                            .max(v0.abs())
                            .max(v1.abs())
                            .max(v2.abs())
                            .max(v3.abs());
                        s0 += v0 * v0;
                        s1 += v1 * v1;
                        s2 += v2 * v2;
                        s3 += v3 * v3;
                    }
                    let mut blk = (s0 + s1) + (s2 + s3);
                    for ((dv, &cv), &sv) in dc
                        .into_remainder()
                        .iter_mut()
                        .zip(cc.remainder().iter())
                        .zip(wc.remainder().iter())
                    {
                        let v = sv * cv;
                        *dv = v;
                        max_abs = max_abs.max(v.abs());
                        blk += v * v;
                    }
                    if !max_abs.is_finite() {
                        for (i, &cv) in col.iter().enumerate() {
                            if !cv.is_finite() {
                                return Err(DepositbetaError::NonFiniteValue {
                                    field: "x",
                                    index: j * n + i,
                                });
                            }
                        }
                        return Err(DepositbetaError::NumericalInstability {
                            context: "linalg::qr_ols_solve_col_slices_into",
                            detail: format!("non-finite weighted entry in column {j}"),
                        });
                    }
                    outer_nsq.add(blk);
                    start = end;
                }
                max_abs_cols[j] = max_abs;
                precomputed_norm_sq[j] = outer_nsq.total();
            }
        }
        None => {
            for (i, &yi) in y.iter().enumerate() {
                if !yi.is_finite() {
                    return Err(DepositbetaError::NonFiniteValue {
                        field: "y",
                        index: i,
                    });
                }
                ws.rhs_buf[i] = yi;
            }
            for (j, col) in x_cols.iter().enumerate() {
                let dst = &mut ws.col_buf[j * n..(j + 1) * n];
                let mut outer_nsq = NeumaierSum::new();
                let mut max_abs = 0.0_f64;
                let mut start = 0usize;
                while start < n {
                    let end = (start + SIMD_BLOCK).min(n);
                    let mut dc = dst[start..end].chunks_exact_mut(4);
                    let mut cc = col[start..end].chunks_exact(4);
                    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                    for (d, c) in (&mut dc).zip(&mut cc) {
                        let v0 = c[0];
                        let v1 = c[1];
                        let v2 = c[2];
                        let v3 = c[3];
                        d[0] = v0;
                        d[1] = v1;
                        d[2] = v2;
                        d[3] = v3;
                        max_abs = max_abs
                            .max(v0.abs())
                            .max(v1.abs())
                            .max(v2.abs())
                            .max(v3.abs());
                        s0 += v0 * v0;
                        s1 += v1 * v1;
                        s2 += v2 * v2;
                        s3 += v3 * v3;
                    }
                    let mut blk = (s0 + s1) + (s2 + s3);
                    for (dv, &cv) in dc.into_remainder().iter_mut().zip(cc.remainder().iter()) {
                        *dv = cv;
                        max_abs = max_abs.max(cv.abs());
                        blk += cv * cv;
                    }
                    outer_nsq.add(blk);
                    start = end;
                }
                if !max_abs.is_finite() {
                    for (i, &cv) in col.iter().enumerate() {
                        if !cv.is_finite() {
                            return Err(DepositbetaError::NonFiniteValue {
                                field: "x",
                                index: j * n + i,
                            });
                        }
                    }
                }
                max_abs_cols[j] = max_abs;
                precomputed_norm_sq[j] = outer_nsq.total();
            }
        }
    }

    qr_ols_solve_prepared_with_norms(
        n,
        k,
        rank_tol,
        ws,
        Some((&max_abs_cols, &precomputed_norm_sq)),
        out_coeffs,
        out_bread,
    )
}

fn qr_ols_solve_prepared(
    n: usize,
    k: usize,
    rank_tol: f64,
    ws: &mut QrWorkspace,
    out_coeffs: &mut [f64],
    out_bread: &mut [f64],
) -> Result<(usize, f64)> {
    qr_ols_solve_prepared_with_norms(n, k, rank_tol, ws, None, out_coeffs, out_bread)
}

#[inline]
const fn format_col_ctx(_j: usize) -> &'static str {
    "linalg::qr_ols_solve_col_slices_into (x_cols)"
}

/// Fast exact normal-equation Cholesky solver for well-conditioned tall panels (`n >= 1024, k <= 64`).
/// Returns `Ok(Some((rank, cond_est)))` when `cond_2(Z) <= 100.0` (guaranteeing `< 1e-12` precision)
/// or `Ok(None)` to fall back transparently to column-pivoted Householder QR.
fn try_equilibrated_cholesky_ols(
    n: usize,
    k: usize,
    x_cols: &[&[f64]],
    y: &[f64],
    weights: Option<&[f64]>,
    out_coeffs: &mut [f64],
    out_bread: &mut [f64],
) -> Result<Option<(usize, f64)>> {
    // Single L1-blocked pass for unweighted k <= 8 fuses validation, max_abs, X^T X, and X^T y.
    let mut scales = vec![0.0_f64; k];
    let mut g_data = vec![0.0_f64; k * k];
    let mut rhs = vec![0.0_f64; k];

    if weights.is_none() && k <= 8 {
        let mut xtx_acc = vec![NeumaierSum::new(); k * k];
        let mut xty_acc = vec![NeumaierSum::new(); k];
        let mut x_max = [0.0_f64; 8];
        let mut y_inf = 0.0_f64;
        let mut blk_xx = [0.0_f64; 64];
        let mut blk_xy = [0.0_f64; 8];
        let mut start = 0usize;
        while start < n {
            let end = (start + SIMD_BLOCK).min(n);
            blk_xx.fill(0.0);
            blk_xy.fill(0.0);
            for i in start..end {
                let yi = y[i];
                if !yi.is_finite() {
                    return Err(DepositbetaError::NonFiniteValue {
                        field: "y",
                        index: i,
                    });
                }
                let ay = yi.abs();
                if ay > y_inf {
                    y_inf = ay;
                }
                let mut xv = [0.0_f64; 8];
                for a in 0..k {
                    let v = x_cols[a][i];
                    if !v.is_finite() {
                        return Err(DepositbetaError::NonFiniteValue {
                            field: "x",
                            index: a * n + i,
                        });
                    }
                    let av = v.abs();
                    if av > x_max[a] {
                        x_max[a] = av;
                    }
                    xv[a] = v;
                    blk_xy[a] += v * yi;
                }
                for a in 0..k {
                    let xa = xv[a];
                    for b in a..k {
                        blk_xx[a * k + b] += xa * xv[b];
                    }
                }
            }
            for a in 0..k {
                xty_acc[a].add(blk_xy[a]);
                for b in a..k {
                    xtx_acc[a * k + b].add(blk_xx[a * k + b]);
                }
            }
            start = end;
        }
        if y_inf > 0.0 && !(1e-80..=1e80).contains(&y_inf) {
            return Ok(None);
        }
        for a in 0..k {
            if x_max[a] == 0.0 || !(1e-80..=1e80).contains(&x_max[a]) {
                return Ok(None);
            }
            let djj = xtx_acc[a * k + a].total();
            if !djj.is_finite() || djj <= 0.0 {
                return Ok(None);
            }
            scales[a] = 1.0 / djj.sqrt();
        }
        for a in 0..k {
            g_data[a * k + a] = 1.0;
            let sa = scales[a];
            rhs[a] = sa * xty_acc[a].total();
            for b in (a + 1)..k {
                let val = sa * scales[b] * xtx_acc[a * k + b].total();
                if !val.is_finite() {
                    return Ok(None);
                }
                g_data[a * k + b] = val;
                g_data[b * k + a] = val;
            }
        }
    } else {
        // Check finiteness + normal range for y and all x columns while computing column norms.
        let mut y_inf = 0.0_f64;
        for (i, &yi) in y.iter().enumerate() {
            if !yi.is_finite() {
                return Err(DepositbetaError::NonFiniteValue {
                    field: "y",
                    index: i,
                });
            }
            let ay = yi.abs();
            if ay > y_inf {
                y_inf = ay;
            }
        }
        if y_inf > 0.0 && !(1e-80..=1e80).contains(&y_inf) {
            return Ok(None);
        }
        if let Some(w) = weights {
            let max_w = w.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
            if max_w > 0.0 && !(1e-80..=1e80).contains(&max_w) {
                return Ok(None);
            }
        }
        for (j, col) in x_cols.iter().enumerate() {
            let mut max_abs = 0.0_f64;
            let mut outer = NeumaierSum::new();
            let mut start = 0usize;
            while start < n {
                let end = (start + SIMD_BLOCK).min(n);
                let mut blk = 0.0_f64;
                match weights {
                    Some(w) => {
                        for i in start..end {
                            let v = col[i];
                            if !v.is_finite() {
                                return Err(DepositbetaError::NonFiniteValue {
                                    field: "x",
                                    index: j * n + i,
                                });
                            }
                            let av = v.abs();
                            if av > max_abs {
                                max_abs = av;
                            }
                            blk += w[i] * v * v;
                        }
                    }
                    None => {
                        for i in start..end {
                            let v = col[i];
                            if !v.is_finite() {
                                return Err(DepositbetaError::NonFiniteValue {
                                    field: "x",
                                    index: j * n + i,
                                });
                            }
                            let av = v.abs();
                            if av > max_abs {
                                max_abs = av;
                            }
                            blk += v * v;
                        }
                    }
                }
                outer.add(blk);
                start = end;
            }
            if max_abs == 0.0 || !(1e-80..=1e80).contains(&max_abs) {
                return Ok(None);
            }
            let djj = outer.total();
            if !djj.is_finite() || djj <= 0.0 {
                return Ok(None);
            }
            scales[j] = 1.0 / djj.sqrt();
        }

        // Form equilibrated symmetric correlation matrix G = D X^T W X D and rhs r = D X^T W y.
        for a in 0..k {
            g_data[a * k + a] = 1.0;
            let sa = scales[a];
            let col_a = x_cols[a];
            let ry = match weights {
                Some(w) => weighted_dot_unrolled4(col_a, y, w),
                None => dot_unrolled4(col_a, y),
            };
            rhs[a] = sa * ry;
            for b in (a + 1)..k {
                let dot = match weights {
                    Some(w) => weighted_dot_unrolled4(col_a, x_cols[b], w),
                    None => dot_unrolled4(col_a, x_cols[b]),
                };
                let val = sa * scales[b] * dot;
                if !val.is_finite() {
                    return Ok(None);
                }
                g_data[a * k + b] = val;
                g_data[b * k + a] = val;
            }
        }
    }

    let g_mat = Matrix {
        rows: k,
        cols: k,
        data: g_data,
    };
    let Ok(l_mat) = cholesky_decompose(&g_mat) else {
        return Ok(None);
    };
    let l = l_mat.as_slice();
    let mut l_max = 0.0_f64;
    let mut l_min = f64::INFINITY;
    for j in 0..k {
        let dj = l[j * k + j];
        if dj > l_max {
            l_max = dj;
        }
        if dj < l_min {
            l_min = dj;
        }
    }
    let cond_est = if l_min > 0.0 {
        l_max / l_min
    } else {
        f64::INFINITY
    };
    if !cond_est.is_finite() || cond_est > 100.0 {
        return Ok(None);
    }

    // Solve L z = r, L^T u = z, unscale beta = D u.
    let mut z = vec![0.0_f64; k];
    for i in 0..k {
        let sum = dot_unrolled4(&l[i * k..i * k + i], &z[..i]);
        z[i] = (rhs[i] - sum) / l[i * k + i];
    }
    let mut u = vec![0.0_f64; k];
    for i in (0..k).rev() {
        let mut acc = NeumaierSum::new();
        for m in (i + 1)..k {
            acc.add(l[m * k + i] * u[m]);
        }
        let ui = (z[i] - acc.total()) / l[i * k + i];
        if !ui.is_finite() {
            return Ok(None);
        }
        u[i] = ui;
        out_coeffs[i] = scales[i] * ui;
        if !out_coeffs[i].is_finite() {
            return Ok(None);
        }
    }

    // Invert L and form symmetric bread B = D (L^{-1})^T L^{-1} D.
    let mut l_inv = vec![0.0_f64; k * k];
    for col in 0..k {
        l_inv[col * k + col] = 1.0 / l[col * k + col];
        for row in (col + 1)..k {
            let mut acc = NeumaierSum::new();
            for m in col..row {
                acc.add(l[row * k + m] * l_inv[m * k + col]);
            }
            let val = -acc.total() / l[row * k + row];
            if !val.is_finite() {
                return Ok(None);
            }
            l_inv[row * k + col] = val;
        }
    }
    for a in 0..k {
        let sa = scales[a];
        for b in a..k {
            let mut acc = NeumaierSum::new();
            for m in b..k {
                acc.add(l_inv[m * k + a] * l_inv[m * k + b]);
            }
            let val = sa * scales[b] * acc.total();
            if !val.is_finite() {
                return Ok(None);
            }
            out_bread[a * k + b] = val;
            out_bread[b * k + a] = val;
        }
    }

    Ok(Some((k, cond_est)))
}

fn qr_ols_solve_prepared_with_norms(
    n: usize,
    k: usize,
    rank_tol: f64,
    ws: &mut QrWorkspace,
    precomputed: Option<(&[f64], &[f64])>,
    out_coeffs: &mut [f64],
    out_bread: &mut [f64],
) -> Result<(usize, f64)> {
    ws.v_buf.resize(n, 0.0);
    ws.r_mat.clear();
    ws.r_mat.resize(k * k, 0.0);
    ws.perm.clear();
    ws.perm.extend(0..k);
    ws.col_scales.clear();
    ws.col_scales.resize(k, 1.0);

    // Overflow/underflow-safe unit-norm column equilibration so mixed-scale regressors
    // (e.g., total assets in USD alongside decimal interest rate changes) never trigger
    // false rank-deficiency or norm-squared overflow during Householder QR pivoting.
    for c in 0..k {
        let col = &mut ws.col_buf[c * n..(c + 1) * n];
        let (max_abs, pre_nsq) = match precomputed {
            Some((ms, ns)) => (ms[c], Some(ns[c])),
            None => (col.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())), None),
        };
        if max_abs == 0.0 || !max_abs.is_finite() {
            return Err(DepositbetaError::RankDeficient {
                rank: c,
                expected_rank: k,
                context: "linalg::qr_ols_solve",
            });
        }
        let col_norm = if !(1e-100..=1e100).contains(&max_abs) {
            let inv_m = 1.0 / max_abs;
            let mut cc = col.chunks_exact_mut(4);
            for chunk in &mut cc {
                chunk[0] *= inv_m;
                chunk[1] *= inv_m;
                chunk[2] *= inv_m;
                chunk[3] *= inv_m;
            }
            for v in cc.into_remainder() {
                *v *= inv_m;
            }
            let scaled_norm = norm_sq_unrolled4(col).sqrt();
            if scaled_norm == 0.0 || !scaled_norm.is_finite() {
                return Err(DepositbetaError::RankDeficient {
                    rank: c,
                    expected_rank: k,
                    context: "linalg::qr_ols_solve",
                });
            }
            let inv_sn = 1.0 / scaled_norm;
            let mut cc = col.chunks_exact_mut(4);
            for chunk in &mut cc {
                chunk[0] *= inv_sn;
                chunk[1] *= inv_sn;
                chunk[2] *= inv_sn;
                chunk[3] *= inv_sn;
            }
            for v in cc.into_remainder() {
                *v *= inv_sn;
            }
            max_abs * scaled_norm
        } else {
            let nsq = pre_nsq.unwrap_or_else(|| norm_sq_unrolled4(col));
            let nrm = nsq.sqrt();
            if nrm == 0.0 || !nrm.is_finite() {
                return Err(DepositbetaError::RankDeficient {
                    rank: c,
                    expected_rank: k,
                    context: "linalg::qr_ols_solve",
                });
            }
            let inv_nrm = 1.0 / nrm;
            let mut cc = col.chunks_exact_mut(4);
            for chunk in &mut cc {
                chunk[0] *= inv_nrm;
                chunk[1] *= inv_nrm;
                chunk[2] *= inv_nrm;
                chunk[3] *= inv_nrm;
            }
            for v in cc.into_remainder() {
                *v *= inv_nrm;
            }
            nrm
        };
        let inv_col_norm = 1.0 / col_norm;
        if !inv_col_norm.is_finite() {
            return Err(DepositbetaError::NumericalInstability {
                context: "linalg::qr_ols_solve",
                detail: format!("non-finite inverse column norm for column {c}"),
            });
        }
        ws.col_scales[c] = inv_col_norm;
    }

    // Column-pivoted Householder QR factorization: Z * D * Pi = Q * R on equilibrated col_buf.
    // All columns start with unit norm (norm^2 == 1.0), eliminating the redundant j=0 norm scan.
    for j in 0..k {
        let mut best_p = j;
        if j > 0 {
            let mut best_norm_sq = -1.0_f64;
            for c in j..k {
                let nsq = norm_sq_unrolled4(&ws.col_buf[c * n + j..(c + 1) * n]);
                if nsq > best_norm_sq {
                    best_norm_sq = nsq;
                    best_p = c;
                }
            }
        }
        if best_p != j {
            let (left, right) = ws.col_buf.split_at_mut(best_p * n);
            left[j * n..(j + 1) * n].swap_with_slice(&mut right[..n]);
            ws.perm.swap(j, best_p);
            for row in 0..j {
                ws.r_mat.swap(row * k + j, row * k + best_p);
            }
        }

        let j_off = j * n;
        let alpha = ws.col_buf[j_off + j];
        let sigma = norm_sq_unrolled4(&ws.col_buf[j_off + j + 1..j_off + n]);
        let norm_x = (alpha * alpha + sigma).sqrt();

        if norm_x == 0.0 {
            ws.r_mat[j * k + j] = 0.0;
            for c in (j + 1)..k {
                ws.r_mat[j * k + c] = ws.col_buf[c * n + j];
            }
            continue;
        }

        let s = if alpha >= 0.0 { -norm_x } else { norm_x };
        let v0 = alpha - s;
        let beta = -v0 / s;
        let inv_v0 = 1.0 / v0;

        ws.v_buf[j] = 1.0;
        scale_copy_unrolled4(
            &mut ws.v_buf[(j + 1)..n],
            inv_v0,
            &ws.col_buf[j_off + j + 1..j_off + n],
        );

        ws.r_mat[j * k + j] = s;
        ws.col_buf[j_off + j] = s;
        ws.col_buf[j_off + j + 1..j_off + n].fill(0.0);

        let v_tail = &ws.v_buf[(j + 1)..n];

        // Apply reflector H = I - beta * v * v^T to trailing columns c = j+1..k and rhs.
        // Cache-blocked 2-column pairing cuts memory reads of v_tail in half.
        let mut c = j + 1;
        while c + 1 < k {
            let c0_off = c * n;
            let (left, right) = ws.col_buf.split_at_mut((c + 1) * n);
            let col0 = &mut left[c0_off..c0_off + n];
            let col1 = &mut right[..n];
            let mut outer0 = NeumaierSum::new();
            let mut outer1 = NeumaierSum::new();
            let tail_len = n - (j + 1);
            let mut pos = 0usize;
            while pos < tail_len {
                let end = (pos + SIMD_BLOCK).min(tail_len);
                let mut vc = v_tail[pos..end].chunks_exact(4);
                let mut c0c = col0[j + 1 + pos..j + 1 + end].chunks_exact(4);
                let mut c1c = col1[j + 1 + pos..j + 1 + end].chunks_exact(4);
                let (mut d00, mut d01, mut d02, mut d03) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                let (mut d10, mut d11, mut d12, mut d13) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                for ((vs, a0), a1) in (&mut vc).zip(&mut c0c).zip(&mut c1c) {
                    let v0 = vs[0];
                    let v1 = vs[1];
                    let v2 = vs[2];
                    let v3 = vs[3];
                    d00 += v0 * a0[0];
                    d01 += v1 * a0[1];
                    d02 += v2 * a0[2];
                    d03 += v3 * a0[3];
                    d10 += v0 * a1[0];
                    d11 += v1 * a1[1];
                    d12 += v2 * a1[2];
                    d13 += v3 * a1[3];
                }
                let mut b0 = (d00 + d01) + (d02 + d03);
                let mut b1 = (d10 + d11) + (d12 + d13);
                for ((&vv, &a0v), &a1v) in vc
                    .remainder()
                    .iter()
                    .zip(c0c.remainder().iter())
                    .zip(c1c.remainder().iter())
                {
                    b0 += vv * a0v;
                    b1 += vv * a1v;
                }
                outer0.add(b0);
                outer1.add(b1);
                pos = end;
            }
            let sc0 = beta * (col0[j] + outer0.total());
            let sc1 = beta * (col1[j] + outer1.total());
            col0[j] -= sc0;
            col1[j] -= sc1;
            ws.r_mat[j * k + c] = col0[j];
            ws.r_mat[j * k + c + 1] = col1[j];
            let mut vc = v_tail.chunks_exact(4);
            let mut c0c = col0[(j + 1)..n].chunks_exact_mut(4);
            let mut c1c = col1[(j + 1)..n].chunks_exact_mut(4);
            for ((vs, a0), a1) in (&mut vc).zip(&mut c0c).zip(&mut c1c) {
                a0[0] -= sc0 * vs[0];
                a0[1] -= sc0 * vs[1];
                a0[2] -= sc0 * vs[2];
                a0[3] -= sc0 * vs[3];
                a1[0] -= sc1 * vs[0];
                a1[1] -= sc1 * vs[1];
                a1[2] -= sc1 * vs[2];
                a1[3] -= sc1 * vs[3];
            }
            for ((&vv, a0v), a1v) in vc
                .remainder()
                .iter()
                .zip(c0c.into_remainder().iter_mut())
                .zip(c1c.into_remainder().iter_mut())
            {
                *a0v -= sc0 * vv;
                *a1v -= sc1 * vv;
            }
            c += 2;
        }
        if c < k {
            // Pair the last remaining column with rhs_buf in one pass over v_tail.
            let c_off = c * n;
            let col_c = &mut ws.col_buf[c_off..c_off + n];
            let mut outer_c = NeumaierSum::new();
            let mut outer_b = NeumaierSum::new();
            let tail_len = n - (j + 1);
            let mut pos = 0usize;
            while pos < tail_len {
                let end = (pos + SIMD_BLOCK).min(tail_len);
                let mut vc = v_tail[pos..end].chunks_exact(4);
                let mut cc = col_c[j + 1 + pos..j + 1 + end].chunks_exact(4);
                let mut bc = ws.rhs_buf[j + 1 + pos..j + 1 + end].chunks_exact(4);
                let (mut dc0, mut dc1, mut dc2, mut dc3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                let (mut db0, mut db1, mut db2, mut db3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                for ((vs, cs), bs) in (&mut vc).zip(&mut cc).zip(&mut bc) {
                    let v0 = vs[0];
                    let v1 = vs[1];
                    let v2 = vs[2];
                    let v3 = vs[3];
                    dc0 += v0 * cs[0];
                    dc1 += v1 * cs[1];
                    dc2 += v2 * cs[2];
                    dc3 += v3 * cs[3];
                    db0 += v0 * bs[0];
                    db1 += v1 * bs[1];
                    db2 += v2 * bs[2];
                    db3 += v3 * bs[3];
                }
                let mut bc_sum = (dc0 + dc1) + (dc2 + dc3);
                let mut bb_sum = (db0 + db1) + (db2 + db3);
                for ((&vv, &cv), &bv) in vc
                    .remainder()
                    .iter()
                    .zip(cc.remainder().iter())
                    .zip(bc.remainder().iter())
                {
                    bc_sum += vv * cv;
                    bb_sum += vv * bv;
                }
                outer_c.add(bc_sum);
                outer_b.add(bb_sum);
                pos = end;
            }
            let sc_c = beta * (col_c[j] + outer_c.total());
            let sc_b = beta * (ws.rhs_buf[j] + outer_b.total());
            col_c[j] -= sc_c;
            ws.rhs_buf[j] -= sc_b;
            ws.r_mat[j * k + c] = col_c[j];
            let mut vc = v_tail.chunks_exact(4);
            let mut cc = col_c[(j + 1)..n].chunks_exact_mut(4);
            let mut bc = ws.rhs_buf[(j + 1)..n].chunks_exact_mut(4);
            for ((vs, cs), bs) in (&mut vc).zip(&mut cc).zip(&mut bc) {
                cs[0] -= sc_c * vs[0];
                cs[1] -= sc_c * vs[1];
                cs[2] -= sc_c * vs[2];
                cs[3] -= sc_c * vs[3];
                bs[0] -= sc_b * vs[0];
                bs[1] -= sc_b * vs[1];
                bs[2] -= sc_b * vs[2];
                bs[3] -= sc_b * vs[3];
            }
            for ((&vv, cv), bv) in vc
                .remainder()
                .iter()
                .zip(cc.into_remainder().iter_mut())
                .zip(bc.into_remainder().iter_mut())
            {
                *cv -= sc_c * vv;
                *bv -= sc_b * vv;
            }
        } else {
            // Apply reflector H to rhs vector b.
            let dot_b = ws.rhs_buf[j] + dot_unrolled4(v_tail, &ws.rhs_buf[(j + 1)..n]);
            let scale_b = beta * dot_b;
            ws.rhs_buf[j] -= scale_b;
            axpy_unrolled4(&mut ws.rhs_buf[(j + 1)..n], -scale_b, v_tail);
        }
    }

    // Numerical rank determination from pivoted R diagonal.
    let r_max = ws.r_mat[0].abs();
    let eff_tol = if rank_tol > 0.0 {
        rank_tol
    } else {
        1e-11 * (n as f64).sqrt()
    };
    let diag_threshold = eff_tol * r_max;

    let mut rank = 0usize;
    let mut r_min = f64::INFINITY;
    for j in 0..k {
        let dj = ws.r_mat[j * k + j].abs();
        if r_max > 0.0 && dj > diag_threshold {
            rank += 1;
            if dj < r_min {
                r_min = dj;
            }
        }
    }

    if rank < k {
        return Err(DepositbetaError::RankDeficient {
            rank,
            expected_rank: k,
            context: "linalg::qr_ols_solve",
        });
    }

    // Solve R z = Q_1^T b via back-substitution.
    ws.z_buf.clear();
    ws.z_buf.resize(k, 0.0);
    for j in (0..k).rev() {
        let tail = dot_unrolled4(&ws.r_mat[j * k + j + 1..j * k + k], &ws.z_buf[(j + 1)..k]);
        ws.z_buf[j] = (ws.rhs_buf[j] - tail) / ws.r_mat[j * k + j];
    }

    // Unpermute and unscale coefficients: out_coeffs[perm[j]] = col_scales[perm[j]] * z[j].
    out_coeffs.fill(0.0);
    for j in 0..k {
        let orig = ws.perm[j];
        let val = ws.col_scales[orig] * ws.z_buf[j];
        if !val.is_finite() {
            return Err(DepositbetaError::NumericalInstability {
                context: "linalg::qr_ols_solve",
                detail: format!("non-finite coefficient at index {orig}"),
            });
        }
        out_coeffs[orig] = val;
    }

    // Compute upper-triangular inverse R^{-1}.
    ws.r_inv.clear();
    ws.r_inv.resize(k * k, 0.0);
    for col in 0..k {
        ws.r_inv[col * k + col] = 1.0 / ws.r_mat[col * k + col];
        for row in (0..col).rev() {
            let mut acc = NeumaierSum::new();
            for m in (row + 1)..=col {
                acc.add(ws.r_mat[row * k + m] * ws.r_inv[m * k + col]);
            }
            ws.r_inv[row * k + col] = -acc.total() / ws.r_mat[row * k + row];
        }
    }

    // Form exact symmetric bread matrix B = D * Pi * R^{-1} * (R^{-1})^T * Pi^T * D.
    out_bread.fill(0.0);
    for a in 0..k {
        let pa = ws.perm[a];
        let sa = ws.col_scales[pa];
        for b in a..k {
            let pb = ws.perm[b];
            let val = sa
                * ws.col_scales[pb]
                * dot_unrolled4(
                    &ws.r_inv[a * k + b..a * k + k],
                    &ws.r_inv[b * k + b..b * k + k],
                );
            if !val.is_finite() {
                return Err(DepositbetaError::NumericalInstability {
                    context: "linalg::qr_ols_solve",
                    detail: format!("non-finite bread entry at ({pa}, {pb})"),
                });
            }
            out_bread[pa * k + pb] = val;
            out_bread[pb * k + pa] = val;
        }
    }

    let condition_estimate = if r_min > 0.0 {
        r_max / r_min
    } else {
        f64::INFINITY
    };

    Ok((rank, condition_estimate))
}

/// Solves a dense weighted/unweighted least-squares system using column-pivoted
/// Householder QR factorization, reusing flat contiguous buffers in `ws`.
pub fn qr_ols_solve_with_workspace(
    x: &Matrix,
    y: &[f64],
    weights: Option<&[f64]>,
    rank_tol: f64,
    ws: &mut QrWorkspace,
) -> Result<QrOlsSolution> {
    let k = x.cols();
    let mut coefficients = vec![0.0; k];
    let mut bread = Matrix::zeros(k, k);
    let (rank, condition_estimate) = qr_ols_solve_raw_into(
        x.rows(),
        k,
        x.as_slice(),
        y,
        weights,
        rank_tol,
        ws,
        &mut coefficients,
        bread.as_mut_slice(),
    )?;
    Ok(QrOlsSolution {
        coefficients,
        bread,
        rank,
        condition_estimate,
    })
}

/// Solves a dense weighted/unweighted least-squares system using column-pivoted
/// Householder QR factorization.
///
/// When `weights` is `None`, solves unweighted OLS ($W = I_N$).
/// `rank_tol` is the relative diagonal threshold $|R_{jj}| \le \text{rank\_tol} \cdot |R_{00}|$;
/// pass `0.0` to use the default $10^{-11}\sqrt{N}$ tolerance.
pub fn qr_ols_solve(
    x: &Matrix,
    y: &[f64],
    weights: Option<&[f64]>,
    rank_tol: f64,
) -> Result<QrOlsSolution> {
    let mut ws = QrWorkspace::with_capacity(x.rows(), x.cols());
    qr_ols_solve_with_workspace(x, y, weights, rank_tol, &mut ws)
}

/// Solves a square linear system $A x = b$ using Gaussian elimination with partial pivoting.
pub fn solve_linear_system(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let n = a.rows();
    if n == 0 || a.cols() == 0 {
        return Err(DepositbetaError::EmptyInput {
            context: "linalg::solve_linear_system",
        });
    }
    if a.cols() != n {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n,
            actual: a.cols(),
            context: "linalg::solve_linear_system (square matrix required)",
        });
    }
    if b.len() != n {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n,
            actual: b.len(),
            context: "linalg::solve_linear_system (rhs)",
        });
    }
    for (idx, &v) in a.as_slice().iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "A",
                index: idx,
            });
        }
    }
    for (idx, &v) in b.iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "b",
                index: idx,
            });
        }
    }

    let mut lu = a.as_slice().to_vec();
    let mut rhs = b.to_vec();

    // Row equilibration (scaled partial pivoting) so mixed-unit linear systems
    // (e.g., rows at 1e8 alongside rows at 1e-8) never trigger false singularity.
    for (row, rhs_row) in rhs.iter_mut().enumerate().take(n) {
        let row_off = row * n;
        let row_max = lu[row_off..row_off + n]
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if row_max == 0.0 {
            return Err(DepositbetaError::RankDeficient {
                rank: row,
                expected_rank: n,
                context: "linalg::solve_linear_system",
            });
        }
        let inv_scale = 1.0 / row_max;
        for v in &mut lu[row_off..row_off + n] {
            *v *= inv_scale;
        }
        *rhs_row *= inv_scale;
    }
    let pivot_tol = 1e-14;

    for col in 0..n {
        // Find partial pivot row.
        let mut pivot_row = col;
        let mut pivot_abs = lu[col * n + col].abs();
        for row in (col + 1)..n {
            let cand = lu[row * n + col].abs();
            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = row;
            }
        }
        if pivot_abs <= pivot_tol {
            return Err(DepositbetaError::RankDeficient {
                rank: col,
                expected_rank: n,
                context: "linalg::solve_linear_system",
            });
        }
        if pivot_row != col {
            for k in col..n {
                lu.swap(col * n + k, pivot_row * n + k);
            }
            rhs.swap(col, pivot_row);
        }

        let pivot = lu[col * n + col];
        for row in (col + 1)..n {
            let factor = lu[row * n + col] / pivot;
            lu[row * n + col] = 0.0;
            if col + 1 < n {
                let (upper, lower) = lu.split_at_mut(row * n);
                let pivot_tail = &upper[col * n + col + 1..col * n + n];
                let row_tail = &mut lower[col + 1..n];
                axpy_unrolled4(row_tail, -factor, pivot_tail);
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    // Back-substitution.
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut acc = NeumaierSum::new();
        for j in (i + 1)..n {
            acc.add(lu[i * n + j] * x[j]);
        }
        let xi = (rhs[i] - acc.total()) / lu[i * n + i];
        if !xi.is_finite() {
            return Err(DepositbetaError::NumericalInstability {
                context: "linalg::solve_linear_system",
                detail: format!("non-finite solution entry at index {i}"),
            });
        }
        x[i] = xi;
    }

    Ok(x)
}

/// Computes the lower-triangular Cholesky factor $L$ of a symmetric positive-definite
/// matrix $A = L L^\top \in \mathbb{R}^{n \times n}$.
pub fn cholesky_decompose(a: &Matrix) -> Result<Matrix> {
    let n = a.rows();
    if n == 0 || a.cols() == 0 {
        return Err(DepositbetaError::EmptyInput {
            context: "linalg::cholesky_decompose",
        });
    }
    if a.cols() != n {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n,
            actual: a.cols(),
            context: "linalg::cholesky_decompose",
        });
    }
    let a_data = a.as_slice();
    let mut max_abs = 0.0_f64;
    for (idx, &v) in a_data.iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "A",
                index: idx,
            });
        }
        max_abs = max_abs.max(v.abs());
    }
    if max_abs == 0.0 {
        return Err(DepositbetaError::RankDeficient {
            rank: 0,
            expected_rank: n,
            context: "linalg::cholesky_decompose",
        });
    }

    // Symmetrize and verify approximate symmetry (scale-invariant).
    let sym_tol = 1e-8 * max_abs;
    let mut sym = vec![0.0; n * n];
    for i in 0..n {
        sym[i * n + i] = a_data[i * n + i];
        for j in (i + 1)..n {
            let aij = a_data[i * n + j];
            let aji = a_data[j * n + i];
            if (aij - aji).abs() > sym_tol {
                return Err(DepositbetaError::InvalidParameter {
                    name: "a",
                    message: format!("matrix is not symmetric at ({i}, {j}): {aij} vs {aji}"),
                });
            }
            let avg = 0.5 * (aij + aji);
            sym[i * n + j] = avg;
            sym[j * n + i] = avg;
        }
    }

    let mut l_mat = Matrix::zeros(n, n);
    for i in 0..n {
        let diag_i = sym[i * n + i];
        if diag_i <= 0.0 {
            return Err(DepositbetaError::NumericalInstability {
                context: "linalg::cholesky_decompose",
                detail: format!("non-positive diagonal entry {diag_i:.3e} at pivot {i}"),
            });
        }
        for j in 0..=i {
            let sum = dot_unrolled4(&l_mat.data[i * n..i * n + j], &l_mat.data[j * n..j * n + j]);
            let diff = sym[i * n + j] - sum;
            if i == j {
                // Scale-invariant Schur-complement tolerance: diff / A_ii = 1 - R^2_{i|0..i-1}.
                if diff <= 1e-15 * diag_i {
                    return Err(DepositbetaError::NumericalInstability {
                        context: "linalg::cholesky_decompose",
                        detail: format!(
                            "matrix is not strictly positive definite at pivot {i} (residual={diff:.3e}, diag={diag_i:.3e})"
                        ),
                    });
                }
                l_mat.data[i * n + i] = diff.sqrt();
            } else {
                l_mat.data[i * n + j] = diff / l_mat.data[j * n + j];
            }
        }
    }
    Ok(l_mat)
}

/// Solves $A x = b$ for symmetric positive-definite $A$ via Cholesky factorization $A = L L^\top$.
pub fn cholesky_solve(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let n = a.rows();
    if b.len() != n {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n,
            actual: b.len(),
            context: "linalg::cholesky_solve",
        });
    }
    for (idx, &v) in b.iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "b",
                index: idx,
            });
        }
    }
    let l_mat = cholesky_decompose(a)?;
    let l = l_mat.as_slice();

    // Forward substitution L y = b.
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut acc = NeumaierSum::new();
        for (j, &yj) in y.iter().enumerate().take(i) {
            acc.add(l[i * n + j] * yj);
        }
        y[i] = (b[i] - acc.total()) / l[i * n + i];
    }

    // Back substitution L^T x = y.
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut acc = NeumaierSum::new();
        for (j, &xj) in x.iter().enumerate().skip(i + 1) {
            acc.add(l[j * n + i] * xj);
        }
        let xi = (y[i] - acc.total()) / l[i * n + i];
        if !xi.is_finite() {
            return Err(DepositbetaError::NumericalInstability {
                context: "linalg::cholesky_solve",
                detail: format!("non-finite solution entry at index {i}"),
            });
        }
        x[i] = xi;
    }
    Ok(x)
}

/// Inverts a symmetric positive-definite matrix $A \in \mathbb{R}^{m \times m}$ via
/// Cholesky factorization $A = L L^\top$.
pub fn invert_spd(a: &Matrix) -> Result<Matrix> {
    let l_mat = cholesky_decompose(a)?;
    let n = l_mat.rows();
    let l = l_mat.as_slice();

    // Compute lower-triangular inverse L^{-1}.
    let mut l_inv = vec![0.0; n * n];
    for col in 0..n {
        let diag_inv = 1.0 / l[col * n + col];
        if !diag_inv.is_finite() {
            return Err(DepositbetaError::NumericalInstability {
                context: "linalg::invert_spd",
                detail: format!("non-finite inverse Cholesky diagonal at {col}"),
            });
        }
        l_inv[col * n + col] = diag_inv;
        for row in (col + 1)..n {
            let mut acc = NeumaierSum::new();
            for k in col..row {
                acc.add(l[row * n + k] * l_inv[k * n + col]);
            }
            let val = -acc.total() / l[row * n + row];
            if !val.is_finite() {
                return Err(DepositbetaError::NumericalInstability {
                    context: "linalg::invert_spd",
                    detail: format!("non-finite inverse Cholesky entry at ({row}, {col})"),
                });
            }
            l_inv[row * n + col] = val;
        }
    }

    // A^{-1} = (L^{-1})^T L^{-1}, guaranteed exact symmetric.
    let mut inv = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let mut acc = NeumaierSum::new();
            for k in j..n {
                acc.add(l_inv[k * n + i] * l_inv[k * n + j]);
            }
            let val = acc.total();
            if !val.is_finite() {
                return Err(DepositbetaError::NumericalInstability {
                    context: "linalg::invert_spd",
                    detail: format!("non-finite inverse matrix entry at ({i}, {j})"),
                });
            }
            inv.data[i * n + j] = val;
            inv.data[j * n + i] = val;
        }
    }

    Ok(inv)
}

/// Computes all eigenvalues and eigenvectors of a real symmetric matrix $A \in \mathbb{R}^{k \times k}$
/// via cyclic Jacobi rotations to tolerance `tol` (e.g., `1e-15`).
pub fn symmetric_eigen_jacobi(a: &Matrix, tol: f64, max_sweeps: usize) -> Result<SymmetricEigen> {
    let n = a.rows();
    if n == 0 || a.cols() == 0 {
        return Err(DepositbetaError::EmptyInput {
            context: "linalg::symmetric_eigen_jacobi",
        });
    }
    if a.cols() != n {
        return Err(DepositbetaError::DimensionMismatch {
            expected: n,
            actual: a.cols(),
            context: "linalg::symmetric_eigen_jacobi",
        });
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "tol",
            message: format!("expected finite tol > 0, got {tol}"),
        });
    }
    if max_sweeps == 0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "max_sweeps",
            message: "expected max_sweeps >= 1".to_string(),
        });
    }

    let a_data = a.as_slice();
    for (idx, &v) in a_data.iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "A",
                index: idx,
            });
        }
    }

    // Exact symmetrization S = 0.5 * (A + A^T) with max-abs scaling for complete
    // scale invariance across the full IEEE-754 f64 exponent range.
    let mut s_mat = vec![0.0; n * n];
    let mut max_abs = 0.0_f64;
    for i in 0..n {
        let dii = a_data[i * n + i];
        s_mat[i * n + i] = dii;
        max_abs = max_abs.max(dii.abs());
        for j in (i + 1)..n {
            let avg = 0.5 * (a_data[i * n + j] + a_data[j * n + i]);
            s_mat[i * n + j] = avg;
            s_mat[j * n + i] = avg;
            max_abs = max_abs.max(avg.abs());
        }
    }

    if n == 1 {
        return Ok(SymmetricEigen {
            eigenvalues: vec![s_mat[0]],
            eigenvectors: Matrix::identity(1),
            sweeps: 0,
        });
    }
    if max_abs == 0.0 {
        return Ok(SymmetricEigen {
            eigenvalues: vec![0.0; n],
            eigenvectors: Matrix::identity(n),
            sweeps: 0,
        });
    }

    let inv_scale = 1.0 / max_abs;
    let mut frob_sq = NeumaierSum::new();
    for i in 0..n {
        s_mat[i * n + i] *= inv_scale;
        let dii = s_mat[i * n + i];
        frob_sq.add(dii * dii);
        for j in (i + 1)..n {
            let v = s_mat[i * n + j] * inv_scale;
            s_mat[i * n + j] = v;
            s_mat[j * n + i] = v;
            frob_sq.add(2.0 * v * v);
        }
    }

    let frob_norm = frob_sq.total().sqrt();
    let stop_threshold = tol * frob_norm;

    let mut v_mat = Matrix::identity(n);
    let mut sweeps_done = 0usize;
    let mut converged = false;

    for sweep in 0..max_sweeps {
        let mut off_sq = NeumaierSum::new();
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let val = s_mat[p * n + q].abs();
                if val > max_off {
                    max_off = val;
                }
                off_sq.add(2.0 * val * val);
            }
        }
        let off_norm = off_sq.total().sqrt();
        if off_norm <= stop_threshold && max_off <= stop_threshold {
            converged = true;
            sweeps_done = sweep;
            break;
        }

        // Cyclic Jacobi sweep over all upper-triangular pairs (p, q).
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = s_mat[p * n + q];
                let app = s_mat[p * n + p];
                let aqq = s_mat[q * n + q];

                // Skip only entries strictly below what could keep off_norm > stop_threshold.
                let pair_skip = (0.1 * stop_threshold / (n as f64))
                    .min(1e-16 * (app.abs() + aqq.abs()).max(frob_norm));
                if apq == 0.0 || apq.abs() <= pair_skip {
                    if apq.abs() <= 1e-300 {
                        s_mat[p * n + q] = 0.0;
                        s_mat[q * n + p] = 0.0;
                    }
                    continue;
                }

                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                let rho = s / (1.0 + c);

                let h = t * apq;
                s_mat[p * n + p] = app - h;
                s_mat[q * n + q] = aqq + h;
                s_mat[p * n + q] = 0.0;
                s_mat[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = s_mat[r * n + p];
                    let arq = s_mat[r * n + q];
                    let new_rp = arp - s * (arq + rho * arp);
                    let new_rq = arq + s * (arp - rho * arq);
                    s_mat[r * n + p] = new_rp;
                    s_mat[p * n + r] = new_rp;
                    s_mat[r * n + q] = new_rq;
                    s_mat[q * n + r] = new_rq;
                }

                for r in 0..n {
                    let vrp = v_mat.data[r * n + p];
                    let vrq = v_mat.data[r * n + q];
                    v_mat.data[r * n + p] = vrp - s * (vrq + rho * vrp);
                    v_mat.data[r * n + q] = vrq + s * (vrp - rho * vrq);
                }
            }
        }
        sweeps_done = sweep + 1;
    }

    if !converged {
        let mut off_sq = NeumaierSum::new();
        for p in 0..n {
            for q in (p + 1)..n {
                let val = s_mat[p * n + q];
                off_sq.add(2.0 * val * val);
            }
        }
        let last_off_norm = off_sq.total().sqrt();
        if last_off_norm > stop_threshold {
            return Err(DepositbetaError::ConvergenceFailure {
                algorithm: "symmetric_eigen_jacobi",
                iterations: sweeps_done,
                residual: last_off_norm * max_abs,
                tolerance: stop_threshold * max_abs,
            });
        }
    }

    // Sort eigenvalues descending and permute eigenvector columns accordingly.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| s_mat[j * n + j].total_cmp(&s_mat[i * n + i]));

    let mut eigenvalues = Vec::with_capacity(n);
    let mut sorted_v = Matrix::zeros(n, n);
    for (new_col, &old_col) in order.iter().enumerate() {
        eigenvalues.push(s_mat[old_col * n + old_col] * max_abs);
        for row in 0..n {
            sorted_v.data[row * n + new_col] = v_mat.data[row * n + old_col];
        }
    }

    Ok(SymmetricEigen {
        eigenvalues,
        eigenvectors: sorted_v,
        sweeps: sweeps_done,
    })
}

/// Projects a symmetric matrix onto the positive semi-definite cone by clamping negative
/// eigenvalues to zero: $A^+ = Q \max(\Lambda, 0) Q^\top$.
///
/// Returns `(projected_matrix, min_raw_eigenvalue, was_projected)`.
pub fn project_psd(a: &Matrix) -> Result<(Matrix, f64, bool)> {
    let eig = symmetric_eigen_jacobi(a, 1e-15, 100)?;
    let n = a.rows();
    let min_eig = eig
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);

    if min_eig >= 0.0 {
        let mut sym = Matrix::zeros(n, n);
        let src = a.as_slice();
        for i in 0..n {
            sym.data[i * n + i] = src[i * n + i];
            for j in (i + 1)..n {
                let avg = 0.5 * (src[i * n + j] + src[j * n + i]);
                sym.data[i * n + j] = avg;
                sym.data[j * n + i] = avg;
            }
        }
        return Ok((sym, min_eig, false));
    }

    let q = eig.eigenvectors.as_slice();
    let mut proj = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let mut acc = NeumaierSum::new();
            for k in 0..n {
                let lam = eig.eigenvalues[k].max(0.0);
                if lam > 0.0 {
                    acc.add(q[i * n + k] * lam * q[j * n + k]);
                }
            }
            let val = acc.total();
            proj.data[i * n + j] = val;
            proj.data[j * n + i] = val;
        }
    }
    Ok((proj, min_eig, true))
}

/// Stirling asymptotic correction $\Delta(z) = \ln\Gamma(z) - \left((z - \frac{1}{2})\ln z - z + \frac{1}{2}\ln(2\pi)\right)$
/// for $z \ge 15$, accurate to $< 10^{-19}$.
#[inline]
fn stirling_error(z: f64) -> f64 {
    let inv_z = 1.0 / z;
    let inv_z2 = inv_z * inv_z;
    // Bernoulli series B_{2k} / (2k * (2k - 1) * z^{2k - 1}) for k = 1..=7.
    let poly = 1.0 / 12.0
        + inv_z2
            * (-1.0 / 360.0
                + inv_z2
                    * (1.0 / 1260.0
                        + inv_z2
                            * (-1.0 / 1680.0
                                + inv_z2
                                    * (1.0 / 1188.0
                                        + inv_z2
                                            * (-691.0 / 360_360.0 + inv_z2 * (1.0 / 156.0))))));
    inv_z * poly
}

/// Loader (2000) saddle-point deviance $d_0(u, v) = u \ln(u / v) + v - u \ge 0$ for $u, v > 0$,
/// evaluated without catastrophic cancellation when $u \approx v$.
#[inline]
fn saddle_deviance(u: f64, v: f64) -> f64 {
    let diff = v - u;
    if diff.abs() < 0.25 * u {
        // Let t = (v - u) / (v + u); u * ln(u / v) + v - u = diff - 2 u (t + t^3/3 + t^5/5 + ...)
        // = 2 u t^2 * (1/(1 - t^2) ...): direct series in s = (v - u) / u:
        // u * (s - ln(1 + s)) = u * s^2 * (1/2 - s/3 + s^2/4 - s^3/5 + ...)
        // Even better: using t = (v - u) / (v + u) (where |t| < 1/9, t^2 < 1/81):
        // ln(v / u) = 2 * (t + t^3/3 + t^5/5 + ...), and v - u = 2 u t / (1 - t) ->
        // u * (v/u - 1 - ln(v/u)) = diff * t - 2 * v_mid ...
        // Let's use the exact rapidly-converging Halley/Loader series in t = (v - u) / (v + u):
        // Notice (v + u) * t = v - u, so u * ln(u/v) + v - u = (v - u) - (u + (v-u)/2 - (v-u)/2) * 2 (t + t^3/3 + ...):
        // Specifically: u = 0.5*(u+v) - 0.5*(v-u) = 0.5*(u+v)*(1 - t), so
        // (v - u) - 2 u (t + t^3/3 + t^5/5 + ...)
        // = (u + v) t - (u + v)(1 - t)(t + t^3/3 + t^5/5 + ...)
        // = (u + v) * [ t^2 + (t - 1)(t^3/3 + t^5/5 + t^7/7 + ...) ]
        // = (u + v) * [ t^2 * (1 - t/3) + t^4 * (1/3 - t/5) + t^6 * (1/5 - t/7) + ... ]
        // Wait: group powers of t cleanly!
        // t - (1 - t)(t + t^3/3 + t^5/5 + ...) = t - t + t^2 - t^3/3 + t^4/3 - t^5/5 + t^6/5 - ...
        // = t^2 - sum_{k=1}^\infty (t^{2k+1} - t^{2k+2}) / (2k + 1)!
        let t = diff / (v + u);
        let t2 = t * t;
        let mut term = t * t2; // t^3
        let mut sum = t2;
        for k in 1..=12 {
            let denom = (2 * k + 1) as f64;
            let contrib = term * (1.0 - t) / denom;
            sum -= contrib;
            term *= t2;
            if contrib.abs() <= 1e-17 * sum.abs() {
                break;
            }
        }
        (u + v) * sum
    } else {
        u * (u / v).ln() + diff
    }
}

/// Computes $\ln \Gamma(x)$ for $x > 0$ via the 9-term Lanczos approximation ($x < 15$)
/// and 7-term Bernoulli–Stirling series ($x \ge 15$), achieving relative accuracy $< 10^{-15}$.
pub fn ln_gamma(x: f64) -> Result<f64> {
    if !x.is_finite() || x <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "x",
            message: format!("ln_gamma requires finite x > 0, got {x}"),
        });
    }
    let half_ln_2pi = 0.5 * (2.0 * PI).ln();
    if x >= 15.0 {
        return Ok(half_ln_2pi + (x - 0.5) * x.ln() - x + stirling_error(x));
    }

    const LANCZOS_G: f64 = 7.0;
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];

    if x < 0.5 {
        let sin_px = (PI * x).sin();
        let lg_1mx = ln_gamma(1.0 - x)?;
        return Ok(PI.ln() - sin_px.ln() - lg_1mx);
    }

    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + (i as f64));
    }
    let t = z + LANCZOS_G + 0.5;
    Ok(half_ln_2pi + (z + 0.5) * t.ln() - t + sum.ln())
}

/// Computes $\ln B(a, b) = \ln\Gamma(a) + \ln\Gamma(b) - \ln\Gamma(a + b)$ for $a, b > 0$
/// without catastrophic subtraction cancellation for large $a$ or $b$.
pub fn ln_beta(a: f64, b: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "a, b",
            message: format!("ln_beta requires finite a, b > 0, got ({a}, {b})"),
        });
    }
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    if hi < 15.0 {
        return Ok(ln_gamma(lo)? + ln_gamma(hi)? - ln_gamma(lo + hi)?);
    }
    if lo < 15.0 {
        let lg_lo = ln_gamma(lo)?;
        return Ok(lg_lo - (hi - 0.5) * (lo / hi).ln_1p() - lo * (lo + hi).ln()
            + lo
            + stirling_error(hi)
            - stirling_error(lo + hi));
    }
    let ab = lo + hi;
    let half_ln_2pi = 0.5 * (2.0 * PI).ln();
    Ok(
        half_ln_2pi + (lo - 0.5) * (-hi / ab).ln_1p() + (hi - 0.5) * (-lo / ab).ln_1p()
            - 0.5 * ab.ln()
            + stirling_error(lo)
            + stirling_error(hi)
            - stirling_error(ab),
    )
}

/// Evaluates the continued fraction for the incomplete beta function via modified Lentz's method.
fn betacf(a: f64, b: f64, x: f64) -> Result<f64> {
    const MAX_ITER: usize = 1_000;
    const EPS: f64 = 1e-15;
    const FPMIN: f64 = 1e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;

    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;

        // Even step.
        let aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step.
        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;

        if (del - 1.0).abs() <= EPS {
            return Ok(h);
        }
    }

    Err(DepositbetaError::ConvergenceFailure {
        algorithm: "linalg::betacf",
        iterations: MAX_ITER,
        residual: EPS,
        tolerance: EPS,
    })
}

/// Evaluates $\ln\left(\frac{x^a (1-x)^b}{B(a, b)}\right)$ with zero cancellation across all magnitudes of $(a, b)$.
fn ln_beta_prefix(x: f64, one_minus_x: f64, a: f64, b: f64) -> Result<f64> {
    if a >= 15.0 && b >= 15.0 {
        let ab = a + b;
        let dev = -saddle_deviance(a, ab * x) - saddle_deviance(b, ab * one_minus_x);
        let scale = 0.5 * ((a / ab) * (b / (2.0 * PI))).ln();
        let stirl = stirling_error(ab) - stirling_error(a) - stirling_error(b);
        return Ok(dev + scale + stirl);
    }
    let ln_x = if one_minus_x < 0.5 {
        (-one_minus_x).ln_1p()
    } else {
        x.ln()
    };
    let ln_1mx = if x < 0.5 {
        (-x).ln_1p()
    } else {
        one_minus_x.ln()
    };
    Ok(a * ln_x + b * ln_1mx - ln_beta(a, b)?)
}

/// Evaluates the regularized incomplete beta function $I_x(a, b)$ given both `x` and `1 - x`
/// separately to eliminate cancellation when $x \approx 1$.
fn regularized_incomplete_beta_pair(x: f64, one_minus_x: f64, a: f64, b: f64) -> Result<f64> {
    if !x.is_finite() || !one_minus_x.is_finite() || x < 0.0 || one_minus_x < 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "x",
            message: format!(
                "regularized_incomplete_beta requires x, 1-x in [0, 1], got ({x}, {one_minus_x})"
            ),
        });
    }
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "a, b",
            message: format!("beta parameters must be finite and > 0, got a={a}, b={b}"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if one_minus_x == 0.0 {
        return Ok(1.0);
    }

    let ln_bt = ln_beta_prefix(x, one_minus_x, a, b)?;
    let bt = ln_bt.exp();

    let result = if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x)? / a
    } else {
        1.0 - bt * betacf(b, a, one_minus_x)? / b
    };
    Ok(result.clamp(0.0, 1.0))
}

/// Evaluates the regularized incomplete beta function $I_x(a, b)$ for $x \in [0, 1]$, $a, b > 0$.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> Result<f64> {
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(DepositbetaError::InvalidParameter {
            name: "x",
            message: format!("expected finite x in [0, 1], got {x}"),
        });
    }
    regularized_incomplete_beta_pair(x, 1.0 - x, a, b)
}

/// Evaluates $-x + a \ln x - \ln\Gamma(a)$ without cancellation for large $a, x$.
#[inline]
fn ln_gamma_kernel(a: f64, x: f64) -> Result<f64> {
    if a >= 15.0 {
        let half_ln = 0.5 * (a / (2.0 * PI)).ln();
        // -x + a ln x - ((a - 0.5) ln a - a + 0.5 ln(2 pi) + Delta(a))
        // = -(a ln(a/x) + x - a) + 0.5 ln(a / (2 pi)) - Delta(a)
        Ok(-saddle_deviance(a, x) + half_ln - stirling_error(a))
    } else {
        Ok(-x + a * x.ln() - ln_gamma(a)?)
    }
}

/// Evaluates the regularized upper incomplete gamma function $Q(a, x) = \Gamma(a, x) / \Gamma(a)$
/// for $a > 0$ and $x \ge 0$ to relative accuracy $< 10^{-14}$.
pub fn regularized_upper_gamma(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "a",
            message: format!("expected finite a > 0, got {a}"),
        });
    }
    if !x.is_finite() || x < 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "x",
            message: format!("expected finite x >= 0, got {x}"),
        });
    }
    if x == 0.0 {
        return Ok(1.0);
    }

    const MAX_ITER: usize = 4_000;
    const EPS: f64 = 1e-15;
    const FPMIN: f64 = 1e-300;
    let log_pref = ln_gamma_kernel(a, x)?;

    if x < a + 1.0 {
        let mut ap = a;
        let mut del = 1.0 / a;
        let mut sum = del;
        for _ in 1..=MAX_ITER {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() <= sum.abs() * EPS {
                let p = sum * log_pref.exp();
                return Ok((1.0 - p).clamp(0.0, 1.0));
            }
        }
        Err(DepositbetaError::ConvergenceFailure {
            algorithm: "linalg::regularized_upper_gamma(series)",
            iterations: MAX_ITER,
            residual: del.abs(),
            tolerance: EPS,
        })
    } else {
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / FPMIN;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=MAX_ITER {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= EPS {
                let q = log_pref.exp() * h;
                return Ok(q.clamp(0.0, 1.0));
            }
        }
        Err(DepositbetaError::ConvergenceFailure {
            algorithm: "linalg::regularized_upper_gamma(cf)",
            iterations: MAX_ITER,
            residual: EPS,
            tolerance: EPS,
        })
    }
}

/// Computes the two-tailed Student-$t$ $p$-value $P(|T_{\nu}| \ge |t|)$ using the
/// regularized incomplete beta function $I_{\nu / (\nu + t^2)}(\nu / 2, 1/2)$.
pub fn student_t_two_tailed_pvalue(t_stat: f64, df: f64) -> Result<f64> {
    if !t_stat.is_finite() {
        return Err(DepositbetaError::InvalidParameter {
            name: "t_stat",
            message: format!("expected finite t_stat, got {t_stat}"),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "df",
            message: format!("expected finite df > 0, got {df}"),
        });
    }
    if t_stat == 0.0 {
        return Ok(1.0);
    }
    if df > 1e12 {
        return standard_normal_two_tailed_pvalue(t_stat);
    }

    let abs_t = t_stat.abs();
    let (x, one_minus_x) = if abs_t > 1e150 {
        (0.0, 1.0)
    } else {
        let t2 = abs_t * abs_t;
        let denom = df + t2;
        (df / denom, t2 / denom)
    };
    regularized_incomplete_beta_pair(x, one_minus_x, 0.5 * df, 0.5)
}

/// Computes the Student-$t$ cumulative distribution function $P(T_{\nu} \le t)$.
pub fn student_t_cdf(t_stat: f64, df: f64) -> Result<f64> {
    let p_two = student_t_two_tailed_pvalue(t_stat, df)?;
    if t_stat >= 0.0 {
        Ok((1.0 - 0.5 * p_two).clamp(0.0, 1.0))
    } else {
        Ok((0.5 * p_two).clamp(0.0, 1.0))
    }
}

/// Computes the Student-$t$ inverse CDF (quantile function) $F_{T_\nu}^{-1}(p)$ for $p \in (0, 1)$.
pub fn student_t_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "p",
            message: format!("expected finite p in (0, 1), got {p}"),
        });
    }
    if (p - 0.5).abs() == 0.0 {
        return Ok(0.0);
    }
    if p > 0.5 {
        let alpha = 2.0 * (1.0 - p);
        student_t_critical_value(alpha, df)
    } else {
        let alpha = 2.0 * p;
        student_t_critical_value(alpha, df).map(|v| -v)
    }
}

/// Computes the standard normal CDF $\Phi(z)$ to $< 10^{-14}$ accuracy.
pub fn standard_normal_cdf(z: f64) -> Result<f64> {
    if !z.is_finite() {
        return Err(DepositbetaError::InvalidParameter {
            name: "z",
            message: format!("expected finite z, got {z}"),
        });
    }
    if z == 0.0 {
        return Ok(0.5);
    }
    let tail = 0.5 * standard_normal_two_tailed_pvalue(z)?;
    if z > 0.0 {
        Ok((1.0 - tail).clamp(0.0, 1.0))
    } else {
        Ok(tail.clamp(0.0, 1.0))
    }
}

/// Computes the standard normal quantile $\Phi^{-1}(p)$ for $p \in (0, 1)$ via Acklam's
/// rational approximation followed by two Halley refinement steps to full IEEE-754 precision.
pub fn standard_normal_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "p",
            message: format!("expected finite p in (0, 1), got {p}"),
        });
    }
    if (p - 0.5).abs() == 0.0 {
        return Ok(0.0);
    }

    // Peter Acklam rational approximation (relative error < 1.15e-9).
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];

    let p_low = 0.02425;
    let p_high = 1.0 - p_low;

    let mut x = if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Halley refinement steps for full 15-digit precision.
    let inv_sqrt_2pi = 1.0 / (2.0 * PI).sqrt();
    for _ in 0..2 {
        let cdf = standard_normal_cdf(x)?;
        let err = cdf - p;
        let pdf = inv_sqrt_2pi * (-0.5 * x * x).exp();
        if pdf <= f64::MIN_POSITIVE {
            break;
        }
        let u = err / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }

    Ok(x)
}

/// Computes the bivariate standard normal CDF $\Phi_2(x, y; \rho) = P(X \le x, Y \le y)$
/// for $\rho \in [-1, 1]$ via Genz's (2004) 20-point Gauss–Legendre algorithm to $< 10^{-14}$ accuracy.
pub fn bivariate_normal_cdf(x: f64, y: f64, rho: f64) -> Result<f64> {
    if !x.is_finite() || !y.is_finite() {
        return Err(DepositbetaError::InvalidParameter {
            name: "x, y",
            message: format!("expected finite (x, y), got ({x}, {y})"),
        });
    }
    if !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
        return Err(DepositbetaError::InvalidParameter {
            name: "rho",
            message: format!("expected correlation rho in [-1, 1], got {rho}"),
        });
    }

    let phi_x = standard_normal_cdf(x)?;
    let phi_y = standard_normal_cdf(y)?;
    if rho == 0.0 {
        return Ok(phi_x * phi_y);
    }
    if rho == 1.0 {
        return Ok(phi_x.min(phi_y));
    }
    if rho == -1.0 {
        return Ok((phi_x + phi_y - 1.0).max(0.0));
    }
    if rho < 0.0 {
        // Reflect along the smaller marginal CDF to avoid catastrophic subtraction cancellation.
        let val = if x <= y {
            phi_x - bivariate_normal_cdf(x, -y, -rho)?
        } else {
            phi_y - bivariate_normal_cdf(y, -x, -rho)?
        };
        return Ok(val.clamp(0.0, 1.0));
    }

    // Symmetric 20-point Gauss-Legendre positive nodes and weights on [-1, 1] (10 positive pairs).
    const GL_X: [f64; 10] = [
        0.076_526_521_133_497_34,
        0.227_785_851_141_645_08,
        0.373_706_088_715_419_5,
        0.510_867_001_950_827_1,
        0.636_053_680_726_515,
        0.746_331_906_460_150_8,
        0.839_116_971_822_218_8,
        0.912_234_428_251_326,
        0.963_971_927_277_913_8,
        0.993_128_599_185_094_9,
    ];
    const GL_W: [f64; 10] = [
        0.152_753_387_130_725_85,
        0.149_172_986_472_603_75,
        0.142_096_109_318_382_05,
        0.131_688_638_449_176_63,
        0.118_194_531_961_518_42,
        0.101_930_119_817_240_44,
        0.083_276_741_576_704_75,
        0.062_672_048_334_109_07,
        0.040_601_429_800_386_94,
        0.017_614_007_139_152_118,
    ];

    let inv_2pi = 1.0 / (2.0 * PI);
    if rho < 0.925 {
        // Exact Genz (2004) arcsin change of variable r = sin(theta) eliminates 1/sqrt(1-r^2).
        let hs = 0.5 * (x * x + y * y);
        let asr = rho.asin();
        let half_asr = 0.5 * asr;
        let xy = x * y;
        let mut acc = NeumaierSum::new();
        for (&xi, &wi) in GL_X.iter().zip(GL_W.iter()) {
            for &sgn in &[-1.0, 1.0] {
                let sn = (half_asr * (1.0 + sgn * xi)).sin();
                let expo = (sn * xy - hs) / (1.0 - sn * sn);
                if expo > -745.0 {
                    acc.add(wi * expo.exp());
                }
            }
        }
        let val = phi_x * phi_y + half_asr * inv_2pi * acc.total();
        Ok(val.clamp(0.0, 1.0))
    } else {
        // Exact Genz (2004) high-correlation algorithm with analytical singularity subtraction.
        let h = -x;
        let k = -y;
        let hk = h * k;
        let a = ((1.0 - rho) * (1.0 + rho)).sqrt();
        let b = (h - k).abs();
        let bs = b * b;
        let c = (4.0 - hk) / 8.0;
        let d = (12.0 - hk) / 16.0;
        let asr = -(bs / (a * a) + hk) / 2.0;

        let mut bvn = 0.0_f64;
        if asr > -100.0 {
            let a2 = a * a;
            bvn = a
                * asr.exp()
                * (1.0 - c * (bs - a2) * (1.0 - d * bs / 5.0) / 3.0 + c * d * a2 * a2 / 5.0);
        }
        if -hk < 100.0 {
            let phi_neg = standard_normal_cdf(-b / a)?;
            bvn -= (-0.5 * hk).exp()
                * (2.0 * PI).sqrt()
                * phi_neg
                * b
                * (1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0);
        }

        let a_half = 0.5 * a;
        let mut acc = NeumaierSum::new();
        for (&xi, &wi) in GL_X.iter().zip(GL_W.iter()) {
            for &sgn in &[-1.0, 1.0] {
                let s = a_half * (1.0 + sgn * xi);
                let xs = s * s;
                let rs = (1.0 - xs).max(0.0).sqrt();
                let asr2 = -(bs / xs + hk) / 2.0;
                if asr2 > -100.0 && rs > 0.0 {
                    let corr = (-hk * (1.0 - rs) / (2.0 * (1.0 + rs))).exp() / rs
                        - (1.0 + c * xs * (1.0 + d * xs));
                    acc.add(a_half * wi * asr2.exp() * corr);
                }
            }
        }
        bvn += acc.total();
        let val = phi_x.min(phi_y) - bvn * inv_2pi;
        Ok(val.clamp(0.0, 1.0))
    }
}

/// Computes the upper-tail critical value $t_{1 - \alpha/2, \nu}$ of the Student-$t$
/// distribution for two-sided confidence interval construction.
pub fn student_t_critical_value(alpha: f64, df: f64) -> Result<f64> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "alpha",
            message: format!("expected finite alpha in (0, 1), got {alpha}"),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "df",
            message: format!("expected finite df > 0, got {df}"),
        });
    }
    if df > 1e12 {
        return standard_normal_inv_cdf(1.0 - 0.5 * alpha);
    }

    // Exact closed form for df = 1 (Cauchy) and df = 2.
    if (df - 1.0).abs() <= 1e-15 {
        return Ok((PI * (0.5 - 0.5 * alpha)).tan());
    }
    if (df - 2.0).abs() <= 1e-15 {
        let q = 1.0 - alpha;
        return Ok((2.0 * q * q / (alpha * (2.0 - alpha))).sqrt());
    }

    let z = standard_normal_inv_cdf(1.0 - 0.5 * alpha)?;
    let mut lo = 0.0_f64;
    let mut hi = z.max(1.0);
    for _ in 0..100 {
        let p_hi = student_t_two_tailed_pvalue(hi, df)?;
        if p_hi <= alpha {
            break;
        }
        lo = hi;
        hi *= 2.0;
    }

    brent_root(
        |t| student_t_two_tailed_pvalue(t, df).map(|p| p - alpha),
        lo,
        hi,
        1e-14,
        1e-15,
        200,
    )
}

/// Computes the upper-tail $F$-distribution $p$-value $P(F_{d_1, d_2} \ge f)$.
pub fn f_distribution_upper_pvalue(f_stat: f64, df1: f64, df2: f64) -> Result<f64> {
    if !f_stat.is_finite() || f_stat < 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "f_stat",
            message: format!("expected finite f_stat >= 0, got {f_stat}"),
        });
    }
    if !df1.is_finite() || df1 <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "df1",
            message: format!("expected finite df1 > 0, got {df1}"),
        });
    }
    if !df2.is_finite() || df2 <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "df2",
            message: format!("expected finite df2 > 0, got {df2}"),
        });
    }
    if f_stat == 0.0 {
        return Ok(1.0);
    }
    if df2 > 1e12 {
        return chi_square_upper_pvalue(df1 * f_stat, df1);
    }

    let d1f = df1 * f_stat;
    let denom = df2 + d1f;
    let (x, one_minus_x) = if !d1f.is_finite() || !denom.is_finite() {
        (0.0, 1.0)
    } else {
        (df2 / denom, d1f / denom)
    };
    regularized_incomplete_beta_pair(x, one_minus_x, 0.5 * df2, 0.5 * df1)
}

/// Computes the $F$-distribution CDF $P(F_{d_1, d_2} \le f)$ for $f \ge 0$.
pub fn f_distribution_cdf(f_stat: f64, df1: f64, df2: f64) -> Result<f64> {
    let upper = f_distribution_upper_pvalue(f_stat, df1, df2)?;
    Ok((1.0 - upper).clamp(0.0, 1.0))
}

/// Computes the $F$-distribution quantile $F_{d_1, d_2}^{-1}(p)$ for $p \in (0, 1)$.
pub fn f_distribution_inv_cdf(p: f64, df1: f64, df2: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "p",
            message: format!("expected finite p in (0, 1), got {p}"),
        });
    }
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "df1, df2",
            message: format!("expected finite df1, df2 > 0, got ({df1}, {df2})"),
        });
    }
    let target_upper = 1.0 - p;
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..120 {
        if f_distribution_upper_pvalue(hi, df1, df2)? <= target_upper {
            break;
        }
        lo = hi;
        hi *= 2.0;
    }
    brent_root(
        |f_val| f_distribution_upper_pvalue(f_val, df1, df2).map(|u| u - target_upper),
        lo,
        hi,
        1e-13,
        1e-15,
        250,
    )
}

/// Computes the upper-tail $\chi^2_k$ $p$-value $P(\chi^2_k \ge x)$.
pub fn chi_square_upper_pvalue(chi2_stat: f64, df: f64) -> Result<f64> {
    if !chi2_stat.is_finite() || chi2_stat < 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "chi2_stat",
            message: format!("expected finite chi2_stat >= 0, got {chi2_stat}"),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "df",
            message: format!("expected finite df > 0, got {df}"),
        });
    }
    regularized_upper_gamma(0.5 * df, 0.5 * chi2_stat)
}

/// Computes the $\chi^2_k$ CDF $P(\chi^2_k \le x)$ for $x \ge 0$.
pub fn chi_square_cdf(chi2_stat: f64, df: f64) -> Result<f64> {
    let upper = chi_square_upper_pvalue(chi2_stat, df)?;
    Ok((1.0 - upper).clamp(0.0, 1.0))
}

/// Computes the $\chi^2_k$ quantile $F_{\chi^2_k}^{-1}(p)$ for $p \in (0, 1)$.
pub fn chi_square_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "p",
            message: format!("expected finite p in (0, 1), got {p}"),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "df",
            message: format!("expected finite df > 0, got {df}"),
        });
    }
    let target_upper = 1.0 - p;
    let z = standard_normal_inv_cdf(p)?;
    // Wilson-Hilferty initial guess.
    let wh_term = 1.0 - 2.0 / (9.0 * df) + z * (2.0 / (9.0 * df)).sqrt();
    let guess = if wh_term > 0.0 {
        (df * wh_term * wh_term * wh_term).max(1e-6)
    } else {
        df.max(1.0)
    };

    let mut lo = 0.0_f64;
    let mut hi = guess;
    for _ in 0..120 {
        if chi_square_upper_pvalue(hi, df)? <= target_upper {
            break;
        }
        lo = hi;
        hi *= 2.0;
    }
    brent_root(
        |x| chi_square_upper_pvalue(x, df).map(|u| u - target_upper),
        lo,
        hi,
        1e-13,
        1e-15,
        250,
    )
}

/// Computes the two-tailed standard normal $p$-value $2 \Phi(-|z|)$.
pub fn standard_normal_two_tailed_pvalue(z: f64) -> Result<f64> {
    if !z.is_finite() {
        return Err(DepositbetaError::InvalidParameter {
            name: "z",
            message: format!("expected finite z, got {z}"),
        });
    }
    if z == 0.0 {
        return Ok(1.0);
    }
    let abs_z = z.abs();
    if abs_z > 40.0 {
        return Ok(0.0);
    }
    regularized_upper_gamma(0.5, 0.5 * abs_z * abs_z)
}

/// Evaluates $\ln(\sum_i e^{x_i})$ without overflow or underflow.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "linalg::log_sum_exp",
        });
    }
    let mut max_val = f64::NEG_INFINITY;
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "values",
                index: idx,
            });
        }
        if v > max_val {
            max_val = v;
        }
    }
    let mut acc = NeumaierSum::new();
    for &v in values {
        acc.add((v - max_val).exp());
    }
    let total = acc.total();
    if (total - 2.0).abs() == 0.0 {
        Ok(max_val + LN_2)
    } else {
        Ok(max_val + total.ln())
    }
}

/// Safeguarded Brent–Dekker 1D root-finder on a sign-changing bracket `[a, b]`.
///
/// Guarantees convergence to $|b - a| \le x_{\text{tol}}$ or $|f(x)| \le f_{\text{tol}}$
/// for any continuous function with $f(a) \cdot f(b) \le 0$.
pub fn brent_root<F>(
    mut f: F,
    mut a: f64,
    mut b: f64,
    x_tol: f64,
    f_tol: f64,
    max_iter: usize,
) -> Result<f64>
where
    F: FnMut(f64) -> Result<f64>,
{
    if !a.is_finite() || !b.is_finite() || a > b {
        return Err(DepositbetaError::InvalidParameter {
            name: "bracket",
            message: format!("expected finite bracket a <= b, got [{a}, {b}]"),
        });
    }
    if !x_tol.is_finite() || x_tol <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "x_tol",
            message: format!("expected finite x_tol > 0, got {x_tol}"),
        });
    }
    if !f_tol.is_finite() || f_tol < 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "f_tol",
            message: format!("expected finite f_tol >= 0, got {f_tol}"),
        });
    }
    if max_iter == 0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "max_iter",
            message: "expected max_iter >= 1".to_string(),
        });
    }

    let mut fa = f(a)?;
    if !fa.is_finite() {
        return Err(DepositbetaError::NonFiniteValue {
            field: "brent_root::f(a)",
            index: 0,
        });
    }
    if fa.abs() <= f_tol {
        return Ok(a);
    }
    let mut fb = f(b)?;
    if !fb.is_finite() {
        return Err(DepositbetaError::NonFiniteValue {
            field: "brent_root::f(b)",
            index: 0,
        });
    }
    if fb.abs() <= f_tol {
        return Ok(b);
    }
    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(DepositbetaError::NumericalInstability {
            context: "linalg::brent_root",
            detail: format!("root not bracketed: f({a})={fa:.3e}, f({b})={fb:.3e}"),
        });
    }

    let mut c = a;
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;

    for iter in 0..max_iter {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }

        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * x_tol;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || fb.abs() <= f_tol {
            return Ok(b);
        }

        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p, q) = if (a - c).abs() <= f64::EPSILON * a.abs().max(1.0) {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q0 = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * xm * q0 * (q0 - r) - (b - a) * (r - 1.0)),
                    (q0 - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            let (p, q) = if p > 0.0 { (p, -q) } else { (-p, q) };
            let min1 = 3.0 * xm * q - (tol1 * q).abs();
            let min2 = (e * q).abs();
            if 2.0 * p < min1.min(min2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }

        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else {
            b += tol1.copysign(xm);
        }
        fb = f(b)?;
        if !fb.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "brent_root::f(x)",
                index: iter,
            });
        }
    }

    Err(DepositbetaError::ConvergenceFailure {
        algorithm: "linalg::brent_root",
        iterations: max_iter,
        residual: fb.abs(),
        tolerance: f_tol,
    })
}

/// Safeguarded 1D Newton–Raphson root-finder on a sign-changing bracket `[a, b]`
/// using exact analytical first derivatives $(f(x), f'(x))$ with bisection fallback.
pub fn newton_raphson_1d<F>(
    mut eval_f_and_df: F,
    mut a: f64,
    mut b: f64,
    x_tol: f64,
    f_tol: f64,
    max_iter: usize,
) -> Result<f64>
where
    F: FnMut(f64) -> Result<(f64, f64)>,
{
    if !a.is_finite() || !b.is_finite() || a > b {
        return Err(DepositbetaError::InvalidParameter {
            name: "bracket",
            message: format!("expected finite bracket a <= b, got [{a}, {b}]"),
        });
    }
    if !x_tol.is_finite() || x_tol <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "x_tol",
            message: format!("expected finite x_tol > 0, got {x_tol}"),
        });
    }
    if !f_tol.is_finite() || f_tol < 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "f_tol",
            message: format!("expected finite f_tol >= 0, got {f_tol}"),
        });
    }
    if max_iter == 0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "max_iter",
            message: "expected max_iter >= 1".to_string(),
        });
    }
    let (fa, _) = eval_f_and_df(a)?;
    if !fa.is_finite() {
        return Err(DepositbetaError::NonFiniteValue {
            field: "newton_raphson_1d::f(a)",
            index: 0,
        });
    }
    if fa.abs() <= f_tol {
        return Ok(a);
    }
    let (fb, _) = eval_f_and_df(b)?;
    if !fb.is_finite() {
        return Err(DepositbetaError::NonFiniteValue {
            field: "newton_raphson_1d::f(b)",
            index: 0,
        });
    }
    if fb.abs() <= f_tol {
        return Ok(b);
    }
    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(DepositbetaError::NumericalInstability {
            context: "linalg::newton_raphson_1d",
            detail: format!("root not bracketed: f({a})={fa:.3e}, f({b})={fb:.3e}"),
        });
    }

    if fa > 0.0 {
        std::mem::swap(&mut a, &mut b);
    }
    let mut x = 0.5 * (a + b);
    let mut dx_old = (b - a).abs();
    let mut dx = dx_old;
    let (mut fx, mut dfx) = eval_f_and_df(x)?;
    if !fx.is_finite() {
        return Err(DepositbetaError::NonFiniteValue {
            field: "newton_raphson_1d::f(x0)",
            index: 0,
        });
    }

    for iter in 0..max_iter {
        if fx.abs() <= f_tol || (b - a).abs() <= x_tol {
            return Ok(x);
        }
        let out_of_range = ((x - b) * dfx - fx) * ((x - a) * dfx - fx) >= 0.0;
        let slow = (2.0 * fx).abs() > (dx_old * dfx).abs() || !dfx.is_finite() || dfx == 0.0;
        if out_of_range || slow {
            dx_old = dx;
            dx = 0.5 * (b - a);
            x = a + dx;
        } else {
            dx_old = dx;
            dx = fx / dfx;
            x -= dx;
        }
        let (next_f, next_df) = eval_f_and_df(x)?;
        if !next_f.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "newton_raphson_1d::f(x)",
                index: iter,
            });
        }
        fx = next_f;
        dfx = next_df;
        if fx.abs() <= f_tol || dx.abs() <= 0.5 * x_tol {
            return Ok(x);
        }
        if fx < 0.0 {
            a = x;
        } else {
            b = x;
        }
    }

    Err(DepositbetaError::ConvergenceFailure {
        algorithm: "linalg::newton_raphson_1d",
        iterations: max_iter,
        residual: fx.abs(),
        tolerance: f_tol,
    })
}

/// Output of BFGS quasi-Newton unconstrained minimization.
#[derive(Debug, Clone)]
pub struct BfgsSolution {
    /// Minimizer $x^* \in \mathbb{R}^K$.
    pub point: Vec<f64>,
    /// Minimum objective value $f(x^*)$.
    pub value: f64,
    /// Infinity norm of gradient $\|\nabla f(x^*)\|_\infty$ at termination.
    pub grad_inf_norm: f64,
    /// Number of quasi-Newton outer iterations executed.
    pub iterations: usize,
}

/// Unconstrained BFGS quasi-Newton minimizer with Armijo backtracking line search.
pub fn bfgs_minimize<F>(
    mut eval_val_and_grad: F,
    x0: &[f64],
    grad_tol: f64,
    max_iter: usize,
) -> Result<BfgsSolution>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    let k = x0.len();
    if k == 0 {
        return Err(DepositbetaError::EmptyInput {
            context: "linalg::bfgs_minimize",
        });
    }
    if !grad_tol.is_finite() || grad_tol <= 0.0 {
        return Err(DepositbetaError::InvalidParameter {
            name: "grad_tol",
            message: format!("expected finite grad_tol > 0, got {grad_tol}"),
        });
    }
    for (idx, &v) in x0.iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "x0",
                index: idx,
            });
        }
    }

    let mut x = x0.to_vec();
    let (mut fx, mut gx) = eval_val_and_grad(&x)?;
    if !fx.is_finite() {
        return Err(DepositbetaError::NonFiniteValue {
            field: "bfgs_minimize::f(x0)",
            index: 0,
        });
    }
    if gx.len() != k {
        return Err(DepositbetaError::DimensionMismatch {
            expected: k,
            actual: gx.len(),
            context: "linalg::bfgs_minimize (grad x0)",
        });
    }
    for (idx, &v) in gx.iter().enumerate() {
        if !v.is_finite() {
            return Err(DepositbetaError::NonFiniteValue {
                field: "bfgs_minimize::grad(x0)",
                index: idx,
            });
        }
    }
    let mut h_inv = Matrix::identity(k);

    // Pre-allocate reusable BFGS workspace buffers (zero internal allocations across outer iterations).
    let mut hg = vec![0.0; k];
    let mut p = vec![0.0; k];
    let mut x_next = vec![0.0; k];
    let mut s = vec![0.0; k];
    let mut y = vec![0.0; k];
    let mut hy = vec![0.0; k];

    for iter in 0..max_iter {
        let g_inf = gx.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if g_inf <= grad_tol {
            return Ok(BfgsSolution {
                point: x,
                value: fx,
                grad_inf_norm: g_inf,
                iterations: iter,
            });
        }

        // Search direction p = -H_inv * g.
        h_inv.matvec_into(&gx, &mut hg)?;
        scale_copy_unrolled4(&mut p, -1.0, &hg);
        let mut dir_deriv = dot_unrolled4(&gx, &p);
        if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
            let h_slice = h_inv.as_mut_slice();
            h_slice.fill(0.0);
            for i in 0..k {
                h_slice[i * k + i] = 1.0;
            }
            scale_copy_unrolled4(&mut p, -1.0, &gx);
            dir_deriv = -norm_sq_unrolled4(&gx);
        }

        // Armijo backtracking line search.
        let mut step = 1.0_f64;
        let mut f_next = fx;
        let mut g_next_opt: Option<Vec<f64>> = None;
        for _ in 0..50 {
            x_next.copy_from_slice(&x);
            axpy_unrolled4(&mut x_next, step, &p);
            if let Ok((fn_cand, gn_cand)) = eval_val_and_grad(&x_next) {
                if fn_cand.is_finite()
                    && gn_cand.len() == k
                    && gn_cand.iter().all(|v| v.is_finite())
                    && fn_cand <= fx + 1e-4 * step * dir_deriv
                {
                    f_next = fn_cand;
                    g_next_opt = Some(gn_cand);
                    break;
                }
            }
            step *= 0.5;
        }
        let Some(g_next) = g_next_opt else {
            let g_inf_now = gx.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            return Err(DepositbetaError::ConvergenceFailure {
                algorithm: "linalg::bfgs_minimize(line_search)",
                iterations: iter,
                residual: g_inf_now,
                tolerance: grad_tol,
            });
        };

        sub_into_unrolled4(&mut s, &x_next, &x);
        sub_into_unrolled4(&mut y, &g_next, &gx);
        let sy = dot_unrolled4(&s, &y);

        if sy > 1e-14 * norm_sq_unrolled4(&s).sqrt() * norm_sq_unrolled4(&y).sqrt() {
            let rho = 1.0 / sy;
            h_inv.matvec_into(&y, &mut hy)?;
            let yhy = dot_unrolled4(&y, &hy);
            let h_data = h_inv.as_mut_slice();
            let c_ss = rho * (1.0 + rho * yhy);
            for i in 0..k {
                for j in i..k {
                    let upd = c_ss * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
                    let val = h_data[i * k + j] + upd;
                    h_data[i * k + j] = val;
                    h_data[j * k + i] = val;
                }
            }
        }

        x.copy_from_slice(&x_next);
        fx = f_next;
        gx = g_next;
    }

    let g_inf = gx.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if g_inf <= grad_tol {
        Ok(BfgsSolution {
            point: x,
            value: fx,
            grad_inf_norm: g_inf,
            iterations: max_iter,
        })
    } else {
        Err(DepositbetaError::ConvergenceFailure {
            algorithm: "linalg::bfgs_minimize",
            iterations: max_iter,
            residual: g_inf,
            tolerance: grad_tol,
        })
    }
}
