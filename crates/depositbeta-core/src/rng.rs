//! Deterministic pure-Rust pseudo-random number generation for wild cluster
//! bootstrapping, permutation inference, Monte Carlo simulation, and synthetic
//! banking panel generation.
//!
//! Uses `SplitMix64` state seeding feeding `Xoshiro256**` (Blackman & Vigna 2021)
//! with exact $2^{128}$-step jump polynomials and deterministic worker substreams
//! for reproducible multi-threaded execution.

use std::f64::consts::{FRAC_1_SQRT_2, TAU};

use crate::error::{DepositbetaError, Result};

/// Deterministic 256-bit `Xoshiro256**` PRNG with zero external dependencies.
#[derive(Debug, Clone)]
pub struct Rng {
    state: [u64; 4],
    cached_normal: Option<f64>,
}

impl Rng {
    /// Seeds a new deterministic `Rng` from a 64-bit integer using `SplitMix64`.
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = seed;
        let mut next_sm = || {
            sm = sm.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut state = [next_sm(), next_sm(), next_sm(), next_sm()];
        if state == [0, 0, 0, 0] {
            state[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self {
            state,
            cached_normal: None,
        }
    }

    /// Advances the `Xoshiro256**` state by $2^{128}$ steps, yielding $2^{128}$ non-overlapping
    /// substreams of length $2^{128}$ (Blackman & Vigna 2021 jump polynomial).
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c,
        ];
        let mut s0 = 0u64;
        let mut s1 = 0u64;
        let mut s2 = 0u64;
        let mut s3 = 0u64;
        for &word in &JUMP {
            for b in 0..64 {
                if (word & (1u64 << b)) != 0 {
                    s0 ^= self.state[0];
                    s1 ^= self.state[1];
                    s2 ^= self.state[2];
                    s3 ^= self.state[3];
                }
                let _ = self.next_u64();
            }
        }
        self.state = [s0, s1, s2, s3];
        self.cached_normal = None;
    }

    /// Derives an independent deterministic substream for worker thread or draw `stream_id`.
    pub fn split_stream(&self, stream_id: u64) -> Self {
        let mixed = self.state[0]
            ^ self.state[1].rotate_left(17)
            ^ stream_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Self::seed_from_u64(mixed)
    }

    /// Generates the next uniform `u64` value using the `Xoshiro256**` scrambler.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);

        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Draws an unbiased uniform integer in `0..bound` (requiring `bound >= 1`) via rejection threshold.
    #[inline]
    pub fn usize_below(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let x = self.next_u64();
            if x >= threshold {
                return (x % b) as usize;
            }
        }
    }

    /// In-place unbiased Fisher–Yates shuffle of `slice`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.usize_below(i + 1);
            slice.swap(i, j);
        }
    }

    /// Generates a uniform `f64` in `[0, 1)` with full 53-bit significand resolution.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Generates a uniform `f64` in `[low, high)`.
    #[inline]
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64()
    }

    /// Generates a standard normal $\mathcal{N}(0, 1)$ variate via Box–Muller transform.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(z) = self.cached_normal.take() {
            return z;
        }
        let u1 = self.next_f64().max(f64::MIN_POSITIVE);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        self.cached_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Generates a general normal $\mathcal{N}(\mu, \sigma^2)$ variate with `std_dev >= 0`.
    pub fn normal(&mut self, mean: f64, std_dev: f64) -> Result<f64> {
        if !mean.is_finite() || !std_dev.is_finite() || std_dev < 0.0 {
            return Err(DepositbetaError::InvalidParameter {
                name: "mean, std_dev",
                message: format!("expected finite mean and std_dev >= 0, got ({mean}, {std_dev})"),
            });
        }
        Ok(mean + std_dev * self.standard_normal())
    }

    /// Generates a Gamma($\alpha$, $\theta$) variate with shape `shape > 0` and scale `scale > 0`
    /// using the Marsaglia–Tsang (2000) rejection method.
    pub fn gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(DepositbetaError::InvalidParameter {
                name: "shape",
                message: format!("gamma shape must be finite and > 0, got {shape}"),
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(DepositbetaError::InvalidParameter {
                name: "scale",
                message: format!("gamma scale must be finite and > 0, got {scale}"),
            });
        }
        if shape < 1.0 {
            let g = self.gamma(shape + 1.0, 1.0)?;
            let u = self.next_f64().max(f64::MIN_POSITIVE);
            return Ok(scale * g * u.powf(1.0 / shape));
        }

        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_f64().max(f64::MIN_POSITIVE);
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(scale * d * v);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(scale * d * v);
            }
        }
    }

    /// Generates a Beta($\alpha$, $\beta$) variate in `(0, 1)` from two independent Gamma draws.
    pub fn beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let g1 = self.gamma(alpha, 1.0)?;
        let g2 = self.gamma(beta, 1.0)?;
        let sum = g1 + g2;
        if sum <= 0.0 {
            Ok(0.5)
        } else {
            Ok(g1 / sum)
        }
    }

    /// Generates a Dirichlet($\boldsymbol{\alpha}$) probability simplex vector summing to `1.0`.
    pub fn dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(DepositbetaError::EmptyInput {
                context: "Rng::dirichlet",
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut total = 0.0_f64;
        for &a in alphas {
            let g = self.gamma(a, 1.0)?;
            draws.push(g);
            total += g;
        }
        if total <= 0.0 {
            let uniform = 1.0 / (alphas.len() as f64);
            return Ok(vec![uniform; alphas.len()]);
        }
        for d in &mut draws {
            *d /= total;
        }
        Ok(draws)
    }

    /// Generates a Student-$t$ variate with `df > 0` degrees of freedom.
    pub fn student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(DepositbetaError::InvalidParameter {
                name: "df",
                message: format!("student_t df must be finite and > 0, got {df}"),
            });
        }
        let z = self.standard_normal();
        let chi2 = self.gamma(0.5 * df, 2.0)?;
        let denom = (chi2 / df).max(f64::MIN_POSITIVE).sqrt();
        Ok(z / denom)
    }

    /// Draws a Rademacher weight in $\{-1.0, +1.0\}$ with equal probability.
    #[inline]
    pub fn rademacher(&mut self) -> f64 {
        if (self.next_u64() & 1) == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// Draws a Webb (2023) 6-point wild cluster bootstrap weight from
    /// $\{-\sqrt{3/2}, -1, -\sqrt{1/2}, +\sqrt{1/2}, +1, +\sqrt{3/2}\}$.
    #[inline]
    pub fn webb6(&mut self) -> f64 {
        const SQRT_1_5: f64 = 1.224_744_871_391_589;
        const WEBB_POINTS: [f64; 6] = [
            -SQRT_1_5,
            -1.0,
            -FRAC_1_SQRT_2,
            FRAC_1_SQRT_2,
            1.0,
            SQRT_1_5,
        ];
        let idx = self.usize_below(6);
        WEBB_POINTS[idx]
    }
}
