//! Vandermonde systems over a field.

use std::fmt::Display;

use super::MatrixError;
use crate::{
    arith,
    domains::{Field, Ring},
    kernels::DensePolynomialMulRequest,
};

/// Maximum column tile width for cache-blocked multi-RHS Vandermonde solves.
const MAX_COL_TILE: usize = 64;
/// Minimum column tile width when `n` is large.
const MIN_COL_TILE: usize = 8;
/// Target element count for the L2-resident tile accumulator (`n * tile_cols`).
const TARGET_TILE_ELEMENTS: usize = 32_768;

/// Error returned by [`VandermondeMatrix::solve_many_checked`].
#[derive(Debug)]
pub enum VandermondeCheckError<F: Ring> {
    /// A shape or singularity error occurred in the underlying matrix operation.
    Matrix(MatrixError<F>),
    /// An extra evaluation row disagreed with the polynomial interpolated from the square node block.
    InconsistentExtraRow {
        /// Zero-based index into `extra_nodes` (and into each column of `extra_cols`).
        row: usize,
        /// Zero-based index of the first inconsistent column in that row.
        col: usize,
        /// Value of the interpolated polynomial evaluated at `extra_nodes[row]`.
        evaluated: F::Element,
        /// Supplied target value `extra_cols[col][row]`.
        expected: F::Element,
    },
}

impl<F: Ring> From<MatrixError<F>> for VandermondeCheckError<F> {
    fn from(error: MatrixError<F>) -> Self {
        Self::Matrix(error)
    }
}

impl<F: Ring> Display for VandermondeCheckError<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Matrix(err) => write!(f, "{err}"),
            Self::InconsistentExtraRow { row, col, .. } => write!(
                f,
                "Overdetermined Vandermonde check failed at extra row {row}, column {col}"
            ),
        }
    }
}

impl<F: Ring> std::error::Error for VandermondeCheckError<F> {}

/// A Vandermonde matrix `V[i,j] = nodes[i]^j` with zero-based indices.
///
/// Prepare the system once to solve for multiple right-hand sides. The
/// solver stores the master polynomial and interpolation weights in O(n)
/// space. Construction and each solve take at most O(n²) field operations.
/// Prefer exact fields, since Vandermonde matrices can be ill-conditioned.
///
/// # Examples
///
/// ```
/// use numerica::{domains::rational::Q, tensors::matrix::VandermondeMatrix};
///
/// let nodes = [1.into(), 2.into(), 3.into()];
/// let v = VandermondeMatrix::new(&Q, &nodes).unwrap();
/// // Interpolate 2 + 3x + x² from its values at 1, 2, 3.
/// assert_eq!(v.solve(&[6.into(), 12.into(), 20.into()]).unwrap(), [2, 3, 1]);
/// // Recover the same coefficients from sums of powers starting at 0 or 1.
/// assert_eq!(v.solve_transposed(&[6.into(), 11.into(), 23.into()]).unwrap(), [2, 3, 1]);
/// assert_eq!(v.solve_shifted_transposed(&[11.into(), 23.into(), 53.into()]).unwrap(), [2, 3, 1]);
/// ```
#[derive(Debug)]
pub struct VandermondeMatrix<'a, F: Field> {
    field: &'a F,
    nodes: &'a [F::Element],
    master: Vec<F::Element>,
    // When possible, include the shift in the denominator before batch
    // inversion. Multiplication by x_i then recovers the ordinary weight.
    weights: Vec<F::Element>,
    shifted: bool,
    geometric: bool,
}

impl<'a, F: Field> VandermondeMatrix<'a, F> {
    /// Prepare a system on distinct nodes. Repeated nodes give
    /// [`MatrixError::Singular`]. An empty system is allowed.
    pub fn new(field: &'a F, nodes: &'a [F::Element]) -> Result<Self, MatrixError<F>> {
        let shifted = !nodes.iter().any(|x| field.is_zero(x));
        let (master, mut weights, geometric) =
            if let Some((master, weights)) = geometric_vandermonde_factors(field, nodes) {
                (master, weights, true)
            } else {
                let (master, weights) = vandermonde_factors(field, nodes, shifted);
                (master, weights, false)
            };
        if field.size().is_some() {
            invert_all(field, &mut weights).ok_or(MatrixError::Singular)?;
        } else {
            // Avoid forming a potentially huge product over fields like Q.
            for w in &mut weights {
                *w = field.try_inv(w).ok_or(MatrixError::Singular)?;
            }
        }
        Ok(Self {
            field,
            nodes,
            master,
            weights,
            shifted,
            geometric,
        })
    }

    /// Return the dimension `n` of the square Vandermonde matrix.
    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Return `true` if the matrix has zero rows and columns.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Return the scalar field.
    #[inline]
    pub fn field(&self) -> &'a F {
        self.field
    }

    /// Return the evaluation nodes `x_0, ..., x_{n-1}`.
    #[inline]
    pub fn nodes(&self) -> &'a [F::Element] {
        self.nodes
    }

    /// Return the coefficients of the monic master polynomial
    /// `M(T) = prod_{i=0}^{n-1} (T - x_i)` in ascending degree order (`len == n + 1`).
    #[inline]
    pub fn master_polynomial(&self) -> &[F::Element] {
        &self.master
    }

    /// Return the stored precomputed inverse weights.
    ///
    /// When [`Self::is_shifted`] is `true` (all nodes nonzero), entry `i` stores
    /// `1 / (x_i * M'(x_i))`; otherwise (when a zero node is present), entry `i`
    /// stores the ordinary barycentric weight `1 / M'(x_i)`.
    #[inline]
    pub fn weights(&self) -> &[F::Element] {
        &self.weights
    }

    /// Return `true` if all nodes are nonzero and [`Self::weights`] includes the
    /// shifted `1 / x_i` factor used by [`Self::solve_shifted_transposed`].
    #[inline]
    pub fn is_shifted(&self) -> bool {
        self.shifted
    }

    /// Return the ordinary barycentric inverse weights `1 / M'(x_i)` for all nodes.
    pub fn ordinary_weights(&self) -> Vec<F::Element> {
        if self.shifted {
            self.weights
                .iter()
                .zip(self.nodes)
                .map(|(w, x)| self.field.mul(w, x))
                .collect()
        } else {
            self.weights.clone()
        }
    }

    /// Solve `V c = rhs`. Returns the coefficients in ascending degree
    /// of the polynomial taking value `rhs[i]` at `nodes[i]`.
    /// Returns [`MatrixError::ShapeMismatch`] for a wrong-length right-hand side.
    pub fn solve(&self, rhs: &[F::Element]) -> Result<Vec<F::Element>, MatrixError<F>> {
        let n = self.nodes.len();
        if rhs.len() != n {
            return Err(MatrixError::ShapeMismatch);
        }
        let f = self.field;
        let mut coefficients = vec![f.zero(); n];
        // Sum the Lagrange basis polynomials rhs[i] M(T) / ((T-x_i) M'(x_i)).
        for ((x, w), y) in self.nodes.iter().zip(&self.weights).zip(rhs) {
            let mut scale = f.mul(w, y);
            if self.shifted {
                f.mul_assign(&mut scale, x);
            }
            let mut q = f.zero();
            for (c, m) in coefficients.iter_mut().zip(&self.master[1..]).rev() {
                f.mul_assign(&mut q, x);
                f.add_assign(&mut q, m);
                f.add_mul_assign(c, &q, &scale);
            }
        }
        Ok(coefficients)
    }

    /// Solve `Vᵀ c = rhs`, i.e. `rhs[k] = sum_i c[i] * nodes[i]^k`.
    /// Returns [`MatrixError::ShapeMismatch`] for a wrong-length right-hand side.
    pub fn solve_transposed(&self, rhs: &[F::Element]) -> Result<Vec<F::Element>, MatrixError<F>> {
        let mut result = self.transposed(rhs)?;
        if self.shifted {
            for (c, x) in result.iter_mut().zip(self.nodes) {
                self.field.mul_assign(c, x);
            }
        }
        Ok(result)
    }

    /// Solve `rhs[k] = sum_i c[i] * nodes[i]^(k+1)`, starting at power one.
    /// Returns [`MatrixError::Singular`] if any node is zero and
    /// [`MatrixError::ShapeMismatch`] for a wrong-length right-hand side.
    pub fn solve_shifted_transposed(
        &self,
        rhs: &[F::Element],
    ) -> Result<Vec<F::Element>, MatrixError<F>> {
        if !self.shifted {
            return Err(MatrixError::Singular);
        }
        self.transposed(rhs)
    }

    /// Solve `V C = Y` simultaneously for all right-hand-side columns in `rhs_cols`.
    ///
    /// Each slice in `rhs_cols` must have length `self.len()`. Returns one ascending-degree
    /// coefficient vector per column.
    ///
    /// Shares each synthetic-division quotient `M(T) / (T - x_i)` across cache-sized column
    /// tiles and blocks four nodes at a time so the tile accumulator stays resident in L1/L2
    /// cache.
    pub fn solve_many(
        &self,
        rhs_cols: &[&[F::Element]],
    ) -> Result<Vec<Vec<F::Element>>, MatrixError<F>> {
        let n = self.nodes.len();
        let ncols = rhs_cols.len();
        for col in rhs_cols {
            if col.len() != n {
                return Err(MatrixError::ShapeMismatch);
            }
        }
        if ncols == 0 {
            return Ok(Vec::new());
        }
        if n == 0 {
            return Ok(vec![Vec::new(); ncols]);
        }
        if n == 1 {
            return Ok(rhs_cols.iter().map(|c| vec![c[0].clone()]).collect());
        }
        if ncols == 1 {
            return Ok(vec![self.solve(rhs_cols[0])?]);
        }

        let f = self.field;
        let eff_weights = self.ordinary_weights();
        let col_tile_cap = (TARGET_TILE_ELEMENTS / n)
            .clamp(MIN_COL_TILE, MAX_COL_TILE)
            .min(ncols);

        let mut results: Vec<Vec<F::Element>> = (0..ncols).map(|_| vec![f.zero(); n]).collect();

        let mut q0 = vec![f.zero(); n];
        let mut q1 = vec![f.zero(); n];
        let mut q2 = vec![f.zero(); n];
        let mut q3 = vec![f.zero(); n];
        let mut s0 = vec![f.zero(); col_tile_cap];
        let mut s1 = vec![f.zero(); col_tile_cap];
        let mut s2 = vec![f.zero(); col_tile_cap];
        let mut s3 = vec![f.zero(); col_tile_cap];
        let mut acc = vec![f.zero(); n * col_tile_cap];

        for col_start in (0..ncols).step_by(col_tile_cap) {
            let tile_cols = (col_start + col_tile_cap).min(ncols) - col_start;
            let cols = &rhs_cols[col_start..col_start + tile_cols];
            let acc_slice = &mut acc[..n * tile_cols];
            for v in acc_slice.iter_mut() {
                *v = f.zero();
            }

            let mut i = 0;
            while i + 4 <= n {
                synthetic_quotient(f, &self.master, &self.nodes[i], &mut q0);
                synthetic_quotient(f, &self.master, &self.nodes[i + 1], &mut q1);
                synthetic_quotient(f, &self.master, &self.nodes[i + 2], &mut q2);
                synthetic_quotient(f, &self.master, &self.nodes[i + 3], &mut q3);

                let (w0, w1, w2, w3) = (
                    &eff_weights[i],
                    &eff_weights[i + 1],
                    &eff_weights[i + 2],
                    &eff_weights[i + 3],
                );
                for tc in 0..tile_cols {
                    let c = cols[tc];
                    s0[tc] = f.mul(&c[i], w0);
                    s1[tc] = f.mul(&c[i + 1], w1);
                    s2[tc] = f.mul(&c[i + 2], w2);
                    s3[tc] = f.mul(&c[i + 3], w3);
                }

                let s0_t = &s0[..tile_cols];
                let s1_t = &s1[..tile_cols];
                let s2_t = &s2[..tile_cols];
                let s3_t = &s3[..tile_cols];

                for k in 0..n {
                    let row = &mut acc_slice[k * tile_cols..(k + 1) * tile_cols];
                    let (q0k, q1k, q2k, q3k) = (&q0[k], &q1[k], &q2[k], &q3[k]);
                    for tc in 0..tile_cols {
                        let v = &mut row[tc];
                        f.add_mul_assign(v, q0k, &s0_t[tc]);
                        f.add_mul_assign(v, q1k, &s1_t[tc]);
                        f.add_mul_assign(v, q2k, &s2_t[tc]);
                        f.add_mul_assign(v, q3k, &s3_t[tc]);
                    }
                }

                i += 4;
            }

            while i < n {
                synthetic_quotient(f, &self.master, &self.nodes[i], &mut q0);
                let wi = &eff_weights[i];
                for tc in 0..tile_cols {
                    s0[tc] = f.mul(&cols[tc][i], wi);
                }
                let s0_t = &s0[..tile_cols];
                for k in 0..n {
                    let q0k = &q0[k];
                    if f.is_zero(q0k) {
                        continue;
                    }
                    let row = &mut acc_slice[k * tile_cols..(k + 1) * tile_cols];
                    for tc in 0..tile_cols {
                        f.add_mul_assign(&mut row[tc], q0k, &s0_t[tc]);
                    }
                }
                i += 1;
            }

            for k in 0..n {
                let row = &acc_slice[k * tile_cols..(k + 1) * tile_cols];
                for tc in 0..tile_cols {
                    results[col_start + tc][k] = row[tc].clone();
                }
            }
        }

        Ok(results)
    }

    /// Solve `V^T C = Y` simultaneously for all right-hand-side columns in `rhs_cols`.
    pub fn solve_transposed_many(
        &self,
        rhs_cols: &[&[F::Element]],
    ) -> Result<Vec<Vec<F::Element>>, MatrixError<F>> {
        let mut results = self.transposed_many(rhs_cols)?;
        if self.shifted {
            for sol in &mut results {
                for (c, x) in sol.iter_mut().zip(self.nodes) {
                    self.field.mul_assign(c, x);
                }
            }
        }
        Ok(results)
    }

    /// Solve the shifted transposed system `rhs_cols[col][k] = sum_i c[i] * nodes[i]^(k+1)`
    /// simultaneously for all columns in `rhs_cols`.
    ///
    /// Returns [`MatrixError::Singular`] if any node is zero.
    pub fn solve_shifted_transposed_many(
        &self,
        rhs_cols: &[&[F::Element]],
    ) -> Result<Vec<Vec<F::Element>>, MatrixError<F>> {
        if !self.shifted {
            return Err(MatrixError::Singular);
        }
        self.transposed_many(rhs_cols)
    }

    /// Solve `V C = Y` on the square node block and verify every solved polynomial against
    /// all overdetermined evaluations `(extra_nodes[row], extra_cols[col][row])` via Horner
    /// evaluation.
    ///
    /// Returns [`VandermondeCheckError::InconsistentExtraRow`] naming the first mismatching
    /// `(row, col)` (scanning `row` outer, `col` inner) if any extra evaluation disagrees.
    pub fn solve_many_checked(
        &self,
        rhs_cols: &[&[F::Element]],
        extra_nodes: &[F::Element],
        extra_cols: &[&[F::Element]],
    ) -> Result<Vec<Vec<F::Element>>, VandermondeCheckError<F>> {
        let ncols = rhs_cols.len();
        let n_extra = extra_nodes.len();
        if extra_cols.len() != ncols {
            return Err(VandermondeCheckError::Matrix(MatrixError::ShapeMismatch));
        }
        for col in extra_cols {
            if col.len() != n_extra {
                return Err(VandermondeCheckError::Matrix(MatrixError::ShapeMismatch));
            }
        }

        let coeffs = self.solve_many(rhs_cols)?;
        if n_extra == 0 || ncols == 0 {
            return Ok(coeffs);
        }

        for (row, x) in extra_nodes.iter().enumerate() {
            for (col, poly) in coeffs.iter().enumerate() {
                let evaluated = horner_eval(self.field, poly, x);
                if evaluated != extra_cols[col][row] {
                    return Err(VandermondeCheckError::InconsistentExtraRow {
                        row,
                        col,
                        evaluated,
                        expected: extra_cols[col][row].clone(),
                    });
                }
            }
        }

        Ok(coeffs)
    }

    fn transposed_many(
        &self,
        rhs_cols: &[&[F::Element]],
    ) -> Result<Vec<Vec<F::Element>>, MatrixError<F>> {
        let n = self.nodes.len();
        let ncols = rhs_cols.len();
        for col in rhs_cols {
            if col.len() != n {
                return Err(MatrixError::ShapeMismatch);
            }
        }
        if ncols == 0 {
            return Ok(Vec::new());
        }
        if n == 0 {
            return Ok(vec![Vec::new(); ncols]);
        }
        if ncols == 1 || self.geometric {
            return rhs_cols.iter().map(|rhs| self.transposed(rhs)).collect();
        }
        if n == 1 {
            return Ok(rhs_cols
                .iter()
                .map(|c| vec![self.field.mul(&c[0], &self.weights[0])])
                .collect());
        }

        let f = self.field;
        let col_tile_cap = (TARGET_TILE_ELEMENTS / n)
            .clamp(MIN_COL_TILE, MAX_COL_TILE)
            .min(ncols);

        let mut results: Vec<Vec<F::Element>> = (0..ncols).map(|_| vec![f.zero(); n]).collect();

        let mut q0 = vec![f.zero(); n];
        let mut q1 = vec![f.zero(); n];
        let mut q2 = vec![f.zero(); n];
        let mut q3 = vec![f.zero(); n];
        let mut a0 = vec![f.zero(); col_tile_cap];
        let mut a1 = vec![f.zero(); col_tile_cap];
        let mut a2 = vec![f.zero(); col_tile_cap];
        let mut a3 = vec![f.zero(); col_tile_cap];
        let mut rhs_tile = vec![f.zero(); n * col_tile_cap];

        for col_start in (0..ncols).step_by(col_tile_cap) {
            let tile_cols = (col_start + col_tile_cap).min(ncols) - col_start;
            let cols = &rhs_cols[col_start..col_start + tile_cols];
            let tile_slice = &mut rhs_tile[..n * tile_cols];

            for k in 0..n {
                let row = &mut tile_slice[k * tile_cols..(k + 1) * tile_cols];
                for tc in 0..tile_cols {
                    row[tc] = cols[tc][k].clone();
                }
            }

            let mut i = 0;
            while i + 4 <= n {
                synthetic_quotient(f, &self.master, &self.nodes[i], &mut q0);
                synthetic_quotient(f, &self.master, &self.nodes[i + 1], &mut q1);
                synthetic_quotient(f, &self.master, &self.nodes[i + 2], &mut q2);
                synthetic_quotient(f, &self.master, &self.nodes[i + 3], &mut q3);

                let a0_t = &mut a0[..tile_cols];
                let a1_t = &mut a1[..tile_cols];
                let a2_t = &mut a2[..tile_cols];
                let a3_t = &mut a3[..tile_cols];
                for tc in 0..tile_cols {
                    a0_t[tc] = f.zero();
                    a1_t[tc] = f.zero();
                    a2_t[tc] = f.zero();
                    a3_t[tc] = f.zero();
                }

                for k in 0..n {
                    let row = &tile_slice[k * tile_cols..(k + 1) * tile_cols];
                    let (q0k, q1k, q2k, q3k) = (&q0[k], &q1[k], &q2[k], &q3[k]);
                    for tc in 0..tile_cols {
                        let y = &row[tc];
                        f.add_mul_assign(&mut a0_t[tc], q0k, y);
                        f.add_mul_assign(&mut a1_t[tc], q1k, y);
                        f.add_mul_assign(&mut a2_t[tc], q2k, y);
                        f.add_mul_assign(&mut a3_t[tc], q3k, y);
                    }
                }

                let (w0, w1, w2, w3) = (
                    &self.weights[i],
                    &self.weights[i + 1],
                    &self.weights[i + 2],
                    &self.weights[i + 3],
                );
                for tc in 0..tile_cols {
                    let dst = &mut results[col_start + tc];
                    dst[i] = f.mul(&a0_t[tc], w0);
                    dst[i + 1] = f.mul(&a1_t[tc], w1);
                    dst[i + 2] = f.mul(&a2_t[tc], w2);
                    dst[i + 3] = f.mul(&a3_t[tc], w3);
                }

                i += 4;
            }

            while i < n {
                synthetic_quotient(f, &self.master, &self.nodes[i], &mut q0);
                let a0_t = &mut a0[..tile_cols];
                for v in a0_t.iter_mut() {
                    *v = f.zero();
                }
                for k in 0..n {
                    let q0k = &q0[k];
                    if f.is_zero(q0k) {
                        continue;
                    }
                    let row = &tile_slice[k * tile_cols..(k + 1) * tile_cols];
                    for tc in 0..tile_cols {
                        f.add_mul_assign(&mut a0_t[tc], q0k, &row[tc]);
                    }
                }
                let wi = &self.weights[i];
                for tc in 0..tile_cols {
                    results[col_start + tc][i] = f.mul(&a0_t[tc], wi);
                }
                i += 1;
            }
        }

        Ok(results)
    }

    fn transposed(&self, rhs: &[F::Element]) -> Result<Vec<F::Element>, MatrixError<F>> {
        let field = self.field;
        let n = self.nodes.len();
        if n != rhs.len() {
            return Err(MatrixError::ShapeMismatch);
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        let fast = if self.geometric {
            geometric_vandermonde_numerators(field, self.nodes, rhs, &self.master)
        } else {
            None
        };
        let mut sol = fast.unwrap_or_else(|| {
            // Two independent Horner chains hide the latency of field
            // multiplication. The tail uses the same recurrence one at a time.
            let mut sums = vec![rhs[n - 1].clone(); n];
            let (blocks, tail) = self.nodes.as_chunks::<2>();
            let (out, rest) = sums.as_chunks_mut::<2>();
            for (xs, ys) in blocks.iter().zip(out) {
                self.dot_quotients(xs, rhs, ys);
            }
            for (x, y) in tail.iter().zip(rest) {
                self.dot_quotients(std::array::from_ref(x), rhs, std::array::from_mut(y));
            }
            sums
        });
        for (c, w) in sol.iter_mut().zip(&self.weights) {
            field.mul_assign(c, w);
        }
        Ok(sol)
    }

    // For each node x, dot the coefficients of M(T)/(T-x) with rhs.
    // The leading coefficient is one and has already contributed rhs[n-1].
    #[inline]
    fn dot_quotients<const N: usize>(
        &self,
        nodes: &[F::Element; N],
        rhs: &[F::Element],
        sums: &mut [F::Element; N],
    ) {
        let n = rhs.len();
        let mut qs: [_; N] = std::array::from_fn(|_| self.field.one());
        for (m, y) in self.master[1..n].iter().zip(&rhs[..n - 1]).rev() {
            for j in 0..N {
                self.field.mul_assign(&mut qs[j], &nodes[j]);
                self.field.add_assign(&mut qs[j], m);
                self.field.add_mul_assign(&mut sums[j], &qs[j], y);
            }
        }
    }
}

/// Compute the synthetic division quotient `M(T) / (T - x)` in ascending degree order.
#[inline]
fn synthetic_quotient<F: Field>(
    field: &F,
    master: &[F::Element],
    x: &F::Element,
    out: &mut [F::Element],
) {
    let n = out.len();
    debug_assert_eq!(master.len(), n + 1);
    if n == 0 {
        return;
    }
    let mut q = master[n].clone();
    out[n - 1] = q.clone();
    for k in (0..n - 1).rev() {
        field.mul_assign(&mut q, x);
        field.add_assign(&mut q, &master[k + 1]);
        out[k] = q.clone();
    }
}

/// Evaluate a polynomial given in ascending degree order at `x` via Horner's method.
#[inline]
fn horner_eval<F: Field>(field: &F, coeffs: &[F::Element], x: &F::Element) -> F::Element {
    let Some(last) = coeffs.last() else {
        return field.zero();
    };
    let mut acc = last.clone();
    for c in coeffs[..coeffs.len() - 1].iter().rev() {
        field.mul_assign(&mut acc, x);
        field.add_assign(&mut acc, c);
    }
    acc
}

/// Compute M(T) = product_i (T - x_i) and M'(x_i), optionally scaled by x_i.
fn vandermonde_factors<F: Field>(
    field: &F,
    nodes: &[F::Element],
    shifted: bool,
) -> (Vec<F::Element>, Vec<F::Element>) {
    let n = nodes.len();
    let mut master = vec![field.zero(); n + 1];
    master[0] = field.one();
    let mut weights = if shifted {
        nodes.to_vec()
    } else {
        vec![field.one(); n]
    };
    for (i, x) in nodes.iter().enumerate() {
        let neg = field.neg(x);
        for j in (1..=i).rev() {
            field.mul_assign(&mut master[j], &neg);
            let (lower, upper) = master.split_at_mut(j);
            field.add_assign(&mut upper[0], &lower[j - 1]);
        }
        field.mul_assign(&mut master[0], &neg);
        master[i + 1] = field.one();

        // Each pair contributes the same difference with opposite signs.
        // Apply the signs once per node below.
        let (earlier, rest) = weights.split_at_mut(i);
        for (weight, other) in earlier.iter_mut().zip(nodes) {
            let difference = field.sub(x, other);
            field.mul_assign(weight, &difference);
            field.mul_assign(&mut rest[0], &difference);
        }
    }
    for w in weights.iter_mut().rev().skip(1).step_by(2) {
        *w = field.neg(&*w);
    }
    (master, weights)
}

/// Replace nonzero elements by their reciprocals with one inversion.
fn invert_all<F: Field>(field: &F, values: &mut [F::Element]) -> Option<()> {
    let Some((first, tail)) = values.split_first_mut() else {
        return Some(());
    };
    let mut prefix = Vec::with_capacity(tail.len());
    let mut product = first.clone();
    for v in tail.iter() {
        let next = field.mul(&product, v);
        prefix.push(product);
        product = next;
    }
    let mut inverse = field.try_inv(&product)?;
    for (v, p) in tail.iter_mut().zip(prefix).rev() {
        let next = field.mul(&inverse, v);
        *v = field.mul(&inverse, &p);
        inverse = next;
    }
    *first = inverse;
    Some(())
}

/// Build the master polynomial and shifted Vandermonde denominators for
/// distinct geometric nodes x_i = a*r^i using q-factorials.
fn geometric_vandermonde_factors<F: Field>(
    ring: &F,
    x: &[F::Element],
) -> Option<(Vec<F::Element>, Vec<F::Element>)> {
    let len = x.len();
    if len < 32 || ring.size().is_none() || ring.is_zero(&x[0]) {
        return None;
    }
    let ratio = ring.div(&x[1], &x[0]);
    if ring.is_zero(&ratio)
        || x.windows(2)
            .any(|pair| ring.mul(&pair[0], &ratio) != pair[1])
    {
        return None;
    }
    let mut powers = Vec::with_capacity(len + 1);
    powers.push(ring.one());
    for index in 0..len {
        powers.push(ring.mul(&powers[index], &ratio));
    }
    // F_k = product_{j=1}^k (r^j-1). These factors also check that
    // the nodes are distinct; r^len=1 is allowed.
    let mut factorials = Vec::with_capacity(len);
    factorials.push(ring.one());
    for index in 1..len {
        let difference = ring.sub(&powers[index], &ring.one());
        if ring.is_zero(&difference) {
            return None;
        }
        factorials.push(ring.mul(&factorials[index - 1], &difference));
    }
    let mut inverse_factorials = vec![ring.zero(); len];
    inverse_factorials[len - 1] = ring.inv(&factorials[len - 1]);
    for index in (1..len).rev() {
        inverse_factorials[index - 1] =
            arith!(ring, &inverse_factorials[index] * &(&powers[index] - &1));
    }
    // Elementary symmetric coefficients satisfy
    // e_(k+1)/e_k = a*r^k*(r^(n-k)-1)/(r^(k+1)-1).
    let mut master = vec![ring.zero(); len + 1];
    master[len] = ring.one();
    for k in 0..len - 1 {
        let mut coefficient = arith!(ring, -&master[len - k]);
        arith!(
            ring,
            coefficient *= &x[0],
            coefficient *= &powers[k],
            coefficient *= &(&powers[len - k] - &1),
            coefficient *= &factorials[k],
            coefficient *= &inverse_factorials[k + 1],
        );
        master[len - k - 1] = coefficient;
    }
    // Compute the constant directly, avoiding division by r^len-1
    // when the points comprise a full multiplicative orbit.
    master[0] = ring.one();
    for point in x {
        ring.mul_assign(&mut master[0], &ring.neg(point));
    }
    let mut denominators = Vec::with_capacity(len);
    let mut weight = ring.pow(&x[0], len as u64);
    for index in 0..len {
        // x_i * product_{j!=i}(x_i-x_j) =
        // (-1)^(n-1-i) a^n r^(i*(2*n-i-1)/2) F_i F_(n-1-i).
        let mut norm = arith!(
            ring,
            &(&weight * &factorials[index]) * &factorials[len - 1 - index]
        );
        if (len - 1 - index) % 2 == 1 {
            norm = ring.neg(&norm);
        }
        denominators.push(norm);
        ring.mul_assign(&mut weight, &powers[len - 1 - index]);
    }
    Some((master, denominators))
}

/// Evaluate all interpolation numerators through the ring's multiplication
/// kernels. The caller has checked that the nodes form a nonzero geometric
/// sequence. Declining a kernel or workspace bound retains direct evaluation.
fn geometric_vandermonde_numerators<F: Field>(
    ring: &F,
    x: &[F::Element],
    rhs: &[F::Element],
    master: &[F::Element],
) -> Option<Vec<F::Element>> {
    let len = x.len();
    debug_assert!(len >= 2);
    debug_assert_eq!(rhs.len(), len);
    debug_assert_eq!(master.len(), len + 1);
    let workspace = len.checked_mul(3)?.checked_sub(2)?;
    if workspace > 1 << 20 {
        return None;
    }
    let kernels = ring.kernels().polynomial()?;
    let indices = (0..2 * len - 1)
        .map(|index| index as u32)
        .collect::<Vec<_>>();
    let multiply = |left: &[F::Element], right: &[F::Element]| {
        let output_len = left.len() + right.len() - 1;
        let coefficients = kernels.try_dense_mul(DensePolynomialMulRequest {
            output_len,
            left_coefficients: left,
            left_indices: &indices[..left.len()],
            right_coefficients: right,
            right_indices: &indices[..right.len()],
        })?;
        let mut output = vec![ring.zero(); output_len];
        for (index, coefficient) in coefficients {
            output[index as usize] = coefficient;
        }
        Some(output)
    };
    // If M(T) is the master polynomial, the numerator at x_i is N(x_i),
    // where N_k = sum_j M_(j+k+1) rhs_j. Reversing M forms these
    // coefficients with one convolution.
    let reversed_master = master[1..].iter().rev().cloned().collect::<Vec<_>>();
    let product = multiply(&reversed_master, rhs)?;
    let ratio = ring.div(&x[1], &x[0]);
    let inverse_ratio = ring.inv(&ratio);
    // At x_i = a*r^i, use i*k = C(i+k,2)-C(i,2)-C(k,2).
    // A second convolution evaluates N at every node without requiring
    // a square root of r (including in characteristic two).
    let mut weights = Vec::with_capacity(len);
    let mut weight = ring.one();
    let mut step = x[0].clone();
    for index in 0..len {
        weights.push(ring.mul(&product[len - 1 - index], &weight));
        ring.mul_assign(&mut weight, &step);
        ring.mul_assign(&mut step, &inverse_ratio);
    }
    weights.reverse();
    let mut chirp = Vec::with_capacity(2 * len - 1);
    let mut value = ring.one();
    let mut step = ring.one();
    for _ in 0..2 * len - 1 {
        chirp.push(value.clone());
        ring.mul_assign(&mut value, &step);
        ring.mul_assign(&mut step, &ratio);
    }
    let product = multiply(&weights, &chirp)?;
    let mut values = Vec::with_capacity(len);
    let mut weight = ring.one();
    let mut step = ring.one();
    for index in 0..len {
        values.push(ring.mul(&product[len - 1 + index], &weight));
        ring.mul_assign(&mut weight, &step);
        ring.mul_assign(&mut step, &inverse_ratio);
    }
    Some(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domains::{
        Ring, RingOps,
        finite_field::{FiniteFieldCore, Zp, Zp64},
    };

    #[test]
    fn ordinary_and_transposed_match_dense_solves() {
        use crate::{domains::rational::Q, tensors::matrix::Matrix};
        for zero in [false, true] {
            let nodes = [
                (-2).into(),
                if zero { Q.zero() } else { Q.one() },
                (3, 2).into(),
            ];
            let system = VandermondeMatrix::new(&Q, &nodes).unwrap();
            let dense = |offset: u64| {
                Matrix::from_nested_vec(
                    nodes
                        .iter()
                        .map(|x| (0u64..3).map(|k| Q.pow(x, k + offset)).collect())
                        .collect(),
                    Q,
                )
                .unwrap()
            };
            let v = dense(0);
            for rhs in [
                [2.into(), (-3).into(), 4.into()],
                [Q.zero(), Q.one(), Q.zero()],
            ] {
                let b = Matrix::new_vec(rhs.to_vec(), Q);
                assert_eq!(system.solve(&rhs).unwrap(), v.solve(&b).unwrap().into_vec());
                assert_eq!(
                    system.solve_transposed(&rhs).unwrap(),
                    v.transpose().solve(&b).unwrap().into_vec()
                );
                if zero {
                    assert!(matches!(
                        system.solve_shifted_transposed(&rhs),
                        Err(MatrixError::Singular)
                    ));
                } else {
                    assert_eq!(
                        system.solve_shifted_transposed(&rhs).unwrap(),
                        dense(1).transpose().solve(&b).unwrap().into_vec()
                    );
                }
            }
        }
    }

    #[test]
    fn empty_singleton_and_invalid_systems() {
        let f = Zp::new(17);
        let empty = VandermondeMatrix::new(&f, &[]).unwrap();
        assert!(empty.solve(&[]).unwrap().is_empty());
        assert!(empty.solve_transposed(&[]).unwrap().is_empty());
        assert!(empty.solve_shifted_transposed(&[]).unwrap().is_empty());
        for x in [f.zero(), f.one()] {
            assert!(matches!(
                VandermondeMatrix::new(&f, &[x, x]),
                Err(MatrixError::Singular)
            ));
            let nodes = [x];
            let one = VandermondeMatrix::new(&f, &nodes).unwrap();
            let rhs = [f.to_element(7)];
            assert_eq!(one.solve(&rhs).unwrap(), rhs);
            assert_eq!(one.solve_transposed(&rhs).unwrap(), rhs);
            assert!(matches!(one.solve(&[]), Err(MatrixError::ShapeMismatch)));
            assert!(matches!(
                one.solve_transposed(&[]),
                Err(MatrixError::ShapeMismatch)
            ));
            if !f.is_zero(&x) {
                assert!(matches!(
                    one.solve_shifted_transposed(&[]),
                    Err(MatrixError::ShapeMismatch)
                ));
            }
        }
    }

    #[test]
    fn shifted_transposed_vandermonde_recovers_coefficients() {
        let field = Zp::new(2_147_483_659);
        for len in 1..=12 {
            let points = (0..len)
                .map(|index| field.to_element(index as u32 + 2))
                .collect::<Vec<_>>();
            let expected = (0..len)
                .map(|index| field.to_element(if index % 4 == 0 { 0 } else { index as u32 + 11 }))
                .collect::<Vec<_>>();
            let rhs = (0..len)
                .map(|power| {
                    points.iter().zip(&expected).fold(
                        field.zero(),
                        |mut value, (point, coefficient)| {
                            arith!(field, value += coefficient * &(point ^ (power as u64 + 1)));
                            value
                        },
                    )
                })
                .collect::<Vec<_>>();

            assert_eq!(
                VandermondeMatrix::new(&field, &points)
                    .unwrap()
                    .solve_shifted_transposed(&rhs)
                    .unwrap(),
                expected
            );
        }
    }

    #[test]
    fn geometric_vandermonde_recovers_full_orbits_and_shifted_nodes() {
        for prime in [101, 2_147_483_659] {
            let field = Zp::new(prime);
            for len in [32, 64, 100, 192]
                .into_iter()
                .filter(|&len| len < prime as usize)
            {
                for offset in [1, 7] {
                    let points = (0..len)
                        .map(|index| arith!(field, field.to_element(offset) * &2 ^ (index as u64)))
                        .collect::<Vec<_>>();
                    let (master, denominators) =
                        geometric_vandermonde_factors(&field, &points).unwrap();
                    assert_eq!(master.len(), len + 1);
                    assert!(field.is_one(&master[len]));
                    for (index, point) in points.iter().enumerate() {
                        let value = master
                            .iter()
                            .rev()
                            .fold(field.zero(), |value, coefficient| {
                                arith!(field, &(&value * point) + coefficient)
                            });
                        assert!(field.is_zero(&value));
                        let mut denominator = point.clone();
                        for (other_index, other) in points.iter().enumerate() {
                            if index != other_index {
                                field.mul_assign(&mut denominator, &field.sub(point, other));
                            }
                        }
                        assert_eq!(denominators[index], denominator);
                    }
                    let expected = (0..len)
                        .map(|index| {
                            field.to_element(if index % 4 == 0 { 0 } else { index as u32 + 11 })
                        })
                        .collect::<Vec<_>>();
                    let rhs = (1..=len)
                        .map(|power| {
                            points.iter().zip(&expected).fold(
                                field.zero(),
                                |mut value, (point, coefficient)| {
                                    arith!(field, value += coefficient * &(point ^ (power as u64)));
                                    value
                                },
                            )
                        })
                        .collect::<Vec<_>>();
                    let numerators =
                        geometric_vandermonde_numerators(&field, &points, &rhs, &master).unwrap();
                    assert_eq!(
                        numerators,
                        expected
                            .iter()
                            .zip(&denominators)
                            .map(|(coefficient, denominator)| field.mul(coefficient, denominator))
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(
                        VandermondeMatrix::new(&field, &points)
                            .unwrap()
                            .solve_shifted_transposed(&rhs)
                            .unwrap(),
                        expected
                    );
                }
            }
            // A nongeometric row and repeated nodes retain the general path.
            let points = (1..=32)
                .map(|index| field.to_element(index))
                .collect::<Vec<_>>();
            assert!(geometric_vandermonde_factors(&field, &points).is_none());
            assert!(geometric_vandermonde_factors(&field, &vec![field.one(); 32]).is_none());
            assert!(geometric_vandermonde_factors(&field, &vec![field.zero(); 32]).is_none());
        }
    }

    #[test]
    fn geometric_vandermonde_convolution_recovers_word64_coefficients() {
        let prime = 18_346_744_073_709_552_031u64;
        let field = Zp64::new(prime);
        let len = 128;
        let points = (0..len)
            .map(|index| arith!(field, 7 * &29 ^ (index as u64)))
            .collect::<Vec<_>>();
        let (master, denominators) = geometric_vandermonde_factors(&field, &points).unwrap();
        for zero_rhs in [false, true] {
            let expected = (0..len)
                .map(|index| {
                    field.to_element(if zero_rhs || index % 5 == 0 {
                        0
                    } else {
                        prime - index as u64 - 1
                    })
                })
                .collect::<Vec<_>>();
            let rhs = (1..=len)
                .map(|power| {
                    points.iter().zip(&expected).fold(
                        field.zero(),
                        |mut value, (point, coefficient)| {
                            arith!(field, value += coefficient * &(point ^ (power as u64)));
                            value
                        },
                    )
                })
                .collect::<Vec<_>>();
            let numerators =
                geometric_vandermonde_numerators(&field, &points, &rhs, &master).unwrap();
            assert_eq!(
                numerators,
                expected
                    .iter()
                    .zip(&denominators)
                    .map(|(coefficient, denominator)| field.mul(coefficient, denominator))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                VandermondeMatrix::new(&field, &points)
                    .unwrap()
                    .solve_shifted_transposed(&rhs)
                    .unwrap(),
                expected
            );
        }
    }

    #[test]
    fn accessors_expose_master_polynomial_and_weights() {
        let field = Zp64::new(10_007);
        for has_zero in [false, true] {
            let nodes = if has_zero {
                [0, 3, 7, 29].map(|x| field.to_element(x))
            } else {
                [3, 7, 11, 29].map(|x| field.to_element(x))
            };
            let vm = VandermondeMatrix::new(&field, &nodes).unwrap();
            assert_eq!(vm.len(), 4);
            assert!(!vm.is_empty());
            assert_eq!(vm.nodes(), &nodes);
            assert_eq!(vm.is_shifted(), !has_zero);
            assert_eq!(vm.master_polynomial().len(), 5);
            assert_eq!(vm.weights().len(), 4);
            assert!(field.is_one(&vm.master_polynomial()[4]));

            let master = vm.master_polynomial();
            let deriv: Vec<_> = (1..master.len())
                .map(|k| field.mul(&master[k], &field.to_element(k as u64)))
                .collect();
            let ordinary = vm.ordinary_weights();
            for (i, x) in nodes.iter().enumerate() {
                assert!(field.is_zero(&horner_eval(&field, master, x)));
                let m_prime = horner_eval(&field, &deriv, x);
                assert!(field.is_one(&field.mul(&m_prime, &ordinary[i])));
                if vm.is_shifted() {
                    let denom = field.mul(x, &m_prime);
                    assert!(field.is_one(&field.mul(&denom, &vm.weights()[i])));
                } else {
                    assert_eq!(vm.weights()[i], ordinary[i]);
                }
            }
        }
    }

    #[test]
    fn solve_many_and_transposed_many_match_single_and_dense() {
        use crate::tensors::matrix::Matrix;
        use rand::{Rng, SeedableRng, rngs::StdRng};

        let field = Zp64::new(2_147_483_647);
        let mut rng = StdRng::seed_from_u64(0x5EED_1234);

        for &u in &[0usize, 1, 2, 5, 17, 40, 65] {
            for &include_zero in &[false, true] {
                if u == 0 && include_zero {
                    continue;
                }
                let nodes: Vec<_> = (0..u)
                    .map(|i| {
                        if include_zero && i == 0 {
                            field.zero()
                        } else {
                            field.to_element((i as u64 + 3) * 19 + 1)
                        }
                    })
                    .collect();
                let vm = VandermondeMatrix::new(&field, &nodes).unwrap();

                for &ncols in &[0usize, 1, 5, 64, 70] {
                    let true_polys: Vec<Vec<_>> = (0..ncols)
                        .map(|_| {
                            (0..u)
                                .map(|_| field.to_element(rng.random_range(0..field.get_prime())))
                                .collect()
                        })
                        .collect();
                    let rhs_owned: Vec<Vec<_>> = true_polys
                        .iter()
                        .map(|poly| nodes.iter().map(|x| horner_eval(&field, poly, x)).collect())
                        .collect();
                    let rhs_refs: Vec<&[_]> = rhs_owned.iter().map(Vec::as_slice).collect();

                    let solved = vm.solve_many(&rhs_refs).unwrap();
                    assert_eq!(solved, true_polys);

                    if ncols > 0 && u <= 17 {
                        assert_eq!(vm.solve(rhs_refs[0]).unwrap(), true_polys[0]);
                        if u > 0 {
                            let dense = Matrix::from_nested_vec(
                                nodes
                                    .iter()
                                    .map(|x| (0..u).map(|k| field.pow(x, k as u64)).collect())
                                    .collect(),
                                field.clone(),
                            )
                            .unwrap();
                            let b = Matrix::new_vec(rhs_owned[0].clone(), field.clone());
                            assert_eq!(dense.solve(&b).unwrap().into_vec(), true_polys[0]);
                        }
                    }

                    // Transposed multi-RHS parity.
                    let rhs_t_owned: Vec<Vec<_>> = true_polys
                        .iter()
                        .map(|c| {
                            (0..u)
                                .map(|k| {
                                    let mut sum = field.zero();
                                    for (i, ci) in c.iter().enumerate() {
                                        field.add_mul_assign(
                                            &mut sum,
                                            ci,
                                            &field.pow(&nodes[i], k as u64),
                                        );
                                    }
                                    sum
                                })
                                .collect()
                        })
                        .collect();
                    let rhs_t_refs: Vec<&[_]> = rhs_t_owned.iter().map(Vec::as_slice).collect();
                    assert_eq!(vm.solve_transposed_many(&rhs_t_refs).unwrap(), true_polys);
                }
            }
        }
    }

    #[test]
    fn solve_many_checked_verifies_and_reports_exact_mismatch() {
        use crate::domains::rational::{Q, Rational};
        use rand::{Rng, SeedableRng, rngs::StdRng};

        // 1. Over Q with exact extra rows.
        let q_nodes: Vec<Rational> = [(-2, 1), (0, 1), (1, 3), (5, 2)]
            .into_iter()
            .map(Rational::from)
            .collect();
        let vm_q = VandermondeMatrix::new(&Q, &q_nodes).unwrap();
        let p0: Vec<Rational> = [(1, 2), (-3, 4), (5, 1), (2, 7)]
            .into_iter()
            .map(Rational::from)
            .collect();
        let p1: Vec<Rational> = [(0, 1), (7, 3), (-1, 5), (11, 2)]
            .into_iter()
            .map(Rational::from)
            .collect();
        let y0: Vec<_> = q_nodes.iter().map(|x| horner_eval(&Q, &p0, x)).collect();
        let y1: Vec<_> = q_nodes.iter().map(|x| horner_eval(&Q, &p1, x)).collect();
        let extra_q: Vec<Rational> = [(7, 1), (-4, 3)].into_iter().map(Rational::from).collect();
        let e0: Vec<_> = extra_q.iter().map(|x| horner_eval(&Q, &p0, x)).collect();
        let e1: Vec<_> = extra_q.iter().map(|x| horner_eval(&Q, &p1, x)).collect();
        assert_eq!(
            vm_q.solve_many_checked(&[&y0, &y1], &extra_q, &[&e0, &e1])
                .unwrap(),
            vec![p0, p1]
        );

        // 2. Over Zp64: exact check passes, corrupted extra row fails loudly with exact (row, col).
        let field = Zp64::new(1_000_000_007);
        let mut rng = StdRng::seed_from_u64(0xC0FFEE);
        let u = 20;
        let ncols = 15;
        let n_extra = 4;
        let nodes: Vec<_> = (0..u).map(|i| field.to_element(i as u64 + 10)).collect();
        let extra_nodes: Vec<_> = (0..n_extra)
            .map(|i| field.to_element(1000 + i as u64))
            .collect();
        let vm = VandermondeMatrix::new(&field, &nodes).unwrap();

        let true_polys: Vec<Vec<_>> = (0..ncols)
            .map(|_| {
                (0..u)
                    .map(|_| field.to_element(rng.random_range(0..field.get_prime())))
                    .collect()
            })
            .collect();
        let rhs_owned: Vec<Vec<_>> = true_polys
            .iter()
            .map(|p| nodes.iter().map(|x| horner_eval(&field, p, x)).collect())
            .collect();
        let rhs_refs: Vec<&[_]> = rhs_owned.iter().map(Vec::as_slice).collect();
        let mut extra_owned: Vec<Vec<_>> = true_polys
            .iter()
            .map(|p| {
                extra_nodes
                    .iter()
                    .map(|x| horner_eval(&field, p, x))
                    .collect()
            })
            .collect();
        let extra_refs: Vec<&[_]> = extra_owned.iter().map(Vec::as_slice).collect();
        assert_eq!(
            vm.solve_many_checked(&rhs_refs, &extra_nodes, &extra_refs)
                .unwrap(),
            true_polys
        );

        let orig = extra_owned[11][2];
        let corrupted = field.add(&orig, &field.one());
        extra_owned[11][2] = corrupted;
        let bad_refs: Vec<&[_]> = extra_owned.iter().map(Vec::as_slice).collect();
        match vm.solve_many_checked(&rhs_refs, &extra_nodes, &bad_refs) {
            Err(VandermondeCheckError::InconsistentExtraRow {
                row,
                col,
                evaluated,
                expected,
            }) => {
                assert_eq!(row, 2);
                assert_eq!(col, 11);
                assert_eq!(evaluated, orig);
                assert_eq!(expected, corrupted);
            }
            other => panic!("expected InconsistentExtraRow at (2, 11), got {other:?}"),
        }

        // Shape mismatch checks.
        assert!(matches!(
            vm.solve_many(&[&rhs_owned[0][..u - 1]]),
            Err(MatrixError::ShapeMismatch)
        ));
        assert!(matches!(
            vm.solve_many_checked(&rhs_refs, &extra_nodes, &bad_refs[..ncols - 1]),
            Err(VandermondeCheckError::Matrix(MatrixError::ShapeMismatch))
        ));
    }
}
