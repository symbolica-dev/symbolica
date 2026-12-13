//! Vandermonde systems over a field.

use std::borrow::Cow;

use super::{Matrix, MatrixError};
use crate::{arith, domains::Field, kernels::DensePolynomialMulRequest};

/// A Vandermonde matrix `V[i,j] = nodes[i]^j` with zero-based indices.
///
/// Prepare the system once to solve for multiple right-hand sides. The
/// solver stores the master polynomial and interpolation weights in O(n)
/// space. Construction and each solve take at most O(n²) field operations.
/// For geometric nodes over finite fields, both orientations can use two
/// polynomial multiplications per column when the field provides a fast kernel.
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
/// assert_eq!(v.transpose().solve(&[6.into(), 11.into(), 23.into()]).unwrap(), [2, 3, 1]);
/// assert_eq!(v.transpose().shifted().solve(&[11.into(), 23.into(), 53.into()]).unwrap(), [2, 3, 1]);
/// ```
#[derive(Debug)]
pub struct VandermondeMatrix<'a, F: Field> {
    field: &'a F,
    nodes: Cow<'a, [F::Element]>,
    master: Vec<F::Element>,
    // When possible, include the shift in the denominator before batch
    // inversion. Multiplication by x_i then recovers the ordinary weight.
    weights: Vec<F::Element>,
    weights_include_shift: bool,
    // Eligible for geometric algorithms (finite field, at least MIN_GEOMETRIC_NODES).
    geometric: bool,
}

/// A borrowed view of a transposed Vandermonde system, obtained with
/// [`VandermondeMatrix::transpose`]. Its columns correspond to the nodes.
/// Row `k` uses power `k` by default and `k + 1` after [`Self::shifted`].
#[derive(Debug)]
pub struct TransposedVandermondeMatrix<'a, F: Field, const SHIFTED: bool = false>(
    &'a VandermondeMatrix<'a, F>,
);

impl<'a, F: Field> TransposedVandermondeMatrix<'a, F> {
    /// Return a view starting at power one, reusing the same prepared system.
    /// Solving or checking this system returns [`MatrixError::Singular`] if any node is zero.
    pub fn shifted(&self) -> TransposedVandermondeMatrix<'a, F, true> {
        TransposedVandermondeMatrix(self.0)
    }
}

impl<F: Field, const SHIFTED: bool> TransposedVandermondeMatrix<'_, F, SHIFTED> {
    fn system(&self) -> Result<&VandermondeMatrix<'_, F>, MatrixError<F>> {
        if SHIFTED && !self.0.weights_include_shift {
            return Err(MatrixError::Singular);
        }
        Ok(self.0)
    }

    /// Solve `rhs[k] = sum_i c[i] * nodes[i]^(k+s)`, where `s` is zero
    /// for the ordinary transpose and one for the shifted view.
    /// Returns [`MatrixError::ShapeMismatch`] for a wrong-length right-hand side.
    pub fn solve(&self, rhs: &[F::Element]) -> Result<Vec<F::Element>, MatrixError<F>> {
        self.system()?.solve_column::<true, SHIFTED>(rhs)
    }

    /// Solve for each column of `rhs`. The first row gives the moments of
    /// order zero or, for the shifted view, order one. Result rows correspond
    /// to the nodes.
    pub fn solve_many(&self, rhs: &Matrix<F>) -> Result<Matrix<F>, MatrixError<F>> {
        self.system()?.batch::<true, SHIFTED>(rhs)
    }

    /// Check consecutive extra moments against one coefficient per node.
    /// The first extra moment has order `n`, or `n + 1` for a shifted view.
    /// Returns `false` on the first mismatch. Uses exact equality.
    ///
    /// ```
    /// use numerica::{domains::rational::Q, tensors::matrix::VandermondeMatrix};
    /// let nodes = [2.into(), 3.into()];
    /// let v = VandermondeMatrix::new(&Q, &nodes).unwrap();
    /// let t = v.transpose();
    /// // 2^k + 2 * 3^k at k = 0, 1, 2, 3.
    /// let samples = [3.into(), 8.into(), 22.into(), 62.into()];
    /// let (rhs, extra) = samples.split_at(v.len());
    /// let coefficients = t.solve(rhs).unwrap();
    /// assert!(t.check(&coefficients, extra).unwrap());
    /// ```
    pub fn check(
        &self,
        coefficients: &[F::Element],
        extra: &[F::Element],
    ) -> Result<bool, MatrixError<F>> {
        let v = self.system()?;
        if coefficients.len() != v.len() {
            return Err(MatrixError::ShapeMismatch);
        }
        if extra.is_empty() {
            return Ok(true);
        }
        let mut terms: Vec<_> = coefficients
            .iter()
            .zip(self.first_powers())
            .map(|(c, power)| v.field.mul(c, &power))
            .collect();
        Ok(self.check_terms(&mut terms, extra.iter()))
    }

    /// Check each column independently as in [`Self::check`]. Rows of `extra`
    /// are consecutive moments starting at order `n` (shifted: `n + 1`).
    /// Returns one validity flag per column, in input order.
    pub fn check_many(
        &self,
        coefficients: &Matrix<F>,
        extra: &Matrix<F>,
    ) -> Result<Vec<bool>, MatrixError<F>> {
        let v = self.system()?;
        v.validate_check(coefficients, extra)?;
        if extra.data.is_empty() {
            return Ok(vec![true; coefficients.ncols()]);
        }
        // Share the initial powers and reuse one column of scratch space.
        let powers: Vec<_> = self.first_powers().collect();
        let mut terms = Vec::with_capacity(v.len());
        Ok((0..coefficients.ncols())
            .map(|col| {
                terms.clear();
                terms.extend(
                    coefficients
                        .row_iter()
                        .zip(&powers)
                        .map(|(row, power)| v.field.mul(&row[col], power)),
                );
                self.check_terms(&mut terms, extra.row_iter().map(|row| &row[col]))
            })
            .collect())
    }

    fn first_powers(&self) -> impl Iterator<Item = F::Element> {
        let power = self.0.len() as u64 + u64::from(SHIFTED);
        self.0
            .nodes()
            .iter()
            .map(move |x| self.0.field.pow(x, power))
    }

    // Advance each term by one multiplication per subsequent moment.
    fn check_terms<'b>(
        &self,
        terms: &mut [F::Element],
        extra: impl Iterator<Item = &'b F::Element>,
    ) -> bool
    where
        F::Element: 'b,
    {
        let f = self.0.field;
        for (row, expected) in extra.enumerate() {
            if row != 0 {
                for (term, x) in terms.iter_mut().zip(self.0.nodes()) {
                    f.mul_assign(term, x);
                }
            }
            let mut evaluated = f.zero();
            for term in terms.iter() {
                f.add_assign(&mut evaluated, term);
            }
            if evaluated != *expected {
                return false;
            }
        }
        true
    }
}

impl<'a, F: Field> VandermondeMatrix<'a, F> {
    /// Prepare a system on distinct nodes. Repeated nodes give
    /// [`MatrixError::Singular`]. An empty system is allowed.
    pub fn new(field: &'a F, nodes: &'a [F::Element]) -> Result<Self, MatrixError<F>> {
        let weights_include_shift = !nodes.iter().any(|x| field.is_zero(x));
        let geometric = is_geometric(field, nodes);
        let (master, mut weights) = if geometric {
            geometric_vandermonde_factors(field, nodes).ok_or(MatrixError::Singular)?
        } else {
            vandermonde_factors(field, nodes, weights_include_shift)
        };
        if field.size().is_some() {
            batch_invert(field, &mut weights).ok_or(MatrixError::Singular)?;
        } else {
            // The product of all denominators can be huge over fields like Q.
            for w in &mut weights {
                *w = field.try_inv(w).ok_or(MatrixError::Singular)?;
            }
        }
        Ok(Self {
            field,
            nodes: Cow::Borrowed(nodes),
            master,
            weights,
            weights_include_shift,
            geometric,
        })
    }

    /// Number of nodes, also the number of rows and columns.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether this system has no nodes.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The field over which the system is defined.
    pub fn field(&self) -> &'a F {
        self.field
    }

    /// Evaluation nodes in row order.
    pub fn nodes(&self) -> &[F::Element] {
        &self.nodes
    }

    /// Coefficients of `M(T) = product_i (T - x_i)` in ascending degree.
    pub fn master_polynomial(&self) -> &[F::Element] {
        &self.master
    }

    /// Ordinary barycentric weights `1 / M'(x_i)` in row order.
    pub fn ordinary_weights(&self) -> impl ExactSizeIterator<Item = F::Element> + '_ {
        (0..self.len()).map(|i| self.weight::<false>(i))
    }

    fn weight<const SHIFTED: bool>(&self, i: usize) -> F::Element {
        if self.weights_include_shift && !SHIFTED {
            self.field.mul(&self.weights[i], &self.nodes[i])
        } else {
            self.weights[i].clone()
        }
    }

    /// Append a node and extend the system by one row and one power in O(n)
    /// field operations. The first insertion copies the borrowed nodes.
    /// A repeated node returns [`MatrixError::Singular`] without changing the system.
    ///
    /// ```
    /// use numerica::{domains::rational::Q, tensors::matrix::VandermondeMatrix};
    /// let mut v = VandermondeMatrix::new(&Q, &[]).unwrap();
    /// v.push(1.into()).unwrap();
    /// v.push(2.into()).unwrap();
    /// assert_eq!(v.solve(&[5.into(), 8.into()]).unwrap(), [2, 3]);
    /// ```
    pub fn push(&mut self, node: F::Element) -> Result<(), MatrixError<F>> {
        let f = self.field;
        if f.is_zero(&node) {
            // For T M(T) the old shifted weights already equal the new
            // ordinary weights. M(0) vanishes exactly for a repeated zero.
            let weight = f.try_inv(&self.master[0]).ok_or(MatrixError::Singular)?;
            self.weights.push(weight);
            self.master.insert(0, f.zero());
            self.weights_include_shift = false;
        } else {
            // M_new'(x_i) = (x_i - node) M'(x_i). The inverse product of
            // these differences gives the new weight up to sign. Include
            // the shift in that product before its single inversion.
            let mut factors = Vec::with_capacity(self.len() + 1);
            factors.extend(self.nodes.iter().map(|x| f.sub(x, &node)));
            if self.weights_include_shift {
                factors.push(node.clone());
            }
            let mut weight = if f.size().is_some() {
                batch_invert(f, &mut factors).ok_or(MatrixError::Singular)?
            } else {
                let mut product = f.one();
                for factor in &mut factors {
                    *factor = f.try_inv(factor).ok_or(MatrixError::Singular)?;
                    f.mul_assign(&mut product, &*factor);
                }
                product
            };
            if self.len() % 2 == 1 {
                weight = f.neg(&weight);
            }
            // All inversions succeeded, so we can commit the update.
            for (w, inverse) in self.weights.iter_mut().zip(factors) {
                f.mul_assign(w, &inverse);
            }
            self.weights.push(weight);
            multiply_linear(f, &mut self.master, &node);
        }
        self.nodes.to_mut().push(node);
        // Check the whole prefix once, when it first becomes eligible.
        // A broken progression cannot be repaired by appending more nodes.
        let n = self.len();
        if n == MIN_GEOMETRIC_NODES {
            self.geometric = is_geometric(f, &self.nodes);
        } else if self.geometric {
            self.geometric = f.mul(&self.nodes[n - 2], &self.nodes[1])
                == f.mul(&self.nodes[n - 1], &self.nodes[0]);
        }
        Ok(())
    }

    /// Remove and return the node at `index`, preserving the order of the
    /// other nodes. Returns `None` without modifying the system if out of bounds.
    /// Takes O(n) field operations and no inversions. The first mutation
    /// copies the nodes if they are borrowed.
    pub fn remove(&mut self, index: usize) -> Option<F::Element> {
        if index >= self.len() {
            return None;
        }
        let f = self.field;
        let removed = self.nodes.to_mut().remove(index);
        self.weights.remove(index);
        self.master.remove(0);
        if f.is_zero(&removed) {
            // Undo multiplication by T. The old ordinary weights already
            // include the factor 1/x_i required by the shifted system.
            self.weights_include_shift = true;
        } else {
            // Synthetic division by T - removed, with zero remainder.
            for k in (1..self.master.len()).rev() {
                let (lower, upper) = self.master.split_at_mut(k);
                f.add_mul_assign(&mut lower[k - 1], &removed, &upper[0]);
            }
            // M_old'(x_i) = (x_i - removed) M_new'(x_i).
            for (w, x) in self.weights.iter_mut().zip(self.nodes.iter()) {
                f.mul_assign(w, &f.sub(x, &removed));
            }
        }
        // Removing an outlier can restore a geometric progression.
        self.geometric = is_geometric(f, &self.nodes);
        Some(removed)
    }

    /// Solve `V c = rhs`. Returns the coefficients in ascending degree
    /// of the polynomial taking value `rhs[i]` at `nodes[i]`.
    /// Returns [`MatrixError::ShapeMismatch`] for a wrong-length right-hand side.
    pub fn solve(&self, rhs: &[F::Element]) -> Result<Vec<F::Element>, MatrixError<F>> {
        self.solve_column::<false, false>(rhs)
    }

    /// Borrow the transposed system. This reuses the nodes, weights and
    /// master polynomial without copying or recomputing them.
    pub fn transpose(&self) -> TransposedVandermondeMatrix<'_, F> {
        TransposedVandermondeMatrix(self)
    }

    /// Solve `V C = Y`. Each column of `rhs` has one value per node. Row
    /// `k` of the result contains the coefficients of degree `k`.
    /// The solve takes at most O(n² k) field operations for k columns.
    /// All batch solves require the same field and row count as the system.
    ///
    /// For polynomials with different degree bounds sampled at the same nodes,
    /// group columns by bound `d`. Solve on the first `d + 1` nodes and use
    /// [`Self::check_many`] on the remaining samples. Process groups in decreasing
    /// order of `d` to reuse the system by [removing](Self::remove) trailing nodes.
    ///
    /// ```
    /// use numerica::{domains::rational::Q, tensors::matrix::{Matrix, VandermondeMatrix}};
    /// let nodes = [1.into(), 2.into()];
    /// let v = VandermondeMatrix::new(&Q, &nodes).unwrap();
    /// let rhs = Matrix::from_nested_vec(vec![
    ///     vec![5.into(), 2.into()],
    ///     vec![8.into(), 1.into()],
    /// ], Q).unwrap();
    /// // Columns represent 2 + 3x and 3 - x.
    /// let coefficients = v.solve_many(&rhs).unwrap();
    /// let extra = Matrix::from_nested_vec(vec![vec![11.into(), 1.into()]], Q).unwrap();
    /// // Only the first polynomial agrees at x = 3.
    /// assert_eq!(v.check_many(&coefficients, &[3.into()], &extra).unwrap(), [true, false]);
    /// assert_eq!(coefficients.into_vec(), [2, 3, 3, -1]);
    /// ```
    pub fn solve_many(&self, rhs: &Matrix<F>) -> Result<Matrix<F>, MatrixError<F>> {
        self.batch::<false, false>(rhs)
    }

    /// Check a polynomial in ascending degree order against additional
    /// evaluations. Expects one coefficient per node of this system and
    /// one target per extra node. Returns `false` on the first mismatch.
    /// Uses exact equality, so prefer exact fields.
    pub fn check(
        &self,
        coefficients: &[F::Element],
        extra_nodes: &[F::Element],
        extra: &[F::Element],
    ) -> Result<bool, MatrixError<F>> {
        if coefficients.len() != self.len() || extra_nodes.len() != extra.len() {
            return Err(MatrixError::ShapeMismatch);
        }
        Ok(extra_nodes.iter().zip(extra).all(|(x, target)| {
            let mut value = self.field.zero();
            for c in coefficients.iter().rev() {
                self.field.mul_assign(&mut value, x);
                self.field.add_assign(&mut value, c);
            }
            value == *target
        }))
    }

    /// Check each polynomial column independently as in [`Self::check`].
    /// Row `i` of `extra` gives the expected values at `extra_nodes[i]`.
    /// Returns one validity flag per column, in input order.
    pub fn check_many(
        &self,
        coefficients: &Matrix<F>,
        extra_nodes: &[F::Element],
        extra: &Matrix<F>,
    ) -> Result<Vec<bool>, MatrixError<F>> {
        if extra.nrows() != extra_nodes.len() {
            return Err(MatrixError::ShapeMismatch);
        }
        self.validate_check(coefficients, extra)?;
        let mut valid = vec![true; coefficients.ncols()];
        if extra.data.is_empty() {
            return Ok(valid);
        }
        let mut values = vec![self.field.zero(); coefficients.ncols()];
        for (x, targets) in extra_nodes.iter().zip(extra.row_iter()) {
            // Horner evaluation across all columns, reading contiguous rows.
            let mut rows = coefficients.row_iter().rev();
            if let Some(leading) = rows.next() {
                values.clone_from_slice(leading);
            }
            for row in rows {
                for (v, c) in values.iter_mut().zip(row) {
                    self.field.mul_assign(v, x);
                    self.field.add_assign(v, c);
                }
            }
            for ((ok, value), target) in valid.iter_mut().zip(&values).zip(targets) {
                *ok &= value == target;
            }
        }
        Ok(valid)
    }

    fn validate_check(
        &self,
        coefficients: &Matrix<F>,
        extra: &Matrix<F>,
    ) -> Result<(), MatrixError<F>> {
        self.validate_batch(coefficients)?;
        if extra.ncols() != coefficients.ncols() {
            return Err(MatrixError::ShapeMismatch);
        }
        if extra.field() != self.field {
            return Err(MatrixError::FieldMismatch);
        }
        Ok(())
    }

    fn solve_column<const TRANSPOSED: bool, const SHIFTED: bool>(
        &self,
        rhs: &[F::Element],
    ) -> Result<Vec<F::Element>, MatrixError<F>> {
        if rhs.len() != self.len() {
            return Err(MatrixError::ShapeMismatch);
        }
        Ok(self.solve_rows::<TRANSPOSED, SHIFTED>(rhs, 1))
    }

    fn validate_batch(&self, rhs: &Matrix<F>) -> Result<(), MatrixError<F>> {
        if rhs.nrows() != self.len() {
            return Err(MatrixError::ShapeMismatch);
        }
        if rhs.field() != self.field {
            return Err(MatrixError::FieldMismatch);
        }
        Ok(())
    }

    fn batch<const TRANSPOSED: bool, const SHIFTED: bool>(
        &self,
        rhs: &Matrix<F>,
    ) -> Result<Matrix<F>, MatrixError<F>> {
        self.validate_batch(rhs)?;
        Ok(Matrix {
            data: self.solve_rows::<TRANSPOSED, SHIFTED>(&rhs.data, rhs.ncols()),
            nrows: rhs.nrows,
            ncols: rhs.ncols,
            field: self.field.clone(),
        })
    }

    // Let Q[k,i] be coefficient k of M(T)/(T-x_i) and W the diagonal
    // weight matrix. Interpolation computes Q (W Y), transposed solves
    // compute W (Qᵀ Y). All columns of a row are contiguous.
    fn solve_rows<const TRANSPOSED: bool, const SHIFTED: bool>(
        &self,
        rhs: &[F::Element],
        width: usize,
    ) -> Vec<F::Element> {
        if rhs.is_empty() {
            return Vec::new();
        }
        if let Some(transform) = self.geometric_transform::<SHIFTED>(width)
            && let Some(result) = transform.apply_columns::<TRANSPOSED>(rhs, width)
        {
            return result;
        }

        // A single transposed column can accumulate straight into the
        // output, keeping four independent Horner chains in registers.
        if TRANSPOSED && width == 1 {
            return self.direct_transposed_column::<SHIFTED>(rhs);
        }

        // A kernel may decline a product even partway through a batch.
        // Start with a clean output for the direct solve.
        let mut out = vec![self.field.zero(); rhs.len()];
        self.solve_blocks::<4, TRANSPOSED, SHIFTED>(0, rhs, width, &mut out);
        let tail = self.len() % 4;
        if tail != 0 {
            self.solve_blocks::<1, TRANSPOSED, SHIFTED>(self.len() - tail, rhs, width, &mut out);
        }
        out
    }

    fn direct_transposed_column<const SHIFTED: bool>(&self, rhs: &[F::Element]) -> Vec<F::Element> {
        let n = self.len();
        let mut sums = vec![rhs[n - 1].clone(); n];
        let (blocks, tail) = self.nodes.as_chunks::<4>();
        let (out, rest) = sums.as_chunks_mut::<4>();
        for (xs, ys) in blocks.iter().zip(out) {
            self.dot_quotients(xs, rhs, ys);
        }
        for (x, y) in tail.iter().zip(rest) {
            self.dot_quotients(std::array::from_ref(x), rhs, std::array::from_mut(y));
        }
        for (i, v) in sums.iter_mut().enumerate() {
            self.field.mul_assign(v, &self.weight::<SHIFTED>(i));
        }
        sums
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

    fn solve_blocks<const N: usize, const TRANSPOSED: bool, const SHIFTED: bool>(
        &self,
        start: usize,
        rhs: &[F::Element],
        width: usize,
        out: &mut [F::Element],
    ) {
        if self.len() - start < N {
            return;
        }
        let mut work = std::array::from_fn(|_| self.field.zero());
        // Keep a single column on the stack with a compile-time known width.
        if width == 1 {
            self.direct::<N, TRANSPOSED, SHIFTED>(start, rhs, out, std::slice::from_mut(&mut work));
        } else {
            self.direct::<N, TRANSPOSED, SHIFTED>(start, rhs, out, &mut vec![work; width]);
        }
    }

    // Run N independent synthetic divisions together. Consume each quotient
    // coefficient across all columns as soon as it is available.
    #[inline(always)]
    fn direct<const N: usize, const TRANSPOSED: bool, const SHIFTED: bool>(
        &self,
        start: usize,
        rhs: &[F::Element],
        out: &mut [F::Element],
        work: &mut [[F::Element; N]],
    ) {
        let f = self.field;
        let width = work.len();
        let (blocks, _) = self.nodes[start..].as_chunks::<N>();
        let last = (self.len() - 1) * width;
        for (block, nodes) in blocks.iter().enumerate() {
            let i = start + block * N;
            // Account for the leading one of every quotient while seeding work.
            if TRANSPOSED {
                for (s, y) in work.iter_mut().zip(&rhs[last..]) {
                    s.fill(y.clone());
                }
            } else {
                for j in 0..N {
                    let weight = self.weight::<SHIFTED>(i + j);
                    let row = &rhs[(i + j) * width..(i + j + 1) * width];
                    for ((s, y), c) in work.iter_mut().zip(row).zip(&mut out[last..]) {
                        s[j] = f.mul(&weight, y);
                        f.add_assign(c, &s[j]);
                    }
                }
            }
            let mut q: [_; N] = std::array::from_fn(|_| f.one());
            for (k, m) in self.master[1..self.len()].iter().enumerate().rev() {
                for j in 0..N {
                    f.mul_assign(&mut q[j], &nodes[j]);
                    f.add_assign(&mut q[j], m);
                }
                let range = k * width..(k + 1) * width;
                if TRANSPOSED {
                    for (value, s) in rhs[range].iter().zip(work.iter_mut()) {
                        for j in 0..N {
                            f.add_mul_assign(&mut s[j], &q[j], value);
                        }
                    }
                } else {
                    for (value, s) in out[range].iter_mut().zip(work.iter()) {
                        for j in 0..N {
                            f.add_mul_assign(value, &q[j], &s[j]);
                        }
                    }
                }
            }
            if TRANSPOSED {
                for j in 0..N {
                    let weight = self.weight::<SHIFTED>(i + j);
                    let row = &mut out[(i + j) * width..(i + j + 1) * width];
                    for (value, s) in row.iter_mut().zip(work.iter()) {
                        *value = f.mul(&s[j], &weight);
                    }
                }
            }
        }
    }

    fn geometric_transform<const SHIFTED: bool>(
        &self,
        columns: usize,
    ) -> Option<GeometricTransform<'_, F>> {
        if !self.geometric
            || !self
                .field
                .kernels()
                .polynomial()?
                .prefer_geometric_vandermonde(self.len(), columns)
        {
            return None;
        }
        let mut transform = GeometricTransform::new(self.field, &self.nodes, &self.master)?;
        // Fuse the weights into the node scaling once for all columns.
        for (i, factor) in transform.node_scale.iter_mut().enumerate() {
            self.field.mul_assign(factor, &self.weight::<SHIFTED>(i));
        }
        Some(transform)
    }
}

// Multiply a monic polynomial by T - x, in place.
fn multiply_linear<F: Field>(f: &F, master: &mut Vec<F::Element>, x: &F::Element) {
    let neg = f.neg(x);
    for j in (1..master.len()).rev() {
        let (lower, upper) = master.split_at_mut(j);
        f.mul_assign(&mut upper[0], &neg);
        f.add_assign(&mut upper[0], &lower[j - 1]);
    }
    f.mul_assign(&mut master[0], &neg);
    master.push(f.one());
}

/// Compute M(T) = product_i (T - x_i) and M'(x_i), optionally scaled by x_i.
fn vandermonde_factors<F: Field>(
    field: &F,
    nodes: &[F::Element],
    include_shift: bool,
) -> (Vec<F::Element>, Vec<F::Element>) {
    let n = nodes.len();
    let mut master = Vec::with_capacity(n + 1);
    master.push(field.one());
    let mut weights = if include_shift {
        nodes.to_vec()
    } else {
        vec![field.one(); n]
    };
    for (i, x) in nodes.iter().enumerate() {
        multiply_linear(field, &mut master, x);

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

/// Invert a finite-field slice with one inversion, returning the inverse
/// of the original product as well.
fn batch_invert<F: Field>(field: &F, values: &mut [F::Element]) -> Option<F::Element> {
    let Some((first, tail)) = values.split_first_mut() else {
        return Some(field.one());
    };
    let mut prefix = Vec::with_capacity(tail.len());
    let mut product = first.clone();
    for v in tail.iter() {
        let next = field.mul(&product, v);
        prefix.push(product);
        product = next;
    }
    let inverse_product = field.try_inv(&product)?;
    let mut inverse = inverse_product.clone();
    for (v, p) in tail.iter_mut().zip(prefix).rev() {
        let next = field.mul(&inverse, v);
        *v = field.mul(&inverse, &p);
        inverse = next;
    }
    *first = inverse;
    Some(inverse_product)
}

const MIN_GEOMETRIC_NODES: usize = 32;

// Check the ratio without an additional inversion.
fn is_geometric<F: Field>(f: &F, x: &[F::Element]) -> bool {
    x.len() >= MIN_GEOMETRIC_NODES
        && f.size().is_some()
        && !f.is_zero(&x[0])
        && !f.is_zero(&x[1])
        && x[1..]
            .windows(2)
            .all(|p| f.mul(&p[0], &x[1]) == f.mul(&p[1], &x[0]))
}

/// Build the master polynomial and shifted Vandermonde denominators for
/// geometric nodes x_i = a*r^i using q-factorials. The caller has checked
/// the progression. A vanishing factorial means a repeated node.
fn geometric_vandermonde_factors<F: Field>(
    ring: &F,
    x: &[F::Element],
) -> Option<(Vec<F::Element>, Vec<F::Element>)> {
    let len = x.len();
    let ratio = ring.div(&x[1], &x[0]);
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

// For H[j,k] = M[j+k+1] (zero past the degree) and W[i,i] = 1/M'(x_i),
// V^-1 = H V^T W and V^-T = W V H. H is symmetric. The caller applies
// W on the node side, which also accommodates the shifted weights.
struct GeometricTransform<'a, F: Field> {
    field: &'a F,
    indices: Vec<u32>,
    reversed_master: Vec<F::Element>,
    power_scale: Vec<F::Element>,
    chirp: Vec<F::Element>,
    node_scale: Vec<F::Element>,
}

impl<'a, F: Field> GeometricTransform<'a, F> {
    fn new(field: &'a F, nodes: &[F::Element], master: &[F::Element]) -> Option<Self> {
        let n = nodes.len();
        if n.checked_mul(3)?.checked_sub(2)? > 1 << 20 {
            return None;
        }
        let ratio = field.div(&nodes[1], &nodes[0]);
        let inverse_ratio = field.inv(&ratio);
        // For x_i = a r^i, use i*k = C(i+k,2)-C(i,2)-C(k,2).
        // Precompute a^k r^-C(k,2), r^C(i+k,2) and r^-C(i,2).
        let mut power_scale = Vec::with_capacity(n);
        let mut node_scale = Vec::with_capacity(n);
        let mut chirp = Vec::with_capacity(2 * n - 1);
        let mut a = field.one();
        let mut value = field.one();
        let mut step = field.one();
        for _ in 0..n {
            power_scale.push(field.mul(&a, &value));
            node_scale.push(value.clone());
            field.mul_assign(&mut a, &nodes[0]);
            field.mul_assign(&mut value, &step);
            field.mul_assign(&mut step, &inverse_ratio);
        }
        let mut value = field.one();
        let mut step = field.one();
        for _ in 0..2 * n - 1 {
            chirp.push(value.clone());
            field.mul_assign(&mut value, &step);
            field.mul_assign(&mut step, &ratio);
        }
        Some(Self {
            field,
            indices: (0..(2 * n - 1) as u32).collect(),
            reversed_master: master[1..].iter().rev().cloned().collect(),
            power_scale,
            chirp,
            node_scale,
        })
    }

    // Replace the input by a window of the product. Kernels omit zeros.
    fn convolve(
        &self,
        values: &mut [F::Element],
        kernel: &[F::Element],
        start: usize,
    ) -> Option<()> {
        let n = values.len();
        let product =
            self.field
                .kernels()
                .polynomial()?
                .try_dense_mul(DensePolynomialMulRequest {
                    output_len: n + kernel.len() - 1,
                    left_coefficients: values,
                    left_indices: &self.indices[..n],
                    right_coefficients: kernel,
                    right_indices: &self.indices[..kernel.len()],
                })?;
        values.fill(self.field.zero());
        for (k, c) in product {
            let k = k as usize;
            if (start..start + n).contains(&k) {
                values[k - start] = c;
            }
        }
        Some(())
    }

    // H times a vector occurs in reverse order in the low half of the product.
    fn apply_master(&self, values: &mut [F::Element]) -> Option<()> {
        self.convolve(values, &self.reversed_master, 0)?;
        values.reverse();
        Some(())
    }

    fn apply<const TRANSPOSED: bool>(&self, values: &mut [F::Element]) -> Option<()> {
        let (before, after) = if TRANSPOSED {
            self.apply_master(values)?;
            (&self.power_scale, &self.node_scale)
        } else {
            (&self.node_scale, &self.power_scale)
        };
        // V and V^T share the symmetric chirp matrix. Transposition swaps
        // its two diagonal scalings. Only the middle n coefficients matter.
        for (v, factor) in values.iter_mut().zip(before) {
            self.field.mul_assign(v, factor);
        }
        values.reverse();
        self.convolve(values, &self.chirp, values.len() - 1)?;
        for (v, factor) in values.iter_mut().zip(after) {
            self.field.mul_assign(v, factor);
        }
        if !TRANSPOSED {
            self.apply_master(values)?;
        }
        Some(())
    }

    fn apply_columns<const TRANSPOSED: bool>(
        &self,
        rhs: &[F::Element],
        width: usize,
    ) -> Option<Vec<F::Element>> {
        if width == 1 {
            let mut column = rhs.to_vec();
            self.apply::<TRANSPOSED>(&mut column)?;
            return Some(column);
        }
        let mut out = vec![self.field.zero(); rhs.len()];
        let mut column = Vec::with_capacity(self.node_scale.len());
        for j in 0..width {
            column.extend(rhs.chunks_exact(width).map(|row| row[j].clone()));
            self.apply::<TRANSPOSED>(&mut column)?;
            for (row, v) in out.chunks_exact_mut(width).zip(column.drain(..)) {
                row[j] = v;
            }
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domains::{
        Ring, RingOps,
        finite_field::{FiniteFieldCore, Zp, Zp64},
    };

    #[test]
    fn check_consecutive_moments() {
        use crate::domains::rational::Q;
        let nodes = [2.into(), 3.into()];
        let v = VandermondeMatrix::new(&Q, &nodes).unwrap();
        // 2^k + 2 * 3^k. The last sample is wrong.
        let samples = [3.into(), 8.into(), 22.into(), 62.into(), 179.into()];
        let t = v.transpose();
        let shifted = t.shifted();
        let coefficients = t.solve(&samples[..2]).unwrap();
        assert_eq!(coefficients, shifted.solve(&samples[1..3]).unwrap());
        assert!(t.check(&coefficients, &samples[2..4]).unwrap());
        assert!(shifted.check(&coefficients, &samples[3..4]).unwrap());
        assert!(!t.check(&coefficients, &samples[2..]).unwrap());
        assert!(!shifted.check(&coefficients, &samples[3..]).unwrap());
        assert!(t.check(&coefficients, &[]).unwrap());
        assert!(matches!(
            t.check(&coefficients[..1], &[]),
            Err(MatrixError::ShapeMismatch)
        ));
        let empty = VandermondeMatrix::new(&Q, &[]).unwrap();
        assert!(empty.transpose().check(&[], &[Q.zero()]).unwrap());
        assert!(!empty.transpose().check(&[], &[Q.one()]).unwrap());
    }

    #[test]
    fn check_moment_columns_independently() {
        use crate::domains::rational::{Q, Rational};
        let nodes = [2.into(), 3.into()];
        let v = VandermondeMatrix::new(&Q, &nodes).unwrap();
        let t = v.transpose();
        let matrix = |data: [i64; 4]| {
            Matrix::from_linear(data.map(Rational::from).to_vec(), 2, 2, Q).unwrap()
        };
        // Columns are 2^k + 2 * 3^k and 3^k - 2^k.
        let coefficients = t.solve_many(&matrix([3, 0, 8, 1])).unwrap();
        let mut extra = matrix([22, 5, 62, 19]);
        assert_eq!(t.check_many(&coefficients, &extra).unwrap(), [true, true]);
        extra[(0, 1)] = Q.zero();
        assert_eq!(t.check_many(&coefficients, &extra).unwrap(), [true, false]);
        let shifted = t.shifted();
        assert_eq!(
            shifted
                .check_many(&coefficients, &matrix([62, 19, 179, 65]))
                .unwrap(),
            [false, true]
        );
        assert_eq!(
            t.check_many(&coefficients, &Matrix::new(0, 2, Q)).unwrap(),
            [true, true]
        );
        let empty = VandermondeMatrix::new(&Q, &[]).unwrap();
        assert_eq!(
            empty
                .transpose()
                .check_many(&Matrix::new(0, 2, Q), &matrix([0, 0, 0, 1]))
                .unwrap(),
            [true, false]
        );
    }

    #[test]
    fn removing_nodes_matches_rebuilding() {
        let f = Zp::new(101);
        let mut nodes: Vec<_> = (0..36).map(|i| f.pow(&f.to_element(2), i)).collect();
        nodes.insert(8, f.zero());
        let mut v = VandermondeMatrix::new(&f, &nodes).unwrap();
        assert!(v.remove(nodes.len()).is_none());
        assert!(matches!(
            v.transpose().shifted().check(&nodes, &[]),
            Err(MatrixError::Singular)
        ));
        let mut remaining = nodes.clone();
        // Delete the zero, break a progression, restore it by dropping a
        // prefix, and eventually delete the last remaining node.
        while !remaining.is_empty() {
            let index = match remaining.len() {
                37 => 8,
                36 => 1,
                35 => 0,
                n => n / 2,
            };
            assert_eq!(v.remove(index), Some(remaining.remove(index)));
            let fresh = VandermondeMatrix::new(&f, &remaining).unwrap();
            assert_eq!(v.nodes(), remaining);
            assert_eq!(v.weights, fresh.weights);
            assert_eq!(v.master_polynomial(), fresh.master_polynomial());
            assert_eq!(v.geometric, fresh.geometric);
            assert_eq!(v.weights_include_shift, fresh.weights_include_shift);
            assert_eq!(
                v.transpose().shifted().solve(&remaining).unwrap(),
                fresh.transpose().shifted().solve(&remaining).unwrap()
            );
        }
        assert!(v.remove(0).is_none());
        assert_eq!(v.master_polynomial(), &[f.one()]);
        for &x in &nodes {
            v.push(x).unwrap();
        }
        assert_eq!(v.remove(v.len() - 1), nodes.last().copied());
        let fresh = VandermondeMatrix::new(&f, &nodes[..nodes.len() - 1]).unwrap();
        assert_eq!(v.weights, fresh.weights);
        assert_eq!(v.master_polynomial(), fresh.master_polynomial());
        assert!(matches!(
            v.transpose().shifted().solve(v.nodes()),
            Err(MatrixError::Singular)
        ));
    }

    #[test]
    fn geometric_progression_rejects_a_second_orbit() {
        let f = Zp::new(101);
        let points: Vec<_> = (0..101).map(|i| f.pow(&f.to_element(2), i)).collect();
        assert!(is_geometric(&f, &points));
        assert!(VandermondeMatrix::new(&f, &points[..100]).is_ok());
        assert!(matches!(
            VandermondeMatrix::new(&f, &points),
            Err(MatrixError::Singular)
        ));
    }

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
            let transposed = system.transpose();
            let shifted = transposed.shifted();
            for rhs in [
                [2.into(), (-3).into(), 4.into()],
                [Q.zero(), Q.one(), Q.zero()],
            ] {
                let b = Matrix::new_vec(rhs.to_vec(), Q);
                assert_eq!(system.solve(&rhs).unwrap(), v.solve(&b).unwrap().into_vec());
                assert_eq!(
                    transposed.solve(&rhs).unwrap(),
                    v.transpose().solve(&b).unwrap().into_vec()
                );
                if zero {
                    assert!(matches!(shifted.solve(&rhs), Err(MatrixError::Singular)));
                } else {
                    assert_eq!(
                        shifted.solve(&rhs).unwrap(),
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
        assert!(empty.transpose().solve(&[]).unwrap().is_empty());
        assert!(empty.transpose().shifted().solve(&[]).unwrap().is_empty());
        for x in [f.zero(), f.one()] {
            assert!(matches!(
                VandermondeMatrix::new(&f, &[x, x]),
                Err(MatrixError::Singular)
            ));
            let nodes = [x];
            let one = VandermondeMatrix::new(&f, &nodes).unwrap();
            let rhs = [f.to_element(7)];
            assert_eq!(one.solve(&rhs).unwrap(), rhs);
            assert_eq!(one.transpose().solve(&rhs).unwrap(), rhs);
            assert!(matches!(one.solve(&[]), Err(MatrixError::ShapeMismatch)));
            assert!(matches!(
                one.transpose().solve(&[]),
                Err(MatrixError::ShapeMismatch)
            ));
            if !f.is_zero(&x) {
                assert!(matches!(
                    one.transpose().shifted().solve(&[]),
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
                    .transpose()
                    .shifted()
                    .solve(&rhs)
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
                        let mut denominator = *point;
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
                    let transform = GeometricTransform::new(&field, &points, &master).unwrap();
                    let mut numerators = rhs.clone();
                    transform.apply::<true>(&mut numerators).unwrap();
                    // Force ordinary convolution even for small full orbits.
                    let v = VandermondeMatrix::new(&field, &points).unwrap();
                    let mut values: Vec<_> = points
                        .iter()
                        .zip(v.ordinary_weights())
                        .map(|(x, w)| {
                            let y = expected
                                .iter()
                                .rev()
                                .fold(field.zero(), |y, c| arith!(field, &(&y * x) + c));
                            field.mul(&w, &y)
                        })
                        .collect();
                    transform.apply::<false>(&mut values).unwrap();
                    assert_eq!(values, expected);
                    assert_eq!(
                        numerators,
                        expected
                            .iter()
                            .zip(&denominators)
                            .map(|(coefficient, denominator)| field.mul(coefficient, denominator))
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(v.transpose().shifted().solve(&rhs).unwrap(), expected);
                }
            }
            // Only geometric rows enter the fast factorization.
            let points = (1..=32)
                .map(|index| field.to_element(index))
                .collect::<Vec<_>>();
            assert!(!is_geometric(&field, &points));
            assert!(matches!(
                VandermondeMatrix::new(&field, &[field.one(); 32]),
                Err(MatrixError::Singular)
            ));
            assert!(!is_geometric(&field, &[field.zero(); 32]));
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
            let mut numerators = rhs.clone();
            GeometricTransform::new(&field, &points, &master)
                .unwrap()
                .apply::<true>(&mut numerators)
                .unwrap();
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
                    .transpose()
                    .shifted()
                    .solve(&rhs)
                    .unwrap(),
                expected
            );
        }
    }

    fn check_prefixes<F: Field>(field: &F, nodes: &[F::Element]) {
        let mut v = VandermondeMatrix::new(field, &[]).unwrap();
        for (i, node) in nodes.iter().enumerate() {
            v.push(node.clone()).unwrap();
            assert!(matches!(v.push(node.clone()), Err(MatrixError::Singular)));
            let fresh = VandermondeMatrix::new(field, &nodes[..=i]).unwrap();
            assert_eq!(v.nodes(), fresh.nodes());
            assert_eq!(v.master_polynomial(), fresh.master_polynomial());
            assert_eq!(v.weights, fresh.weights);
            assert_eq!(v.geometric, fresh.geometric);
            assert_eq!(v.weights_include_shift, fresh.weights_include_shift);
            let rhs = &nodes[..=i];
            assert_eq!(v.solve(rhs).unwrap(), fresh.solve(rhs).unwrap());
            assert_eq!(
                v.transpose().solve(rhs).unwrap(),
                fresh.transpose().solve(rhs).unwrap()
            );
            for (x, w) in v.nodes().iter().zip(v.ordinary_weights()) {
                let mut product = w;
                for y in v.nodes().iter().filter(|y| *y != x) {
                    field.mul_assign(&mut product, &field.sub(x, y));
                }
                assert!(field.is_one(&product));
            }
        }
    }

    #[test]
    fn pushing_nodes_matches_rebuilding() {
        use crate::domains::rational::Q;
        let borrowed = [Q.one(), (2, 3).into()];
        let mut extended = VandermondeMatrix::new(&Q, &borrowed).unwrap();
        extended.push(Q.zero()).unwrap();
        assert_eq!(extended.nodes(), &[Q.one(), (2, 3).into(), Q.zero()]);
        assert_eq!(
            extended.master_polynomial(),
            &[Q.zero(), (2, 3).into(), (-5, 3).into(), Q.one()]
        );
        check_prefixes(&Q, &[(-2).into(), (3, 2).into(), Q.zero(), Q.one()]);
        let f = Zp::new(101);
        // Cross the threshold, extend the progression, then skip a power.
        // The next pair has ratio 2 again, but the prefix is still broken.
        let mut nodes: Vec<_> = (0..34)
            .chain(35..37)
            .map(|k| f.pow(&f.to_element(2), k))
            .collect();
        nodes.extend([f.zero(), f.to_element(100)]);
        check_prefixes(&f, &nodes);
        let mut v = VandermondeMatrix::new(&f, &[]).unwrap();
        assert!(v.is_empty());
        v.push(f.zero()).unwrap();
        assert_eq!(v.len(), 1);
        assert_eq!(v.field(), &f);
        assert_eq!(v.solve(&[f.one()]).unwrap(), [f.one()]);
        assert!(matches!(
            v.transpose().shifted().solve(&[f.one()]),
            Err(MatrixError::Singular)
        ));
    }

    fn check_batch<F: Field>(v: &VandermondeMatrix<F>, rhs: &Matrix<F>) {
        let ordinary = v.solve_many(rhs).unwrap();
        let transposed = v.transpose().solve_many(rhs).unwrap();
        let shifted = v.transpose().shifted().solve_many(rhs);
        for result in [&ordinary, &transposed] {
            assert_eq!(result.nrows(), rhs.nrows());
            assert_eq!(result.ncols(), rhs.ncols());
            assert_eq!(result.field(), rhs.field());
        }
        let shifted = if v.nodes().iter().any(|x| v.field().is_zero(x)) {
            assert!(matches!(shifted, Err(MatrixError::Singular)));
            None
        } else {
            Some(shifted.unwrap())
        };
        for j in 0..rhs.ncols() {
            let column = |m: &Matrix<F>| m.row_iter().map(|row| row[j].clone()).collect::<Vec<_>>();
            let b = column(rhs);
            assert_eq!(column(&ordinary), v.solve(&b).unwrap());
            assert_eq!(column(&transposed), v.transpose().solve(&b).unwrap());
            if let Some(result) = &shifted {
                assert_eq!(column(result), v.transpose().shifted().solve(&b).unwrap());
            }
        }
    }

    #[test]
    fn batches_match_individual_solves() {
        let f = Zp64::new(2_147_483_647);
        for n in [0, 1, 2, 3, 4, 5, 6, 7, 33, 64] {
            for nodes in [
                (0..n).map(|i| f.to_element(i)).collect::<Vec<_>>(),
                (0..n).map(|i| f.to_element(i + 1)).collect(),
                (0..n).map(|i| f.pow(&f.to_element(7), i)).collect(),
            ] {
                let v = VandermondeMatrix::new(&f, &nodes).unwrap();
                for width in [0, 1, 2, 70] {
                    let data = (0..n)
                        .flat_map(|i| {
                            let base = f.to_element(i + 3);
                            let f = &f;
                            (0..width).map(move |j| f.pow(&base, j))
                        })
                        .collect();
                    let rhs = Matrix::from_linear(data, n as u32, width as u32, f.clone()).unwrap();
                    check_batch(&v, &rhs);
                }
            }
        }
    }

    #[test]
    fn geometric_batch_matches_direct_solve() {
        let f = Zp64::new(2_305_843_009_213_693_951);
        let nodes: Vec<_> = (0..1001).map(|i| f.pow(&f.to_element(7), i)).collect();
        let mut v = VandermondeMatrix::new(&f, &nodes[..1000]).unwrap();
        v.push(nodes[1000]).unwrap();
        assert!(v.geometric);
        let mut rhs = Matrix::new(1001, 3, f.clone());
        for i in 0..1001 {
            rhs[(i, 0)] = f.to_element(i as u64 + 1);
            rhs[(i, 2)] = nodes[i as usize];
        }
        assert_eq!(
            v.geometric_transform::<true>(3).is_some(),
            cfg!(feature = "integer-gmp")
        );
        let ordinary = v.solve_many(&rhs).unwrap();
        let transposed = v.transpose().solve_many(&rhs).unwrap();
        let shifted = v.transpose().shifted().solve_many(&rhs).unwrap();
        let column: Vec<_> = rhs.row_iter().map(|row| row[0]).collect();
        let scalar = v.solve(&column).unwrap();
        v.geometric = false;
        assert_eq!(ordinary, v.solve_many(&rhs).unwrap());
        assert_eq!(transposed, v.transpose().solve_many(&rhs).unwrap());
        assert_eq!(shifted, v.transpose().shifted().solve_many(&rhs).unwrap());
        assert_eq!(scalar, v.solve(&column).unwrap());
    }

    #[test]
    fn batches_check_shapes_and_fields() {
        let f = Zp::new(17);
        let nodes = [f.one(), f.to_element(3)];
        let v = VandermondeMatrix::new(&f, &nodes).unwrap();
        let rhs = Matrix::identity(2, f.clone());
        let wrong_field = Matrix::new(2, 2, Zp::new(19));
        let wrong_rows = Matrix::new(1, 2, f.clone());
        let solve_all = |rhs: &Matrix<_>| {
            [
                v.solve_many(rhs),
                v.transpose().solve_many(rhs),
                v.transpose().shifted().solve_many(rhs),
            ]
        };
        for result in solve_all(&wrong_rows) {
            assert!(matches!(result, Err(MatrixError::ShapeMismatch)));
        }
        for result in solve_all(&wrong_field) {
            assert!(matches!(result, Err(MatrixError::FieldMismatch)));
        }
        let check_all = |coefficients: &Matrix<_>, extra: &Matrix<_>| {
            [
                v.check_many(coefficients, &nodes, extra),
                v.transpose().check_many(coefficients, extra),
                v.transpose().shifted().check_many(coefficients, extra),
            ]
        };
        for result in check_all(&rhs, &wrong_field)
            .into_iter()
            .chain(check_all(&wrong_field, &rhs))
        {
            assert!(matches!(result, Err(MatrixError::FieldMismatch)));
        }
        for result in check_all(&wrong_rows, &rhs)
            .into_iter()
            .chain(check_all(&rhs, &Matrix::new(2, 1, f.clone())))
        {
            assert!(matches!(result, Err(MatrixError::ShapeMismatch)));
        }
        assert!(matches!(
            v.check_many(&rhs, &nodes, &wrong_rows),
            Err(MatrixError::ShapeMismatch)
        ));
        assert!(matches!(
            v.check(&nodes, &nodes, &[]),
            Err(MatrixError::ShapeMismatch)
        ));
        assert!(matches!(
            v.check(&[], &[], &[]),
            Err(MatrixError::ShapeMismatch)
        ));
        let no_columns = Matrix::new(2, 0, f.clone());
        for result in check_all(&no_columns, &no_columns) {
            assert!(result.unwrap().is_empty());
        }
    }

    #[test]
    fn check_interpolated_columns_independently() {
        use crate::domains::rational::{Q, Rational};
        let nodes = [(-1).into(), 0.into(), 1.into(), 2.into()];
        let v = VandermondeMatrix::new(&Q, &nodes).unwrap();
        let matrix = |data: [i64; 8]| {
            Matrix::from_linear(data.map(Rational::from).to_vec(), 4, 2, Q).unwrap()
        };
        // 2 + x² and x³ - x.
        let rhs = matrix([3, 0, 2, 0, 3, 0, 6, 6]);
        let extra = [3.into(), (-2).into()];
        let mut targets =
            Matrix::from_linear(vec![11.into(), 24.into(), 6.into(), (-6).into()], 2, 2, Q)
                .unwrap();
        let result = v.solve_many(&rhs).unwrap();
        assert_eq!(result, matrix([2, 0, 0, -1, 1, 0, 0, 1]));
        let first: Vec<_> = result.row_iter().map(|row| row[0].clone()).collect();
        assert!(v.check(&first, &extra, &[11.into(), 6.into()]).unwrap());
        assert!(!v.check(&first, &extra, &[11.into(), 7.into()]).unwrap());
        assert_eq!(
            v.check_many(&result, &extra, &targets).unwrap(),
            [true, true]
        );
        targets[(0, 1)] = Q.zero();
        assert_eq!(
            v.check_many(&result, &extra, &targets).unwrap(),
            [true, false]
        );
        targets[(1, 0)] = Q.zero();
        assert_eq!(
            v.check_many(&result, &extra, &targets).unwrap(),
            [false, false]
        );
        let empty = Matrix::new(0, 2, Q);
        assert_eq!(v.check_many(&result, &[], &empty).unwrap(), [true, true]);
        let zero = VandermondeMatrix::new(&Q, &[]).unwrap();
        assert!(zero.check(&[], &extra, &[Q.zero(), Q.zero()]).unwrap());
        assert_eq!(
            zero.check_many(&empty, &extra, &Matrix::new(2, 2, Q))
                .unwrap(),
            [true, true]
        );
    }
}
