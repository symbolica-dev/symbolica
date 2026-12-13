//! Vandermonde systems over a field.

use std::{borrow::Cow, fmt::Display};

use super::{Matrix, MatrixError};
use crate::{
    arith,
    domains::{Field, Ring},
    kernels::DensePolynomialMulRequest,
};

/// Error returned by [`VandermondeMatrix::solve_many_checked`].
#[derive(Debug)]
pub enum VandermondeCheckError<F: Ring> {
    /// The supplied matrix has the wrong shape or coefficient field.
    Matrix(MatrixError<F>),
    /// An extra evaluation row disagreed with the polynomial interpolated from the square node block.
    InconsistentExtraRow {
        /// Zero-based index into `extra_nodes`.
        row: usize,
        /// Zero-based index of the first inconsistent column in that row.
        col: usize,
        /// Value of the interpolated polynomial evaluated at `extra_nodes[row]`.
        evaluated: F::Element,
        /// Supplied target value `extra[(row, col)]`.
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
    nodes: Cow<'a, [F::Element]>,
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
            shifted,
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
        self.weights.iter().zip(self.nodes.iter()).map(|(w, x)| {
            if self.shifted {
                self.field.mul(w, x)
            } else {
                w.clone()
            }
        })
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
            self.shifted = false;
        } else {
            // M_new'(x_i) = (x_i - node) M'(x_i). The inverse product of
            // these differences gives the new weight up to sign. Include
            // the shift in that product before its single inversion.
            let mut factors = Vec::with_capacity(self.len() + 1);
            factors.extend(self.nodes.iter().map(|x| f.sub(x, &node)));
            if self.shifted {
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
        self.geometric = self.shifted && is_geometric(f, &self.nodes);
        Ok(())
    }

    /// Solve `V c = rhs`. Returns the coefficients in ascending degree
    /// of the polynomial taking value `rhs[i]` at `nodes[i]`.
    /// Returns [`MatrixError::ShapeMismatch`] for a wrong-length right-hand side.
    pub fn solve(&self, rhs: &[F::Element]) -> Result<Vec<F::Element>, MatrixError<F>> {
        let n = self.nodes.len();
        if rhs.len() != n {
            return Err(MatrixError::ShapeMismatch);
        }
        let mut coefficients = vec![self.field.zero(); n];
        let (blocks, tail) = self.nodes.as_chunks::<4>();
        for (i, nodes) in blocks.iter().enumerate() {
            self.add_interpolants(nodes, 4 * i, rhs, &mut coefficients);
        }
        for (i, x) in tail.iter().enumerate() {
            self.add_interpolants(
                std::array::from_ref(x),
                4 * blocks.len() + i,
                rhs,
                &mut coefficients,
            );
        }
        Ok(coefficients)
    }

    // Sum the Lagrange basis polynomials rhs[i] M(T) / ((T-x_i) M'(x_i)).
    // Independent synthetic divisions hide the latency of field multiplication.
    #[inline]
    fn add_interpolants<const N: usize>(
        &self,
        nodes: &[F::Element; N],
        start: usize,
        rhs: &[F::Element],
        coefficients: &mut [F::Element],
    ) {
        let f = self.field;
        let scales: [_; N] = std::array::from_fn(|j| {
            let mut scale = f.mul(&self.weights[start + j], &rhs[start + j]);
            if self.shifted {
                f.mul_assign(&mut scale, &nodes[j]);
            }
            scale
        });
        let mut q: [_; N] = std::array::from_fn(|_| f.zero());
        for (c, m) in coefficients.iter_mut().zip(&self.master[1..]).rev() {
            for j in 0..N {
                f.mul_assign(&mut q[j], &nodes[j]);
                f.add_assign(&mut q[j], m);
                f.add_mul_assign(c, &q[j], &scales[j]);
            }
        }
    }

    /// Solve `Vᵀ c = rhs`, i.e. `rhs[k] = sum_i c[i] * nodes[i]^k`.
    /// Returns [`MatrixError::ShapeMismatch`] for a wrong-length right-hand side.
    pub fn solve_transposed(&self, rhs: &[F::Element]) -> Result<Vec<F::Element>, MatrixError<F>> {
        let mut result = self.transposed(rhs)?;
        if self.shifted {
            for (c, x) in result.iter_mut().zip(self.nodes.iter()) {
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

    /// Solve `V C = Y`. Each column of `rhs` has one value per node. Row
    /// `k` of the result contains the coefficients of degree `k`.
    /// The solve takes O(n² k) field operations for k columns.
    /// All batch solves require the same field and row count as the system.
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
    /// assert_eq!(v.solve_many(&rhs).unwrap().into_vec(), [2, 3, 3, -1]);
    /// ```
    pub fn solve_many(&self, rhs: &Matrix<F>) -> Result<Matrix<F>, MatrixError<F>> {
        self.batch::<false>(rhs, false)
    }

    /// Interpolate with [`Self::solve_many`], then check each polynomial at
    /// `extra_nodes`. Row `i` of `extra` gives the expected values at node `i`.
    /// Returns the first mismatch in row order, breaking ties by column.
    /// Uses exact equality, so prefer exact fields.
    pub fn solve_many_checked(
        &self,
        rhs: &Matrix<F>,
        extra_nodes: &[F::Element],
        extra: &Matrix<F>,
    ) -> Result<Matrix<F>, VandermondeCheckError<F>> {
        if extra.nrows() != extra_nodes.len() || extra.ncols() != rhs.ncols() {
            return Err(MatrixError::ShapeMismatch.into());
        }
        if extra.field() != self.field {
            return Err(MatrixError::FieldMismatch.into());
        }
        let result = self.solve_many(rhs)?;
        if extra.data.is_empty() {
            return Ok(result);
        }
        let mut values = vec![self.field.zero(); rhs.ncols()];
        for (row, (x, targets)) in extra_nodes.iter().zip(extra.row_iter()).enumerate() {
            // Horner evaluation across all columns, reading contiguous rows.
            let mut coefficients = result.row_iter().rev();
            if let Some(leading) = coefficients.next() {
                values.clone_from_slice(leading);
            }
            for coefficients in coefficients {
                for (v, c) in values.iter_mut().zip(coefficients) {
                    self.field.mul_assign(v, x);
                    self.field.add_assign(v, c);
                }
            }
            for (col, (v, target)) in values.iter().zip(targets).enumerate() {
                if v != target {
                    return Err(VandermondeCheckError::InconsistentExtraRow {
                        row,
                        col,
                        evaluated: v.clone(),
                        expected: target.clone(),
                    });
                }
            }
        }
        Ok(result)
    }

    /// Solve `Vᵀ C = Y` for the columns of `rhs`. Row `k` of `rhs` gives
    /// the moments of order `k`. Result rows correspond to the nodes.
    pub fn solve_transposed_many(&self, rhs: &Matrix<F>) -> Result<Matrix<F>, MatrixError<F>> {
        self.batch::<true>(rhs, false)
    }

    /// Solve the transposed system starting at power one for each column.
    /// Returns [`MatrixError::Singular`] if any node is zero.
    pub fn solve_shifted_transposed_many(
        &self,
        rhs: &Matrix<F>,
    ) -> Result<Matrix<F>, MatrixError<F>> {
        if !self.shifted {
            return Err(MatrixError::Singular);
        }
        self.batch::<true>(rhs, true)
    }

    // Let Q[k,i] be coefficient k of M(T)/(T-x_i) and W the diagonal
    // weight matrix. Interpolation computes Q (W Y), transposed solves
    // compute W (Qᵀ Y). All columns of a row are contiguous.
    fn batch<const TRANSPOSED: bool>(
        &self,
        rhs: &Matrix<F>,
        shifted: bool,
    ) -> Result<Matrix<F>, MatrixError<F>> {
        if rhs.nrows() != self.len() {
            return Err(MatrixError::ShapeMismatch);
        }
        if rhs.field() != self.field {
            return Err(MatrixError::FieldMismatch);
        }
        if rhs.data.is_empty() {
            return Ok(rhs.clone());
        }
        if rhs.ncols() == 1 {
            let column = if shifted {
                self.solve_shifted_transposed(&rhs.data)?
            } else if TRANSPOSED {
                self.solve_transposed(&rhs.data)?
            } else {
                self.solve(&rhs.data)?
            };
            return Ok(Matrix::new_vec(column, self.field.clone()));
        }
        let weights = if self.shifted && !shifted {
            Cow::Owned(self.ordinary_weights().collect::<Vec<_>>())
        } else {
            Cow::Borrowed(self.weights.as_slice())
        };
        let mut out = Matrix::new(rhs.nrows, rhs.ncols, self.field.clone());
        if TRANSPOSED
            && let Some(transform) = self.geometric_transform(rhs.ncols())
            && transform.apply_columns(rhs, &weights, &mut out).is_some()
        {
            return Ok(out);
        }
        // The direct transposed solve overwrites every row even if a
        // multiplication kernel declined partway through the batch.
        self.batch_blocks::<4, TRANSPOSED>(0, &weights, rhs, &mut out);
        let tail = self.len() % 4;
        if tail != 0 {
            self.batch_blocks::<1, TRANSPOSED>(self.len() - tail, &weights, rhs, &mut out);
        }
        Ok(out)
    }

    // Run N independent synthetic divisions together. Consume each quotient
    // coefficient across all columns as soon as it is available.
    fn batch_blocks<const N: usize, const TRANSPOSED: bool>(
        &self,
        start: usize,
        weights: &[F::Element],
        rhs: &Matrix<F>,
        out: &mut Matrix<F>,
    ) {
        let f = self.field;
        let width = rhs.ncols();
        let mut work = vec![std::array::from_fn::<_, N, _>(|_| f.zero()); width];
        for (block, nodes) in self.nodes[start..].as_chunks::<N>().0.iter().enumerate() {
            let i = start + block * N;
            for j in 0..N {
                let row = &rhs.data[(i + j) * width..(i + j + 1) * width];
                for (s, y) in work.iter_mut().zip(row) {
                    s[j] = if TRANSPOSED {
                        f.zero()
                    } else {
                        f.mul(&weights[i + j], y)
                    };
                }
            }
            let mut q: [_; N] = std::array::from_fn(|_| f.zero());
            for (k, m) in self.master[1..].iter().enumerate().rev() {
                for j in 0..N {
                    f.mul_assign(&mut q[j], &nodes[j]);
                    f.add_assign(&mut q[j], m);
                }
                let range = k * width..(k + 1) * width;
                if TRANSPOSED {
                    for (value, s) in rhs.data[range].iter().zip(&mut work) {
                        for j in 0..N {
                            f.add_mul_assign(&mut s[j], &q[j], value);
                        }
                    }
                } else {
                    for (value, s) in out.data[range].iter_mut().zip(&work) {
                        for j in 0..N {
                            f.add_mul_assign(value, &q[j], &s[j]);
                        }
                    }
                }
            }
            if TRANSPOSED {
                for j in 0..N {
                    let row = &mut out.data[(i + j) * width..(i + j + 1) * width];
                    for (value, s) in row.iter_mut().zip(&work) {
                        *value = f.mul(&s[j], &weights[i + j]);
                    }
                }
            }
        }
    }

    fn geometric_transform(&self, columns: usize) -> Option<GeometricTransform<'_, F>> {
        if !self.geometric
            || !self
                .field
                .kernels()
                .polynomial()?
                .prefer_geometric_vandermonde(self.len(), columns)
        {
            return None;
        }
        GeometricTransform::new(self.field, &self.nodes, &self.master)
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
        let fast = self
            .geometric_transform(1)
            .and_then(|transform| transform.apply(rhs));
        let mut sol = fast.unwrap_or_else(|| {
            // Four independent Horner chains hide the latency of field
            // multiplication. The tail uses the same recurrence one at a time.
            let mut sums = vec![rhs[n - 1].clone(); n];
            let (blocks, tail) = self.nodes.as_chunks::<4>();
            let (out, rest) = sums.as_chunks_mut::<4>();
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
    shifted: bool,
) -> (Vec<F::Element>, Vec<F::Element>) {
    let n = nodes.len();
    let mut master = Vec::with_capacity(n + 1);
    master.push(field.one());
    let mut weights = if shifted {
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

// Check the ratio without an additional inversion.
fn is_geometric<F: Field>(f: &F, x: &[F::Element]) -> bool {
    x.len() >= 32
        && f.size().is_some()
        && !f.is_zero(&x[0])
        && !f.is_zero(&x[1])
        && x[1..]
            .windows(2)
            .all(|p| f.mul(&p[0], &x[1]) == f.mul(&p[1], &x[0]))
}

/// Build the master polynomial and shifted Vandermonde denominators for
/// distinct geometric nodes x_i = a*r^i using q-factorials.
fn geometric_vandermonde_factors<F: Field>(
    ring: &F,
    x: &[F::Element],
) -> Option<(Vec<F::Element>, Vec<F::Element>)> {
    let len = x.len();
    if !is_geometric(ring, x) {
        return None;
    }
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

// The two convolutions for a transposed solve depend on the nodes but
// only their inputs change from column to column.
struct GeometricTransform<'a, F: Field> {
    field: &'a F,
    indices: Vec<u32>,
    reversed_master: Vec<F::Element>,
    pre: Vec<F::Element>,
    chirp: Vec<F::Element>,
    post: Vec<F::Element>,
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
        let mut pre = Vec::with_capacity(n);
        let mut post = Vec::with_capacity(n);
        let mut chirp = Vec::with_capacity(2 * n - 1);
        let mut a = field.one();
        let mut value = field.one();
        let mut step = field.one();
        for _ in 0..n {
            pre.push(field.mul(&a, &value));
            post.push(value.clone());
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
            pre,
            chirp,
            post,
        })
    }

    fn apply(&self, rhs: &[F::Element]) -> Option<Vec<F::Element>> {
        let f = self.field;
        let n = rhs.len();
        let kernels = f.kernels().polynomial()?;
        let multiply = |left: &[F::Element], right: &[F::Element]| {
            kernels.try_dense_mul(DensePolynomialMulRequest {
                output_len: left.len() + right.len() - 1,
                left_coefficients: left,
                left_indices: &self.indices[..left.len()],
                right_coefficients: right,
                right_indices: &self.indices[..right.len()],
            })
        };
        // The coefficients N_k = sum_j M_(j+k+1) rhs_j occur in
        // reverse order in the low half of the first product.
        let mut weighted = vec![f.zero(); n];
        for (i, c) in multiply(&self.reversed_master, rhs)? {
            let i = i as usize;
            if i >= n {
                break;
            }
            weighted[i] = f.mul(&c, &self.pre[n - 1 - i]);
        }
        // Only the middle n coefficients contribute to N(x_i).
        let mut values = vec![f.zero(); n];
        for (k, c) in multiply(&weighted, &self.chirp)? {
            let k = k as usize;
            if (n - 1..2 * n - 1).contains(&k) {
                let i = k - (n - 1);
                values[i] = f.mul(&c, &self.post[i]);
            }
        }
        Some(values)
    }

    fn apply_columns(
        &self,
        rhs: &Matrix<F>,
        weights: &[F::Element],
        out: &mut Matrix<F>,
    ) -> Option<()> {
        let mut column = Vec::with_capacity(rhs.nrows());
        for j in 0..rhs.ncols() {
            column.clear();
            column.extend(rhs.row_iter().map(|row| row[j].clone()));
            let values = self.apply(&column)?;
            for ((row, v), w) in out
                .data
                .chunks_exact_mut(rhs.ncols())
                .zip(values)
                .zip(weights)
            {
                row[j] = self.field.mul(&v, w);
            }
        }
        Some(())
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
                    let numerators = GeometricTransform::new(&field, &points, &master)
                        .unwrap()
                        .apply(&rhs)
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
            let numerators = GeometricTransform::new(&field, &points, &master)
                .unwrap()
                .apply(&rhs)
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
                    .solve_shifted_transposed(&rhs)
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
            assert_eq!(v.shifted, fresh.shifted);
            let rhs = &nodes[..=i];
            assert_eq!(v.solve(rhs).unwrap(), fresh.solve(rhs).unwrap());
            assert_eq!(
                v.solve_transposed(rhs).unwrap(),
                fresh.solve_transposed(rhs).unwrap()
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
        let mut nodes: Vec<_> = (0..34).map(|k| f.pow(&f.to_element(2), k)).collect();
        nodes.swap(32, 33);
        // Enter the geometric fast path at 32 nodes, then leave it.
        nodes.extend([f.zero(), f.to_element(100)]);
        check_prefixes(&f, &nodes);
        let mut v = VandermondeMatrix::new(&f, &[]).unwrap();
        assert!(v.is_empty());
        v.push(f.zero()).unwrap();
        assert_eq!(v.len(), 1);
        assert_eq!(v.field(), &f);
        assert_eq!(v.solve(&[f.one()]).unwrap(), [f.one()]);
        assert!(matches!(
            v.solve_shifted_transposed(&[f.one()]),
            Err(MatrixError::Singular)
        ));
    }

    fn check_batch<F: Field>(v: &VandermondeMatrix<F>, rhs: &Matrix<F>) {
        let ordinary = v.solve_many(rhs).unwrap();
        let transposed = v.solve_transposed_many(rhs).unwrap();
        let shifted = v.solve_shifted_transposed_many(rhs);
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
            assert_eq!(column(&transposed), v.solve_transposed(&b).unwrap());
            if let Some(result) = &shifted {
                assert_eq!(column(result), v.solve_shifted_transposed(&b).unwrap());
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
        let mut v = VandermondeMatrix::new(&f, &nodes).unwrap();
        let mut rhs = Matrix::new(1001, 3, f.clone());
        for i in 0..1001 {
            rhs[(i, 0)] = f.to_element(i as u64 + 1);
            rhs[(i, 2)] = nodes[i as usize];
        }
        let selected = v.solve_shifted_transposed_many(&rhs).unwrap();
        assert_eq!(
            v.geometric_transform(3).is_some(),
            cfg!(feature = "integer-gmp")
        );
        v.geometric = false;
        let direct = v.solve_shifted_transposed_many(&rhs).unwrap();
        assert_eq!(selected, direct);
        let mut transformed = Matrix::new(1001, 3, f.clone());
        GeometricTransform::new(&f, &nodes, &v.master)
            .unwrap()
            .apply_columns(&rhs, &v.weights, &mut transformed)
            .unwrap();
        assert_eq!(direct, transformed);
    }

    #[test]
    fn batches_check_shapes_and_fields() {
        let f = Zp::new(17);
        let nodes = [f.one(), f.to_element(3)];
        let v = VandermondeMatrix::new(&f, &nodes).unwrap();
        let rhs = Matrix::identity(2, f.clone());
        let wrong_field = Matrix::new(2, 2, Zp::new(19));
        let wrong_rows = Matrix::new(1, 2, f.clone());
        for solve in [
            VandermondeMatrix::solve_many,
            VandermondeMatrix::solve_transposed_many,
            VandermondeMatrix::solve_shifted_transposed_many,
        ] {
            assert!(matches!(
                solve(&v, &wrong_rows),
                Err(MatrixError::ShapeMismatch)
            ));
            assert!(matches!(
                solve(&v, &wrong_field),
                Err(MatrixError::FieldMismatch)
            ));
        }
        assert!(matches!(
            v.solve_many_checked(&rhs, &nodes, &wrong_field),
            Err(VandermondeCheckError::Matrix(MatrixError::FieldMismatch))
        ));
        for bad in [wrong_rows, Matrix::new(2, 1, f.clone())] {
            assert!(matches!(
                v.solve_many_checked(&rhs, &nodes, &bad),
                Err(VandermondeCheckError::Matrix(MatrixError::ShapeMismatch))
            ));
        }
    }

    #[test]
    fn checked_solve_reports_first_mismatch_in_row_order() {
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
        let result = v.solve_many_checked(&rhs, &extra, &targets).unwrap();
        assert_eq!(result, matrix([2, 0, 0, -1, 1, 0, 0, 1]));
        targets[(1, 0)] = Q.zero();
        targets[(0, 1)] = Q.zero();
        assert!(matches!(v.solve_many_checked(&rhs, &extra, &targets),
            Err(VandermondeCheckError::InconsistentExtraRow {
                row: 0, col: 1, evaluated, expected,
            }) if evaluated == 24 && expected == Q.zero()));
        let empty = Matrix::new(0, 2, Q);
        assert_eq!(v.solve_many_checked(&rhs, &[], &empty).unwrap(), result);
        let zero = VandermondeMatrix::new(&Q, &[]).unwrap();
        assert_eq!(
            zero.solve_many_checked(&empty, &extra, &Matrix::new(2, 2, Q))
                .unwrap(),
            empty
        );
    }
}
