//! Linear algebra methods using matrices and vectors.
//!
//! # Examples
//!
//! Solve an underdetermined linear system:
//!
//! ```
//! use numerica::domains::rational::Q;
//! use numerica::tensors::matrix::Matrix;
//! let m = vec![
//!     vec![1.into(), 1.into(), 1.into()],
//!     vec![1.into(), 1.into(), 2.into()],
//! ];
//! let rhs = Matrix::new_vec(vec![3.into(), 2.into()], Q);
//!
//! let mat = Matrix::from_nested_vec(m, Q).unwrap();
//! let r = mat.solve_any(&rhs).unwrap();
//! assert_eq!(r.into_vec(), [4, 0, -1]);
//! ```

mod vandermonde;
pub use vandermonde::{TransposedVandermondeMatrix, VandermondeMatrix};

use std::{
    fmt::Display,
    ops::{Add, AddAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign},
};

use crate::{
    domains::{
        Derivable, EuclideanDomain, Field, InternalOrdering, Ring, RingOps, SelfRing,
        integer::{Integer, Z},
        rational::Rational,
    },
    printer::{
        composite::Grid,
        legacy::{PrintOptions, PrintState},
    },
    tensors::sparse::SparseMatrix,
};

/// An n-dimensional vector.
///
/// # Examples
///
/// ```
/// use numerica::domains::rational::Q;
/// use numerica::tensors::matrix::Vector;
/// let v1 = Vector::new(vec![(3,1).into(), (1,1).into()], Q);
/// let v2 = Vector::new(vec![(2,1).into(), (2,1).into()], Q);
/// let b = Vector::orthogonalize(&[v1, v2]);
///
/// let r = Vector::new(vec![(-2,5).into(), (6,5).into()], Q);
/// assert_eq!(b[1], r);
/// ```
#[derive(Clone, Hash, PartialEq, Eq, Debug)]
pub struct Vector<F: Ring> {
    pub(crate) data: Vec<F::Element>,
    pub(crate) field: F,
}

impl<F: Ring> Vector<F> {
    /// Create a new vector from a list of scalars.
    pub fn new(data: Vec<F::Element>, field: F) -> Vector<F> {
        Vector { data, field }
    }

    /// Create a new zero vector from an existing one.
    pub fn new_zero(&self) -> Vector<F> {
        Vector {
            data: vec![self.field.zero(); self.data.len()],
            field: self.field.clone(),
        }
    }

    /// The ring of the vector entries.
    pub fn field(&self) -> &F {
        &self.field
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Create a row vector. This operation is very cheap.
    pub fn into_matrix(self) -> Matrix<F> {
        Matrix {
            nrows: 1,
            ncols: self.data.len() as u32,
            data: self.data,
            field: self.field,
        }
    }

    /// Yield the vector as a list of scalars.
    pub fn into_vec(self) -> Vec<F::Element> {
        self.data
    }

    /// Apply a function `f` to each entry of the vector.
    pub fn map<G: Ring>(&self, f: impl Fn(&F::Element) -> G::Element, field: G) -> Vector<G> {
        Vector {
            data: self.data.iter().map(f).collect(),
            field,
        }
    }

    pub fn norm_squared(&self) -> F::Element {
        let mut res = self.field.zero();
        for e in &self.data {
            self.field.add_mul_assign(&mut res, e, e);
        }
        res
    }

    /// Take the Euclidean scalar product of two column or row vectors.
    pub fn dot(&self, rhs: &Self) -> F::Element {
        assert_eq!(
            self.field, rhs.field,
            "Cannot combine different scalar domains"
        );
        if self.data.len() != rhs.data.len() {
            panic!(
                "Vectors do not have equal dimension: {} vs {}",
                self.data.len(),
                rhs.data.len()
            );
        }

        let mut res = self.field.zero();
        for (e1, e2) in self.data.iter().zip(&rhs.data) {
            self.field.add_mul_assign(&mut res, e1, e2);
        }

        res
    }

    /// Compute the Euclidean cross product in three dimensions.
    pub fn cross_product(&self, rhs: &Self) -> Vector<F> {
        assert_eq!(
            self.field, rhs.field,
            "Cannot combine different scalar domains"
        );
        if self.data.len() != rhs.data.len() {
            panic!(
                "Vectors do not have equal dimension: {} vs {}",
                self.data.len(),
                rhs.data.len()
            );
        }
        if self.data.len() != 3 {
            panic!(
                "Vectors must be three-dimensional instead of {}",
                self.data.len(),
            );
        }

        // Round each product separately in float fields so that `v x v` is
        // exactly zero. The same holds for the closed forms in `det` and `inv`
        // and the Bareiss step.
        // A fused `sub_mul_assign` in the Bareiss step would be 3-11% faster
        // over `Z`, but it turns most exactly singular float matrices into ones
        // with a determinant of about 1e-12 (see `float_cancellation`).
        Vector {
            data: vec![
                self.field.sub(
                    &self.field.mul(&self.data[1], &rhs.data[2]),
                    &self.field.mul(&self.data[2], &rhs.data[1]),
                ),
                self.field.sub(
                    &self.field.mul(&self.data[2], &rhs.data[0]),
                    &self.field.mul(&self.data[0], &rhs.data[2]),
                ),
                self.field.sub(
                    &self.field.mul(&self.data[0], &rhs.data[1]),
                    &self.field.mul(&self.data[1], &rhs.data[0]),
                ),
            ],
            field: self.field.clone(),
        }
    }
}

impl<F: Ring> SelfRing for Vector<F> {
    fn is_one(&self) -> bool {
        self.data.iter().all(|e| self.field.is_one(e))
    }

    fn is_zero(&self) -> bool {
        self.data.iter().all(|x| self.field.is_zero(x))
    }

    fn format<W: std::fmt::Write>(
        &self,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        Grid::vector(self).write_legacy(opts, state, f)
    }
}

impl<F: Ring> InternalOrdering for Vector<F> {
    fn internal_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.data.internal_cmp(&other.data)
    }
}

impl<F: Derivable> Vector<F> {
    /// Compute the derivative in the variable `x`.
    pub fn derivative(&self, x: &F::Variable) -> Vector<F> {
        self.map(|e| self.field.derivative(e, x), self.field.clone())
    }

    /// Compute the gradient in the variables `x`.
    pub fn grad(&self, x: &[F::Variable]) -> Vector<F> {
        if self.len() != x.len() {
            panic!(
                "The number of variables ({}) does not match the number of entries ({})",
                x.len(),
                self.len()
            );
        }

        Vector::new(
            self.data
                .iter()
                .zip(x)
                .map(|(e, v)| self.field.derivative(e, v))
                .collect(),
            self.field.clone(),
        )
    }

    /// Compute the curl of the vector in the variables `x`.
    pub fn curl(&self, x: &[F::Variable]) -> Vector<F> {
        if self.len() != 3 || x.len() != 3 {
            panic!("Vector and variable list must be three-dimensional");
        }

        Vector {
            data: vec![
                self.field.sub(
                    &self.field.derivative(&self.data[2], &x[1]),
                    &self.field.derivative(&self.data[1], &x[2]),
                ),
                self.field.sub(
                    &self.field.derivative(&self.data[0], &x[2]),
                    &self.field.derivative(&self.data[2], &x[0]),
                ),
                self.field.sub(
                    &self.field.derivative(&self.data[1], &x[0]),
                    &self.field.derivative(&self.data[0], &x[1]),
                ),
            ],
            field: self.field.clone(),
        }
    }

    /// Compute the Jacobian matrix of the vector of functions in the variables `x`.
    pub fn jacobian(&self, x: &[F::Variable]) -> Matrix<F> {
        let mut jacobian = Vec::with_capacity(self.data.len());

        for e in &self.data {
            for v in x {
                jacobian.push(self.field.derivative(e, v));
            }
        }

        Matrix {
            data: jacobian,
            ncols: x.len() as u32,
            nrows: self.len() as u32,
            field: self.field.clone(),
        }
    }
}

impl<F: Derivable> Matrix<F> {
    /// Compute the derivative in the variable `x`.
    pub fn derivative(&self, x: &F::Variable) -> Matrix<F> {
        self.map(|e| self.field.derivative(e, x), self.field.clone())
    }
}

impl<F: Ring> Mul<F::Element> for Vector<F> {
    type Output = Vector<F>;

    fn mul(mut self, rhs: F::Element) -> Self::Output {
        for x in &mut self.data {
            self.field.mul_assign(x, &rhs);
        }
        self
    }
}

impl<F: Ring> Mul<F::Element> for &Vector<F> {
    type Output = Vector<F>;

    fn mul(self, rhs: F::Element) -> Self::Output {
        self.clone() * rhs
    }
}

impl<F: EuclideanDomain> Matrix<F> {
    /// Write the first `max_col` columns of the matrix in (non-reduced) echelon form.
    /// Returns the matrix rank.
    pub fn partial_row_reduce_fraction_free(&mut self, max_col: u32) -> u32 {
        if self.nrows == 0 {
            return 0;
        }
        let mut i = 0;
        for j in 0..max_col.min(self.ncols) {
            if self.field.is_zero(&self[(i, j)]) {
                // Select a non-zero pivot.
                for k in i + 1..self.nrows {
                    if !self.field.is_zero(&self[(k, j)]) {
                        // Swap i-th row and k-th row.
                        self.swap_rows(i, k, j);
                        break;
                    }
                }

                // zero column found
                if self.field.is_zero(&self[(i, j)]) {
                    continue;
                }
            }

            // strip content from pivot row to prevent number growth
            let mut g = self[(i, j)].clone();
            for l in j + 1..self.ncols {
                if F::one_is_gcd_unit() && self.field.is_one(&g) {
                    break;
                }
                g = self.field.gcd(&g, &self[(i, l)]);
            }
            if !self.field.is_one(&g) {
                for l in j..self.ncols {
                    self[(i, l)] = self.field.try_div(&self[(i, l)], &g).unwrap();
                }
            }

            let x = self[(i, j)].clone();
            for k in i + 1..self.nrows {
                if !self.field.is_zero(&self[(k, j)]) {
                    let g = self.field.gcd(&x, &self[(k, j)]);
                    let scale_pivot = self.field.try_div(&self[(k, j)], &g).unwrap();
                    let scale_row = self.field.try_div(&x, &g).unwrap();

                    self[(k, j)] = self.field.zero();
                    for l in j + 1..self.ncols {
                        self[(k, l)] = self.field.sub(
                            &self.field.mul(&self[(k, l)], &scale_row),
                            &self.field.mul(&self[(i, l)], &scale_pivot),
                        );
                    }
                }
            }

            i += 1;
            if i >= self.nrows {
                break;
            }
        }

        i
    }

    /// Create a row-reduced (but not necessarily normalized) matrix from a matrix in echelon form.
    pub fn back_substitution_fraction_free(&mut self, mut max_col: u32) {
        max_col = max_col.min(self.ncols);
        for i in (0..self.nrows).rev() {
            if let Some(j) = (0..max_col).find(|&j| !self.field.is_zero(&self[(i, j)])) {
                // strip content from pivot row to prevent number growth
                let mut g = self[(i, j)].clone();
                for l in j + 1..self.ncols {
                    if F::one_is_gcd_unit() && self.field.is_one(&g) {
                        break;
                    }
                    g = self.field.gcd(&g, &self[(i, l)]);
                }
                if !self.field.is_one(&g) {
                    for l in j..self.ncols {
                        self[(i, l)] = self.field.try_div(&self[(i, l)], &g).unwrap();
                    }
                }

                for k in 0..i {
                    if !self.field.is_zero(&self[(k, j)]) {
                        let g = self.field.gcd(&self[(i, j)], &self[(k, j)]);

                        let scale_pivot = self.field.try_div(&self[(k, j)], &g).unwrap();
                        let scale_row = self.field.try_div(&self[(i, j)], &g).unwrap();

                        if !self.field.is_one(&scale_row) {
                            for l in 0..self.ncols {
                                if !self.field.is_zero(&self[(k, l)]) {
                                    self[(k, l)] = self.field.mul(&self[(k, l)], &scale_row);
                                }
                            }
                        }

                        self[(k, j)] = self.field.zero();
                        for l in j + 1..self.ncols {
                            self[(k, l)] = self
                                .field
                                .sub(&self[(k, l)], &self.field.mul(&self[(i, l)], &scale_pivot));
                        }
                    }
                }
            }
        }
    }

    /// Solve `A * x = b` for `x`, where `A` is `self` if `x` exists in the domain `F`.
    pub fn solve_fraction_free(&self, b: &Matrix<F>) -> Result<Matrix<F>, MatrixError<F>> {
        if self.nrows != b.nrows {
            return Err(MatrixError::ShapeMismatch);
        }
        if b.ncols != 1 {
            return Err(MatrixError::RightHandSideIsNotVector);
        }

        let (neqs, nvars) = (self.nrows, self.ncols);

        let mut m = self.augment(b)?;

        let rank = m.partial_row_reduce_fraction_free(nvars);

        for k in rank..neqs {
            if !self.field.is_zero(&m[(k, nvars)]) {
                return Err(MatrixError::Inconsistent);
            }
        }

        m.back_substitution_fraction_free(nvars);

        if rank < nvars {
            return Err(MatrixError::Underdetermined {
                rank,
                row_reduced_augmented_matrix: m,
            });
        }

        // now divide by the pivot, if it fails the result is not in the domain
        for x in 0..self.nrows {
            if let Some(q) = self.field.try_div(&m[(x, nvars)], &m[(x, x)]) {
                m[(x, nvars)] = q;
            } else {
                return Err(MatrixError::ResultNotInDomain);
            }
        }

        let result = Matrix {
            nrows: nvars,
            ncols: 1,
            data: (0..nvars).map(|i| m[(i, nvars)].clone()).collect(),
            field: m.field,
        };

        Ok(result)
    }
}

impl<F: Field> Vector<F> {
    /// Project the vector onto the `target` vector.
    pub fn project(&self, target: &Self) -> Self {
        target.clone() * self.field.div(&self.dot(target), &target.norm_squared())
    }

    /// Use the Gram–Schmidt method to create an orthogonal basis.
    pub fn orthogonalize(system: &[Self]) -> Vec<Vector<F>> {
        let mut res = vec![];

        for s in system {
            let mut new_vec = s.clone();
            for x in &res {
                new_vec -= &new_vec.project(x);
            }

            res.push(new_vec);
        }

        res
    }

    /// Apply the Gram-Schmidt method in-place and compute its factors.
    pub fn gram_schmidt(system: &mut [Self], factor: &mut [F::Element]) {
        for s in 0..system.len() {
            let mut res = system[s].clone();
            for j in 0..s {
                factor[s * system.len() + j] = system[0]
                    .field
                    .div(&system[s].dot(&system[j]), &factor[j * system.len() + j]);
                res -= &(system[j].clone() * factor[s * system.len() + j].clone());
            }

            factor[s * system.len() + s] = res.norm_squared();
            system[s] = res;
        }
    }
}

impl Vector<Z> {
    fn approximate_gram_schmidt(system: &[Self]) -> Option<(Vec<f64>, Vec<f64>)> {
        let dimension = system.len();

        fn scaled_f64(value: &Integer, scale_bits: u64) -> Option<f64> {
            let bits = value.significant_bits();
            if bits == 0 {
                return Some(0.0);
            }

            let shift = bits.saturating_sub(f64::MANTISSA_DIGITS.into());
            let high = u64::try_from(value.abs() >> shift).ok()?;
            let exponent = i32::try_from(i128::from(shift) - i128::from(scale_bits)).ok()?;
            let magnitude = (high as f64) * 2.0_f64.powi(exponent);
            Some(if value.is_negative() {
                -magnitude
            } else {
                magnitude
            })
        }

        let scale_bits = system
            .iter()
            .flat_map(|vector| &vector.data)
            .map(Integer::significant_bits)
            .max()
            .unwrap_or(0);
        let mut orthogonal = system
            .iter()
            .map(|vector| {
                vector
                    .data
                    .iter()
                    .map(|value| scaled_f64(value, scale_bits))
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>()?;
        let mut mu = vec![0.0_f64; dimension * dimension];
        let mut norms = vec![0.0_f64; dimension];

        for i in 0..dimension {
            let (previous, current) = orthogonal.split_at_mut(i);
            let current = &mut current[0];
            for j in 0..i {
                // Modified Gram–Schmidt projects the residual to limit cancellation.
                let numerator = current
                    .iter()
                    .zip(&previous[j])
                    .map(|(left, right)| left * right)
                    .sum::<f64>();
                if !norms[j].is_normal() {
                    return None;
                }
                mu[i * dimension + j] = numerator / norms[j];
                for (value, basis_value) in current.iter_mut().zip(&previous[j]) {
                    *value -= mu[i * dimension + j] * basis_value;
                }
            }

            norms[i] = current.iter().map(|value| value * value).sum();
            if !norms[i].is_normal() {
                return None;
            }
        }

        Some((mu, norms))
    }

    // Fraction-free Gram-Schmidt. With D[j] the leading Gram determinant
    // through row j (D[-1] = 1), store D[j] on the diagonal and
    // D[j] * mu[i,j] below it. In verification mode stop at the first
    // failed inequality so another floating-point pass can start cheaply.
    fn lll_gram_row(
        system: &[Self],
        gram: &[Vec<Integer>],
        check: Option<&Rational>,
    ) -> Option<Vec<Integer>> {
        let i = gram.len();
        let mut row: Vec<_> = system[..=i].iter().map(|v| system[i].dot(v)).collect();
        for j in 0..i {
            let pivot = &gram[j][j];
            if let Some(delta) = check {
                if row[j].abs() * 2 > *pivot {
                    return None;
                }
                // Before the last projection row[i] still includes the
                // component along b*_{i-1}, as required by Lovász.
                if j + 1 == i && &row[i] * delta.denominator_ref() < pivot * delta.numerator_ref() {
                    return None;
                }
            }
            for k in j + 1..=i {
                let cross = if k == i { &row[j] } else { &gram[k][j] };
                let value = pivot * &row[k] - &row[j] * cross;
                row[k] = if j == 0 {
                    value
                } else {
                    Z.exact_div_owned(value, &gram[j - 1][j - 1])
                };
            }
        }
        (!row[i].is_zero()).then_some(row)
    }

    fn verified_lll_gram(system: &[Self], delta: &Rational) -> Option<Vec<Vec<Integer>>> {
        let mut gram = Vec::with_capacity(system.len());
        for _ in system {
            gram.push(Self::lll_gram_row(system, &gram, Some(delta))?);
        }
        Some(gram)
    }

    fn lll_sub_multiple(system: &mut [Self], k: usize, j: usize, multiple: &Integer) {
        let (prefix, rest) = system.split_at_mut(k);
        for (value, base) in rest[0].data.iter_mut().zip(&prefix[j].data) {
            Z.sub_mul_assign(value, base, multiple);
        }
    }

    // Complete the reduction exactly, extending the Gram matrix only when
    // the current prefix is reduced. A size reduction preserves all D[j].
    fn exact_lll_pass(system: &mut [Self], delta: &Rational) -> Option<Vec<Vec<Integer>>> {
        let mut gram = Vec::with_capacity(system.len());
        let one = Integer::one();
        let mut k = 1;
        for _ in 0..system.len() {
            gram.push(Self::lll_gram_row(system, &gram, None)?);
            while k < gram.len() {
                let (prefix, rest) = gram.split_at_mut(k);
                let (row, later) = rest.split_first_mut().unwrap();
                for j in (0..k).rev() {
                    let pivot = &prefix[j][j];
                    if row[j].abs() * 2 <= *pivot {
                        continue;
                    }
                    let (mut multiple, remainder) = row[j].quot_rem(pivot);
                    if remainder * 2 > *pivot {
                        multiple += 1;
                    }
                    Self::lll_sub_multiple(system, k, j, &multiple);
                    for (value, base) in row.iter_mut().zip(&prefix[j]) {
                        Z.sub_mul_assign(value, base, &multiple);
                    }
                }

                // Swapping adjacent rows changes only D[k-1]. Its proposed
                // value is the projected norm used in the Lovász test,
                // scaled by D[k-2].
                let j = k - 1;
                let prior = if j == 0 { &one } else { &prefix[j - 1][j - 1] };
                let pivot = &prefix[j][j];
                let cross = &row[j];
                let next = Z.exact_div_owned(prior * &row[k] + cross * cross, pivot);
                if &next * delta.denominator_ref() >= pivot * delta.numerator_ref() {
                    k += 1;
                    continue;
                }

                // Transform the two affected projections of later rows.
                // The cross term itself is symmetric in the swapped pair.
                for other in later {
                    let x = prior * &other[k] + cross * &other[j];
                    let y = &row[k] * &other[j] - cross * &other[k];
                    other[j] = Z.exact_div_owned(x, pivot);
                    other[k] = Z.exact_div_owned(y, pivot);
                }
                prefix[j][..j].swap_with_slice(&mut row[..j]);
                prefix[j][j] = next;
                system.swap(j, k);
                k = j.max(1);
            }
        }
        Some(gram)
    }

    /// Apply LLL basis reduction using floating-point Gram–Schmidt data and exact integer row
    /// operations. Size reduction and the Lovász condition are verified exactly before returning.
    /// If floating-point reduction stalls or loses precision, finish the partially reduced basis
    /// in exact arithmetic. Returns `None` for invalid input or linearly dependent rows.
    ///
    /// Use [`Self::basis_reduction`] to perform the entire reduction in exact arithmetic.
    pub fn basis_reduction_approximate(system: &[Self], delta: f64) -> Option<Vec<Vector<Z>>> {
        let mut result = system.to_vec();
        Self::reduce_lll_with_gram(&mut result, delta)?;
        Some(result)
    }

    /// Reduce as in [`Self::basis_reduction_approximate`], keeping a prefix
    /// whose integer span contains every lattice vector of squared norm at
    /// most `max_norm_squared`. The prefix may also contain longer vectors.
    pub fn basis_reduction_with_removal(
        system: &[Self],
        delta: f64,
        max_norm_squared: &Integer,
    ) -> Option<Vec<Self>> {
        let mut result = system.to_vec();
        let gram = Self::reduce_lll_with_gram(&mut result, delta)?;
        // If i is the last nonzero coefficient of a lattice vector in
        // this basis, its projection orthogonal to the preceding rows is
        // a nonzero integer multiple of b*_i. Compare ||b*_i||² = D[i]/D[i-1]
        // exactly, and remove only a suffix, even when the norms decrease.
        let one = Integer::one();
        for i in (0..gram.len()).rev() {
            let prior = if i == 0 { &one } else { &gram[i - 1][i - 1] };
            if gram[i][i] <= prior * max_norm_squared {
                break;
            }
            result.pop();
        }
        Some(result)
    }

    // Keep the exact Gram data already computed during verification or
    // repair so callers can bound short vectors without a second elimination.
    fn reduce_lll_with_gram(system: &mut [Self], delta: f64) -> Option<Vec<Vec<Integer>>> {
        if !(0.25..1.0).contains(&delta) {
            return None;
        }

        let width = system.first().map_or(0, Vector::len);
        if system.len() > width || system.iter().any(|vector| vector.len() != width) {
            return None;
        }

        let exact_delta = Rational::try_from(delta).ok()?;
        // A partially reduced basis can be much better conditioned than the input.
        const PASSES: usize = 3;
        for pass in 1..=PASSES {
            if Self::approximate_lll_pass(system, delta).is_none() {
                break;
            }
            if pass < PASSES
                && let Some(gram) = Self::verified_lll_gram(system, &exact_delta)
            {
                return Some(gram);
            }
        }
        Self::exact_lll_pass(system, &exact_delta)
    }

    fn approximate_lll_pass(result: &mut [Self], delta: f64) -> Option<()> {
        let dimension = result.len();
        let mut k = 1;
        let mut iterations = 0;
        let iteration_limit = dimension.saturating_mul(dimension).saturating_mul(100);
        let refresh_interval = dimension.saturating_mul(10).max(1);
        let (mut mu, mut norms) = Self::approximate_gram_schmidt(result)?;

        while k < dimension {
            iterations += 1;
            if iterations > iteration_limit {
                return None;
            }

            for j in (0..k).rev() {
                let approximate_multiple = mu[k * dimension + j].round();
                if approximate_multiple.abs() < 1.0 {
                    continue;
                }
                if !approximate_multiple.is_finite() {
                    return None;
                }
                // Even above 2^53 the rounded f64 denotes an exact integer.
                // A later pass corrects any low bits lost in the projection.
                let multiple = if approximate_multiple.abs() < (1_u64 << 63) as f64 {
                    Integer::from(approximate_multiple as i64)
                } else {
                    Integer::from_f64(approximate_multiple)
                };
                Self::lll_sub_multiple(result, k, j, &multiple);
                for i in 0..j {
                    mu[k * dimension + i] -= approximate_multiple * mu[j * dimension + i];
                }
                mu[k * dimension + j] -= approximate_multiple;
            }

            let adjacent_mu = mu[k * dimension + k - 1];
            let lovasz = (delta - adjacent_mu.powi(2)) * norms[k - 1];
            if norms[k] >= lovasz {
                k += 1;
            } else {
                result.swap(k, k - 1);

                for j in 0..k - 1 {
                    mu.swap(k * dimension + j, (k - 1) * dimension + j);
                }

                let combined_norm = norms[k] + adjacent_mu.powi(2) * norms[k - 1];
                if !combined_norm.is_normal() {
                    return None;
                }
                let updated_mu = adjacent_mu * norms[k - 1] / combined_norm;
                norms[k] = norms[k] * norms[k - 1] / combined_norm;
                norms[k - 1] = combined_norm;
                mu[k * dimension + k - 1] = updated_mu;

                for i in k + 1..dimension {
                    let old_upper = mu[i * dimension + k];
                    let updated_upper = mu[i * dimension + k - 1] - adjacent_mu * old_upper;
                    mu[i * dimension + k] = updated_upper;
                    mu[i * dimension + k - 1] = old_upper + updated_mu * updated_upper;
                }

                k = 1.max(k - 1);
            }

            if iterations % refresh_interval == 0 {
                (mu, norms) = Self::approximate_gram_schmidt(result)?;
            }
        }

        Some(())
    }

    /// Apply LLL basis reduction using fraction-free integer arithmetic.
    /// The input rows must be linearly independent.
    /// `delta` should be a constant between `1/4` and `1`. The most commonly used value is `3/4`.
    pub fn basis_reduction(system: &[Self], delta: Rational) -> Vec<Vector<Z>> {
        let mut res = system.to_vec();
        Self::exact_lll_pass(&mut res, &delta).expect("LLL requires a linearly independent basis");
        res
    }
}

impl<F: Ring> Index<u32> for Vector<F> {
    type Output = F::Element;

    /// Get the `i`th entry of the vector.
    #[inline]
    fn index(&self, index: u32) -> &Self::Output {
        &self.data[index as usize]
    }
}

impl<F: Ring> IndexMut<u32> for Vector<F> {
    /// Get the `i`th entry of the vector.
    #[inline]
    fn index_mut(&mut self, index: u32) -> &mut F::Element {
        &mut self.data[index as usize]
    }
}

impl<F: Ring> Index<usize> for Vector<F> {
    type Output = F::Element;

    /// Get the `i`th entry of the vector.
    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

impl<F: Ring> IndexMut<usize> for Vector<F> {
    /// Get the `i`th entry of the vector.
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut F::Element {
        &mut self.data[index]
    }
}

impl<F: Ring> Display for Vector<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        PrintOptions::from_fmt(f)
            .write_value(self, PrintState::from_fmt(f), f)
            .map(|_| ())
    }
}

impl<F: Ring> Add<&Vector<F>> for &Vector<F> {
    type Output = Vector<F>;

    /// Add two vectors.
    fn add(self, rhs: &Vector<F>) -> Self::Output {
        assert_eq!(
            self.field, rhs.field,
            "Cannot combine different scalar domains"
        );
        if self.data.len() != rhs.data.len() {
            panic!(
                "Cannot add vectors of different dimensions: {}  vs {}",
                self.data.len(),
                rhs.data.len()
            );
        }

        let mut m = self.new_zero();
        for (c, (a, b)) in m.data.iter_mut().zip(self.data.iter().zip(rhs.data.iter())) {
            *c = self.field.add(a, b);
        }

        m
    }
}

impl<F: Ring> AddAssign<&Vector<F>> for Vector<F> {
    ///Add two vectors in place.
    fn add_assign(&mut self, rhs: &Vector<F>) {
        assert_eq!(
            self.field, rhs.field,
            "Cannot combine different scalar domains"
        );
        if self.data.len() != rhs.data.len() {
            panic!(
                "Cannot add vectors of different dimensions: {}  vs {}",
                self.data.len(),
                rhs.data.len()
            );
        }

        for (a, b) in self.data.iter_mut().zip(rhs.data.iter()) {
            self.field.add_assign(a, b);
        }
    }
}

impl<F: Ring> Sub<&Vector<F>> for &Vector<F> {
    type Output = Vector<F>;

    /// Subtract two vectors.
    fn sub(self, rhs: &Vector<F>) -> Self::Output {
        assert_eq!(
            self.field, rhs.field,
            "Cannot combine different scalar domains"
        );
        if self.data.len() != rhs.data.len() {
            panic!(
                "Cannot subtract vectors of different dimensions: {}  vs {}",
                self.data.len(),
                rhs.data.len()
            );
        }

        let mut m = self.new_zero();
        for (c, (a, b)) in m.data.iter_mut().zip(self.data.iter().zip(rhs.data.iter())) {
            *c = self.field.sub(a, b);
        }

        m
    }
}

impl<F: Ring> SubAssign<&Vector<F>> for Vector<F> {
    fn sub_assign(&mut self, rhs: &Vector<F>) {
        assert_eq!(
            self.field, rhs.field,
            "Cannot combine different scalar domains"
        );
        if self.data.len() != rhs.data.len() {
            panic!(
                "Cannot subtract vectors of different dimensions: {}  vs {}",
                self.data.len(),
                rhs.data.len()
            );
        }

        for (a, b) in self.data.iter_mut().zip(rhs.data.iter()) {
            self.field.sub_assign(a, b);
        }
    }
}

impl<F: Ring> Neg for Vector<F> {
    type Output = Vector<F>;

    /// Negate each entry of the vector.
    fn neg(mut self) -> Self::Output {
        for e in &mut self.data {
            *e = self.field.neg(&*e);
        }

        self
    }
}

/// A matrix with entries that are elements of a ring `F`.
/// A vector can be represented as a matrix with one row or one column.
///
/// # Examples
///
/// ```
/// # use numerica::domains::rational::Q;
/// # use numerica::tensors::matrix::Matrix;
/// let a = Matrix::from_linear(vec![3.into(), 2.into(), 15.into(), 4.into()], 2, 2, Q).unwrap();
/// let inv = a.inv().unwrap();
/// assert_eq!(&a * &inv, Matrix::identity(2, Q));
/// ```
#[derive(Clone, Hash, PartialEq, Eq, Debug)]
pub struct Matrix<F: Ring> {
    pub(crate) data: Vec<F::Element>,
    pub(crate) nrows: u32,
    pub(crate) ncols: u32,
    pub(crate) field: F,
}

impl<F: Ring> Matrix<F> {
    /// Create a new zeroed matrix with `nrows` rows and `ncols` columns.
    pub fn new(nrows: u32, ncols: u32, field: F) -> Matrix<F> {
        Matrix {
            data: (0..(nrows as usize)
                .checked_mul(ncols as usize)
                .expect("Matrix dimensions overflow"))
                .map(|_| field.zero())
                .collect(),
            nrows,
            ncols,
            field,
        }
    }

    /// Create a new square matrix with `nrows` rows and ones on the main diagonal and zeroes elsewhere.
    pub fn identity(nrows: u32, field: F) -> Matrix<F> {
        Matrix {
            data: (0..(nrows as usize)
                .checked_mul(nrows as usize)
                .expect("Matrix dimensions overflow"))
                .map(|i| {
                    if i % nrows as usize == i / nrows as usize {
                        field.one()
                    } else {
                        field.zero()
                    }
                })
                .collect(),
            nrows,
            ncols: nrows,
            field,
        }
    }

    /// Create a new matrix with the scalars `diag` on the main diagonal and zeroes elsewhere.
    pub fn eye(diag: &[F::Element], field: F) -> Matrix<F> {
        let mut m = Matrix::new(diag.len() as u32, diag.len() as u32, field);
        for (i, e) in diag.iter().enumerate() {
            m[(i as u32, i as u32)] = e.clone();
        }
        m
    }

    /// Create a new column vector from a list of scalars.
    pub fn new_vec(data: Vec<F::Element>, field: F) -> Matrix<F> {
        Matrix {
            nrows: data.len() as u32,
            ncols: 1,
            data,
            field,
        }
    }

    /// Convert a linear representation of a matrix to a `Matrix`.
    pub fn from_linear(
        data: Vec<F::Element>,
        nrows: u32,
        ncols: u32,
        field: F,
    ) -> Result<Matrix<F>, String> {
        if Some(data.len()) == (nrows as usize).checked_mul(ncols as usize) {
            Ok(Matrix {
                data,
                nrows,
                ncols,
                field,
            })
        } else {
            Err(format!(
                "Data length does not match matrix dimensions: {} vs ({},{})",
                data.len(),
                nrows,
                ncols
            ))
        }
    }

    /// Create a new matrix from a 2-dimensional vector of scalars.
    pub fn from_nested_vec(matrix: Vec<Vec<F::Element>>, field: F) -> Result<Matrix<F>, String> {
        let mut data = vec![];

        let rows = u32::try_from(matrix.len()).map_err(|_| "Too many matrix rows")?;
        let cols = matrix.first().map(|r| r.len()).unwrap_or(0);
        let ncols = u32::try_from(cols).map_err(|_| "Too many matrix columns")?;

        for d in matrix {
            if d.len() != cols {
                return Err("Matrix is not rectangular".to_string());
            }

            data.extend(d);
        }

        Ok(Matrix {
            nrows: rows,
            ncols,
            data,
            field,
        })
    }

    /// Return the number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows as usize
    }

    /// Return the number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols as usize
    }

    /// Return the field of the matrix entries.
    pub fn field(&self) -> &F {
        &self.field
    }

    /// Return an iterator over all rows, including empty rows when there are zero columns.
    pub fn row_iter(
        &self,
    ) -> impl DoubleEndedIterator<Item = &[F::Element]> + ExactSizeIterator + Clone {
        (0..self.nrows as usize).map(|row| {
            let start = row * self.ncols as usize;
            &self.data[start..start + self.ncols as usize]
        })
    }

    /// Return true iff every entry in the matrix is zero.
    pub fn is_zero(&self) -> bool {
        self.data.iter().all(|e| self.field.is_zero(e))
    }

    /// Return true iff every non- main diagonal entry in the matrix is zero.
    pub fn is_diagonal(&self) -> bool {
        self.data.iter().enumerate().all(|(i, e)| {
            i % self.ncols as usize == i / self.ncols as usize || self.field.is_zero(e)
        })
    }

    /// Transpose the matrix.
    pub fn transpose(&self) -> Matrix<F> {
        if self.nrows == 1 || self.ncols == 1 {
            return Matrix {
                nrows: self.ncols,
                ncols: self.nrows,
                data: self.data.clone(),
                field: self.field.clone(),
            };
        }

        let mut m = Matrix::new(self.ncols, self.nrows, self.field.clone());
        for i in 0..self.nrows {
            for j in 0..self.ncols {
                m[(j, i)] = self[(i, j)].clone();
            }
        }
        m
    }

    /// Return the underlying vector of scalars.
    pub fn into_vec(self) -> Vec<F::Element> {
        self.data
    }

    /// Transpose the matrix in-place.
    pub fn into_transposed(mut self) -> Matrix<F> {
        if self.nrows == 1 || self.ncols == 1 {
            (self.nrows, self.ncols) = (self.ncols, self.nrows);
            return self;
        }

        if self.nrows == self.ncols {
            for i in 0..self.nrows {
                for j in 0..i {
                    self.data.swap(
                        i as usize * self.ncols as usize + j as usize,
                        j as usize * self.ncols as usize + i as usize,
                    );
                }
            }

            (self.nrows, self.ncols) = (self.ncols, self.nrows);
            self
        } else {
            let mut m = Matrix::new(self.ncols, self.nrows, self.field.clone());
            for i in 0..self.nrows {
                for j in 0..self.ncols {
                    m[(j, i)] = std::mem::replace(&mut self[(i, j)], m.field.zero());
                }
            }
            m
        }
    }

    // Swap the i-th row with the j-th row, starting at column `start`.
    pub fn swap_rows(&mut self, mut i: u32, mut j: u32, start: u32) {
        assert!(
            i < self.nrows && j < self.nrows && start <= self.ncols,
            "Matrix index out of bounds"
        );
        if i == j {
            return;
        }

        if i > j {
            (i, j) = (j, i);
        }

        let (a, b) = self.data.split_at_mut(j as usize * self.ncols as usize);

        a[i as usize * self.ncols as usize + start as usize
            ..(i as usize + 1) * self.ncols as usize]
            .swap_with_slice(&mut b[start as usize..self.ncols as usize]);
    }

    // Swap the i-th column with the j-th column.
    pub fn swap_cols(&mut self, i: u32, j: u32) {
        assert!(
            i < self.ncols && j < self.ncols,
            "Matrix column out of bounds"
        );
        if i == j {
            return;
        }

        for k in 0..self.nrows {
            self.data.swap(
                k as usize * self.ncols as usize + i as usize,
                k as usize * self.ncols as usize + j as usize,
            );
        }
    }

    /// Multiply the scalar `e` to each entry of the matrix.
    pub fn mul_scalar(&self, e: &F::Element) -> Matrix<F> {
        Matrix {
            data: self.data.iter().map(|ee| self.field.mul(ee, e)).collect(),
            nrows: self.nrows,
            ncols: self.ncols,
            field: self.field.clone(),
        }
    }

    /// Return a row-first iterator over the entries of the matrix.
    pub fn iter(&self) -> std::slice::Iter<'_, F::Element> {
        self.data.iter()
    }

    /// Apply a function `f` to each entry of the matrix.
    pub fn map<G: Ring>(&self, f: impl Fn(&F::Element) -> G::Element, field: G) -> Matrix<G> {
        Matrix {
            data: self.data.iter().map(f).collect(),
            nrows: self.nrows,
            ncols: self.ncols,
            field,
        }
    }

    /// Get the squared Euclidean norm of the matrix.
    pub fn norm_squared(&self) -> F::Element {
        let mut norm = self.field.zero();
        for d in &self.data {
            self.field.add_mul_assign(&mut norm, d, d);
        }
        norm
    }

    /// Convert a matrix that is a row or column vector into a [Vector].
    /// Will panic if the input is not vector-like.
    pub fn into_vector(self) -> Vector<F> {
        if self.nrows != 1 && self.ncols != 1 {
            panic!("The matrix is not a vector");
        }

        Vector {
            data: self.data,
            field: self.field,
        }
    }

    /// Convert the matrix into a sparse matrix in CSR format.
    pub fn to_sparse(&self) -> SparseMatrix<F> {
        let mut values = vec![];
        let mut col_idcs = vec![];
        let mut row_idcs = vec![0];

        for row in self.row_iter() {
            for (col, val) in row.iter().enumerate() {
                if !self.field.is_zero(val) {
                    values.push(val.clone());
                    col_idcs.push(col as u32);
                }
            }
            row_idcs.push(values.len());
        }

        SparseMatrix::from_csr(
            self.nrows,
            self.ncols,
            values,
            row_idcs,
            col_idcs,
            self.field.clone(),
        )
    }

    fn augmented_width(&self, matrix: &Matrix<F>) -> Result<u32, MatrixError<F>> {
        if self.nrows != matrix.nrows {
            return Err(MatrixError::ShapeMismatch);
        }
        if self.field != matrix.field {
            return Err(MatrixError::FieldMismatch);
        }
        self.ncols
            .checked_add(matrix.ncols)
            .ok_or(MatrixError::ShapeMismatch)
    }

    /// Augment the matrix with another matrix, e.g. create `[A B]` from matrix `A` and `B`.
    ///
    /// Returns an error for different row counts or scalar domains, or if the
    /// combined column count overflows.
    pub fn augment(&self, matrix: &Matrix<F>) -> Result<Matrix<F>, MatrixError<F>> {
        let ncols = self.augmented_width(matrix)?;
        let len = self
            .data
            .len()
            .checked_add(matrix.data.len())
            .ok_or(MatrixError::ShapeMismatch)?;
        let mut data = Vec::with_capacity(len);
        for (left, right) in self.row_iter().zip(matrix.row_iter()) {
            data.extend_from_slice(left);
            data.extend_from_slice(right);
        }
        Ok(Matrix {
            data,
            nrows: self.nrows,
            ncols,
            field: self.field.clone(),
        })
    }

    /// Split the matrix into two matrices at the `index`-th column.
    /// The index may range from zero through the number of columns, inclusive;
    /// a split at either boundary produces a matrix with zero columns.
    pub fn split_col(&self, index: u32) -> Result<(Matrix<F>, Matrix<F>), MatrixError<F>> {
        if index > self.ncols {
            return Err(MatrixError::ShapeMismatch);
        }

        let mut m1 = Matrix::new(self.nrows, index, self.field.clone());
        let mut m2 = Matrix::new(self.nrows, self.ncols - index, self.field.clone());
        for (row, values) in self.row_iter().enumerate() {
            let (left, right) = values.split_at(index as usize);
            let left_start = row * m1.ncols as usize;
            let right_start = row * m2.ncols as usize;
            m1.data[left_start..left_start + left.len()].clone_from_slice(left);
            m2.data[right_start..right_start + right.len()].clone_from_slice(right);
        }

        Ok((m1, m2))
    }

    /// Compute the determinant of the matrix.
    pub fn det(&self) -> Result<F::Element, MatrixError<F>> {
        if self.nrows != self.ncols {
            Err(MatrixError::NotSquare)?;
        }

        let f = &self.field;
        match self.nrows {
            0 => Ok(f.one()),
            1 => Ok(self.data[0].clone()),
            2 => Ok(f.sub(
                &f.mul(&self.data[0], &self.data[3]),
                &f.mul(&self.data[1], &self.data[2]),
            )),
            3 => {
                let m0 = f.mul(
                    &self.data[0],
                    &f.sub(
                        &f.mul(&self.data[4], &self.data[8]),
                        &f.mul(&self.data[5], &self.data[7]),
                    ),
                );
                let m1 = f.mul(
                    &self.data[1],
                    &f.sub(
                        &f.mul(&self.data[5], &self.data[6]),
                        &f.mul(&self.data[3], &self.data[8]),
                    ),
                );
                let m2 = f.mul(
                    &self.data[2],
                    &f.sub(
                        &f.mul(&self.data[3], &self.data[7]),
                        &f.mul(&self.data[4], &self.data[6]),
                    ),
                );

                Ok(f.add(&f.add(&m0, &m1), &m2))
            }
            _ => {
                // Bareiss fraction-free determinant algorithm
                let mut m = self.clone();
                let mut flip_sign = false;

                for k in 0..self.nrows - 1 {
                    if self.field.is_zero(&m[(k, k)]) {
                        let mut pivot_row = k;
                        while pivot_row < self.nrows && self.field.is_zero(&m[(pivot_row, k)]) {
                            pivot_row += 1;
                        }

                        if pivot_row == self.nrows {
                            return Ok(self.field.zero());
                        }

                        m.swap_rows(k, pivot_row, k);
                        flip_sign = !flip_sign;
                    }

                    for i in k + 1..self.nrows {
                        for j in k + 1..self.ncols {
                            let val = f.sub(
                                &f.mul(&m[(i, j)], &m[(k, k)]),
                                &f.mul(&m[(i, k)], &m[(k, j)]),
                            );

                            if k > 0 {
                                m[(i, j)] =
                                    f.try_div(&val, &m[(k - 1, k - 1)]).unwrap_or_else(|| {
                                        panic!(
                                            "Inexact division in determinant calculation of {}",
                                            self
                                        )
                                    });
                            } else {
                                m[(i, j)] = val;
                            }
                        }
                    }
                }

                let det = m[(self.nrows - 1, self.nrows - 1)].clone();
                if flip_sign { Ok(f.neg(&det)) } else { Ok(det) }
            }
        }
    }
}

impl<F: Ring> SelfRing for Matrix<F> {
    /// Returns `true` iff the matrix is the identity matrix.
    fn is_one(&self) -> bool {
        if self.nrows != self.ncols {
            return false;
        }

        self.data.iter().enumerate().all(|(i, e)| {
            if i % self.ncols as usize == i / self.ncols as usize {
                self.field.is_one(e)
            } else {
                self.field.is_zero(e)
            }
        })
    }

    fn is_zero(&self) -> bool {
        self.data.iter().all(|x| self.field.is_zero(x))
    }

    fn format<W: std::fmt::Write>(
        &self,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        Grid::matrix(self, opts.pretty_matrix).write_legacy(opts, state, f)
    }
}

impl<F: Ring> InternalOrdering for Matrix<F> {
    fn internal_cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.nrows, self.ncols)
            .cmp(&(other.nrows, other.ncols))
            .then_with(|| self.data.internal_cmp(&other.data))
    }
}

impl<F: Ring> Index<u32> for Matrix<F> {
    type Output = [F::Element];

    /// Get the `index`th row of the matrix.
    #[inline]
    fn index(&self, index: u32) -> &Self::Output {
        assert!(index < self.nrows, "Matrix row out of bounds");
        &self.data[index as usize * self.ncols as usize..(index as usize + 1) * self.ncols as usize]
    }
}

impl<F: Ring> Index<(u32, u32)> for Matrix<F> {
    type Output = F::Element;

    /// Get the `i`th row and `j`th column of the matrix, where `index=(i,j)`.
    #[inline]
    fn index(&self, index: (u32, u32)) -> &Self::Output {
        assert!(
            index.0 < self.nrows && index.1 < self.ncols,
            "Matrix index out of bounds"
        );
        &self.data[index.0 as usize * self.ncols as usize + index.1 as usize]
    }
}

impl<F: Ring> IndexMut<(u32, u32)> for Matrix<F> {
    /// Get the `i`th row and `j`th column of the matrix, where `index=(i,j)`.
    #[inline]
    fn index_mut(&mut self, index: (u32, u32)) -> &mut F::Element {
        assert!(
            index.0 < self.nrows && index.1 < self.ncols,
            "Matrix index out of bounds"
        );
        &mut self.data[index.0 as usize * self.ncols as usize + index.1 as usize]
    }
}

impl<F: Ring> Display for Matrix<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        PrintOptions::from_fmt(f)
            .write_value(self, PrintState::from_fmt(f), f)
            .map(|_| ())
    }
}

impl<F: Ring> Add<&Matrix<F>> for &Matrix<F> {
    type Output = Matrix<F>;

    /// Add two matrices.
    fn add(self, rhs: &Matrix<F>) -> Self::Output {
        assert_eq!(
            self.field, rhs.field,
            "Cannot combine different scalar domains"
        );
        if self.nrows != rhs.nrows || self.ncols != rhs.ncols {
            panic!(
                "Cannot add matrices of different dimensions: ({},{}) vs ({},{})",
                self.nrows, self.ncols, rhs.nrows, rhs.ncols
            );
        }

        let mut m = Matrix::new(self.nrows, self.ncols, self.field.clone());
        for (c, (a, b)) in m.data.iter_mut().zip(self.data.iter().zip(rhs.data.iter())) {
            *c = self.field.add(a, b);
        }

        m
    }
}

impl<F: Ring> AddAssign<&Matrix<F>> for Matrix<F> {
    ///Add two matrices in place.
    fn add_assign(&mut self, rhs: &Matrix<F>) {
        assert_eq!(
            self.field, rhs.field,
            "Cannot combine different scalar domains"
        );
        if self.nrows != rhs.nrows || self.ncols != rhs.ncols {
            panic!(
                "Cannot add matrices of different dimensions: ({},{}) vs ({},{})",
                self.nrows, self.ncols, rhs.nrows, rhs.ncols
            );
        }

        for (a, b) in self.data.iter_mut().zip(rhs.data.iter()) {
            self.field.add_assign(a, b);
        }
    }
}

impl<F: Ring> Sub<&Matrix<F>> for &Matrix<F> {
    type Output = Matrix<F>;

    /// Subtract two matrices.
    fn sub(self, rhs: &Matrix<F>) -> Self::Output {
        assert_eq!(
            self.field, rhs.field,
            "Cannot combine different scalar domains"
        );
        if self.nrows != rhs.nrows || self.ncols != rhs.ncols {
            panic!(
                "Cannot add matrices of different dimensions: ({},{}) vs ({},{})",
                self.nrows, self.ncols, rhs.nrows, rhs.ncols
            );
        }

        let mut m = Matrix::new(self.nrows, self.ncols, self.field.clone());
        for (c, (a, b)) in m.data.iter_mut().zip(self.data.iter().zip(rhs.data.iter())) {
            *c = self.field.sub(a, b);
        }

        m
    }
}

impl<F: Ring> SubAssign<&Matrix<F>> for Matrix<F> {
    ///Add two matrices in place.
    fn sub_assign(&mut self, rhs: &Matrix<F>) {
        assert_eq!(
            self.field, rhs.field,
            "Cannot combine different scalar domains"
        );
        if self.nrows != rhs.nrows || self.ncols != rhs.ncols {
            panic!(
                "Cannot add matrices of different dimensions: ({},{}) vs ({},{})",
                self.nrows, self.ncols, rhs.nrows, rhs.ncols
            );
        }

        for (a, b) in self.data.iter_mut().zip(rhs.data.iter()) {
            self.field.sub_assign(a, b);
        }
    }
}

impl<F: Ring> Mul<&Matrix<F>> for &Matrix<F> {
    type Output = Matrix<F>;

    /// Multiply two matrices.
    fn mul(self, rhs: &Matrix<F>) -> Self::Output {
        assert_eq!(
            self.field, rhs.field,
            "Cannot combine different scalar domains"
        );
        if self.ncols != rhs.nrows {
            panic!(
                "Cannot multiply matrices because of a dimension mismatch: ({},{}) vs ({},{})",
                self.nrows, self.ncols, rhs.nrows, rhs.ncols
            );
        }

        let mut m = Matrix::new(self.nrows, rhs.ncols, self.field.clone());

        for i in 0..self.nrows {
            for j in 0..rhs.ncols {
                let sum = &mut m[(i, j)];
                for k in 0..self.ncols {
                    self.field.add_mul_assign(sum, &self[(i, k)], &rhs[(k, j)]);
                }
            }
        }

        m
    }
}

impl<F: Ring> MulAssign<&Matrix<F>> for Matrix<F> {
    ///Multiply two matrices in place.
    fn mul_assign(&mut self, rhs: &Matrix<F>) {
        *self = &*self * rhs;
    }
}

impl<F: Ring> Neg for Matrix<F> {
    type Output = Matrix<F>;

    /// Negate each entry of the matrix.
    fn neg(mut self) -> Self::Output {
        for e in &mut self.data {
            *e = self.field.neg(&*e);
        }

        self
    }
}

impl<'a, F: Ring> IntoIterator for &'a Matrix<F> {
    type Item = &'a F::Element;
    type IntoIter = std::slice::Iter<'a, F::Element>;

    /// Create a row-major iterator over the matrix.
    fn into_iter(self) -> Self::IntoIter {
        self.data.iter()
    }
}

/// Errors that can occur when performing matrix operations.
#[derive(Debug)]
pub enum MatrixError<F: Ring> {
    Underdetermined {
        rank: u32,
        row_reduced_augmented_matrix: Matrix<F>,
    },
    Inconsistent,
    NotSquare,
    Singular,
    ShapeMismatch,
    FieldMismatch,
    RightHandSideIsNotVector,
    ResultNotInDomain,
}

impl<F: Ring> std::fmt::Display for MatrixError<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MatrixError::Underdetermined {
                rank,
                row_reduced_augmented_matrix,
            } => {
                writeln!(f, "The system is underdetermined with rank {rank}")?;
                writeln!(
                    f,
                    "\nRow reduced augmented matrix:\n{row_reduced_augmented_matrix}"
                )
            }
            MatrixError::Inconsistent => write!(f, "The system is inconsistent"),
            MatrixError::NotSquare => write!(f, "The matrix is not square"),
            MatrixError::Singular => write!(f, "The matrix is singular"),
            MatrixError::FieldMismatch => write!(f, "The scalar domains do not match"),
            MatrixError::ShapeMismatch => write!(f, "The shape of the matrix is not compatible"),
            MatrixError::RightHandSideIsNotVector => {
                write!(f, "The right-hand side is not a vector")
            }
            MatrixError::ResultNotInDomain => write!(
                f,
                "The result does not belong to the same domain as the matrix."
            ),
        }
    }
}

impl<F: Ring> std::error::Error for MatrixError<F> {}

impl<F: EuclideanDomain> Matrix<F> {
    /// Get the content of the matrix, i.e. the gcd of all entries.
    pub fn content(&self) -> F::Element {
        let mut gcd = self.field.zero();
        for e in &self.data {
            gcd = self.field.gcd(&gcd, e);
        }

        gcd
    }

    /// Divide each entry in the matrix by the scalar `e`.
    pub fn div_scalar(&self, e: &F::Element) -> Matrix<F> {
        Matrix {
            data: self
                .data
                .iter()
                .map(|ee| {
                    let (q, r) = self.field.quot_rem(ee, e);
                    assert_eq!(r, self.field.zero());
                    q
                })
                .collect(),
            nrows: self.nrows,
            ncols: self.ncols,
            field: self.field.clone(),
        }
    }

    /// Construct the same matrix, but with the content removed.
    pub fn primitive_part(&self) -> Matrix<F> {
        let c = self.content();
        if self.field.is_one(&c) {
            self.clone()
        } else {
            self.div_scalar(&c)
        }
    }
}

impl<F: Field> Matrix<F> {
    /// Compute the inverse of a square matrix, if it exists.
    /// Otherwise, this function returns `MatrixError::Singular`.
    pub fn inv(&self) -> Result<Self, MatrixError<F>> {
        if self.nrows != self.ncols {
            Err(MatrixError::NotSquare)?;
        }

        // hardcode options for 1x1, 2x2 and 3x3 matrices
        let f = &self.field;
        if self.nrows == 1 {
            if f.is_zero(&self.data[0]) {
                return Err(MatrixError::Singular);
            }

            return Ok(Matrix {
                nrows: 1,
                ncols: 1,
                data: vec![f.inv(&self.data[0])],
                field: f.clone(),
            });
        }

        if self.nrows == 2 {
            let d = self.field.sub(
                &f.mul(&self.data[0], &self.data[3]),
                &f.mul(&self.data[1], &self.data[2]),
            );

            if self.field.is_zero(&d) {
                return Err(MatrixError::Singular);
            }

            let d_inv = self.field.inv(&d);
            return Ok(Matrix {
                nrows: 2,
                ncols: 2,
                data: vec![
                    f.mul(&self.data[3], &d_inv),
                    f.mul(&f.neg(&self.data[1]), &d_inv),
                    f.mul(&f.neg(&self.data[2]), &d_inv),
                    f.mul(&self.data[0], &d_inv),
                ],
                field: f.clone(),
            });
        }

        if self.nrows == 3 {
            #[inline(always)]
            fn sub_mul_mul<F: Field>(
                f: &F,
                r: &[F::Element],
                a: usize,
                b: usize,
                c: usize,
                d: usize,
            ) -> F::Element {
                f.sub(&f.mul(&r[a], &r[b]), &f.mul(&r[c], &r[d]))
            }

            let mut m = Matrix {
                nrows: 3,
                ncols: 3,
                data: vec![
                    sub_mul_mul(f, &self.data, 4, 8, 5, 7),
                    sub_mul_mul(f, &self.data, 2, 7, 1, 8),
                    sub_mul_mul(f, &self.data, 1, 5, 2, 4),
                    sub_mul_mul(f, &self.data, 5, 6, 3, 8),
                    sub_mul_mul(f, &self.data, 0, 8, 2, 6),
                    sub_mul_mul(f, &self.data, 2, 3, 0, 5),
                    sub_mul_mul(f, &self.data, 3, 7, 4, 6),
                    sub_mul_mul(f, &self.data, 1, 6, 0, 7),
                    sub_mul_mul(f, &self.data, 0, 4, 1, 3),
                ],
                field: f.clone(),
            };

            let d = f.add(
                &f.mul(&self.data[0], &m.data[0]),
                &f.add(
                    &f.mul(&self.data[1], &m.data[3]),
                    &f.mul(&self.data[2], &m.data[6]),
                ),
            );

            if self.field.is_zero(&d) {
                return Err(MatrixError::Singular);
            }

            let d_inv = self.field.inv(&d);
            for e in &mut m.data {
                *e = f.mul(&*e, &d_inv);
            }
            return Ok(m);
        }

        // use Gaussian elimination with an augmented matrix to find the inverse
        let mut m = Matrix::new(self.nrows, self.nrows * 2, self.field.clone());
        for r in 0..self.nrows {
            for c in 0..self.ncols {
                m[(r, c)] = self[(r, c)].clone();
            }
            m[(r, self.nrows + r)] = self.field.one();
        }

        if m.partial_row_reduce(self.ncols) < self.nrows {
            return Err(MatrixError::Singular);
        }
        m.back_substitute_rhs(self.ncols);

        for r in 0..self.nrows {
            for c in 0..self.ncols {
                m.data[r as usize * self.ncols as usize + c as usize] = std::mem::replace(
                    &mut m.data
                        [r as usize * 2 * self.ncols as usize + self.ncols as usize + c as usize],
                    self.field.zero(),
                );
            }
        }

        m.ncols = self.ncols;
        m.data.truncate(m.nrows as usize * m.ncols as usize);

        Ok(m)
    }

    /// Compute the determinant of the matrix in-place.
    pub fn det_in_place(&mut self) -> Result<F::Element, MatrixError<F>> {
        if self.nrows != self.ncols {
            Err(MatrixError::NotSquare)?;
        }

        let (rank, odd_swaps) = self.partial_row_reduce_with_swaps(self.nrows);
        if self.nrows != rank {
            return Ok(self.field.zero());
        }

        let mut det = self.field.one();
        for x in 0..self.nrows {
            self.field
                .mul_assign(&mut det, &self.data[(x + self.nrows * x) as usize]);
        }

        if odd_swaps {
            Ok(self.field.neg(&det))
        } else {
            Ok(det)
        }
    }

    /// Write the first `max_col` columns of the matrix in (non-reduced) echelon form.
    /// Returns the matrix rank.
    pub fn partial_row_reduce(&mut self, max_col: u32) -> u32 {
        self.partial_row_reduce_with_swaps(max_col).0
    }

    /// Return the rank and whether row reduction made an odd number of swaps.
    fn partial_row_reduce_with_swaps(&mut self, max_col: u32) -> (u32, bool) {
        if self.nrows == 0 {
            return (0, false);
        }
        let zero = self.field.zero();

        let mut i = 0;
        let mut odd_swaps = false;
        for j in 0..max_col.min(self.ncols) {
            if self.field.is_zero(&self[(i, j)]) {
                // Select a non-zero pivot.
                for k in i + 1..self.nrows {
                    if !self.field.is_zero(&self[(k, j)]) {
                        self.swap_rows(i, k, j);
                        odd_swaps = !odd_swaps;
                        break;
                    }
                }

                // zero column found
                if self.field.is_zero(&self[(i, j)]) {
                    continue;
                }
            }
            if i + 1 == self.nrows {
                // no rows below the last pivot
                i += 1;
                break;
            }

            let inv_x = self.field.inv(&self[(i, j)]);
            let ncols = self.ncols as usize;
            for k in i + 1..self.nrows {
                if !self.field.is_zero(&self[(k, j)]) {
                    let s = self.field.mul(&self[(k, j)], &inv_x);
                    self[(k, j)] = zero.clone();

                    // borrow the pivot row and row `k > i` at the same time
                    let (top, bottom) = self.data.split_at_mut(k as usize * ncols);
                    let pivot_row = &top[i as usize * ncols..(i as usize + 1) * ncols];
                    let row = &mut bottom[..ncols];
                    for l in j as usize + 1..ncols {
                        self.field.sub_mul_assign(&mut row[l], &pivot_row[l], &s);
                    }
                }
            }

            i += 1;
        }

        (i, odd_swaps)
    }

    /// Create a row-reduced matrix from a matrix in echelon form.
    pub fn back_substitution(&mut self, mut max_col: u32) {
        max_col = max_col.min(self.ncols);
        let field = self.field.clone();
        for i in (0..self.nrows).rev() {
            if let Some(j) = (0..max_col).find(|&j| !self.field.is_zero(&self[(i, j)])) {
                if !field.is_one(&self[(i, j)]) {
                    let inv_x = field.inv(&self[(i, j)]);

                    for k in j..self.ncols {
                        field.mul_assign(&mut self[(i, k)], &inv_x);
                    }
                }

                let ncols = self.ncols as usize;
                for k in 0..i {
                    if !self.field.is_zero(&self[(k, j)]) {
                        let scale = std::mem::replace(&mut self[(k, j)], field.zero());

                        // borrow row `k < i` and the pivot row at the same time
                        let (top, bottom) = self.data.split_at_mut(i as usize * ncols);
                        let row = &mut top[k as usize * ncols..(k as usize + 1) * ncols];
                        let pivot_row = &bottom[..ncols];
                        for l in j as usize + 1..ncols {
                            field.sub_mul_assign(&mut row[l], &pivot_row[l], &scale);
                        }
                    }
                }
            }
        }
    }

    // The leading block is upper triangular with nonzero diagonal. Only
    // update the right-hand sides, leaving the coefficient block untouched.
    fn back_substitute_rhs(&mut self, nvars: u32) {
        let n = nvars as usize;
        let stride = self.ncols();
        let f = &self.field;
        for i in (0..n).rev() {
            let (above, rest) = self.data.split_at_mut(i * stride);
            let (coeffs, solution) = rest[..stride].split_at_mut(n);
            if !f.is_one(&coeffs[i]) {
                let inv = f.inv(&coeffs[i]);
                for value in &mut *solution {
                    f.mul_assign(value, &inv);
                }
            }
            for row in above.chunks_exact_mut(stride) {
                let (coeffs, rhs) = row.split_at_mut(n);
                let scale = &coeffs[i];
                if !f.is_zero(scale) {
                    for (value, x) in rhs.iter_mut().zip(solution.iter()) {
                        f.sub_mul_assign(value, x, scale);
                    }
                }
            }
        }
    }

    /// Solve `A * x = b` for one column vector `b`, where `A` is `self`.
    /// Use [`Self::solve_many`] for several right-hand sides.
    pub fn solve(&self, b: &Matrix<F>) -> Result<Matrix<F>, MatrixError<F>> {
        if self.nrows != b.nrows {
            return Err(MatrixError::ShapeMismatch);
        }
        if b.ncols != 1 {
            return Err(MatrixError::RightHandSideIsNotVector);
        }

        self.solve_many(b)
    }

    /// Solve `A * X = rhs` with one Gaussian elimination for all columns.
    /// For an `m × n` matrix `A` and an `m × k` right-hand side, the result
    /// is `n × k`. An empty batch (`k = 0`) returns an `n × 0` matrix.
    ///
    /// If any column is inconsistent, return [`MatrixError::Inconsistent`].
    /// Otherwise, if solutions are nonunique, [`MatrixError::Underdetermined`]
    /// includes the rank of `A` and the reduced augmented matrix with all
    /// right-hand sides. The row counts and scalar domains must match.
    ///
    /// ```
    /// use numerica::{domains::rational::Q, tensors::matrix::Matrix};
    /// let a = Matrix::from_linear(vec![0.into(), 2.into(), 1.into(), 3.into()], 2, 2, Q).unwrap();
    /// let b = Matrix::from_linear(vec![4.into(), 2.into(), 7.into(), 6.into()], 2, 2, Q).unwrap();
    /// let x = a.solve_many(&b).unwrap();
    /// assert_eq!(&a * &x, b);
    /// assert_eq!(x.into_vec(), [1, 3, 2, 1]);
    /// ```
    pub fn solve_many(&self, rhs: &Matrix<F>) -> Result<Matrix<F>, MatrixError<F>> {
        let nvars = self.ncols;
        if rhs.ncols == 0 {
            self.augmented_width(rhs)?;
            return Ok(Matrix::new(nvars, 0, self.field.clone()));
        }
        let mut m = self.augment(rhs)?;
        let rank = m.partial_row_reduce(nvars);
        // Below the pivots the entire coefficient block is zero.
        if m.row_iter()
            .skip(rank as usize)
            .any(|row| row[self.ncols()..].iter().any(|c| !self.field.is_zero(c)))
        {
            return Err(MatrixError::Inconsistent);
        }
        if rank < nvars {
            m.back_substitution(nvars);
            return Err(MatrixError::Underdetermined {
                rank,
                row_reduced_augmented_matrix: m,
            });
        }

        m.back_substitute_rhs(nvars);
        // Move the solution out without cloning entries or retaining the
        // much larger augmented allocation for a narrow batch.
        let mut data = Vec::with_capacity(self.ncols() * rhs.ncols());
        let mut entries = m.data.into_iter();
        for _ in 0..nvars {
            data.extend(entries.by_ref().skip(self.ncols()).take(rhs.ncols()));
        }
        Ok(Matrix {
            nrows: nvars,
            ncols: rhs.ncols,
            data,
            field: m.field,
        })
    }

    /// Solve `A * x = b` for `x`, where `A` is `self` and return any solution if the
    /// system is underdetermined.
    pub fn solve_any(&self, b: &Matrix<F>) -> Result<Matrix<F>, MatrixError<F>> {
        match self.solve(b) {
            Ok(x) => Ok(x),
            Err(MatrixError::Underdetermined {
                row_reduced_augmented_matrix,
                ..
            }) => {
                let mut x = Matrix::new(self.ncols, 1, self.field.clone());
                for r in row_reduced_augmented_matrix.row_iter() {
                    for (i, e) in r.iter().enumerate().take(self.ncols as usize) {
                        if !self.field.is_zero(e) {
                            x.data[i] = r.last().unwrap().clone();
                            break;
                        }
                    }
                }

                debug_assert_eq!(&(self * &x), b);

                Ok(x)
            }
            Err(e) => Err(e),
        }
    }

    /// Row-reduce the first `max_col` columns of the matrix in-place using Gaussian elimination and return the rank.
    pub fn row_reduce(&mut self, max_col: u32) -> usize {
        let rank = self.partial_row_reduce(max_col) as usize;
        self.back_substitution(max_col);
        rank
    }

    /// Get the rank of the matrix.
    pub fn rank(&self) -> usize {
        self.clone().partial_row_reduce(self.ncols) as usize
    }
}

#[cfg(test)]
mod test {
    use crate::{
        domains::{
            Ring,
            float::{F64, FloatField},
            integer::{Integer, Z},
            rational::Q,
        },
        tensors::matrix::{Matrix, MatrixError, Vector},
    };

    #[test]
    fn basics() {
        let a = Matrix::from_linear(
            vec![1.into(), 2.into(), 3.into(), 4.into(), 5.into(), 6.into()],
            2,
            3,
            Z,
        )
        .unwrap();

        assert_eq!(a.transpose().data, vec![1, 4, 2, 5, 3, 6]);

        assert_eq!(a.clone().into_transposed().data, vec![1, 4, 2, 5, 3, 6]);

        assert_eq!((-a.clone()).data, vec![-1, -2, -3, -4, -5, -6]);

        assert_eq!((&a - &a).data, vec![0, 0, 0, 0, 0, 0]);

        let b = Matrix::from_nested_vec(
            vec![
                vec![7.into(), 8.into()],
                vec![9.into(), 10.into()],
                vec![11.into(), 12.into()],
            ],
            Z,
        )
        .unwrap();

        let c = &a * &b;

        assert_eq!(c.data, vec![58, 64, 139, 154]);
        assert_eq!(&c[1], &[139, 154]);
        assert_eq!(c[(0, 1)], 64);

        let mut d = a.clone();
        d += &a;

        assert_eq!(d.data, vec![2, 4, 6, 8, 10, 12]);

        let c_m = c.map(|x| x * 2u64, Z);
        assert_eq!(c_m.data, vec![116, 128, 278, 308]);
    }

    #[test]
    fn solve() {
        let a = Matrix::from_linear(
            vec![
                1.into(),
                2.into(),
                3.into(),
                4.into(),
                5.into(),
                16.into(),
                7.into(),
                8.into(),
                9.into(),
            ],
            3,
            3,
            Q,
        )
        .unwrap();

        assert_eq!(
            a.inv().unwrap().data,
            vec![
                (-83, 60),
                (1, 10),
                (17, 60),
                (19, 15),
                (-1, 5),
                (-1, 15),
                (-1, 20),
                (1, 10),
                (-1, 20)
            ]
        );
        assert_eq!(a.det().unwrap(), 60);

        let b = Matrix::from_linear(vec![1.into(), 2.into(), 3.into()], 3, 1, Q).unwrap();

        let r = a.solve(&b).unwrap();
        assert_eq!(r.data, vec![(-1, 3), (2, 3), (0, 1)]);
    }

    #[test]
    fn solve_any() {
        let m = vec![
            vec![1.into(), 1.into(), 1.into()],
            vec![1.into(), 1.into(), 2.into()],
        ];
        let rhs = Matrix::new_vec(vec![3.into(), 2.into()], Q);

        let mat = Matrix::from_nested_vec(m, Q).unwrap();
        let r = mat.solve_any(&rhs).unwrap();
        assert_eq!(r.data, vec![4, 0, -1]);
    }

    #[test]
    fn row_reduce() {
        let mut a = Matrix::from_linear(
            vec![
                1.into(),
                2.into(),
                3.into(),
                4.into(),
                5.into(),
                6.into(),
                7.into(),
                8.into(),
                9.into(),
            ],
            3,
            3,
            Q,
        )
        .unwrap();

        assert_eq!(a.row_reduce(a.ncols() as u32), 2);

        assert_eq!(a.data, vec![1, 0, (-1), 0, 1, 2, 0, 0, 0]);
    }

    #[test]
    fn orthogonalize() {
        let a = vec![
            Vector::new(vec![1.into(), 2.into(), 3.into()], Q),
            Vector::new(vec![4.into(), 5.into(), 6.into()], Q),
            Vector::new(vec![7.into(), 8.into(), 9.into()], Q),
        ];

        let res = Vector::orthogonalize(&a);
        for x in &res {
            for y in &res {
                if x != y {
                    assert_eq!(x.dot(y), (0, 1));
                }
            }
        }
    }

    #[test]
    fn inverse() {
        let a = Matrix::from_linear(vec![(-3, 2).into()], 1, 1, Q).unwrap();
        assert_eq!(a.inv().unwrap().into_vec(), [(-2, 3)]);
        assert!(matches!(
            Matrix::new(1, 1, Q).inv(),
            Err(MatrixError::Singular)
        ));

        let a =
            Matrix::from_linear(vec![3.into(), 2.into(), 15.into(), 4.into()], 2, 2, Q).unwrap();

        let inv = a.inv().unwrap();
        assert_eq!(&a * &inv, Matrix::identity(2, Q));

        let a = Matrix::from_linear(
            vec![
                3.into(),
                2.into(),
                15.into(),
                4.into(),
                9.into(),
                6.into(),
                7.into(),
                8.into(),
                17.into(),
            ],
            3,
            3,
            Q,
        )
        .unwrap();

        let inv = a.inv().unwrap();
        assert_eq!(&a * &inv, Matrix::identity(3, Q));

        let a = Matrix::from_linear(
            vec![
                3.into(),
                2.into(),
                15.into(),
                4.into(),
                9.into(),
                6.into(),
                7.into(),
                8.into(),
                17.into(),
                45.into(),
                23.into(),
                12.into(),
                13.into(),
                14.into(),
                15.into(),
                16.into(),
            ],
            4,
            4,
            Q,
        )
        .unwrap();

        let inv = a.inv().unwrap();
        assert_eq!(&a * &inv, Matrix::identity(4, Q));

        let singular = Matrix::new(4, 4, Q);
        assert!(matches!(singular.inv(), Err(MatrixError::Singular)));
    }

    #[test]
    fn basis_reduction() {
        let v1 = Vector::new(vec![1.into(), 0.into(), 0.into(), 31416.into()], Z);
        let v2 = Vector::new(vec![0.into(), 1.into(), 0.into(), 27183.into()], Z);
        let v3 = Vector::new(vec![0.into(), 0.into(), 1.into(), (-320177).into()], Z);

        let basis = Vector::basis_reduction(&[v1, v2, v3], (3, 4).into());

        // 32.0177 = 5 * pi + 6 * e
        assert_eq!(basis[0].data, &[5, 6, 1, 1]);
    }

    #[test]
    fn approximate_basis_reduction() {
        let v1 = Vector::new(vec![1.into(), 0.into(), 0.into(), 31416.into()], Z);
        let v2 = Vector::new(vec![0.into(), 1.into(), 0.into(), 27183.into()], Z);
        let v3 = Vector::new(vec![0.into(), 0.into(), 1.into(), (-320177).into()], Z);

        let basis = Vector::basis_reduction_approximate(&[v1, v2, v3], 0.75).unwrap();

        // 32.0177 = 5 * pi + 6 * e
        assert_eq!(basis[0].data, &[5, 6, 1, 1]);
    }

    #[test]
    fn approximate_basis_reduction_nearly_parallel_rows() {
        // The other rows retained large projections onto the short first row (#162).
        let input = [
            [1, 0, 0, -101366277],
            [0, 1, 0, 693147181],
            [0, 0, 1, 1098612289],
        ]
        .map(|row| Vector::new(row.into_iter().map(Into::into).collect(), Z));

        let basis = Vector::basis_reduction_approximate(&input, 0.75).unwrap();
        assert_eq!(basis, Vector::basis_reduction(&input, (3, 4).into()));
    }

    #[test]
    fn approximate_basis_reduction_checks_rounding_boundaries() {
        // Rounding n + 1 to n hides both a size violation after subtracting
        // the first row and a Lovász violation for the orthogonal pair.
        let n = 1_i64 << 54;
        let row = |x: i64, y: i64| Vector::new(vec![x.into(), y.into()], Z);
        let first = row(n + 1, 0);
        let size = [first.clone(), row(n / 2, n)];
        let lovasz = [first, row(0, 3 * n / 4)];
        // A fresh pass can undo the erroneous subtraction.
        assert_eq!(
            Vector::basis_reduction_approximate(&size, 0.75).unwrap(),
            size
        );
        assert_eq!(
            Vector::basis_reduction_approximate(&lovasz, 0.5625).unwrap(),
            [lovasz[1].clone(), lovasz[0].clone()]
        );

        // Equality in either condition is valid.
        let boundary = [row(n, 0), row(n / 2, 3 * n / 4)];
        assert!(Vector::basis_reduction_approximate(&boundary, 0.8125).is_some());
    }

    #[test]
    fn approximate_basis_reduction_large_multipliers() {
        // A rounded multiplier can exceed i64 and miss low bits. Even if
        // the whole short row underflows in f64, exact reduction must work.
        for bits in [63_u32, 103, 1200] {
            let n = Integer::one() << bits;
            for x in [n.clone(), -n] {
                let short = Vector::new(vec![1.into(), 0.into()], Z);
                let long = Vector::new(vec![x + 17, 1.into()], Z);
                let input = [short.clone(), long];
                if bits <= 103 {
                    // These multipliers should stay on the floating-point path.
                    assert!(Vector::approximate_lll_pass(&mut input.clone(), 0.75).is_some());
                }
                let basis = Vector::basis_reduction_approximate(&input, 0.75).unwrap();
                assert_eq!(basis, [short, Vector::new(vec![0.into(), 1.into()], Z)]);
            }
        }
    }

    #[test]
    fn basis_reduction_recombination_lattice() {
        // Scaled indicator columns and two 103-bit modular columns, as in
        // factor recombination. Each pair of leaves sums to zero modulo m.
        let m = (1_i128 << 103) - 37;
        let mut input: Vec<Vector<Z>> = Vec::new();
        let mut seed = 1_u128;
        for i in 0..12 {
            let mut row = vec![Integer::zero(); 14];
            row[i] = 32.into();
            for (j, value) in row.iter_mut().enumerate().skip(12) {
                if i < 6 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *value = Integer::from((seed >> 26) as i128);
                } else {
                    *value = Integer::from(m) - &input[i - 6].data[j];
                }
            }
            input.push(Vector::new(row, Z));
        }
        for j in 12..14 {
            let mut row = vec![Integer::zero(); 14];
            row[j] = m.into();
            input.push(Vector::new(row, Z));
        }

        for basis in [
            Vector::basis_reduction_approximate(&input, 0.75).unwrap(),
            Vector::basis_reduction(&input, (3, 4).into()),
        ] {
            assert!(Vector::verified_lll_gram(&basis, &(3, 4).into()).is_some());
            assert_eq!(
                basis
                    .iter()
                    .filter(|v| v.norm_squared() == 2 * 32 * 32)
                    .count(),
                6
            );

            // Membership and equal covolume together prove lattice equality.
            for row in &basis {
                for j in 12..14 {
                    let mut value = row.data[j].clone();
                    for (x, original) in row.data[..12].iter().zip(&input) {
                        assert_eq!(x % 32, 0);
                        value -= (x / 32) * &original.data[j];
                    }
                    assert_eq!(value % Integer::from(m), 0);
                }
            }
            let matrix =
                Matrix::from_nested_vec(basis.into_iter().map(Vector::into_vec).collect(), Z)
                    .unwrap();
            assert_eq!(
                matrix.det().unwrap().abs(),
                Integer::from(32).pow(12) * Integer::from(m).pow(2)
            );
        }
    }

    #[test]
    fn basis_reduction_removes_only_a_strict_gram_schmidt_suffix() {
        // Squared row norms are 16, 13, 100 but GS norms are 16, 9, 100.
        // Equality at the cutoff and the longer preceding row must survive.
        let input = [[4, 0, 0], [2, 3, 0], [0, 0, 10]]
            .map(|row| Vector::new(row.into_iter().map(Into::into).collect(), Z));
        let reduce =
            |limit: i64| Vector::basis_reduction_with_removal(&input, 0.75, &limit.into()).unwrap();
        assert_eq!(reduce(100).len(), 3);
        assert_eq!(reduce(9).len(), 2);
        assert!(reduce(8).is_empty());
    }

    #[test]
    fn approximate_basis_reduction_rejects_invalid_input() {
        let row = Vector::new(vec![1.into(), 2.into()], Z);
        let dependent = Vector::new(vec![3.into(), 6.into()], Z);
        let ragged = Vector::new(vec![1.into()], Z);
        assert!(Vector::basis_reduction_approximate(&[row.clone(), dependent], 0.75).is_none());
        assert!(Vector::basis_reduction_approximate(&[row.clone(), ragged], 0.75).is_none());
        assert!(Vector::basis_reduction_approximate(&[row], f64::NAN).is_none());
    }

    #[test]
    fn split_augment() {
        let a = Matrix::from_linear(
            vec![1.into(), 1.into(), 1.into(), 1.into(), 1.into(), 2.into()],
            2,
            3,
            Q,
        )
        .unwrap();

        let b = Matrix::from_linear(vec![5.into(), 6.into(), 7.into(), 8.into()], 2, 2, Q).unwrap();

        let c = a.augment(&b).unwrap();

        let (d, e) = c.split_col(3).unwrap();

        assert_eq!(a, d);
        assert_eq!(b, e);
    }

    #[test]
    fn solve_fraction_free() {
        let a = Matrix::from_linear(
            vec![
                1.into(),
                (-2).into(),
                (3).into(),
                2.into(),
                (1).into(),
                1.into(),
                (-3).into(),
                2.into(),
                (-2).into(),
            ],
            3,
            3,
            Z,
        )
        .unwrap();

        let rhs = Matrix::from_linear(vec![7.into(), 4.into(), (-10).into()], 3, 1, Z).unwrap();

        let r = a.solve_fraction_free(&rhs).unwrap();
        assert_eq!(r.data, [2, -1, 1]);
    }

    /// The products in the closed forms must be rounded separately: a fused
    /// multiply-add does not cancel `a*b - b*a` exactly.
    #[test]
    fn float_cancellation() {
        let f = FloatField::<F64>::new();
        let x = |v: &[f64]| v.iter().map(|&e| F64::from(e)).collect::<Vec<_>>();

        let v = Vector::new(x(&[0.1, 0.2, 0.3]), f);
        assert!(v.cross_product(&v).data.iter().all(|e| f.is_zero(e)));

        let m = Matrix::from_linear(x(&[0.1, 0.3, 0.1, 0.3]), 2, 2, f).unwrap();
        assert!(f.is_zero(&m.det().unwrap()));
        assert!(matches!(m.inv(), Err(MatrixError::Singular)));

        // Bareiss step: the last row is the sum of the first two. With a fused
        // multiply-add in the step, the determinant is not exactly zero.
        #[rustfmt::skip]
        let m = Matrix::from_linear(
            x(&[
                -0.2, 0.4, -0.1, -1.3,
                -1.3, -0.4, 1.6, 0.5,
                0.9, -0.1, 0.5, 1.5,
                -1.5, 0.0, 1.5, -0.8,
            ]),
            4,
            4,
            f,
        )
        .unwrap();
        assert!(f.is_zero(&m.det().unwrap()));
    }
}
