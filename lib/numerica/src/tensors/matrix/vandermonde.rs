//! Vandermonde systems over a field.

use std::borrow::Cow;

use super::MatrixError;
use crate::{arith, domains::Field, kernels::DensePolynomialMulRequest};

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
        invert_all(field, &mut weights).ok_or(MatrixError::Singular)?;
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
        let shifted = self.shifted && !f.is_zero(&node);
        // M_new'(x_i) = (x_i - node) M'(x_i), M_new'(node) = M(node).
        // Invert all factors before committing any change to the system.
        let mut factors = Vec::with_capacity(self.len() + 1);
        let mut denominator = if shifted { node.clone() } else { f.one() };
        for x in self.nodes.iter() {
            let difference = f.sub(x, &node);
            f.mul_assign(&mut denominator, &difference);
            factors.push(difference);
        }
        if self.len() % 2 == 1 {
            denominator = f.neg(&denominator);
        }
        factors.push(denominator);
        invert_all(f, &mut factors).ok_or(MatrixError::Singular)?;
        let weight = factors.pop().unwrap();
        // When adding zero, the old shifted weights already include 1/x_i.
        if self.shifted == shifted {
            for (w, inverse) in self.weights.iter_mut().zip(factors) {
                f.mul_assign(w, &inverse);
            }
        }
        self.weights.push(weight);
        self.shifted = shifted;
        multiply_linear(f, &mut self.master, &node);
        self.nodes.to_mut().push(node);
        self.geometric = shifted && is_geometric(f, &self.nodes);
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
            geometric_vandermonde_numerators(field, &self.nodes, rhs, &self.master)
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

/// Invert all elements, using a single inversion over finite fields.
fn invert_all<F: Field>(field: &F, values: &mut [F::Element]) -> Option<()> {
    if field.size().is_none() {
        // Avoid forming a potentially huge product over fields like Q.
        for w in values {
            *w = field.try_inv(w)?;
        }
        return Some(());
    }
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

    fn check_prefixes<F: Field>(field: &F, nodes: &[F::Element]) {
        let mut v = VandermondeMatrix::new(field, &nodes[..1]).unwrap();
        for (i, node) in nodes.iter().enumerate().skip(1) {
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
}
