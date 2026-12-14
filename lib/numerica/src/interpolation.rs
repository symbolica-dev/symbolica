//! Incremental polynomial and rational interpolation over a field.

use crate::domains::Field;

mod thiele;
pub use thiele::{ThieleBatch, ThieleError, ThieleInterpolator, ThieleStatus};

// Multiply a monic polynomial by T - x, in place.
pub(crate) fn multiply_linear<F: Field>(f: &F, master: &mut Vec<F::Element>, x: &F::Element) {
    let neg = f.neg(x);
    for j in (1..master.len()).rev() {
        let (lower, upper) = master.split_at_mut(j);
        f.mul_assign(&mut upper[0], &neg);
        f.add_assign(&mut upper[0], &lower[j - 1]);
    }
    f.mul_assign(&mut master[0], &neg);
    master.push(f.one());
}

/// Interpolate samples as they arrive, keeping the polynomial `P` and the
/// monic product `M(X) = product_i (X - x_i)` in ascending powers of `X`.
///
/// Each new sample adds `c M` to `P`, where `c = (y - P(x)) / M(x)`. Even
/// when `c` is zero, the new node becomes a factor of `M`, preserving that
/// sample during later updates. Use [`Self::evaluate`] to test a point
/// without incorporating it. Prefer exact fields.
///
/// With `n` samples and `w` columns, storage and the cost of one update are
/// O(n w). All columns share at most one inversion per update.
///
/// ```
/// use numerica::{domains::rational::Q, interpolation::NewtonInterpolator};
/// let mut p = NewtonInterpolator::new(&Q);
/// p.push(0.into(), 1.into()).unwrap();
/// p.push(1.into(), 1.into()).unwrap();
/// p.push(2.into(), 3.into()).unwrap();
/// // 1 + X(X - 1)
/// assert_eq!(p.coefficients(), [1, -1, 1]);
/// assert_eq!(p.evaluate(&3.into()), 7);
/// ```
#[derive(Clone, Debug)]
pub struct NewtonInterpolator<F: Field, const BATCHED: bool = false> {
    field: F,
    master: Vec<F::Element>,
    coefficients: Vec<F::Element>,
    // Empty for scalar interpolation. Otherwise one value per column.
    row: Vec<F::Element>,
}

impl<F: Field> NewtonInterpolator<F> {
    /// Start with the zero polynomial and no samples.
    pub fn new(field: &F) -> Self {
        Self::with_capacity(field, 0)
    }

    /// Reserve space for `capacity` samples.
    pub fn with_capacity(field: &F, capacity: usize) -> Self {
        let mut master = Vec::with_capacity(capacity.checked_add(1).expect("capacity overflow"));
        master.push(field.one());
        Self {
            field: field.clone(),
            master,
            coefficients: Vec::with_capacity(capacity),
            row: Vec::new(),
        }
    }

    /// Start a batch of polynomials sampled at the same nodes.
    ///
    /// # Panics
    /// Panics if `width` is zero.
    ///
    /// ```
    /// use numerica::{domains::rational::Q, interpolation::NewtonInterpolator};
    /// let mut p = NewtonInterpolator::with_width(&Q, 2);
    /// p.reserve(2);
    /// p.push_row(0.into(), &[2.into(), 3.into()]).unwrap();
    /// let corrections = p.push_row(1.into(), &[5.into(), 2.into()]).unwrap();
    /// assert_eq!(corrections, [3, -1]);
    /// // Columns are 2 + 3X and 3 - X.
    /// assert_eq!(p.coefficients(), [2, 3, 3, -1]);
    /// let mut values = [0.into(), 0.into()];
    /// p.evaluate_row_into(&2.into(), &mut values).unwrap();
    /// assert_eq!(values, [8, 1]);
    /// ```
    pub fn with_width(field: &F, width: usize) -> NewtonInterpolator<F, true> {
        assert!(width > 0, "a Newton batch needs at least one column");
        NewtonInterpolator {
            field: field.clone(),
            master: vec![field.one()],
            coefficients: Vec::new(),
            row: vec![field.zero(); width],
        }
    }

    /// Evaluate the current polynomial, returning zero before the first sample.
    pub fn evaluate(&self, x: &F::Element) -> F::Element {
        evaluate(&self.field, &self.coefficients, x)
    }

    /// Incorporate `(x, y)` and return the new Newton coefficient.
    /// Returns `None` without changing the interpolant if `M(x)` is not
    /// invertible, in particular if the node was already used.
    pub fn push(&mut self, x: F::Element, y: F::Element) -> Option<F::Element> {
        let inverse = self.inverse_at(&x)?;
        let c = self
            .field
            .mul(&self.field.sub(&y, &self.evaluate(&x)), &inverse);
        self.push_newton_coefficient(x, &c);
        Some(c)
    }

    /// Append a known Newton coefficient `c` (not a sample value).
    /// Adds `c M` to the polynomial, then multiplies `M` by `X - x`.
    /// This replays a Newton expansion without divisions or checking nodes
    /// for distinctness.
    pub fn push_newton_coefficient(&mut self, x: F::Element, c: &F::Element) {
        update(
            &self.field,
            &mut self.master,
            &mut self.coefficients,
            &x,
            std::slice::from_ref(c),
        );
    }
}

impl<F: Field> NewtonInterpolator<F, true> {
    /// Evaluate all columns at a single node, in input order.
    pub fn evaluate_row(&self, x: &F::Element) -> Vec<F::Element> {
        let mut values = vec![self.field.zero(); self.width()];
        evaluate_row(&self.field, &self.coefficients, x, &mut values);
        values
    }

    /// Evaluate all columns in input order, reusing the caller's buffer.
    /// Returns `None` without writing if its length differs from [`Self::width`].
    pub fn evaluate_row_into(&self, x: &F::Element, values: &mut [F::Element]) -> Option<()> {
        if values.len() != self.width() {
            return None;
        }
        evaluate_row(&self.field, &self.coefficients, x, values);
        Some(())
    }

    /// Incorporate one sample per column and borrow the new Newton
    /// coefficients in input order. A zero coefficient means the corresponding
    /// polynomial already matched. Even if all columns match, the node is
    /// added to the master polynomial.
    ///
    /// Returns `None` without changing the state for a wrong row width
    /// or a noninvertible `M(x)` (including repeated nodes).
    pub fn push_row(&mut self, x: F::Element, values: &[F::Element]) -> Option<&[F::Element]> {
        if values.len() != self.width() {
            return None;
        }
        let inverse = self.inverse_at(&x)?;
        let f = &self.field;
        evaluate_row(f, &self.coefficients, &x, &mut self.row);
        for (c, y) in self.row.iter_mut().zip(values) {
            *c = f.mul(&f.sub(y, &*c), &inverse);
        }
        update(f, &mut self.master, &mut self.coefficients, &x, &self.row);
        Some(&self.row)
    }
}

impl<F: Field, const BATCHED: bool> NewtonInterpolator<F, BATCHED> {
    fn inverse_at(&self, x: &F::Element) -> Option<F::Element> {
        self.field.try_inv(&evaluate(&self.field, &self.master, x))
    }

    /// The field over which the interpolation is performed.
    pub fn field(&self) -> &F {
        &self.field
    }

    /// Number of polynomials interpolated at each node, one for scalar interpolation.
    pub fn width(&self) -> usize {
        if BATCHED { self.row.len() } else { 1 }
    }

    /// Reserve storage for at least `additional` more nodes across all columns.
    pub fn reserve(&mut self, additional: usize) {
        if additional == 0 {
            return;
        }
        // Matching samples grow the master polynomial but can leave trailing
        // coefficient rows unstored until the next nonzero correction.
        let cells = self
            .len()
            .checked_add(additional)
            .and_then(|nodes| nodes.checked_mul(self.width()))
            .expect("capacity overflow");
        self.master.reserve(additional);
        self.coefficients.reserve(cells - self.coefficients.len());
    }

    /// Number of incorporated nodes, including samples with zero update.
    pub fn len(&self) -> usize {
        self.master.len() - 1
    }

    /// Whether no samples have been incorporated.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Highest degree in any column, or `None` for the zero polynomial.
    pub fn degree(&self) -> Option<usize> {
        (self.coefficients.len() / self.width()).checked_sub(1)
    }

    /// Monomial coefficients in ascending degree. A batch stores contiguous
    /// rows of `width` coefficients per degree. Trailing all-zero rows are omitted.
    pub fn coefficients(&self) -> &[F::Element] {
        &self.coefficients
    }

    /// Coefficients of the monic product of the factors `X - x_i`.
    pub fn master_polynomial(&self) -> &[F::Element] {
        &self.master
    }

    /// Take the monomial coefficients and the master polynomial, in that order.
    pub fn into_parts(self) -> (Vec<F::Element>, Vec<F::Element>) {
        (self.coefficients, self.master)
    }

    /// Forget all samples while retaining the allocated storage and batch width.
    pub fn clear(&mut self) {
        self.coefficients.clear();
        self.master.truncate(1);
        self.master[0] = self.field.one();
    }
}

// The leading coefficient of M is one, so the top row of P + M c is c.
// Skip zero updates without losing the corresponding factor of M.
#[inline]
fn update<F: Field>(
    f: &F,
    master: &mut Vec<F::Element>,
    coefficients: &mut Vec<F::Element>,
    x: &F::Element,
    c: &[F::Element],
) {
    if c.iter().any(|v| !f.is_zero(v)) {
        coefficients.resize((master.len() - 1) * c.len(), f.zero());
        for (row, m) in coefficients.chunks_exact_mut(c.len()).zip(master.iter()) {
            for (v, value) in row.iter_mut().zip(c) {
                f.add_mul_assign(v, value, m);
            }
        }
        coefficients.extend_from_slice(c);
    }
    multiply_linear(f, master, x);
}

fn evaluate<F: Field>(f: &F, coefficients: &[F::Element], x: &F::Element) -> F::Element {
    let mut value = f.zero();
    evaluate_row(f, coefficients, x, std::slice::from_mut(&mut value));
    value
}

#[inline]
fn evaluate_row<F: Field>(
    f: &F,
    coefficients: &[F::Element],
    x: &F::Element,
    values: &mut [F::Element],
) {
    let mut rows = coefficients.chunks_exact(values.len()).rev();
    let Some(leading) = rows.next() else {
        values.fill(f.zero());
        return;
    };
    values.clone_from_slice(leading);
    for row in rows {
        for (v, c) in values.iter_mut().zip(row) {
            f.mul_assign(v, x);
            f.add_assign(v, c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domains::{
        Ring,
        finite_field::{FiniteFieldCore, Zp64},
        rational::Q,
    };
    use crate::tensors::matrix::VandermondeMatrix;

    #[test]
    fn matching_samples_constrain_later_updates() {
        let mut p = NewtonInterpolator::with_capacity(&Q, 4);
        assert_eq!(p.evaluate(&5.into()), 0);
        assert!(p.is_empty());
        assert_eq!(p.push(0.into(), 0.into()).unwrap(), 0);
        assert_eq!(p.push(1.into(), 0.into()).unwrap(), 0);
        assert_eq!(p.degree(), None);
        assert_eq!(p.len(), 2);
        assert!(p.push(1.into(), 0.into()).is_none());
        assert!(p.push(1.into(), 2.into()).is_none());
        assert_eq!(p.master_polynomial(), [0, -1, 1]);
        assert_eq!(p.push(2.into(), 4.into()).unwrap(), 2);
        assert_eq!(p.coefficients(), [0, -2, 2]);
        assert_eq!(p.degree(), Some(2));
        assert_eq!(p.push(3.into(), 12.into()).unwrap(), 0);
        assert_eq!(p.degree(), Some(2));
        assert_eq!(p.len(), 4);
        p.clear();
        assert!(p.is_empty());
        assert_eq!(p.master_polynomial(), [1]);
        assert!(p.coefficients().is_empty());
        p.push(1.into(), 7.into()).unwrap();
        let (coefficients, master) = p.into_parts();
        assert_eq!(coefficients, [7]);
        assert_eq!(master, [-1, 1]);
    }

    #[test]
    fn compare_every_prefix_with_vandermonde_and_replay() {
        let f = Zp64::new(101);
        let mut p = NewtonInterpolator::new(&f);
        let mut replay = NewtonInterpolator::new(&f);
        let mut batch = NewtonInterpolator::with_width(&f, 3);
        let mut nodes = Vec::new();
        let mut values = Vec::new();
        for i in 0..36 {
            let x = f.to_element((i * 13) % 101);
            let y = f.pow(&f.to_element(2), i);
            nodes.push(x);
            values.push(y);
            let c = p.push(x, y).unwrap();
            replay.push_newton_coefficient(x, &c);
            let corrections = batch.push_row(x, &[y, f.zero(), x]).unwrap();
            assert_eq!(
                corrections,
                [c, f.zero(), if i == 1 { f.one() } else { f.zero() }]
            );
            let v = VandermondeMatrix::new(&f, &nodes).unwrap();
            let mut expected = v.solve(&values).unwrap();
            while expected.last().is_some_and(|c| f.is_zero(c)) {
                expected.pop();
            }
            assert_eq!(p.coefficients(), expected);
            assert_eq!(replay.coefficients(), expected);
            assert_eq!(batch.master_polynomial(), v.master_polynomial());
            assert_eq!(p.master_polynomial(), v.master_polynomial());
            for (&node, &value) in nodes.iter().zip(&values) {
                assert_eq!(batch.evaluate_row(&node), [value, f.zero(), node]);
                assert_eq!(p.evaluate(&node), value);
            }
        }
    }

    #[test]
    fn reserve_accounts_for_omitted_zero_rows() {
        let f = Zp64::new(101);
        let mut p = NewtonInterpolator::new(&f);
        let mut batch = NewtonInterpolator::with_width(&f, 2);
        for i in 0..8 {
            let x = f.to_element(i);
            p.push(x, f.zero()).unwrap();
            batch.push_row(x, &[f.zero(), f.zero()]).unwrap();
        }
        p.reserve(3);
        batch.reserve(3);
        // Eleven samples can require eleven rows and a degree-eleven master.
        assert!(p.master.capacity() >= 12);
        assert!(p.coefficients.capacity() >= 11);
        assert!(batch.master.capacity() >= 12);
        assert!(batch.coefficients.capacity() >= 22);
    }

    #[test]
    fn batch_keeps_zero_rows_and_rejects_invalid_input() {
        let mut batch = NewtonInterpolator::with_width(&Q, 2);
        assert_eq!(
            batch.push_row(0.into(), &[2.into(), 0.into()]).unwrap(),
            [2, 0]
        );
        assert_eq!(
            batch.push_row(1.into(), &[2.into(), 0.into()]).unwrap(),
            [0, 0]
        );
        assert_eq!(batch.push_row(1.into(), &[3.into(), 1.into()]), None);
        assert_eq!(batch.push_row(2.into(), &[1.into()]), None);
        assert_eq!(batch.coefficients(), [2, 0]);
        assert_eq!(batch.len(), 2);
        assert_eq!(batch.degree(), Some(0));
        assert_eq!(
            batch.push_row(2.into(), &[2.into(), 6.into()]).unwrap(),
            [0, 3]
        );
        assert_eq!(batch.coefficients(), [2, 0, 0, -3, 0, 3]);
        let mut values = [7.into(), 8.into()];
        assert_eq!(batch.evaluate_row_into(&3.into(), &mut values[..1]), None);
        assert_eq!(values, [7, 8]);
        batch.evaluate_row_into(&3.into(), &mut values).unwrap();
        assert_eq!(values, [2, 18]);
        batch.clear();
        batch.evaluate_row_into(&3.into(), &mut values).unwrap();
        assert_eq!(values, [0, 0]);
        assert_eq!(batch.width(), 2);
        assert_eq!(
            batch.push_row(1.into(), &[0.into(), 0.into()]).unwrap(),
            [0, 0]
        );
        assert_eq!(batch.degree(), None);
    }
}
