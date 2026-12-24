//! Several rational functions at one node, or one function at several nodes.

use smallvec::SmallVec;

use super::{ThieleError, ThieleInterpolator, ThieleStatus, evaluate, horner};
use crate::domains::Field;

impl<F: Field> ThieleInterpolator<F> {
    /// Interpolate `width` functions at shared nodes with three verification
    /// points per function. See [`ThieleBatch`] for missing values and completion.
    ///
    /// # Panics
    /// Panics if `width` is zero.
    pub fn with_width(field: &F, width: usize) -> ThieleBatch<F> {
        ThieleBatch::from_column(Self::new(field), width)
    }

    /// Evaluate the candidate at several nodes in input order. Missing
    /// candidates and poles give `None`. Over a finite field all nonzero
    /// denominators share a single inversion.
    pub fn evaluate_many(&self, xs: &[F::Element]) -> Vec<Option<F::Element>> {
        let mut values = vec![None; xs.len()];
        self.evaluate_many_into(xs, &mut values).unwrap();
        values
    }

    /// Like [`Self::evaluate_many`], reusing the output buffer. A length
    /// mismatch returns `None` without writing to `values`.
    pub fn evaluate_many_into(
        &self,
        xs: &[F::Element],
        values: &mut [Option<F::Element>],
    ) -> Option<()> {
        if values.len() != xs.len() {
            return None;
        }
        evaluate_into(values, |i| (self, &xs[i]));
        Some(())
    }
}

/// A batch of independent Thiele interpolations sampled at common nodes.
///
/// Each column has its own degrees, accepted nodes and verification progress.
/// A missing or unlucky value in one column does not prevent the others
/// from advancing. Completed columns stay fixed until [`Self::clear`].
/// Use [`ThieleInterpolator::with_width`] for the default three checks.
///
/// ```
/// use numerica::{domains::rational::Q, interpolation::{ThieleBatch, ThieleStatus}};
/// let mut t = ThieleBatch::with_verification_points(&Q, 2, 1);
/// // The first column is constant. The second is x and is missing at 0.
/// t.push_optional_row(0.into(), &[Some(3.into()), None]).unwrap();
/// let status = t.push_row(1.into(), &[3.into(), 1.into()]).unwrap();
/// assert_eq!(status, [ThieleStatus::Done, ThieleStatus::NeedMore]);
/// t.push_row(2.into(), &[3.into(), 2.into()]).unwrap();
/// t.push_row(3.into(), &[3.into(), 3.into()]).unwrap();
/// assert!(t.is_done());
/// assert_eq!(t.result(1).unwrap().0, [0, 1]);
/// assert_eq!(t.evaluate_row(&4.into()), [Some(3.into()), Some(4.into())]);
/// ```
#[derive(Clone, Debug)]
pub struct ThieleBatch<F: Field> {
    columns: Vec<ThieleInterpolator<F>>,
    active: Vec<usize>,
    statuses: Vec<ThieleStatus>,
    errors: Vec<Option<ThieleError>>,
}

impl<F: Field> ThieleBatch<F> {
    /// Start `width` independent columns requiring `points` checks apiece.
    ///
    /// # Panics
    /// Panics if `width` or `points` is zero.
    pub fn with_verification_points(field: &F, width: usize, points: usize) -> Self {
        Self::from_column(
            ThieleInterpolator::with_verification_points(field, points),
            width,
        )
    }

    fn from_column(column: ThieleInterpolator<F>, width: usize) -> Self {
        assert!(width > 0, "a Thiele batch needs at least one column");
        Self {
            columns: vec![column; width],
            active: (0..width).collect(),
            statuses: vec![ThieleStatus::NeedMore; width],
            errors: vec![None; width],
        }
    }

    /// Field shared by all columns.
    pub fn field(&self) -> &F {
        self.columns[0].field()
    }

    /// Number of columns, including completed ones.
    pub fn width(&self) -> usize {
        self.columns.len()
    }

    /// Borrow one column to inspect its candidate, degrees or verification progress.
    pub fn column(&self, index: usize) -> Option<&ThieleInterpolator<F>> {
        self.columns.get(index)
    }

    /// Reserve space for additional samples in each unfinished column.
    pub fn reserve(&mut self, additional: usize) {
        for &i in &self.active {
            self.columns[i].reserve(additional);
        }
    }

    /// Whether every column has a verified result.
    pub fn is_done(&self) -> bool {
        self.active.is_empty()
    }

    /// Minimum number of additional complete rows needed to finish the batch.
    pub fn samples_needed(&self) -> usize {
        self.active
            .iter()
            .map(|&i| self.columns[i].samples_needed())
            .max()
            .unwrap_or(0)
    }

    /// Borrow a verified numerator and denominator in ascending degree.
    /// Returns `None` for an unfinished or out-of-range column.
    pub fn result(&self, index: usize) -> Option<(&[F::Element], &[F::Element])> {
        self.column(index)?.result()
    }

    /// Take all verified coefficient pairs in column order, or `None` if
    /// any column is unfinished.
    pub fn into_results(self) -> Option<Vec<(Vec<F::Element>, Vec<F::Element>)>> {
        self.columns
            .into_iter()
            .map(ThieleInterpolator::into_result)
            .collect()
    }

    /// Reason a column was unlucky on the last correctly sized row.
    pub fn last_error(&self, index: usize) -> Option<ThieleError> {
        self.errors.get(index).copied().flatten()
    }

    /// Push one value per column and borrow the per-column statuses.
    /// A wrong width returns `None` without changing any column.
    pub fn push_row(&mut self, x: F::Element, values: &[F::Element]) -> Option<&[ThieleStatus]> {
        if values.len() != self.width() {
            return None;
        }
        Some(self.push(x, |i| Some(&values[i])))
    }

    /// Like [`Self::push_row`], skipping `None` entries, for example at poles.
    /// A skipped column reports `NeedMore` or `Done` and retains its progress.
    /// Its missing sample can still be supplied at this node later.
    pub fn push_optional_row(
        &mut self,
        x: F::Element,
        values: &[Option<F::Element>],
    ) -> Option<&[ThieleStatus]> {
        if values.len() != self.width() {
            return None;
        }
        Some(self.push(x, |i| values[i].as_ref()))
    }

    fn push<'a>(
        &mut self,
        x: F::Element,
        value: impl Fn(usize) -> Option<&'a F::Element>,
    ) -> &[ThieleStatus]
    where
        F::Element: 'a,
    {
        self.active.retain(|&i| {
            let result = match value(i) {
                Some(y) => self.columns[i].try_push(x.clone(), y.clone()),
                None => Ok(ThieleStatus::NeedMore),
            };
            self.errors[i] = result.err();
            self.statuses[i] = result.unwrap_or(ThieleStatus::Unlucky);
            self.statuses[i] != ThieleStatus::Done
        });
        &self.statuses
    }

    /// Evaluate each candidate at `x`, returning `None` for missing candidates
    /// and poles. Finite-field columns share one inversion.
    pub fn evaluate_row(&self, x: &F::Element) -> Vec<Option<F::Element>> {
        let mut values = vec![None; self.width()];
        self.evaluate_row_into(x, &mut values).unwrap();
        values
    }

    /// Like [`Self::evaluate_row`], reusing the output buffer. A wrong width
    /// returns `None` without writing to `values`.
    pub fn evaluate_row_into(
        &self,
        x: &F::Element,
        values: &mut [Option<F::Element>],
    ) -> Option<()> {
        if values.len() != self.width() {
            return None;
        }
        evaluate_into(values, |i| (&self.columns[i], x));
        Some(())
    }

    /// Reset all columns, retaining their storage, width and verification count.
    pub fn clear(&mut self) {
        self.columns.iter_mut().for_each(ThieleInterpolator::clear);
        self.active.clear();
        self.active.extend(0..self.width());
        self.statuses.fill(ThieleStatus::NeedMore);
        self.errors.fill(None);
    }
}

// Montgomery's trick with the prefix products folded into the numerators.
// Only save nonzero denominators so a pole cannot spoil other evaluations.
fn evaluate_into<'a, F: Field + 'a>(
    values: &mut [Option<F::Element>],
    pair: impl Fn(usize) -> (&'a ThieleInterpolator<F>, &'a F::Element),
) {
    if values.is_empty() {
        return;
    }
    let first = pair(0).0;
    if !first.finite || values.len() == 1 {
        for (i, value) in values.iter_mut().enumerate() {
            let (t, x) = pair(i);
            *value = t.evaluate(x);
        }
        return;
    }
    let f = first.field();
    let mut product = f.one();
    let mut denominators = SmallVec::<[F::Element; 16]>::with_capacity(values.len());
    let mut accumulate = |mut n: F::Element, d: F::Element| {
        if f.is_zero(&d) {
            return None;
        }
        f.mul_assign(&mut n, &product);
        f.mul_assign(&mut product, &d);
        denominators.push(d);
        Some(n)
    };
    let mut start = 0;
    if first.can_interleave() {
        const WIDTH: usize = 4;
        for group in values.chunks_exact_mut(WIDTH) {
            // An empty denominator evaluates to zero, so unstarted columns
            // follow the same path as poles.
            let entries: [_; WIDTH] = std::array::from_fn(|i| {
                let (t, x) = pair(start + i);
                let (p, q) = t.candidate().unwrap_or((&[], &[]));
                (p, q, x)
            });
            let xs = entries.map(|(_, _, x)| x);
            let ns = horner(f, entries.map(|(p, _, _)| p), xs);
            let ds = horner(f, entries.map(|(_, q, _)| q), xs);
            for ((value, n), d) in group.iter_mut().zip(ns).zip(ds) {
                *value = accumulate(n, d);
            }
            start += WIDTH;
        }
    }
    for (i, value) in values.iter_mut().enumerate().skip(start) {
        let (t, x) = pair(i);
        *value = t
            .candidate()
            .and_then(|(p, q)| accumulate(evaluate(f, p, x), evaluate(f, q, x)));
    }
    if denominators.is_empty() {
        return;
    }
    let mut inverse = f.inv(&product);
    for (value, d) in values
        .iter_mut()
        .rev()
        .flatten()
        .zip(denominators.iter().rev())
    {
        f.mul_assign(value, &inverse);
        f.mul_assign(&mut inverse, d);
    }
}
