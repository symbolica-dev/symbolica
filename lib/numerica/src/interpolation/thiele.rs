//! Streaming rational interpolation by Thiele's continued fraction.

use std::collections::{HashMap, hash_map::Entry};

use super::evaluate;
use crate::domains::Field;

mod batch;
pub use batch::ThieleBatch;

/// Reason for an unlucky sample, returned by [`ThieleInterpolator::try_push`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThieleError {
    /// The node was already accepted. The stream is unchanged.
    RepeatedNode,
    /// The update was singular. The node can be retried after another update.
    SingularUpdate,
    /// The candidate failed a check against an earlier accepted sample.
    FailedVerification,
}

impl std::fmt::Display for ThieleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::RepeatedNode => "node already accepted",
            Self::SingularUpdate => "singular Thiele update",
            Self::FailedVerification => "candidate failed verification against earlier samples",
        })
    }
}

impl std::error::Error for ThieleError {}

/// Outcome of [`ThieleInterpolator::push`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub enum ThieleStatus {
    /// The candidate changed or still needs more verification points.
    NeedMore,
    /// The candidate passed verification. See [`ThieleInterpolator::result`].
    Done,
    /// A repeated node, a singular update or a failed consistency check.
    /// See [`ThieleInterpolator::push`] for recovery.
    Unlucky,
}

/// Interpolate a rational function over a field without knowing its degrees.
///
/// Push samples at distinct nodes, skipping poles of the function being sampled.
/// The first sample gives a constant candidate. A disagreement normally extends
/// the continued fraction and resets verification. After three consecutive
/// agreements at fresh nodes (configurable with [`Self::with_verification_points`]),
/// the candidate must also fit every earlier accepted sample without a pole.
/// Use independent random nodes in a sufficiently large exact field. Agreement
/// at finitely many points does not prove that two functions are identical.
///
/// Use [`Self::with_width`] to sample multiple functions at the same nodes,
/// or [`Self::evaluate_many`] to evaluate one candidate at several nodes.
///
/// With n accepted samples, storage and a continued fraction update take O(n)
/// space and O(n) field operations respectively. The final check takes O(n²)
/// field operations at most.
///
/// ```
/// use numerica::{domains::rational::{Q, Rational}, interpolation::{ThieleInterpolator, ThieleStatus}};
///
/// // Recover (2x + 1)/(x + 1).
/// let mut t = ThieleInterpolator::new(&Q);
/// for x in 0..10 {
///     let y = Rational::from((2 * x + 1, x + 1));
///     if t.push(x.into(), y) == ThieleStatus::Done {
///         break;
///     }
/// }
/// let (num, den) = t.result().unwrap();
/// assert_eq!(num, [1, 2]);
/// assert_eq!(den, [1, 1]);
/// assert_eq!(t.evaluate(&(-1).into()), None);
/// ```
#[derive(Clone, Debug)]
pub struct ThieleInterpolator<F: Field> {
    field: F,
    // None for nodes where the recurrence already guarantees P(x) = y Q(x).
    samples: HashMap<F::Element, Option<F::Element>>,
    last: Option<F::Element>,
    previous: Convergent<F::Element>,
    current: Convergent<F::Element>,
    required: usize,
    checks: usize,
    finite: bool,
}

#[derive(Clone, Debug)]
struct Convergent<E> {
    p: Vec<E>,
    q: Vec<E>,
}

impl<F: Field> ThieleInterpolator<F> {
    /// Start an empty interpolator requiring three fresh verification points.
    pub fn new(field: &F) -> Self {
        Self::with_verification_points(field, 3)
    }

    /// Start an interpolator with space for `capacity` samples.
    pub fn with_capacity(field: &F, capacity: usize) -> Self {
        let mut t = Self::new(field);
        t.reserve(capacity);
        t
    }

    /// Reserve space for `additional` more samples and their convergents.
    pub fn reserve(&mut self, additional: usize) {
        if additional == 0 {
            return;
        }
        self.samples.reserve(additional);
        // Each pair of updates raises the maximum degree by at most one.
        let terms = (self.len() + additional) / 2 + 1;
        for c in [&mut self.previous, &mut self.current] {
            c.p.reserve(terms.saturating_sub(c.p.len()));
            c.q.reserve(terms.saturating_sub(c.q.len()));
        }
    }

    /// Start an empty interpolator requiring `points` consecutive agreements.
    ///
    /// # Panics
    /// Panics if `points` is zero.
    pub fn with_verification_points(field: &F, points: usize) -> Self {
        assert!(points > 0, "at least one verification point is required");
        Self {
            field: field.clone(),
            samples: HashMap::new(),
            last: None,
            previous: Convergent {
                p: vec![field.one()],
                q: Vec::new(),
            },
            current: Convergent {
                p: Vec::new(),
                q: vec![field.one()],
            },
            required: points,
            checks: 0,
            finite: field.size().is_some(),
        }
    }

    /// The field used for interpolation.
    pub fn field(&self) -> &F {
        &self.field
    }

    /// Number of distinct accepted nodes, including verification points.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Whether no samples have been incorporated.
    pub fn is_empty(&self) -> bool {
        self.last.is_none()
    }

    /// Number of consecutive agreements required for verification.
    pub fn verification_points(&self) -> usize {
        self.required
    }

    /// Whether a verified [result](Self::result) is available.
    pub fn is_done(&self) -> bool {
        self.checks == self.required
    }

    /// Degrees of the current numerator and denominator, or `None` before
    /// the first sample. The zero numerator is assigned degree zero.
    pub fn degrees(&self) -> Option<(usize, usize)> {
        let (p, q) = self.candidate()?;
        Some((p.len().saturating_sub(1), q.len().saturating_sub(1)))
    }

    /// Minimum number of further samples needed to reach [`ThieleStatus::Done`].
    pub fn samples_needed(&self) -> usize {
        (self.required - self.checks).saturating_add(usize::from(self.is_empty()))
    }

    /// Current numerator and denominator in ascending degree, if started.
    /// Before verification their scale is arbitrary and they can share factors
    /// that vanish at earlier nodes.
    pub fn candidate(&self) -> Option<(&[F::Element], &[F::Element])> {
        self.last.as_ref()?;
        Some((&self.current.p, &self.current.q))
    }

    /// Verified numerator and denominator in ascending degree. They are coprime
    /// and the denominator is monic. An empty numerator represents zero.
    pub fn result(&self) -> Option<(&[F::Element], &[F::Element])> {
        self.is_done()
            .then_some((self.current.p.as_slice(), self.current.q.as_slice()))
    }

    /// Take the verified numerator and denominator without copying them.
    pub fn into_result(self) -> Option<(Vec<F::Element>, Vec<F::Element>)> {
        self.is_done().then_some((self.current.p, self.current.q))
    }

    /// Evaluate the current candidate, returning `None` before the first sample
    /// or when the denominator vanishes.
    pub fn evaluate(&self, x: &F::Element) -> Option<F::Element> {
        let (p, q) = self.candidate()?;
        let inv = self.field.try_inv(&evaluate(&self.field, q, x))?;
        Some(self.field.mul(&evaluate(&self.field, p, x), &inv))
    }

    /// Check a sample without division or a change to verification progress.
    /// Returns false before the first sample and at a pole.
    pub fn check(&self, x: &F::Element, y: &F::Element) -> bool {
        let Some((p, q)) = self.candidate() else {
            return false;
        };
        let d = evaluate(&self.field, q, x);
        !self.field.is_zero(&d) && self.field.mul(y, &d) == evaluate(&self.field, p, x)
    }

    /// Forget all samples, retaining allocated storage and the required check count.
    pub fn clear(&mut self) {
        self.samples.clear();
        self.last = None;
        self.previous.p.clear();
        self.previous.p.push(self.field.one());
        self.previous.q.clear();
        self.current.p.clear();
        self.current.q.clear();
        self.current.q.push(self.field.one());
        self.checks = 0;
    }

    // Interleaving independent Horner evaluations helps for machine-word
    // finite fields. Avoid speculative arithmetic on large or heap-backed values.
    fn can_interleave(&self) -> bool {
        self.finite
            && size_of::<F::Element>() <= size_of::<u64>()
            && !std::mem::needs_drop::<F::Element>()
    }

    /// Incorporate a sample or check it against the current candidate.
    ///
    /// A repeated node returns [`ThieleStatus::Unlucky`] without changing state.
    /// A singular update also returns `Unlucky` and discards the new point,
    /// resetting the consecutive checks. Try a different node. If the final
    /// check against earlier samples fails, `Unlucky` resets verification.
    /// Continue sampling or [clear](Self::clear) and retry in a different order.
    ///
    /// Further samples after `Done` can still invalidate the result.
    pub fn push(&mut self, x: F::Element, y: F::Element) -> ThieleStatus {
        self.try_push(x, y).unwrap_or(ThieleStatus::Unlucky)
    }

    /// Like [`Self::push`], returning the reason for `Unlucky` as an error.
    /// Successful pushes return `NeedMore` or `Done`.
    pub fn try_push(&mut self, x: F::Element, y: F::Element) -> Result<ThieleStatus, ThieleError> {
        let interleave = self.can_interleave();
        let Entry::Vacant(slot) = self.samples.entry(x) else {
            return Err(ThieleError::RepeatedNode);
        };
        let x = slot.key();
        let f = &self.field;
        if let Some(last) = &self.last {
            let Convergent { p, q } = &self.current;
            // During verification the previous convergent is unlikely to be
            // needed. Short polynomials also cost less to evaluate separately.
            let (mut a, q, previous) =
                if interleave && self.checks == 0 && p.len().min(q.len()) >= 7 {
                    let [p, q, r, s] =
                        horner(f, [p, q, &self.previous.p, &self.previous.q], [x; 4]);
                    (p, q, Some((r, s)))
                } else {
                    (evaluate(f, p, x), evaluate(f, q, x), None)
                };
            f.sub_mul_assign(&mut a, &y, &q);
            if f.is_zero(&a) && !f.is_zero(&q) {
                slot.insert(Some(y));
                if self.is_done() {
                    return Ok(ThieleStatus::Done);
                }
                self.checks += 1;
                if self.checks < self.required {
                    return Ok(ThieleStatus::NeedMore);
                }
                return self.verify();
            }

            self.checks = 0;
            // For consecutive convergents C=(P,Q) and D=(R,S), solve
            //     B C + A (X - last) D
            // at x using A=P(x)-y Q(x), B=(x-last)(y S(x)-R(x)).
            // This is Thiele's next partial quotient B/A. Keep both
            // factors over finite fields to avoid any inversion.
            let (r, s) = previous.unwrap_or_else(|| {
                (
                    evaluate(f, &self.previous.p, x),
                    evaluate(f, &self.previous.q, x),
                )
            });
            let mut b = f.mul(&y, &s);
            f.sub_assign(&mut b, &r);
            f.mul_assign(&mut b, &f.sub(x, last));
            if f.is_zero(&a) || f.is_zero(&b) {
                return Err(ThieleError::SingularUpdate);
            }
            if !self.finite {
                // Avoid accumulating large common factors over the rationals.
                let inv = f.try_inv(&a).ok_or(ThieleError::SingularUpdate)?;
                f.mul_assign(&mut b, &inv);
                a = f.one();
            }
            advance(f, &mut self.previous.p, &self.current.p, last, &a, &b);
            advance(f, &mut self.previous.q, &self.current.q, last, &a, &b);
            std::mem::swap(&mut self.previous, &mut self.current);
        } else if !f.is_zero(&y) {
            self.current.p.push(y.clone());
        }
        self.last = Some(x.clone());
        // At this node the next update multiplies D by X - last, and
        // thereafter both convergents satisfy P(x) = y Q(x). Only Q(x) = 0
        // can invalidate the sample in exact arithmetic. Retain y for all
        // infinite fields, which include floating-point implementations.
        slot.insert((!self.finite).then_some(y));
        Ok(ThieleStatus::NeedMore)
    }

    fn matches_samples(&self) -> bool {
        let f = &self.field;
        let Convergent { p, q } = &self.current;
        let valid = |x: &F::Element, y: &Option<F::Element>, d: &F::Element| {
            !f.is_zero(d) && y.as_ref().is_none_or(|y| f.mul(y, d) == evaluate(f, p, x))
        };
        let mut samples = self.samples.iter();
        if self.can_interleave() {
            const WIDTH: usize = 8;
            while samples.len() >= WIDTH {
                let group = std::array::from_fn(|_| samples.next().unwrap());
                let denominators = horner(f, [q.as_slice(); WIDTH], group.map(|(x, _)| x));
                for ((x, y), d) in group.into_iter().zip(&denominators) {
                    if !valid(x, y, d) {
                        return false;
                    }
                }
            }
        }
        samples.all(|(x, y)| valid(x, y, &evaluate(f, q, x)))
    }

    fn verify(&mut self) -> Result<ThieleStatus, ThieleError> {
        if !self.matches_samples() {
            self.checks = 0;
            return Err(ThieleError::FailedVerification);
        }
        let f = &self.field;
        let Convergent { p, q } = &mut self.current;
        // The determinant of adjacent convergents only gains factors
        // X - last (and nonzero scalars). Any common factor of p and q
        // would therefore vanish at a checked node. No gcd is needed.
        let inv = f.inv(q.last().unwrap());
        for c in p.iter_mut().chain(q) {
            f.mul_assign(c, &inv);
        }
        Ok(ThieleStatus::Done)
    }
}

// Interleave N independent Horner chains. Evaluate any unequal high-degree
// tails separately so the main loop needs no padding or degree tests.
#[inline]
fn horner<F: Field, const N: usize>(
    f: &F,
    polys: [&[F::Element]; N],
    xs: [&F::Element; N],
) -> [F::Element; N] {
    let common = polys
        .iter()
        .map(|p| p.len())
        .min()
        .unwrap()
        .saturating_sub(1);
    let mut values = std::array::from_fn(|i| evaluate(f, &polys[i][common..], xs[i]));
    for j in (0..common).rev() {
        for i in 0..N {
            f.mul_assign(&mut values[i], xs[i]);
            f.add_assign(&mut values[i], &polys[i][j]);
        }
    }
    values
}

// Replace previous by a (X - last) previous + b current, in place.
fn advance<F: Field>(
    f: &F,
    previous: &mut Vec<F::Element>,
    current: &[F::Element],
    last: &F::Element,
    a: &F::Element,
    b: &F::Element,
) {
    previous.resize((previous.len() + 1).max(current.len()), f.zero());
    for i in (0..previous.len()).rev() {
        let mut c = if i == 0 {
            f.zero()
        } else {
            previous[i - 1].clone()
        };
        f.sub_mul_assign(&mut c, last, &previous[i]);
        f.mul_assign(&mut c, a);
        if let Some(v) = current.get(i) {
            f.add_mul_assign(&mut c, b, v);
        }
        previous[i] = c;
    }
    while previous.last().is_some_and(|c| f.is_zero(c)) {
        previous.pop();
    }
}

#[cfg(test)]
mod tests {
    use super::{ThieleInterpolator, ThieleStatus::*};
    use crate::domains::{
        Field, Ring,
        finite_field::{FiniteFieldCore, Zp64},
        rational::{Q, Rational},
    };

    #[test]
    fn only_distinct_nodes_verify_and_clear_allows_reuse() {
        let mut t = ThieleInterpolator::new(&Q);
        assert!(t.is_empty());
        assert_eq!(t.samples_needed(), 4);
        assert!(t.candidate().is_none());
        assert!(t.result().is_none());
        assert!(t.evaluate(&Q.zero()).is_none());
        assert_eq!(t.push(0.into(), 0.into()), NeedMore);
        assert_eq!(t.push(1.into(), 0.into()), NeedMore);
        assert_eq!(t.push(1.into(), 0.into()), Unlucky);
        assert_eq!(t.push(0.into(), 1.into()), Unlucky);
        assert_eq!(t.len(), 2);
        assert_eq!(t.samples_needed(), 2);
        assert_eq!(t.push(2.into(), 0.into()), NeedMore);
        assert_eq!(t.push(3.into(), 0.into()), Done);
        assert_eq!(t.samples_needed(), 0);
        assert!(t.result().unwrap().0.is_empty());
        assert_eq!(t.result().unwrap().1, [1]);
        t.clear();
        assert!(t.is_empty());
        for x in 0..4 {
            assert_eq!(
                t.push(x.into(), 5.into()),
                if x == 3 { Done } else { NeedMore }
            );
        }
        let (p, q) = t.into_result().unwrap();
        assert_eq!(p, [5]);
        assert_eq!(q, [1]);
    }

    #[test]
    fn a_later_disagreement_reopens_verification() {
        // x(x-1) agrees with zero at 0 and 1. At 4 the intermediate
        // candidate has a pole, but the actual sample is finite.
        let mut t = ThieleInterpolator::with_verification_points(&Q, 1);
        for (x, status) in [NeedMore, Done, NeedMore, NeedMore, NeedMore, Done]
            .into_iter()
            .enumerate()
        {
            let x = x as i64;
            if x == 4 {
                assert_eq!(t.evaluate(&x.into()), None);
            }
            assert_eq!(t.push(x.into(), (x * (x - 1)).into()), status);
            assert_eq!(t.result().is_some(), status == Done);
        }
        let (p, q) = t.result().unwrap();
        assert_eq!(p, [0, -1, 1]);
        assert_eq!(q, [1]);
        assert_eq!(t.push(6.into(), 30.into()), Done);
    }

    #[test]
    fn singular_update_can_be_retried_after_another_node() {
        let mut t = ThieleInterpolator::with_verification_points(&Q, 2);
        // x² at -1, 0, 1: the third sample matches the first convergent.
        assert_eq!(t.push((-1).into(), 1.into()), NeedMore);
        assert_eq!(t.push(0.into(), 0.into()), NeedMore);
        assert_eq!(t.push(1.into(), 1.into()), Unlucky);
        assert_eq!(t.evaluate(&1.into()), Some((-1).into()));
        assert_eq!(t.len(), 2);
        assert_eq!(t.push(2.into(), 4.into()), NeedMore);
        assert_eq!(t.push(1.into(), 1.into()), NeedMore);
        assert_eq!(t.push(3.into(), 9.into()), NeedMore);
        assert_eq!(t.push(4.into(), 16.into()), Done);
        assert_eq!(t.result().unwrap().0, [0, 0, 1]);
    }

    #[test]
    fn verification_detects_old_poles_and_discarded_agreements() {
        let mut t = ThieleInterpolator::with_verification_points(&Q, 2);
        // The third sample produces x/x. Later values of 1 cannot
        // certify it because it has become undefined at the first node.
        for (x, y) in [(0, 0), (1, 1), (2, 1), (3, 1)] {
            assert_eq!(t.push(x.into(), y.into()), NeedMore);
        }
        assert_eq!(t.evaluate(&0.into()), None);
        assert_eq!(t.push(4.into(), 1.into()), Unlucky);
        assert_eq!(t.samples_needed(), 2);
        assert!(t.result().is_none());

        // y=x fits the new points, but violates the early check at x=1.
        t.clear();
        for (x, y) in [(0, 0), (1, 0), (2, 2), (3, 3)] {
            assert_eq!(t.push(x.into(), y.into()), NeedMore);
        }
        assert_eq!(t.push(4.into(), 4.into()), Unlucky);
        assert!(t.into_result().is_none());
    }

    #[test]
    fn batched_verification_checks_poles_and_earlier_agreements() {
        let f = Zp64::new(101);
        // Exactly eight samples, so both failures must be caught inside
        // a full batch, regardless of the hash table's iteration order.
        for ys in [
            [0, 1, 1, 1, 1, 1, 1, 1], // x/x is undefined at the first node
            [0, 0, 2, 3, 4, 5, 6, 7], // x violates the check at the second
        ] {
            let mut t = ThieleInterpolator::with_verification_points(&f, 5);
            for (i, y) in ys.into_iter().enumerate() {
                let status = t.push(f.to_element(i as u64), f.to_element(y));
                assert_eq!(status, if i == 7 { Unlucky } else { NeedMore });
            }
            assert_eq!(t.samples_needed(), 5);
            assert!(t.result().is_none());
        }
    }

    #[test]
    fn interleaved_horner_matches_scalar_at_unequal_degrees() {
        let f = Zp64::new(101);
        let coeffs: Vec<_> = (1..=23).map(|i| f.to_element(i)).collect();
        let xs = [0, 1, 2, 100].map(|x| f.to_element(x));
        for lengths in [[0, 1, 5, 12], [9, 8, 7, 8], [17, 23, 21, 21]] {
            let polys = lengths.map(|n| &coeffs[..n]);
            let actual = super::horner(&f, polys, xs.each_ref());
            for i in 0..4 {
                assert_eq!(actual[i], super::evaluate(&f, polys[i], &xs[i]));
            }
        }
    }

    #[test]
    fn recovers_balanced_and_unbalanced_degrees_over_a_prime_field() {
        let f = Zp64::new(2_305_843_009_213_693_951);
        let mut t = ThieleInterpolator::new(&f);
        for (n, d) in [(0, 12), (12, 0), (1, 1), (18, 18), (3, 23), (23, 3)] {
            t.clear();
            let value = |x| {
                let num = f.pow(&f.to_element(x + 2), n);
                let den = f.pow(&f.to_element(x + 3), d);
                f.div(&num, &den)
            };
            for i in 0..100 {
                if t.push(f.to_element(i), value(i)) == Done {
                    break;
                }
            }
            let (p, q) = t.result().unwrap();
            assert_eq!((p.len() - 1, q.len() - 1), (n as usize, d as usize));
            assert_eq!(q.last(), Some(&f.one()));
            for i in 100..150 {
                assert_eq!(t.evaluate(&f.to_element(i)), Some(value(i)));
            }
        }
    }

    #[test]
    fn rational_coefficients_and_poles() {
        let mut t = ThieleInterpolator::new(&Q);
        for x in 0i64..16 {
            if t.push(x.into(), Rational::from((x * x + 5, 2 * x + 2))) == Done {
                break;
            }
        }
        let (p, q) = t.result().unwrap();
        assert_eq!(
            p,
            [Rational::from((5, 2)), Q.zero(), Rational::from((1, 2))]
        );
        assert_eq!(q, [1, 1]);
        assert_eq!(t.evaluate(&(-1).into()), None);
    }
}
