//! The Ben-Or–Tiwari race of the univariate polynomial steps (FireFly,
//! arXiv:1904.00009, Sect. 2.1, `PolyReconst::berlekamp_massey_step`),
//! behind the hidden switches [`Reconstructor::ben_or_tiwari_race`] and
//! [`Reconstructor::ben_or_tiwari_lines`].
//!
//! When the samples of a univariate polynomial `h` of degree at most `d` lie
//! on a geometric sequence `x_0 * a^j`, they satisfy a linear recurrence of
//! order `t`, the number of terms of `h`: `s_j = sum_e c_e x_0^e (a^e)^j`.
//! An online Berlekamp–Massey algorithm ([`OnlineBm`]) runs next to the
//! interpolation that discovers the degree (Newton or Thiele) on the same
//! samples. Once its recurrence has predicted `checks` samples in a row after
//! at least `2t + checks` samples, the roots of the characteristic polynomial
//! are the powers `a^e`: the exponents follow from evaluating the
//! characteristic polynomial at `a^0, a^1, ..., a^d` ([`exponents`]), and a
//! transposed Vandermonde solve gives the coefficients ([`recover`]). That
//! takes about `2t + checks` samples instead of `d + 1 + checks`.
//!
//! The exponents are bounded by `d`, small compared to the prime, so they
//! can be found on any prime, smooth or not: by FireFly's scan of the powers
//! `a^0, ..., a^d`, by a chirp-z transform, or, for few terms and a large
//! `d`, by root finding and a discrete logarithm bounded by `d` (see
//! [`exponents`]).
//!
//! Whichever finishes first wins; the interpolation that discovers the
//! degree wins a tie. A recovery that fails (the scan finds fewer roots than
//! the recurrence has terms, the base has a small order, or the candidate
//! disagrees with a sample) drops the race, and the interpolation continues
//! as without it.
use super::*;
use crate::{
    domains::{Field, Ring, RingOps},
    kernels::{DensePolynomialMulRequest, GeometricSequenceStepRequest},
    poly::univariate::DenseFiniteFieldRootContext,
};
use ahash::HashMap;

/// The Berlekamp–Massey algorithm, one sample at a time: after every
/// [`push`](Self::push), the state is that of
/// [`Field::find_linear_recurrence_relation`] on all samples so far.
#[derive(Clone, Debug)]
pub(super) struct OnlineBm {
    samples: Vec<Element>,
    /// The connection polynomial `1 + c_1 z + ... + c_L z^L`, possibly
    /// followed by zeros.
    c: Vec<Element>,
    /// The connection polynomial before the last length change.
    b: Vec<Element>,
    /// The length `L` of the shortest recurrence.
    terms: usize,
    /// The samples since the last length change.
    m: usize,
    /// The inverse of the discrepancy at the last length change.
    b_inv: Element,
    /// The samples predicted in a row by the current recurrence.
    stable: usize,
}

impl OnlineBm {
    pub(super) fn new(f: &Zp64) -> Self {
        Self {
            samples: Vec::new(),
            c: vec![f.one()],
            b: vec![f.one()],
            terms: 0,
            m: 1,
            b_inv: f.one(),
            stable: 0,
        }
    }

    /// Add the next sample: `O(L)` field operations.
    pub(super) fn push(&mut self, f: &Zp64, y: Element) {
        let n = self.samples.len();
        self.samples.push(y);
        let mut error = y;
        for i in 1..=self.terms {
            f.add_mul_assign(&mut error, &self.c[i], &self.samples[n - i]);
        }
        if f.is_zero(&error) {
            self.m += 1;
            self.stable += 1;
            return;
        }
        let factor = f.mul(&error, &self.b_inv);
        let previous = (2 * self.terms <= n).then(|| self.c.clone());
        if self.c.len() < self.m + self.b.len() {
            self.c.resize(self.m + self.b.len(), f.zero());
        }
        for (j, b) in self.b.iter().enumerate() {
            f.sub_mul_assign(&mut self.c[j + self.m], b, &factor);
        }
        if let Some(previous) = previous {
            self.terms = n + 1 - self.terms;
            self.b = previous;
            self.b_inv = f.inv(&error);
            self.m = 1;
        } else {
            self.m += 1;
        }
        self.stable = 0;
    }

    /// The number of samples.
    pub(super) fn len(&self) -> usize {
        self.samples.len()
    }

    /// The length of the shortest recurrence: the number of terms of a
    /// polynomial that it describes.
    pub(super) fn terms(&self) -> usize {
        self.terms
    }

    /// The recurrence `s_n = sum_j r_j s_(n-j-1)` and the number of samples
    /// that it predicted in a row, as
    /// [`Field::find_linear_recurrence_relation`] gives them.
    #[cfg(test)]
    pub(super) fn recurrence(&self, f: &Zp64) -> (Vec<Element>, usize) {
        (
            self.c[1..=self.terms].iter().map(|x| f.neg(x)).collect(),
            self.stable,
        )
    }

    /// Whether a recovery can be tried with `checks` checks: at least
    /// `2L + checks` samples, the last `checks` of them predicted. This is
    /// the rule of the BMA methods (`bma::recover`).
    pub(super) fn ready(&self, checks: usize) -> bool {
        self.samples.len() >= 2 * self.terms + checks && self.stable >= checks
    }

    /// The samples still to be added before [`Self::ready`] can hold, at
    /// least one: a lower bound, since a recurrence never gets shorter (see
    /// `bma::recovery_bound`).
    pub(super) fn needed(&self, checks: usize) -> usize {
        let n = self.samples.len();
        super::bma::recovery_bound(n, self.terms, self.stable, checks) - n
    }

    /// The characteristic polynomial `z^L + c_1 z^(L-1) + ... + c_L`, in
    /// ascending order: its roots are the ratios of the geometric terms.
    fn characteristic(&self, f: &Zp64) -> Vec<Element> {
        let mut lambda: Vec<_> = (1..=self.terms).rev().map(|i| self.c[i]).collect();
        lambda.push(f.one());
        lambda
    }
}

/// The ratio `a` of a geometric sequence of sample points, with the largest
/// bound below its multiplicative order checked so far. Exponents in
/// `0..=bound` are only told apart by `a^e` when the order exceeds `bound`.
#[derive(Clone, Debug)]
pub(super) struct Ratio {
    ratio: Element,
    /// `a^k != 1` for `0 < k <= checked`.
    checked: u16,
    /// `a^checked`.
    power: Element,
    /// `a^k == 1` for some `0 < k`, at most the first bound that failed.
    small_order: bool,
}

impl Ratio {
    pub(super) fn new(f: &Zp64, ratio: Element) -> Self {
        Self {
            ratio,
            checked: 0,
            power: f.one(),
            small_order: false,
        }
    }

    /// Whether the order of the ratio exceeds `bound`.
    fn order_exceeds(&mut self, f: &Zp64, bound: u16) -> bool {
        while !self.small_order && self.checked < bound {
            f.mul_assign(&mut self.power, &self.ratio);
            self.checked += 1;
            self.small_order = f.is_one(&self.power);
        }
        !self.small_order || self.checked > bound
    }
}

/// Above this many terms, and `TERMS_TIMES_WIDTH_FOR_CHIRP` terms times
/// exponents, [`exponents`] evaluates the characteristic polynomial at all
/// powers with one convolution (tuned empirically).
const TERMS_FOR_CHIRP: usize = 64;
/// See [`TERMS_FOR_CHIRP`].
const TERMS_TIMES_WIDTH_FOR_CHIRP: usize = 1 << 19;
/// From this many exponents per term on, [`exponents`] finds the roots and
/// their discrete logarithms (tuned empirically).
const WIDTH_PER_TERM_FOR_ROOTS: usize = 1024;

/// The exponents `e` in `0..=bound` at which `lambda` (ascending, monic, of
/// degree `L`, with a nonzero constant term) vanishes at `ratio^e`, with the
/// roots `ratio^e`, in ascending order of `e`; `None` unless there are
/// exactly `L`. The ratio must have order above `bound`.
///
/// Three routes give the same result; the cheapest is chosen by size. With
/// `W = bound + 1` exponents (measured at 64-bit primes, in field
/// multiplications of about 1.6 ns):
/// - FireFly's scan (`PolyReconst::rootsexponents`): `lambda` at `ratio^0`,
///   `ratio^1`, ... as the sum of the `L + 1` geometric sequences
///   `lambda_i (ratio^i)^k`, summed with lazy reduction by the ring's
///   kernel, until the `L`-th root: `L W` multiplications at most.
/// - For `L >= 64` and `L W >= 2^19`, all values at once by a chirp-z
///   transform, one convolution of `L + 1` by `L + W` coefficients
///   (up to four times faster at `L = 256, W = 4096`).
/// - For `W >= 1024 L`, the roots by Cantor–Zassenhaus (about `600 L^2`
///   multiplications), then the discrete logarithm of each, bounded by
///   `bound`, by baby-step giant-step with `sqrt(L W)` baby steps. The
///   discrete logarithm takes a negligible part; root finding dominates, so
///   this only wins for few terms and wide windows, e.g. five times
///   faster than the scan at `L = 4, W = 16384`. Pohlig–Hellman would need
///   a smooth `p - 1` and a ratio of known order, and saves nothing more.
pub(super) fn exponents(
    f: &Zp64,
    lambda: &[Element],
    ratio: &Element,
    bound: u16,
) -> Option<Vec<(u16, Element)>> {
    let terms = lambda.len() - 1;
    let width = usize::from(bound) + 1;
    if terms == 0 {
        Some(Vec::new())
    } else if width >= WIDTH_PER_TERM_FOR_ROOTS * terms {
        roots_and_logarithms(f, lambda, ratio, bound)
    } else if terms >= TERMS_FOR_CHIRP && terms * width >= TERMS_TIMES_WIDTH_FOR_CHIRP {
        chirp(f, lambda, ratio, bound).unwrap_or_else(|| scan(f, lambda, ratio, bound))
    } else {
        scan(f, lambda, ratio, bound)
    }
}

/// The scan route of [`exponents`].
fn scan(f: &Zp64, lambda: &[Element], ratio: &Element, bound: u16) -> Option<Vec<(u16, Element)>> {
    let terms = lambda.len() - 1;
    let mut found = Vec::with_capacity(terms);
    let mut ratios = Vec::with_capacity(terms + 1);
    let mut power = f.one();
    for _ in 0..=terms {
        ratios.push(power);
        f.mul_assign(&mut power, ratio);
    }
    let mut current = lambda.to_vec();
    let kernels = f.kernels().geometric_sequences();
    let mut root = f.one();
    for e in 0..=bound {
        let sum = kernels
            .and_then(|k| {
                k.try_sum_and_advance_geometric_sequences(GeometricSequenceStepRequest {
                    current: &mut current,
                    ratios: &ratios,
                })
            })
            .unwrap_or_else(|| {
                let mut sum = f.zero();
                for (c, r) in current.iter_mut().zip(&ratios) {
                    f.add_assign(&mut sum, &*c);
                    f.mul_assign(c, r);
                }
                sum
            });
        if f.is_zero(&sum) {
            found.push((e, root));
            if found.len() == terms {
                return Some(found);
            }
        }
        f.mul_assign(&mut root, ratio);
    }
    None
}

/// The chirp-z route of [`exponents`], or `None` when the ring's kernel
/// declines the convolution. With `a = ratio` and
/// `i k = C(i+k, 2) - C(i, 2) - C(k, 2)`,
/// `lambda(a^k) = a^-C(k,2) sum_i lambda_i a^-C(i,2) a^C(i+k,2)`.
fn chirp(
    f: &Zp64,
    lambda: &[Element],
    ratio: &Element,
    bound: u16,
) -> Option<Option<Vec<(u16, Element)>>> {
    let terms = lambda.len() - 1;
    let width = usize::from(bound) + 1;
    let kernels = f.kernels().polynomial()?;
    let len = terms + width;
    // `chirp[j] = a^C(j,2)` for `j < len`, and the weighted coefficients in
    // reverse order.
    let inverse = f.inv(ratio);
    let mut chirp = Vec::with_capacity(len);
    let mut weighted = Vec::with_capacity(terms + 1);
    let (mut value, mut step, mut inverse_value, mut inverse_step) =
        (f.one(), f.one(), f.one(), f.one());
    for j in 0..len {
        chirp.push(value);
        if j <= terms {
            weighted.push(f.mul(&lambda[j], &inverse_value));
        }
        f.mul_assign(&mut value, &step);
        f.mul_assign(&mut step, ratio);
        f.mul_assign(&mut inverse_value, &inverse_step);
        f.mul_assign(&mut inverse_step, &inverse);
    }
    weighted.reverse();
    let indices: Vec<u32> = (0..len as u32).collect();
    let product = kernels.try_dense_mul(DensePolynomialMulRequest {
        output_len: terms + len,
        left_coefficients: &weighted,
        left_indices: &indices[..=terms],
        right_coefficients: &chirp,
        right_indices: &indices,
    })?;
    // `lambda(a^k)` vanishes when coefficient `terms + k` of the product does.
    let mut nonzero = vec![false; width];
    for (index, coefficient) in product {
        if let Some(k) = (index as usize).checked_sub(terms)
            && k < width
        {
            nonzero[k] = !f.is_zero(&coefficient);
        }
    }
    let mut found = Vec::with_capacity(terms);
    let mut root = f.one();
    for (e, nonzero) in nonzero.into_iter().enumerate() {
        if !nonzero {
            if found.len() == terms {
                return Some(None);
            }
            found.push((e as u16, root));
        }
        f.mul_assign(&mut root, ratio);
    }
    Some((found.len() == terms).then_some(found))
}

/// The route of [`exponents`] through the roots of `lambda` and their
/// discrete logarithms, by baby-step giant-step bounded by `bound`.
///
/// The root finder splits factors at unseeded random shifts. They change
/// only the order in which the roots are found, which the sort removes,
/// except that the finder gives up, failing the recovery, with probability
/// at most 2^-64 per factor (see `bma::recover`).
fn roots_and_logarithms(
    f: &Zp64,
    lambda: &[Element],
    ratio: &Element,
    bound: u16,
) -> Option<Vec<(u16, Element)>> {
    let terms = lambda.len() - 1;
    let roots = DenseFiniteFieldRootContext::new(f).find_distinct_nonzero_roots(lambda)?;
    if roots.len() != terms {
        return None;
    }
    let width = usize::from(bound) + 1;
    // `ratio^j` for `j < baby`; a root `ratio^(i baby + j)` is found after
    // `i` giant steps.
    let baby = (((terms * width) as f64).sqrt().ceil() as usize).clamp(1, width);
    let mut table = HashMap::with_capacity_and_hasher(baby, Default::default());
    let mut power = f.one();
    for j in 0..baby {
        table.insert(power, j);
        f.mul_assign(&mut power, ratio);
    }
    let giant = f.inv(&power);
    let mut found = Vec::with_capacity(terms);
    for root in roots {
        let mut value = root;
        let mut offset = 0;
        let e = loop {
            if let Some(j) = table.get(&value) {
                break offset + j;
            }
            offset += baby;
            if offset >= width {
                return None;
            }
            f.mul_assign(&mut value, &giant);
        };
        if e >= width {
            return None;
        }
        found.push((e as u16, root));
    }
    found.sort_unstable_by_key(|(e, _)| *e);
    Some(found)
}

/// Recover the polynomial `h(x) = sum_e c_e x^e` of degree at most `bound`
/// from its samples `s_j = h(x0 * ratio^j)` in `bm`, which must be
/// [ready](OnlineBm::ready). Returns the terms `(e, c_e)` with nonzero
/// coefficients in ascending order of `e`, or `None` when the samples do not
/// come from such a polynomial (as far as the checks can tell) or the
/// exponents cannot be told apart.
pub(super) fn recover(
    template: &Polynomial,
    bm: &OnlineBm,
    ratio: &mut Ratio,
    x0: &Element,
    bound: u16,
) -> Option<Vec<(u16, Element)>> {
    let f = template.ring();
    let terms = bm.terms();
    if terms == 0 {
        return Some(Vec::new());
    }
    if terms > usize::from(bound) + 1 || !ratio.order_exceeds(f, bound) {
        return None;
    }
    let lambda = bm.characteristic(f);
    // A root zero is no power of the ratio.
    if f.is_zero(&lambda[0]) {
        return None;
    }
    let found = exponents(f, &lambda, &ratio.ratio, bound)?;
    let roots: Vec<_> = found.iter().map(|(_, r)| *r).collect();
    // `s_j = sum_i w_i r_i^(j+1)` with `w_i = c_e x0^e / r_i`.
    let weights = template.solve_shifted_transposed_vandermonde(&roots, &bm.samples[..terms]);
    let mut current: Vec<_> = weights
        .iter()
        .zip(&roots)
        .map(|(w, r)| f.mul(w, r))
        .collect();
    for expected in &bm.samples {
        if current.iter().fold(f.zero(), |s, c| f.add(&s, c)) != *expected {
            return None;
        }
        for (c, r) in current.iter_mut().zip(&roots) {
            f.mul_assign(c, r);
        }
    }
    // `c_e = w_i (ratio / x0)^e`.
    let scale = f.div(&ratio.ratio, x0);
    let unit = f.is_one(&scale);
    Some(
        found
            .into_iter()
            .zip(weights)
            .map(|((e, _), w)| {
                let c = if unit {
                    w
                } else {
                    f.mul(&w, &f.pow(&scale, u64::from(e)))
                };
                (e, c)
            })
            .collect(),
    )
}

/// One consecutive run of samples of a line.
#[derive(Clone, Debug)]
struct Run {
    /// The stream index of the first sample of the run.
    first: u64,
    bm: OnlineBm,
}

/// The Ben-Or–Tiwari race of a Thiele interpolation along a line whose
/// samples are `t_i = start * ratio^i` (see [`Reconstructor::ben_or_tiwari_lines`]):
/// one run for the function and one for its reciprocal. A run covers
/// consecutive samples of the stream; a sample without a value, a repeated
/// `t` or, for the reciprocal, a zero starts the run again after it. A run
/// whose recurrence is too long for a polynomial of degree `bound`, or whose
/// recovery fails, is dropped for good.
pub(super) struct LineRace {
    start: Element,
    ratio: Ratio,
    bound: u16,
    checks: usize,
    /// The known sample of the interpolation, which is not on the sequence:
    /// a free check of a candidate.
    known: Option<(Element, Element)>,
    /// The runs of the function and of its reciprocal, `None` once dropped.
    runs: [Option<Option<Run>>; 2],
}

impl LineRace {
    pub(super) fn new(
        f: &Zp64,
        (start, ratio): (Element, Element),
        bound: u16,
        checks: usize,
        known: Option<(Element, Element)>,
    ) -> Self {
        Self {
            start,
            ratio: Ratio::new(f, ratio),
            bound,
            checks,
            known,
            runs: [Some(None), Some(None)],
        }
    }

    /// The samples that the race still reads at least before a run can
    /// finish, or `None` when both runs are dropped.
    pub(super) fn needed(&self) -> Option<usize> {
        self.runs
            .iter()
            .flatten()
            .map(|run| {
                run.as_ref()
                    .map_or(self.checks.max(1), |run| run.bm.needed(self.checks))
            })
            .min()
    }

    /// Add sample `index` of the stream with the value `y`. Returns the
    /// terms of a polynomial `h` of degree at most the bound, and whether
    /// the function is `1 / h` rather than `h`, once a run recovers one.
    pub(super) fn add(
        &mut self,
        template: &Polynomial,
        index: u64,
        y: Element,
    ) -> Option<(Vec<(u16, Element)>, bool)> {
        let f = template.ring();
        for reciprocal in [false, true] {
            let Some(slot) = &mut self.runs[usize::from(reciprocal)] else {
                continue;
            };
            if reciprocal && f.is_zero(&y) {
                // Start again at the next sample.
                *slot = None;
                continue;
            }
            let value = if reciprocal { f.inv(&y) } else { y };
            if !slot
                .as_ref()
                .is_some_and(|run| run.first + run.bm.len() as u64 == index)
            {
                *slot = Some(Run {
                    first: index,
                    bm: OnlineBm::new(f),
                });
            }
            let run = slot.as_mut().unwrap();
            run.bm.push(f, value);
            if run.bm.terms() > usize::from(self.bound) + 1 {
                self.runs[usize::from(reciprocal)] = None;
                continue;
            }
            if !run.bm.ready(self.checks) {
                continue;
            }
            let x0 = f.mul(&self.start, &f.pow(&self.ratio.ratio, run.first));
            let terms = recover(template, &run.bm, &mut self.ratio, &x0, self.bound)
                .filter(|terms| self.agrees_with_known(f, terms, reciprocal));
            match terms {
                Some(terms) => return Some((terms, reciprocal)),
                None => self.runs[usize::from(reciprocal)] = None,
            }
        }
        None
    }

    /// Whether the candidate agrees with the known sample, if any.
    fn agrees_with_known(&self, f: &Zp64, terms: &[(u16, Element)], reciprocal: bool) -> bool {
        let Some((t, y)) = &self.known else {
            return true;
        };
        let h = terms.iter().fold(f.zero(), |s, (e, c)| {
            f.add(&s, &f.mul(c, &f.pow(t, u64::from(*e))))
        });
        if reciprocal {
            f.is_one(&f.mul(&h, y))
        } else {
            h == *y
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domains::finite_field::FiniteFieldCore;

    fn field() -> Zp64 {
        Zp64::new(2305843009213693967)
    }

    /// After every sample, the online state equals the batch algorithm on
    /// the prefix, also for sequences that are not recurrences of small
    /// order.
    #[test]
    fn online_bm_matches_batch_on_every_prefix() {
        let f = field();
        let a = f.to_element(1234567);
        let sequences: Vec<Vec<Element>> = vec![
            // 3 x^2 + 5 x^17 at a^(j+1)
            (1..40u64)
                .map(|j| {
                    let x = f.pow(&a, j);
                    f.add(
                        &f.mul(&f.to_element(3), &f.pow(&x, 2)),
                        &f.mul(&f.to_element(5), &f.pow(&x, 17)),
                    )
                })
                .collect(),
            // pseudo-random
            (1..40u64)
                .map(|j| f.to_element(j.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 8))
                .collect(),
            // zeros, then a jump
            (0..30u64)
                .map(|j| f.to_element(u64::from(j >= 7) * (j * j + 1)))
                .collect(),
        ];
        for samples in sequences {
            let mut bm = OnlineBm::new(&f);
            for (n, y) in samples.iter().enumerate() {
                bm.push(&f, *y);
                let (recurrence, stable) = f.find_linear_recurrence_relation(&samples[..=n]);
                assert_eq!(bm.recurrence(&f), (recurrence, stable), "prefix {}", n + 1);
            }
        }
    }

    /// A sparse polynomial of high degree is recovered from `2t + checks`
    /// samples on any geometric sequence; exponents beyond the bound are not.
    #[test]
    fn recovers_sparse_polynomial() {
        let f = field();
        let template = Polynomial::new(&f, None, Arc::new(vec![]));
        let ratio = f.to_element(987654321);
        let x0 = f.to_element(31415926);
        let terms = [(0u16, 7u64), (5, 11), (999, 13)];
        let h = |x: &Element| {
            terms.iter().fold(f.zero(), |s, (e, c)| {
                f.add(&s, &f.mul(&f.to_element(*c), &f.pow(x, u64::from(*e))))
            })
        };
        let mut bm = OnlineBm::new(&f);
        let mut x = x0;
        while !bm.ready(3) {
            bm.push(&f, h(&x));
            f.mul_assign(&mut x, &ratio);
        }
        assert_eq!(bm.len(), 9);
        let expected: Vec<_> = terms.iter().map(|(e, c)| (*e, f.to_element(*c))).collect();
        let mut r = Ratio::new(&f, ratio);
        assert_eq!(recover(&template, &bm, &mut r, &x0, 1000), Some(expected));
        assert_eq!(recover(&template, &bm, &mut r, &x0, 998), None);
    }

    /// The scan, the chirp-z transform and the roots with bounded discrete
    /// logarithms find the same exponents, on a prime above 2^61 and on a
    /// smooth one, with the largest exponent at the bound; with one root
    /// that is no power within the bound, all of them fail.
    #[test]
    fn exponent_routes_agree() {
        let smooth = crate::domains::finite_field::SMOOTH_PRIMES
            .iter()
            .find(|(p, _, _)| *p > 1 << 61)
            .unwrap()
            .0;
        for prime in [2305843009213693967, smooth] {
            let f = Zp64::new(prime);
            let ratio = f.to_element(0x1234_5678_9abc_def % prime);
            for (terms, bound) in [(1usize, 9u16), (4, 64), (16, 512), (70, 4095)] {
                let mut exponents: Vec<u16> = (0..terms as u64)
                    .map(|i| ((i * 0x9e37_79b9 + 17) % u64::from(bound)) as u16)
                    .collect();
                exponents[0] = bound;
                exponents.sort_unstable();
                exponents.dedup();
                let roots: Vec<_> = exponents
                    .iter()
                    .map(|e| f.pow(&ratio, u64::from(*e)))
                    .collect();
                // `prod (z - r)`, ascending.
                let characteristic = |roots: &[Element]| {
                    let mut lambda = vec![f.one()];
                    for r in roots {
                        lambda.insert(0, f.zero());
                        for i in 0..lambda.len() - 1 {
                            let shifted = f.mul(&lambda[i + 1], r);
                            f.sub_assign(&mut lambda[i], &shifted);
                        }
                    }
                    lambda
                };
                let lambda = characteristic(&roots);
                let expected: Vec<_> = exponents.iter().copied().zip(roots.clone()).collect();
                let scanned = scan(&f, &lambda, &ratio, bound);
                assert_eq!(scanned.as_ref(), Some(&expected), "{prime} {terms} {bound}");
                // The kernel takes the convolution at 64-bit primes.
                let chirped = chirp(&f, &lambda, &ratio, bound).unwrap();
                assert_eq!(chirped, scanned, "{prime} {terms} {bound}");
                assert_eq!(roots_and_logarithms(&f, &lambda, &ratio, bound), scanned);
                assert_eq!(super::exponents(&f, &lambda, &ratio, bound), scanned);

                let mut foreign = roots.clone();
                foreign[0] = f.pow(&ratio, u64::from(bound) + 1);
                let lambda = characteristic(&foreign);
                assert_eq!(scan(&f, &lambda, &ratio, bound), None);
                assert_eq!(chirp(&f, &lambda, &ratio, bound), Some(None));
                assert_eq!(roots_and_logarithms(&f, &lambda, &ratio, bound), None);
            }
        }
    }

    /// A ratio whose order is within the bound gives no result.
    #[test]
    fn small_order_ratio_is_refused() {
        let f = Zp64::new(17);
        let mut r = Ratio::new(&f, f.to_element(16));
        assert!(r.order_exceeds(&f, 1));
        assert!(!r.order_exceeds(&f, 2));
        assert!(!r.order_exceeds(&f, 1000));
        assert!(r.order_exceeds(&f, 1));
    }
}
