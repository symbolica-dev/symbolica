//! The BMA methods. `PolynomialBma` is sparse polynomial interpolation after
//! Ben-Or–Tiwari: the oracle is sampled along a geometric sequence
//! `shift * alpha^k`, the Berlekamp–Massey algorithm (BMA) finds the linear
//! recurrence of the samples, its roots give the monomials through discrete
//! logarithms and a Kronecker map, and a transposed Vandermonde solve gives the
//! coefficients. `HuMonagan` interpolates rational functions: rows along the
//! last variable are reconstructed with Thiele interpolation at geometric points
//! of the other variables, scaled by a recursively reconstructed slice, and each
//! row coefficient is recovered by BMA. Both reuse the primitives of the
//! Hu–Monagan sparse GCD and need a prime from `SMOOTH_PRIMES`, whose
//! multiplicative group has a known factorization. For a polynomial output,
//! `Automatic` alternates the BMA sequence with balanced Zippel
//! ([`Context::automatic_polynomial`]).
//!
//! Every sample point is a function of the seed, the prime and the step. The
//! generator `alpha` of the multiplicative group is fixed by the prime, and the
//! bases of the sequences by `alpha` and the Kronecker box. The fixed point of
//! the sequences is the point of the epoch with the role `BmaFixed`, and the
//! checks of a slice are keyed by the role `SliceCheck`, the epoch and the
//! number of variables of the slice. The
//! fixed point does not depend on the box: an attempt that is repeated with a
//! larger degree bound after a slice exceeded the bound (which also widens a
//! uniform box) continues its Thiele rows through the point from the cache.
use super::*;
use super::{
    context::{Context, Hook, LineSamples, evaluate, univariate_coefficient},
    driver::{FIELD_ELEMENTS_PER_SAMPLE, MAX_DEGREE_BOUND, field_degree_cap},
    keys::Role,
    univariate::along,
};
use crate::{
    domains::{
        Field, Ring, RingOps,
        finite_field::{FiniteFieldCore, SMOOTH_PRIME_BASE, SMOOTH_PRIMES, Zp64DiscreteLogContext},
        rational_polynomial::FromNumeratorAndDenominator,
    },
    poly::{gcd::HuMonaganKroneckerMap, univariate::DenseFiniteFieldRootContext},
};
use std::collections::VecDeque;

/// Over Q, the BMA methods use the smooth primes below this bound.
const MAX_IMAGE_PRIME: u64 = 1 << 63;
/// The number of samples before the first recovery attempt of a sequence.
const MIN_RECOVERY_SAMPLES: usize = 4;
/// Up to this many samples, recovery is attempted after every sample; beyond,
/// only at powers of two (tuned empirically).
const RECOVERY_AT_EVERY_SAMPLE_UP_TO: usize = 32;

fn parameters(field: &Zp64) -> Result<(Element, Vec<(u64, u32)>)> {
    let prime = field.get_prime();
    let (_, generator, factors) = SMOOTH_PRIMES
        .iter()
        .find(|(p, _, _)| *p == prime)
        .ok_or_else(|| Error::UnsupportedField(format!("{prime} is not in SMOOTH_PRIMES")))?;
    Ok((
        field.to_element(u64::from(*generator)),
        SMOOTH_PRIME_BASE
            .iter()
            .zip(factors)
            .filter_map(|(&p, &e)| (e != 0).then_some((p, u32::from(e))))
            .collect(),
    ))
}

/// The number of variables in the Kronecker box: `HuMonagan` reconstructs the
/// last variable with Thiele interpolation; `PolynomialBma`, also under
/// `Automatic`, encodes all.
fn active_variables(variables: usize, method: ReconstructionMethod) -> usize {
    if method == ReconstructionMethod::HuMonagan {
        variables - 1
    } else {
        variables
    }
}

/// Whether `PolynomialBma` can run in `field` at `degree_bound` for
/// `Automatic`: the prime is listed in `SMOOTH_PRIMES` and the uniform
/// Kronecker box of the degree bound in all `variables` fits below `p - 1`.
pub(super) fn fits(field: &Zp64, degree_bound: u16, variables: usize) -> bool {
    parameters(field).is_ok()
        && largest_fitting_degree(field.get_prime(), variables) >= degree_bound
}

/// The first probe budget of each method in [`Context::automatic_polynomial`]:
/// enough for the BMA sequence of a polynomial with as many terms as a dense
/// univariate polynomial of degree `degree_bound`, plus the checks.
fn automatic_sample_limit(degree_bound: u16, checks: usize) -> usize {
    (usize::from(degree_bound) + 1)
        .saturating_mul(2)
        .saturating_add(checks)
}

/// The Kronecker map of the first `active` variables: the explicit bounds, or
/// `degree_bound` in every variable.
fn encoding(
    settings: &Settings,
    degree_bound: u16,
    active: usize,
) -> Result<HuMonaganKroneckerMap> {
    let radices: Vec<_> = (0..active)
        .map(|i| {
            u32::from(
                settings
                    .bma_degree_bounds
                    .as_ref()
                    .map_or(degree_bound, |b| b[i]),
            ) + 1
        })
        .collect();
    HuMonaganKroneckerMap::new(&radices, 0)
        .ok_or_else(|| Error::UnsupportedField("the Kronecker box exceeds 2^64 exponents".into()))
}

/// Check that a BMA method can run in `field`. Returns the largest degree bound
/// whose uniform Kronecker box fits. Explicit bounds fix the box: `HuMonagan`
/// then only uses the degree bound for the last variable, which is not encoded,
/// and `PolynomialBma` uses none, so its search ends at the starting bound.
pub(super) fn validate(field: &Zp64, variables: usize, settings: &Settings) -> Result<u16> {
    parameters(field)?;
    let prime = field.get_prime();
    let active = active_variables(variables, settings.method);
    if settings.bma_degree_bounds.is_some() {
        let range = encoding(settings, 0, active)?.range();
        if range >= prime - 1 {
            return Err(Error::UnsupportedField(format!(
                "the Kronecker box of bma_degree_bounds has {range} exponents, \
                 which does not fit below p - 1 = {}",
                prime - 1
            )));
        }
        return Ok(if settings.method == ReconstructionMethod::PolynomialBma {
            settings.starting_degree_bound()
        } else {
            MAX_DEGREE_BOUND
        });
    }
    let degree = largest_fitting_degree(prime, active);
    if degree == 0 {
        return Err(Error::UnsupportedField(format!(
            "{prime} is too small for a Kronecker box in {active} variables"
        )));
    }
    Ok(degree)
}

/// The largest `d <= MAX_DEGREE_BOUND` with `(d + 1)^active < p - 1`, so that
/// the uniform Kronecker box of degree `d` fits in the multiplicative group.
fn largest_fitting_degree(prime: u64, active: usize) -> u16 {
    let fits = |degree: u16| {
        (0..active)
            .try_fold(1u64, |range, _| range.checked_mul(u64::from(degree) + 1))
            .is_some_and(|range| range < prime - 1)
    };
    if fits(MAX_DEGREE_BOUND) {
        return MAX_DEGREE_BOUND;
    }
    // Invariant: `fits(high)` is false, and `fits(low)` is true unless low = 0.
    let (mut low, mut high) = (0, MAX_DEGREE_BOUND);
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if fits(middle) {
            low = middle;
        } else {
            high = middle;
        }
    }
    low
}

/// The smooth primes below 2^63, largest first.
fn image_candidates() -> impl Iterator<Item = u64> {
    SMOOTH_PRIMES
        .iter()
        .rev()
        .map(|&(p, _, _)| p)
        .filter(|&p| p < MAX_IMAGE_PRIME)
}

/// Over Q, the image primes of `Automatic` for a polynomial output: those of
/// [`image_primes`] when the largest smooth prime below 2^63 holds the uniform
/// box of the starting degree bound, so that `PolynomialBma` can run in the
/// first attempts. Otherwise `None`, and the images use the primes of the
/// rational methods, of which there are more.
pub(super) fn automatic_image_primes(variables: usize, settings: &Settings) -> Option<Vec<u64>> {
    let largest = image_candidates().max()?;
    if largest_fitting_degree(largest, variables) < settings.starting_degree_bound() {
        return None;
    }
    image_primes(variables, settings).ok()
}

/// The smooth primes below 2^63 for the prime images over Q, largest first.
///
/// Every returned prime holds the explicit box, or else the uniform box of the
/// starting degree bound clamped to what the largest of these primes holds, so
/// that all images start from the same box.
pub(super) fn image_primes(variables: usize, settings: &Settings) -> Result<Vec<u64>> {
    let active = active_variables(variables, settings.method);
    let mut degree = settings.starting_degree_bound();
    if settings.bma_degree_bounds.is_none() {
        let largest = image_candidates().max().unwrap_or(0);
        degree = degree
            .min(largest_fitting_degree(largest, active))
            .min(field_degree_cap(largest, settings.verification_points));
    }
    let samples = u64::from(degree)
        .saturating_add(u64::try_from(settings.verification_points).unwrap_or(u64::MAX))
        .saturating_add(1)
        .saturating_mul(FIELD_ELEMENTS_PER_SAMPLE);
    let minimum = encoding(settings, degree, active)?
        .range()
        .checked_add(1)
        .ok_or_else(|| Error::UnsupportedField("the Kronecker box exceeds 2^64 exponents".into()))?
        .max(samples);
    let primes: Vec<_> = if degree == 0 {
        Vec::new()
    } else {
        image_candidates().filter(|&p| p > minimum).collect()
    };
    if primes.is_empty() {
        return Err(Error::UnsupportedField(format!(
            "no prime of SMOOTH_PRIMES below 2^63 holds the Kronecker box in {active} variables"
        )));
    }
    Ok(primes)
}

struct Geometry {
    map: HuMonaganKroneckerMap,
    bases: Vec<Element>,
    shift: Vec<Element>,
}

// Small supports are checked near 2T samples. For larger supports, geometric
// checkpoints keep repeated batch-BMA work quadratic overall.
fn recovery_checkpoint(samples: usize) -> bool {
    samples >= MIN_RECOVERY_SAMPLES
        && (samples <= RECOVERY_AT_EVERY_SAMPLE_UP_TO || samples.is_power_of_two())
}

/// The first number of samples, at least `lower`, at which a sequence of at
/// most `limit` samples tries a recovery: a recovery checkpoint, or the
/// limit. A sequence that cannot end before `lower` samples therefore reads
/// at least this many.
fn recovery_horizon(lower: usize, limit: usize) -> usize {
    let lower = lower.max(MIN_RECOVERY_SAMPLES);
    let checkpoint = if lower <= RECOVERY_AT_EVERY_SAMPLE_UP_TO {
        lower
    } else {
        lower.checked_next_power_of_two().unwrap_or(usize::MAX)
    };
    checkpoint.min(limit)
}

/// The fewest samples at which a sequence can be recovered, after `samples`
/// samples that needed more (see [`Recovery::NeedMore`]) with a shortest
/// recurrence of `terms` terms that predicted the last `stable` of them: one
/// more sample, `2 * terms + checks` samples, since a recurrence never gets
/// shorter, and `checks` predicted ones, since each sample adds at most one.
pub(super) fn recovery_bound(samples: usize, terms: usize, stable: usize, checks: usize) -> usize {
    (samples + 1)
        .max(terms.saturating_mul(2).saturating_add(checks))
        .max(samples + checks.saturating_sub(stable))
}

/// The fewest samples at which [`recover`] can find a polynomial from the
/// sequence that starts with `samples`, with `checks` checks: zero when it
/// would find one now (or refute one), otherwise its [`recovery_bound`].
fn sequence_bound(field: &Zp64, samples: &[Element], checks: usize) -> usize {
    if samples.iter().all(|x| field.is_zero(x)) {
        return 0;
    }
    let (recurrence, stable) = field.find_linear_recurrence_relation(samples);
    let terms = recurrence.len();
    if terms == 0 || samples.len() < 2 * terms + checks || stable < checks {
        recovery_bound(samples.len(), terms, stable, checks)
    } else {
        0
    }
}

/// The sequence of the coefficients of `variable^power` in the numerators
/// (`side` 0) or denominators (`side` 1) of the rows of Hu–Monagan.
fn coefficient_sequence(
    rows: &[Fraction],
    side: usize,
    variable: usize,
    power: u16,
) -> Vec<Element> {
    rows.iter()
        .map(|row| {
            univariate_coefficient(
                if side == 0 {
                    &row.numerator
                } else {
                    &row.denominator
                },
                variable,
                power,
            )
        })
        .collect()
}

/// The samples of a geometric sequence that a function has announced (see
/// [`Context::announce_sequence`]).
struct SequenceAhead {
    /// The samples announced as certain: those before this one.
    certain: usize,
    /// The points of the samples announced as speculative, in order, from
    /// sample `certain` on.
    speculated: VecDeque<Vec<Element>>,
    /// The point of the first sample not announced.
    next: Vec<Element>,
}

impl SequenceAhead {
    /// Nothing announced of the sequence that starts at `fixed`.
    fn new(fixed: &[Element]) -> Self {
        Self {
            certain: 0,
            speculated: VecDeque::new(),
            next: fixed.to_vec(),
        }
    }
}

impl Geometry {
    fn new(
        field: &Zp64,
        settings: &Settings,
        degree_bound: u16,
        active: usize,
        shift: &[Element],
        alpha: Element,
    ) -> Result<Self> {
        let map = encoding(settings, degree_bound, active)?;
        if map.range() >= field.get_prime() - 1 {
            return Err(Error::UnsupportedField(format!(
                "the Kronecker box has {} exponents, which does not fit below p - 1 = {}",
                map.range(),
                field.get_prime() - 1
            )));
        }
        let bases = (0..active)
            .map(|i| {
                if i == 0 {
                    alpha
                } else {
                    field.pow(&alpha, map.powers()[i - 1])
                }
            })
            .collect();
        Ok(Self {
            map,
            bases,
            shift: shift[..active].to_vec(),
        })
    }

    fn advance(&self, field: &Zp64, point: &mut [Element]) {
        for (x, base) in point.iter_mut().zip(&self.bases) {
            field.mul_assign(x, base);
        }
    }

    fn sample_limit(&self, field: &Zp64, checks: usize) -> usize {
        sample_limit(self.map.range(), field, checks)
    }
}

/// The number of samples of one sequence after which every polynomial in a
/// box of `range` exponents has been recovered: it has at most `range` terms.
/// The points repeat after `p - 1` samples.
fn sample_limit(range: u64, field: &Zp64, checks: usize) -> usize {
    let limit = range
        .saturating_mul(2)
        .saturating_add(checks as u64)
        .min(field.get_prime() - 1);
    usize::try_from(limit).unwrap_or(usize::MAX)
}

/// The outcome of [`recover`].
enum Recovery {
    Found(Polynomial),
    /// The recurrence is not stable yet: the shortest recurrence of the
    /// samples has `terms` terms and predicted the last `stable` of them.
    /// Recovery needs at least `2 * terms + checks` samples, the last
    /// `checks` of them predicted, so the sequence will read at least that
    /// many, and those samples can be named before they are read.
    NeedMore {
        terms: usize,
        stable: usize,
    },
    /// A stable recurrence does not describe a polynomial in the box.
    Refuted,
}

/// Recover a polynomial from its consecutive samples at `shift * alpha^k`,
/// `k = 0, 1, ...`, with the linear recurrence, root finding, discrete
/// logarithms and the shifted Vandermonde solver of the Hu–Monagan GCD.
fn recover(
    template: &Polynomial,
    samples: &[Element],
    geometry: &Geometry,
    logs: &Zp64DiscreteLogContext<'_>,
    checks: usize,
) -> Recovery {
    let f = template.ring();
    if samples.iter().all(|x| f.is_zero(x)) {
        return Recovery::Found(template.zero());
    }
    let (recurrence, stable) = f.find_linear_recurrence_relation(samples);
    let terms = recurrence.len();
    if terms == 0 || samples.len() < 2 * terms + checks || stable < checks {
        return Recovery::NeedMore { terms, stable };
    }
    // A polynomial in the box has at most `range` terms and nonzero roots, so
    // the constant term of the characteristic polynomial, `-recurrence[terms - 1]`,
    // is nonzero. (The roots may sum to zero: `recurrence[0]` can vanish.)
    if terms as u64 > geometry.map.range() || f.is_zero(&recurrence[terms - 1]) {
        return Recovery::Refuted;
    }
    let mut characteristic: Vec<_> = recurrence.iter().rev().map(|x| f.neg(x)).collect();
    characteristic.push(f.one());
    // The root finder splits factors at unseeded random shifts. They change
    // only the order of the roots, on which nothing depends, except that the
    // finder gives up, refuting the sequence, with probability at most 2^-64
    // per factor; only then do the oracle calls depend on more than the
    // settings.
    let Some(roots) =
        DenseFiniteFieldRootContext::new(f).find_distinct_nonzero_roots(&characteristic)
    else {
        return Recovery::Refuted;
    };
    if roots.len() != terms {
        return Recovery::Refuted;
    }
    let encoded: Vec<_> = roots.iter().map(|root| logs.discrete_log(root)).collect();
    if encoded.iter().any(|&e| e >= geometry.map.range()) {
        return Recovery::Refuted;
    }
    let mut coefficients = template.solve_shifted_transposed_vandermonde(&roots, &samples[..terms]);
    // That solver starts at power one; our first sample is at power zero.
    for (c, root) in coefficients.iter_mut().zip(&roots) {
        f.mul_assign(c, root);
    }
    let mut current = coefficients.clone();
    for expected in samples {
        if current.iter().fold(f.zero(), |s, c| f.add(&s, c)) != *expected {
            return Recovery::Refuted;
        }
        for (c, root) in current.iter_mut().zip(&roots) {
            f.mul_assign(c, root);
        }
    }
    let mut result = template.zero();
    for (mut coefficient, exponent) in coefficients.into_iter().zip(encoded) {
        let mut powers = vec![0u16; template.nvars()];
        if geometry
            .map
            .decode(exponent, &mut powers[..geometry.bases.len()])
            .is_none()
        {
            return Recovery::Refuted;
        }
        for (shift, &power) in geometry.shift.iter().zip(&powers) {
            f.div_assign(&mut coefficient, &f.pow(shift, u64::from(power)));
        }
        result.append_monomial(coefficient, &powers);
    }
    Recovery::Found(result)
}

impl Context<'_> {
    /// Interpolate the polynomial in the first `active` variables through at
    /// most `limit` geometric samples. Returns `None` when the samples run out
    /// and fails with [`Error::Unlucky`] at a pole or when a stable recurrence
    /// refutes a polynomial in the box.
    pub(super) fn bma_polynomial(
        &mut self,
        active: usize,
        fixed: &[Element],
        limit: usize,
    ) -> Result<Option<Fraction>> {
        let field = self.field.clone();
        let (alpha, factors) = parameters(&field)?;
        let geometry = Geometry::new(
            &field,
            self.settings,
            self.degree_bound,
            active,
            fixed,
            alpha,
        )?;
        let logs = Zp64DiscreteLogContext::new(&field, &alpha, field.get_prime() - 1, &factors);
        let checks = self.settings.verification_points;
        let limit = limit.min(geometry.sample_limit(&field, checks));
        let mut point = fixed.to_vec();
        let mut samples = Vec::new();
        // The samples announced so far: up to the first recovery, which even
        // a sequence of zeros needs.
        let mut announced = SequenceAhead::new(fixed);
        if self.announcing() {
            let end = recovery_horizon(1, limit);
            self.announce_sequence(&geometry, &mut announced, end, limit);
        }
        for _ in 0..limit {
            // A missing value breaks the consecutive sequence; retry a new
            // shift instead of silently feeding a gapped sequence to BMA.
            samples.push(self.probe(&point)?.ok_or(Error::Unlucky)?);
            if recovery_checkpoint(samples.len()) || samples.len() == limit {
                self.settings.deadline.check()?;
                match recover(&self.template, &samples, &geometry, &logs, checks) {
                    Recovery::Found(numerator) => {
                        self.stats.bma_sequences += 1;
                        return Ok(Some(Fraction {
                            numerator,
                            denominator: self.template.one(),
                        }));
                    }
                    Recovery::NeedMore { terms, stable } => {
                        // The next recovery that can succeed is the next end
                        // of the sequence; a refutation also needs a stable
                        // recurrence, so it cannot come before it either.
                        if self.announcing() && samples.len() >= announced.certain {
                            let lower = recovery_bound(samples.len(), terms, stable, checks);
                            let end = recovery_horizon(lower, limit);
                            self.announce_sequence(&geometry, &mut announced, end, limit);
                        }
                    }
                    Recovery::Refuted => return Err(Error::Unlucky),
                }
            }
            geometry.advance(&field, &mut point);
        }
        Ok(None)
    }

    /// Announce the samples of the geometric sequence `geometry` of at most
    /// `limit` samples up to sample `end` as certain, after those in
    /// `announced`. With [`Lookahead::Speculative`], also announce the
    /// samples after `end` as speculative, as many as the step would
    /// speculate after reading `end` samples (see
    /// [`Context::speculative_end`]): the recovery at `end` may still need
    /// more samples.
    fn announce_sequence(
        &mut self,
        geometry: &Geometry,
        announced: &mut SequenceAhead,
        end: usize,
        limit: usize,
    ) {
        while announced.certain < end {
            if let Some(point) = announced.speculated.pop_front() {
                self.announce(&point, Priority::Certain, Hook::BmaHorizon);
            } else {
                self.announce(&announced.next, Priority::Certain, Hook::BmaHorizon);
                geometry.advance(&self.field, &mut announced.next);
            }
            announced.certain += 1;
        }
        let speculative = self.speculative_end(end as u64, end as u64, limit as u64) as usize;
        while announced.certain + announced.speculated.len() < speculative {
            self.announce(&announced.next, Priority::Speculative, Hook::BmaHorizon);
            announced.speculated.push_back(announced.next.clone());
            geometry.advance(&self.field, &mut announced.next);
        }
        self.flush();
    }

    /// Reconstruct a polynomial output under `Automatic` with the anchor
    /// `fixed`, when the box of the degree bound fits the field: the BMA
    /// sequence and balanced Zippel take turns with the same probe budget,
    /// which starts at [`automatic_sample_limit`] and doubles every turn, and
    /// the first to finish wins. So a polynomial with many terms costs at most
    /// about twice its BMA probes, and a function that is not a polynomial
    /// about three times the probes of its rational reconstruction by balanced
    /// Zippel, after which its denominator fails the check of the output.
    ///
    /// Every turn of balanced Zippel runs at the anchor of the epoch, so its
    /// earlier probes come from the cache; so do those of the BMA sequence,
    /// which restarts with the larger budget. Once the budget covers the whole
    /// box, balanced Zippel runs without a budget.
    pub(super) fn automatic_polynomial(&mut self, fixed: &[Element]) -> Result<Fraction> {
        let active = self.template.nvars();
        let checks = self.settings.verification_points;
        let whole_box = sample_limit(
            encoding(self.settings, self.degree_bound, active)?.range(),
            &self.field,
            checks,
        );
        let mut budget = automatic_sample_limit(self.degree_bound, checks);
        let mut balanced_probes = 0;
        loop {
            self.selected_method = Some(ReconstructionMethod::PolynomialBma);
            if let Some(polynomial) = self.bma_polynomial(active, fixed, budget)? {
                return Ok(polynomial);
            }
            self.note_failure();
            self.selected_method = Some(ReconstructionMethod::BalancedZippel);
            let before = self.stats.probes;
            self.trial_probe_limit =
                (budget < whole_box).then(|| before + budget.saturating_sub(balanced_probes));
            let result = self.balanced(false);
            self.trial_probe_limit = None;
            balanced_probes += self.stats.probes - before;
            match result {
                Err(Error::TrialLimit) => {
                    self.note_failure();
                    budget = budget.saturating_mul(2);
                }
                result => return result,
            }
        }
    }

    /// Whether `candidate` agrees with the oracle at `verification_points`
    /// fresh points that are random in the first `active` coordinates and equal
    /// to `fixed` in the others. The random coordinates of check `j` are those
    /// of the point keyed by the epoch, `active` and `j`, so they do not depend
    /// on the probes before the check.
    fn verify_active(
        &mut self,
        candidate: &Fraction,
        active: usize,
        fixed: &[Element],
    ) -> Result<bool> {
        let key = self.epoch_key(Role::SliceCheck).with(active as u64);
        let check_point = |ctx: &Self, j: usize| {
            let mut point = fixed.to_vec();
            point[..active].copy_from_slice(&ctx.keyed_point(key.with(j as u64))[..active]);
            point
        };
        // Like a check of the output, this reads points until enough of them
        // have values, unless one refutes the candidate first.
        let mut announced = self.announce_check_points(
            0,
            self.settings.verification_points,
            Hook::VerifyActive,
            Self::announce,
            check_point,
        );
        let mut checked = 0;
        for j in 0..self.verification_samples() {
            let point = check_point(self, j);
            if self.has_cached_probe(&point) {
                continue;
            }
            if let Some(y) = self.probe(&point)? {
                if evaluate(candidate, &point) != Some(y) {
                    return Ok(false);
                }
                checked += 1;
                if checked == self.settings.verification_points {
                    return Ok(true);
                }
            } else {
                announced = self.announce_check_points(
                    announced,
                    1,
                    Hook::VerifyActive,
                    Self::announce,
                    check_point,
                );
            }
        }
        Ok(false)
    }

    /// Reconstruct the function of the first `active` variables, with the
    /// others at `fixed`: try a short polynomial probe first, then Thiele rows
    /// along variable `active - 1` with BMA in the variables before it.
    pub(super) fn hu_monagan(&mut self, active: usize, fixed: &[Element]) -> Result<Fraction> {
        if self.settings.bma_polynomial_probe_limit > 0 {
            // The polynomial probe is optional. Its box covers one more variable
            // than the rational rows and need not fit the field.
            match self.bma_polynomial(active, fixed, self.settings.bma_polynomial_probe_limit) {
                Ok(Some(candidate)) if self.verify_active(&candidate, active, fixed)? => {
                    return Ok(candidate);
                }
                Ok(_) => self.note_failure(),
                Err(error)
                    if error.is_retryable() || matches!(error, Error::UnsupportedField(_)) =>
                {
                    self.note_failure();
                }
                Err(error) => return Err(error),
            }
        }
        if active == 1 {
            return self.thiele(0, |t| {
                let mut point = fixed.to_vec();
                point[0] = t;
                point
            });
        }
        let main = active - 1;
        // This recursively reconstructed slice fixes a common scale across
        // monic rational images. A specialization can introduce a common
        // factor; fresh full-dimensional checks guard that hypothesis.
        let slice = self.hu_monagan(main, fixed)?;
        let slice = Fraction::from_num_den(slice.numerator, slice.denominator, &self.field, true);
        if slice.numerator.is_zero() {
            // A zero specialization has lost the denominator normalization.
            // Distinguish an identically zero function from an unlucky anchor.
            if self.verify_active(&slice, active, fixed)? {
                return Ok(slice);
            }
            return Err(Error::Unlucky);
        }
        let field = self.field.clone();
        let (alpha, factors) = parameters(&field)?;
        let geometry = Geometry::new(&field, self.settings, self.degree_bound, main, fixed, alpha)?;
        let logs = Zp64DiscreteLogContext::new(&field, &alpha, field.get_prime() - 1, &factors);
        let mut point = fixed.to_vec();
        let mut rows = Vec::new();
        let mut degrees = None;
        let mut minimum = (0, 0);
        let mut powers = [Vec::new(), Vec::new()];
        // Every row is one sample of each coefficient sequence. The limit also
        // ends constant slices, whose rows need no new oracle values.
        let checks = self.settings.verification_points;
        let row_limit = geometry.sample_limit(&field, checks);
        // The rows announced so far, the first one included, which is a
        // Thiele interpolation with its own announcements, and the point of
        // the next one.
        let mut announced_rows = 1;
        let mut next_row = Vec::new();
        if self.announcing() {
            next_row = fixed.to_vec();
            geometry.advance(&field, &mut next_row);
        }
        for _ in 0..row_limit {
            let known = evaluate(&slice, &point).ok_or(Error::Unlucky)?;
            let mut row = if let Some(degrees) = degrees {
                self.degree_row(main, &point, known, degrees, minimum, None, false, &powers)?
            } else {
                let row = self.thiele_seeded(
                    main,
                    |t| {
                        let mut p = point.clone();
                        p[main] = t;
                        p
                    },
                    Some((point[main], known)),
                )?;
                degrees = Some((row.numerator.degree(main), row.denominator.degree(main)));
                for (side, poly) in [&row.numerator, &row.denominator].into_iter().enumerate() {
                    powers[side] = poly.into_iter().map(|m| m.exponents[main]).collect();
                    powers[side].sort_unstable();
                }
                minimum = (
                    powers[0].first().copied().unwrap_or(0),
                    powers[1].first().copied().unwrap_or(0),
                );
                row
            };
            let denominator = row.denominator.replace_all(&point);
            if field.is_zero(&denominator) {
                return Err(Error::Unlucky);
            }
            let scale = field.div(&slice.denominator.replace_all(&point), &denominator);
            if field.is_zero(&scale) {
                return Err(Error::Unlucky);
            }
            row.numerator = row.numerator.mul_coeff(scale);
            row.denominator = row.denominator.mul_coeff(scale);
            rows.push(row);
            if recovery_checkpoint(rows.len()) || rows.len() == row_limit {
                self.settings.deadline.check()?;
                let mut result = [self.template.zero(), self.template.zero()];
                let mut complete = true;
                for side in 0..2 {
                    for &power in &powers[side] {
                        let samples = coefficient_sequence(&rows, side, main, power);
                        let poly = match recover(&self.template, &samples, &geometry, &logs, checks)
                        {
                            Recovery::Found(poly) => poly,
                            Recovery::NeedMore { .. } => {
                                complete = false;
                                break;
                            }
                            Recovery::Refuted => return Err(Error::Unlucky),
                        };
                        for monomial in &poly {
                            let mut exponents = monomial.exponents.to_vec();
                            exponents[main] = power;
                            result[side].append_monomial(*monomial.coefficient, &exponents);
                        }
                    }
                    if !complete {
                        break;
                    }
                }
                if complete {
                    self.stats.bma_sequences += powers.iter().map(Vec::len).sum::<usize>();
                    let [numerator, denominator] = result;
                    let candidate = Fraction {
                        numerator,
                        denominator,
                    };
                    if self.verify_active(&candidate, active, fixed)? {
                        return Ok(candidate);
                    }
                    // A stable but invalid support/normalization hypothesis
                    // needs a new anchor, not further repetitions of this row.
                    return Err(Error::Unlucky);
                }
            }
            if self.announcing() && rows.len() >= announced_rows {
                // Every coefficient sequence must be recovered at the same
                // checkpoint, so the rows reach the first one at which the
                // slowest sequence can be.
                let lower = (0..2)
                    .flat_map(|side| powers[side].iter().map(move |&power| (side, power)))
                    .map(|(side, power)| {
                        let samples = coefficient_sequence(&rows, side, main, power);
                        sequence_bound(&field, &samples, checks)
                    })
                    .max()
                    .unwrap_or(0);
                let end = recovery_horizon(lower, row_limit);
                if let Some(degrees) = degrees {
                    let samples = self
                        .row_plan(degrees, minimum, false, false, &powers)
                        .certain_samples(checks);
                    while announced_rows < end {
                        {
                            let line = LineSamples::new(self, along(&next_row, main));
                            self.announce_line(&line, 0, samples, Hook::HuMonaganRows);
                        }
                        geometry.advance(&field, &mut next_row);
                        announced_rows += 1;
                    }
                }
            }
            geometry.advance(&field, &mut point);
        }
        Err(Error::Unlucky)
    }
}
