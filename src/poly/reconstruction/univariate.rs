//! Univariate rational interpolation, the building block of every method:
//! Thiele interpolation with degree discovery (FireFly, arXiv:1904.00009,
//! Eqs. (22)-(25), in the division-free form of arXiv:2409.08757, Eqs. (6)-(7)),
//! the optional race against unbalanced approximants, rows at degrees learned
//! from an earlier row (`degree_row`), and sparse rows on the exponents of an
//! earlier row (`sparse_row`). Also embedding univariate results in the
//! multivariate template.
//!
//! The samples along a line come from the stream keyed by the line (see
//! [`Context::line_key`]), so all interpolations along one line share them.
use super::ben_or_tiwari::LineRace;
use super::context::{
    Context, DRAWS_PER_SAMPLE, Hook, LineSamples, evaluate, univariate_coefficient,
};
use super::*;
use crate::{
    domains::{Field, Ring, RingOps, rational_polynomial::FromNumeratorAndDenominator},
    poly::univariate::UnivariatePolynomial,
    tensors::matrix::Matrix,
};
use std::{collections::HashSet, ops::Range};

/// Thiele interpolation draws at most
/// `THIELE_DRAWS_PER_SAMPLE * (degree_bound + verification_points + THIELE_EXTRA_SAMPLES)`
/// points before it gives up. The interpolant takes up to `2 * degree_bound + 1`
/// nodes plus `verification_points` agreeing samples; the margin covers poles,
/// repeated points and samples that are skipped or fail a check (tuned
/// empirically).
const THIELE_DRAWS_PER_SAMPLE: usize = 8;
/// See [`THIELE_DRAWS_PER_SAMPLE`].
const THIELE_EXTRA_SAMPLES: usize = 8;
/// The largest denominator (or, for the reciprocal, numerator) degree of the
/// candidates of a degree race. Balanced degrees are found by Thiele anyway
/// (tuned empirically).
const RACE_MAX_DENOMINATOR_DEGREE: usize = 32;

/// How a row at known degrees is sampled (see [`Context::row_plan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RowPlan {
    /// A sparse row on the exponents of the earlier row is tried first; when
    /// it fails, the dense row follows.
    pub(super) sparse: bool,
    /// The samples of the linear system of a sparse row, the known point
    /// included: one per unknown coefficient.
    pub(super) sparse_samples: usize,
    /// The samples of a dense row, the known point included: one per
    /// coefficient to interpolate.
    pub(super) dense_samples: usize,
}

impl RowPlan {
    /// The samples of the row's line that the row reads at least, besides
    /// the known point, when every sample has a value: those of the system
    /// and its `checks` for a sparse row, which a dense row after a rejected
    /// sparse one reads again (it needs more than twice as many), otherwise
    /// those of the dense row.
    pub(super) fn certain_samples(&self, checks: usize) -> u64 {
        let samples = if self.sparse && self.sparse_samples > 0 {
            self.sparse_samples - 1 + checks
        } else {
            self.dense_samples - 1
        };
        samples as u64
    }
}

impl Context<'_> {
    /// Reconstruct the univariate function `t -> oracle(map(t))` in `variable`
    /// by Thiele interpolation, with degrees up to the current degree bound.
    /// Fails with [`Error::Unlucky`] when a degree exceeds the bound (and then
    /// sets `degree_overflow` if the oracle is untransformed) or the samples
    /// run out.
    pub(super) fn thiele(
        &mut self,
        variable: usize,
        map: impl Fn(Element) -> Vec<Element>,
    ) -> Result<Fraction> {
        self.thiele_seeded(variable, map, None)
    }

    /// [`Self::thiele`], with `known = Some((t, value))` used as the first
    /// sample instead of an oracle call.
    pub(super) fn thiele_seeded(
        &mut self,
        variable: usize,
        map: impl Fn(Element) -> Vec<Element>,
        mut known: Option<(Element, Element)>,
    ) -> Result<Fraction> {
        let mut line = LineSamples::new(self, map);
        self.stats.univariate_interpolations += 1;
        let f = self.field.clone();
        let mut nodes = Vec::new();
        let mut differences = Vec::new();
        let mut seen = HashSet::new();
        let dense = UnivariatePolynomial::new(
            &f,
            None,
            Arc::new(self.template.variables()[variable].clone()),
        );
        let mut p_prev = dense.one();
        let mut q_prev = dense.zero();
        let mut p = dense.zero();
        let mut q = dense.one();
        let mut checks = 0;
        // The slices of a polynomial output are polynomials: only the rows
        // with a constant denominator can win, and the reciprocal never.
        let polynomial = self.settings.polynomial;
        let max_degree = self.degree_bound as usize;
        let race_bound = if polynomial {
            0
        } else {
            RACE_MAX_DENOMINATOR_DEGREE.min(max_degree)
        };
        let mut race = self
            .settings
            .degree_race
            .then(|| DegreeRace::new(&dense, max_degree, race_bound));
        let mut reciprocal_race = (self.settings.degree_race && !polynomial)
            .then(|| DegreeRace::new(&dense, max_degree, race_bound));
        // On geometric samples (see `LineSamples`), Ben-Or–Tiwari for the
        // function and its reciprocal.
        let mut sparse_race = line.geometric().map(|geometric| {
            LineRace::new(
                &f,
                geometric,
                self.degree_bound,
                self.settings.verification_points,
                known,
            )
        });
        let samples = (self.degree_bound as usize)
            .saturating_add(self.settings.verification_points)
            .saturating_add(THIELE_EXTRA_SAMPLES)
            .saturating_mul(THIELE_DRAWS_PER_SAMPLE);
        // Every draw but the known one reads the next sample of the line.
        let reads = (samples - usize::from(known.is_some())) as u64;
        // The ends of the samples announced as certain and as speculative.
        let mut announced = 0;
        let mut speculated = 0;
        for _ in 0..samples {
            if self.announcing() {
                // The interpolation ends only after `verification_points`
                // agreeing samples in a row, after a first node; a race only
                // after its candidate has agreed as often. The samples it
                // therefore still reads, besides a known one, are announced.
                let checks_missing = if nodes.is_empty() {
                    self.settings.verification_points + 1
                } else {
                    self.settings.verification_points - checks
                };
                let needed = [&race, &reciprocal_race]
                    .into_iter()
                    .flatten()
                    .map(|race| race.needed(self.settings.verification_points))
                    .fold(checks_missing, usize::min);
                // The known sample is not on the sequence of the race.
                let needed = sparse_race
                    .as_ref()
                    .and_then(LineRace::needed)
                    .map_or(needed, |race| {
                        needed.min(race + usize::from(known.is_some()))
                    });
                // A candidate that agrees with a sample is almost surely the
                // function: a wrong one agrees with a random sample with
                // probability about its degree over the prime.
                let agreeing = needed < self.settings.verification_points;
                let needed = needed - usize::from(known.is_some());
                let read = line.position();
                let to = (read + needed as u64).min(reads);
                if to > announced {
                    announced = self.announce_line(&line, announced, to, Hook::Thiele);
                }
                // Otherwise how many samples the interpolation reads depends
                // on the degrees, which it learns only at its end: the next
                // ones may be read.
                let end = if agreeing {
                    to
                } else {
                    self.speculative_end(read, to, reads)
                };
                if end > speculated.max(to) {
                    speculated = self.announce_line_as(
                        &line,
                        speculated.max(to),
                        end,
                        Priority::Speculative,
                        Hook::Thiele,
                    );
                }
            }
            // An already reconstructed slice supplies its intersection with
            // this row, so the first sample needs no oracle call.
            let sample = known.take();
            let index = line.position();
            let t = if let Some((t, _)) = sample {
                t
            } else {
                line.next_t()
            };
            if !seen.insert(t) {
                continue;
            }
            let Some(y) = (if let Some((_, y)) = sample {
                Some(y)
            } else {
                self.probe(&line.point(t))?
            }) else {
                continue;
            };
            let outcome = race
                .as_mut()
                .and_then(|race| race.add(t, y, self.settings.verification_points));
            // The reciprocal covers large denominator degree with a small
            // numerator. Its poles are zeros of the original oracle; skip them
            // without extra calls.
            let (outcome, reciprocal) = match outcome {
                Some(outcome) => (Some(outcome), false),
                None if !f.is_zero(&y) => (
                    reciprocal_race
                        .as_mut()
                        .and_then(|race| race.add(t, f.inv(&y), self.settings.verification_points)),
                    true,
                ),
                None => (None, false),
            };
            match outcome {
                Some(RaceOutcome::Win(p, q)) => {
                    let (numerator, denominator) = if reciprocal { (q, p) } else { (p, q) };
                    return Ok(Fraction::from_num_den(
                        embed(&self.template, variable, numerator),
                        embed(&self.template, variable, denominator),
                        &f,
                        true,
                    ));
                }
                Some(RaceOutcome::Overflow) => {
                    // As below: only the function's own slices show that the
                    // bound is too small.
                    self.degree_overflow |= self.untransformed();
                    return Err(Error::Unlucky);
                }
                None => {}
            }
            let sparse = if sample.is_none()
                && let Some(race) = &mut sparse_race
            {
                race.add(&self.template, index, y)
            } else {
                None
            };
            let dv = q.evaluate(&t);
            let agrees = !nodes.is_empty() && !f.is_zero(&dv) && f.mul(&y, &dv) == p.evaluate(&t);
            if agrees {
                checks += 1;
                if checks == self.settings.verification_points {
                    return Ok(Fraction::from_num_den(
                        embed(&self.template, variable, p),
                        embed(&self.template, variable, q),
                        &f,
                        true,
                    ));
                }
            }
            // Thiele interpolation wins a tie.
            if let Some((terms, reciprocal)) = sparse {
                self.stats.ben_or_tiwari_interpolations += 1;
                let mut h = self.template.zero();
                let mut ex = vec![0; h.nvars()];
                for (e, c) in terms {
                    ex[variable] = e;
                    h.append_monomial(c, &ex);
                }
                let one = self.template.one();
                let (numerator, denominator) = if reciprocal { (one, h) } else { (h, one) };
                return Ok(Fraction::from_num_den(numerator, denominator, &f, true));
            }
            if agrees {
                continue;
            }
            checks = 0;
            // Division-free reciprocal differences (arXiv:2409.08757, Eqs. (6)-(7)).
            // Keeping b = numerator/denominator replaces one inversion per
            // previous node with a single final inversion. Check intermediate
            // zero denominators exactly as in the ordinary Thiele recurrence.
            let mut numerator = y;
            let mut denominator = f.one();
            let mut valid = true;
            for (x, a) in nodes.iter().zip(&differences) {
                let den = f.sub(&numerator, &f.mul(a, &denominator));
                if f.is_zero(&den) {
                    valid = false;
                    break;
                }
                numerator = f.mul(&f.sub(&t, x), &denominator);
                denominator = den;
            }
            if !valid {
                continue;
            }
            let b = f.div(&numerator, &denominator);
            if nodes.is_empty() {
                p = dense.constant(b);
            } else {
                let factor = &dense.monomial(f.one(), 1) - &dense.constant(*nodes.last().unwrap());
                let next_p = p.clone().mul_coeff(&b) + &factor * &p_prev;
                let next_q = q.clone().mul_coeff(&b) + &factor * &q_prev;
                p_prev = p;
                q_prev = q;
                p = next_p;
                q = next_q;
            }
            nodes.push(t);
            differences.push(b);
            if p.degree() > self.degree_bound as usize || q.degree() > self.degree_bound as usize {
                // A transformed oracle can exceed the bound because a
                // hypothesized factor is wrong; only the function's own
                // slices show that the bound is too small.
                self.degree_overflow |= self.untransformed();
                return Err(Error::Unlucky);
            }
        }
        Err(Error::Unlucky)
    }

    /// How [`Self::degree_row`] samples a row with these arguments: whether
    /// it tries a sparse row first, and the samples of a dense row. A known
    /// `denominator` (`known_denominator`) leaves only the numerator to
    /// interpolate.
    pub(super) fn row_plan(
        &self,
        degrees: (u16, u16),
        min_degrees: (u16, u16),
        known_denominator: bool,
        reciprocal: bool,
        powers: &[Vec<u16>; 2],
    ) -> RowPlan {
        let [numerator, denominator] = if reciprocal {
            [powers[1].len(), powers[0].len()]
        } else {
            [powers[0].len(), powers[1].len()]
        };
        let sparse_samples = numerator
            + if known_denominator {
                0
            } else {
                denominator.saturating_sub(1)
            };
        let dense_samples = usize::from(degrees.0 - min_degrees.0)
            + if known_denominator {
                0
            } else {
                usize::from(degrees.1 - min_degrees.1)
            }
            + 1;
        RowPlan {
            // A sparse row pays off when it needs less than half the samples
            // (including its checks) of a dense one.
            sparse: self.settings.reuse_row_support
                && 2 * (sparse_samples + self.settings.verification_points) < dense_samples,
            sparse_samples,
            dense_samples,
        }
    }

    /// Interpolate the row along `variable` through `point` (whose value is
    /// `known`) at the degrees learned from an earlier row: `degrees` and
    /// `min_degrees` of numerator and denominator, and their exponents
    /// `powers`. A given `denominator` is used instead of interpolating one;
    /// `reciprocal` interpolates `1/f`. Uses a sparse row when that needs far
    /// fewer samples.
    ///
    /// The dense path interpolates the samples as a polynomial, then recovers
    /// P/Q modulo the product of (x - x_i) with a partial extended Euclidean
    /// algorithm. This costs O((deg P + deg Q)^2) field operations rather than
    /// a dense rational linear solve.
    ///
    /// The samples come from the stream of the row's line, whatever step the
    /// row belongs to. A dense row after a rejected sparse one starts that
    /// stream again and reuses the sparse row's samples from the cache.
    pub(super) fn degree_row(
        &mut self,
        variable: usize,
        point: &[Element],
        known: Element,
        degrees: (u16, u16),
        min_degrees: (u16, u16),
        denominator: Option<&Polynomial>,
        reciprocal: bool,
        powers: &[Vec<u16>; 2],
    ) -> Result<Fraction> {
        self.stats.degree_interpolations += 1;
        let plan = self.row_plan(
            degrees,
            min_degrees,
            denominator.is_some(),
            reciprocal,
            powers,
        );
        let ordered: [&[u16]; 2] = if reciprocal {
            [&powers[1], &powers[0]]
        } else {
            [&powers[0], &powers[1]]
        };
        if plan.sparse {
            match self.sparse_row(variable, point, known, ordered, denominator, reciprocal) {
                Ok(row) => {
                    self.stats.sparse_rows += 1;
                    return Ok(row);
                }
                Err(error) if !error.is_retryable() => return Err(error),
                Err(_) => {
                    self.stats.sparse_row_fallbacks += 1;
                    self.note_failure();
                }
            }
        }
        let f = self.field.clone();
        let dense = UnivariatePolynomial::new(
            &f,
            None,
            Arc::new(self.template.variables()[variable].clone()),
        );
        let mut interpolant = dense.zero();
        let mut modulus = dense.one();
        // A monomial factor seen in the first generic row predicts zero low
        // coefficients in later rows. Remove it from the interpolation problem;
        // the final verification catches an exceptional row.
        let degrees = (degrees.0 - min_degrees.0, degrees.1 - min_degrees.1);
        let known_denominator = denominator.map(|p| {
            let cs = (min_degrees.1..=p.degree(variable))
                .map(|d| univariate_coefficient(p, variable, d))
                .collect();
            UnivariatePolynomial::from_coefficients(&f, cs, dense.variable.clone())
        });
        let count = plan.dense_samples;
        let mut line = LineSamples::new(self, along(point, variable));
        let mut samples = Vec::with_capacity(count);
        let mut seen = HashSet::new();
        let draws = count * DRAWS_PER_SAMPLE + DRAWS_PER_SAMPLE;
        // The samples of the line that the row will read: the first sample is
        // `known`, so the next `count - 1` of the stream, and one more for
        // each that it skips, within the draws of the loop.
        let reads = (draws - 1) as u64;
        let mut announced = 0;
        for _ in 0..draws {
            let (t, y) = if samples.is_empty() {
                seen.insert(point[variable]);
                if reciprocal && f.is_zero(&known) {
                    return Err(Error::Unlucky);
                }
                announced = self.announce_line(
                    &line,
                    0,
                    (count as u64).saturating_sub(1).min(reads),
                    Hook::DegreeRow,
                );
                (
                    point[variable],
                    if reciprocal { f.inv(&known) } else { known },
                )
            } else {
                let t = line.next_t();
                if !seen.insert(t) {
                    announced = self.announce_one_more(&line, announced, reads, Hook::DegreeRow);
                    continue;
                }
                let Some(y) = self.probe(&line.point(t))? else {
                    announced = self.announce_one_more(&line, announced, reads, Hook::DegreeRow);
                    continue;
                };
                if reciprocal && f.is_zero(&y) {
                    announced = self.announce_one_more(&line, announced, reads, Hook::DegreeRow);
                    continue;
                }
                (t, if reciprocal { f.inv(&y) } else { y })
            };
            let y = if min_degrees.0 != 0 {
                f.div(&y, &f.pow(&t, min_degrees.0 as u64))
            } else {
                y
            };
            let y = if min_degrees.1 != 0 {
                f.mul(&y, &f.pow(&t, min_degrees.1 as u64))
            } else {
                y
            };
            let polynomial_value = known_denominator
                .as_ref()
                .map_or(y, |d| f.mul(&y, &d.evaluate(&t)));
            let c = f.div(
                &f.sub(&polynomial_value, &interpolant.evaluate(&t)),
                &modulus.evaluate(&t),
            );
            if !f.is_zero(&c) {
                interpolant = interpolant + modulus.clone().mul_coeff(&c);
            }
            modulus = modulus * &(dense.monomial(f.one(), 1) - dense.constant(t));
            samples.push((t, y));
            if samples.len() == count {
                break;
            }
        }
        if samples.len() != count {
            return Err(Error::Unlucky);
        }
        if let Some(denominator) = denominator {
            return Ok(Fraction {
                numerator: embed_times_power(&self.template, variable, interpolant, min_degrees.0),
                denominator: denominator.clone(),
            });
        }
        let (mut r0, mut r1) = (modulus, interpolant);
        let (mut q0, mut q1) = (dense.zero(), dense.one());
        while !r1.is_zero() && r1.degree() > degrees.0 as usize {
            let (quotient, remainder) = r0.quot_rem(&r1);
            (r0, r1) = (r1, remainder);
            let next = q0 - &quotient * &q1;
            (q0, q1) = (q1, next);
        }
        if q1.is_zero() || q1.degree() > degrees.1 as usize {
            return Err(Error::Unlucky);
        }
        // Check the row against its own samples; the caller verifies the
        // whole function at fresh points.
        if samples.iter().any(|(t, y)| {
            let d = q1.evaluate(t);
            f.is_zero(&d) || r1.evaluate(t) != f.mul(y, &d)
        }) {
            return Err(Error::Unlucky);
        }
        Ok(Fraction::from_num_den(
            embed_times_power(&self.template, variable, r1, min_degrees.0),
            embed_times_power(&self.template, variable, q1, min_degrees.1),
            &f,
            true,
        ))
    }
}

/// Races Thiele against unbalanced approximants with a small denominator
/// degree, on the same samples. A candidate must fit every stored sample and
/// `checks` later ones.
///
/// After `m` samples, with `M = (x - x_1)...(x - x_m)` and `I` the
/// interpolating polynomial of the samples, the candidates are rows `(r, t)`
/// of the extended Euclidean algorithm on `M` and `I` (so `r = t I mod M`)
/// with `deg t` at most `bound` (`min(RACE_MAX_DENOMINATOR_DEGREE,
/// max_degree)`, or 0 for a polynomial output) and `deg r > deg t + 1`. A candidate is checked at every
/// later sample and ends the race once it has agreed with `checks` of them:
/// it wins when `deg r` is at most `max_degree`, and otherwise shows that
/// the degree bound is too small ([`RaceOutcome::Overflow`]), with the same
/// confidence, long before Thiele interpolation exceeds the bound.
///
/// Rerunning that algorithm after every sample costs about `bound * m`
/// operations per sample. Instead, as long as every row up to degree
/// `bound + 1` is *tight* (`deg r + deg t = m - 1`, the generic case), the
/// race only keeps the continued fraction of `I / M`: the three-term
/// recurrence `p_{k+1} = (x - alpha_k) p_k - beta_k p_{k-1}` of the monic
/// denominators `p_k` of its rows (the orthogonal polynomials of the
/// functional `phi -> sum_i phi(x_i) y_i / M'(x_i)`, whose Stieltjes
/// transform is `I / M`). A new sample `(a, y)` with Newton coefficient `c`
/// maps that functional to one whose orthogonal polynomials are
/// `p_k + A_k p_{k-1}` with `A_k = -L_k / L_{k-1}`, `L_k = c p_k(a) + s_k(a)`
/// and `s_k` the numerators (a Geronimus transformation), so the update costs
/// `O(bound)` operations besides the `O(m)` Newton step. `L_k = 0` says
/// exactly that row `k` fits the new sample (its candidate survives where
/// `p_k(a) != 0`), and so is no longer tight; only then does the race fall
/// back to the explicit rows ([`RaceState::Exact`]), which it leaves again
/// once every row is tight. One exception stays with the recurrence: when the
/// first row that fits is no candidate (`deg r <= deg t + 1`, typically the
/// function that Thiele interpolation found), no later row can be one while
/// it keeps fitting, so the race only follows the rows before it. The
/// candidates, their checks and the winner are those of the explicit
/// algorithm.
struct DegreeRace {
    field: Zp64,
    variable: Arc<PolyVariable>,
    max_degree: usize,
    bound: usize,
    /// The samples and the coefficients of the interpolant in Newton form:
    /// `I = sum_i newton[i] (x - nodes[0]) ... (x - nodes[i - 1])`.
    nodes: Vec<Element>,
    values: Vec<Element>,
    newton: Vec<Element>,
    state: RaceState,
    /// Scratch space of [`Self::add_tight`].
    scratch: [Vec<Element>; 5],
}

/// How a [`DegreeRace`] ends.
enum RaceOutcome {
    /// The numerator and denominator of the function.
    Win(UnivariatePolynomial<Zp64>, UnivariatePolynomial<Zp64>),
    /// The numerator of the function exceeds the degree bound.
    Overflow,
}

/// A candidate of a [`DegreeRace`], as dense coefficients from the constant
/// term up, and the samples it agreed with since it was found.
struct Candidate {
    numerator: Vec<Element>,
    denominator: Vec<Element>,
    good: usize,
}

enum RaceState {
    /// Every row up to degree `alpha.len()` is tight, or with `gap`, every row
    /// below it, and the row of degree `alpha.len()` fits every sample but is
    /// no candidate. The candidates are the rows `fresh` (by the degree of
    /// `t`), found at the last sample.
    Tight {
        alpha: Vec<Element>,
        /// `beta[0]` is unused.
        beta: Vec<Element>,
        /// The sum of the weights `y_i / M'(x_i)`: the leading coefficient
        /// of `I` at `x^(m-1)`.
        weight: Element,
        fresh: Range<usize>,
        gap: bool,
    },
    /// The explicit interpolant, modulus (dense, from the constant term up)
    /// and candidates.
    Exact {
        interpolant: Vec<Element>,
        modulus: Vec<Element>,
        candidates: Vec<Candidate>,
    },
}

impl DegreeRace {
    /// A race for numerators up to `max_degree` and denominators up to
    /// `bound`.
    fn new(template: &UnivariatePolynomial<Zp64>, max_degree: usize, bound: usize) -> Self {
        Self {
            field: template.coefficient_ring().clone(),
            variable: template.variable.clone(),
            max_degree,
            bound,
            nodes: Vec::new(),
            values: Vec::new(),
            newton: Vec::new(),
            state: RaceState::Tight {
                alpha: Vec::new(),
                beta: Vec::new(),
                weight: template.coefficient_ring().zero(),
                fresh: 0..0,
                gap: false,
            },
            scratch: Default::default(),
        }
    }

    /// The samples that the race reads at least before it can end with
    /// `checks` checks: those that its best candidate still lacks, or a new
    /// candidate, which [`Self::add`] creates after a sample, and its checks.
    /// A candidate that failed the stored samples can never win.
    fn needed(&self, checks: usize) -> usize {
        match &self.state {
            RaceState::Tight { fresh, .. } if !fresh.is_empty() && checks > 0 => checks,
            RaceState::Tight { .. } => checks + 1,
            RaceState::Exact { candidates, .. } => candidates
                .iter()
                .filter(|c| c.good < checks)
                .map(|c| checks - c.good)
                .fold(checks + 1, usize::min),
        }
    }

    /// Add the sample `(x, y)`, with `x` distinct from the earlier ones, and
    /// return how the race ends, if it does.
    fn add(&mut self, x: Element, y: Element, checks: usize) -> Option<RaceOutcome> {
        if let RaceState::Tight { .. } = self.state {
            let survivors = self.add_tight(x, y)?;
            self.leave_tight(&survivors);
        }
        self.add_exact(x, y, checks)
    }

    /// The candidate rows after `m` samples when the first `levels` rows are
    /// tight: row `k` has degrees `(m - 1 - k, k)`, and `deg r > deg t + 1`.
    fn fresh_rows(m: usize, levels: usize) -> Range<usize> {
        0..levels.min(m.saturating_sub(1) / 2)
    }

    /// [`Self::add`] in the tight state. Returns the rows of the candidates
    /// that fit the sample when a row is no longer tight, and leaves the
    /// state for [`Self::leave_tight`]; otherwise updates it.
    fn add_tight(&mut self, x: Element, y: Element) -> Option<Vec<usize>> {
        let f = &self.field;
        let m = self.nodes.len();
        // The interpolant and the modulus at x, from the Newton form.
        let mut value = f.zero();
        let mut modulus = f.one();
        for (node, coefficient) in self.nodes.iter().zip(&self.newton) {
            value = f.add(&value, &f.mul(coefficient, &modulus));
            modulus = f.mul(&modulus, &f.sub(&x, node));
        }
        // The Newton coefficient is c = residual / modulus; its inversion
        // joins those of the update below.
        let residual = f.sub(&y, &value);

        let RaceState::Tight {
            alpha,
            beta,
            weight,
            fresh,
            gap,
        } = &mut self.state
        else {
            unreachable!()
        };
        let levels = alpha.len();
        let next_levels = if *gap {
            levels
        } else {
            (m + 1).min(self.bound + 1)
        };
        // p_k(x) and s_k(x), with s_k the numerators of the continued
        // fraction (s_0 = 0, s_1 = weight, the same recurrence), and
        // L_k = c p_k(x) + s_k(x), the new functional at p_k, times the
        // modulus at x.
        let [p, s, l, a, prefix] = &mut self.scratch;
        p.clear();
        s.clear();
        l.clear();
        p.push(f.one());
        s.push(f.zero());
        if levels > 0 {
            p.push(f.sub(&x, &alpha[0]));
            s.push(*weight);
        }
        for k in 1..levels {
            let u = f.sub(&x, &alpha[k]);
            p.push(f.sub(&f.mul(&u, &p[k]), &f.mul(&beta[k], &p[k - 1])));
            s.push(f.sub(&f.mul(&u, &s[k]), &f.mul(&beta[k], &s[k - 1])));
        }
        l.extend(
            p.iter()
                .zip(s.iter())
                .map(|(p, s)| f.add(&f.mul(&residual, p), &f.mul(&modulus, s))),
        );
        // Row k + 1 stays tight exactly when L_k != 0, and row k fits the
        // sample when L_k = 0 (and its denominator does not vanish there).
        let first = l[..next_levels].iter().position(|l| f.is_zero(l));
        let fits = |k: usize| f.is_zero(&l[k]) && !f.is_zero(&p[k]);
        // The rows that the recurrence keeps.
        let live = match first {
            // The row after the gap still fits.
            None if *gap && fits(levels) => levels,
            None if !*gap => next_levels,
            // A new gap, at a row that is no candidate.
            Some(k) if !*gap && !fresh.contains(&k) && fits(k) => k,
            _ => return Some(fresh.clone().filter(|&k| fits(k)).collect()),
        };
        *gap = live < next_levels || *gap;

        // A_k = -L_k / L_{k-1} for the rows that remain (A_live = 0 at a gap)
        // and c, with one inversion (an inversion costs far more than a
        // multiplication).
        let known = live.min(levels);
        a.clear();
        a.resize(known + 1, f.zero());
        prefix.clear();
        prefix.push(modulus);
        for k in 0..known {
            prefix.push(f.mul(&prefix[k], &l[k]));
        }
        // inverse = 1 / (modulus L_0 ... L_{k-1})
        let mut inverse = f.inv(&prefix[known]);
        for k in (0..known).rev() {
            a[k + 1] = f.neg(&f.mul(&l[k + 1], &f.mul(&inverse, &prefix[k])));
            inverse = f.mul(&inverse, &l[k]);
        }
        let c = f.mul(&residual, &inverse);
        alpha.truncate(live);
        beta.truncate(live);
        if live > levels {
            // A new level: p_m = M, extended by p_{m+1} = (z - x) M.
            alpha.push(x);
            beta.push(f.zero());
            a.push(f.zero());
        }
        let mut previous = f.zero();
        for k in 0..live {
            let old = alpha[k];
            alpha[k] = f.sub(&f.add(&old, &a[k]), &a[k + 1]);
            if k > 0 {
                beta[k] = f.add(&beta[k], &f.mul(&a[k], &f.sub(&previous, &alpha[k])));
            }
            previous = old;
        }
        *weight = c;
        *fresh = Self::fresh_rows(m + 1, live);
        self.nodes.push(x);
        self.values.push(y);
        self.newton.push(c);
        None
    }

    /// Switch from the tight state to the explicit rows, keeping the
    /// candidates of the rows `survivors`, which fit the sample that is being
    /// added.
    fn leave_tight(&mut self, survivors: &[usize]) {
        let f = &self.field;
        let mut interpolant = Vec::with_capacity(self.nodes.len() + 1);
        let mut modulus = Vec::with_capacity(self.nodes.len() + 1);
        modulus.push(f.one());
        for (node, c) in self.nodes.iter().zip(&self.newton) {
            newton_step(f, &mut interpolant, &mut modulus, c, node);
        }
        let mut candidates = Vec::with_capacity(survivors.len());
        if !survivors.is_empty() {
            euclid(f, &modulus, &interpolant, self.bound, |r, t| {
                // `add_exact` checks them at the sample again and counts it.
                if survivors.contains(&degree(t)) {
                    candidates.push(Candidate {
                        numerator: r.to_vec(),
                        denominator: t.to_vec(),
                        good: 0,
                    });
                }
            });
        }
        self.state = RaceState::Exact {
            interpolant,
            modulus,
            candidates,
        };
    }

    /// [`Self::add`] on the explicit rows.
    fn add_exact(&mut self, x: Element, y: Element, checks: usize) -> Option<RaceOutcome> {
        let f = self.field.clone();
        let RaceState::Exact {
            interpolant,
            modulus,
            candidates,
        } = &mut self.state
        else {
            unreachable!()
        };
        let fits = |candidate: &Candidate, x: &Element, y: &Element| {
            let d = evaluate_dense(&f, &candidate.denominator, x);
            !f.is_zero(&d) && evaluate_dense(&f, &candidate.numerator, x) == f.mul(y, &d)
        };
        candidates.retain_mut(|candidate| {
            if !fits(candidate, &x, &y) {
                return false;
            }
            candidate.good += 1;
            true
        });
        for candidate in candidates.iter() {
            if candidate.good >= checks
                && self
                    .nodes
                    .iter()
                    .zip(&self.values)
                    .all(|(t, v)| fits(candidate, t, v))
            {
                return Some(if degree(&candidate.numerator) <= self.max_degree {
                    let dense = |c: &[Element]| {
                        UnivariatePolynomial::from_coefficients(
                            &f,
                            c.to_vec(),
                            self.variable.clone(),
                        )
                    };
                    RaceOutcome::Win(dense(&candidate.numerator), dense(&candidate.denominator))
                } else {
                    RaceOutcome::Overflow
                });
            }
        }
        let c = f.div(
            &f.sub(&y, &evaluate_dense(&f, interpolant, &x)),
            &evaluate_dense(&f, modulus, &x),
        );
        newton_step(&f, interpolant, modulus, &c, &x);
        self.nodes.push(x);
        self.values.push(y);
        self.newton.push(c);
        let m = self.nodes.len();
        let levels = m.min(self.bound + 1);
        // The top coefficients of the denominators of the rows, while they
        // are those of tight rows.
        let mut tight = Vec::with_capacity(levels + 1);
        let tops = |t: &[Element]| {
            let k = degree(t);
            let below = |i: usize| if k >= i { t[k - i] } else { f.zero() };
            [t[k], below(1), below(2)]
        };
        let last = euclid(&f, modulus, interpolant, self.bound, |r, t| {
            if degree(r) > degree(t) + 1
                && degree(r) + degree(t) < m
                && !candidates.iter().any(|c| {
                    degree(&c.numerator) == degree(r) && degree(&c.denominator) == degree(t)
                })
            {
                candidates.push(Candidate {
                    numerator: r.to_vec(),
                    denominator: t.to_vec(),
                    good: 0,
                });
            }
            if degree(t) == tight.len() {
                tight.push(tops(t));
            }
        });
        if degree(&last) == tight.len() {
            tight.push(tops(&last));
        }
        // Back to the continued fraction once every row is tight, which
        // leaves only the candidates of this sample.
        if tight.len() == levels + 1 && candidates.iter().all(|c| c.good == 0) {
            let (alpha, beta) = recurrence(&f, &tight);
            let weight = interpolant.get(m - 1).copied().unwrap_or(f.zero());
            let fresh = Self::fresh_rows(m, levels);
            debug_assert_eq!(candidates.len(), fresh.len());
            self.state = RaceState::Tight {
                alpha,
                beta,
                weight,
                fresh,
                gap: false,
            };
        }
        None
    }
}

/// The degree of the dense polynomial `p` (0 for zero).
fn degree(p: &[Element]) -> usize {
    p.len().saturating_sub(1)
}

/// The dense polynomial `p` at `x`.
fn evaluate_dense(f: &Zp64, p: &[Element], x: &Element) -> Element {
    p.iter()
        .rev()
        .fold(f.zero(), |value, c| f.add(&f.mul(&value, x), c))
}

/// Add the sample at `node` with Newton coefficient `c` to the dense
/// `interpolant` and `modulus`: `interpolant += c modulus`, then
/// `modulus *= x - node`.
fn newton_step(
    f: &Zp64,
    interpolant: &mut Vec<Element>,
    modulus: &mut Vec<Element>,
    c: &Element,
    node: &Element,
) {
    if !f.is_zero(c) {
        // The modulus is monic of a higher degree, so the sum has its degree.
        interpolant.resize(modulus.len(), f.zero());
        for (i, m) in interpolant.iter_mut().zip(modulus.iter()) {
            *i = f.add(&*i, &f.mul(c, m));
        }
    }
    modulus.push(f.zero());
    for k in (0..modulus.len()).rev() {
        let below = if k > 0 { modulus[k - 1] } else { f.zero() };
        modulus[k] = f.sub(&below, &f.mul(node, &modulus[k]));
    }
}

/// The bounded extended Euclidean algorithm on the dense `modulus` and
/// `interpolant`, of a lower degree: calls `visit(r, t)` for every row
/// `r = t interpolant mod modulus` with `r != 0` and `deg t <= bound`, in
/// order, and returns the `t` of the row that ends it.
fn euclid(
    f: &Zp64,
    modulus: &[Element],
    interpolant: &[Element],
    bound: usize,
    mut visit: impl FnMut(&[Element], &[Element]),
) -> Vec<Element> {
    let trim = |p: &mut Vec<Element>| {
        while p.last().is_some_and(|c| f.is_zero(c)) {
            p.pop();
        }
    };
    let (mut r0, mut r1) = (modulus.to_vec(), interpolant.to_vec());
    trim(&mut r1);
    let (mut t0, mut t1) = (vec![], vec![f.one()]);
    let mut quotient = vec![];
    let mut t = vec![];
    while !r1.is_empty() && degree(&t1) <= bound {
        visit(&r1, &t1);
        // r0 = quotient r1 + remainder, the remainder in place of r0.
        let d = degree(&r1);
        let inverse = f.inv(&r1[d]);
        quotient.clear();
        quotient.resize(r0.len() - d, f.zero());
        for i in (d..r0.len()).rev() {
            let q = f.mul(&r0[i], &inverse);
            if !f.is_zero(&q) {
                for (j, c) in r1[..d].iter().enumerate() {
                    r0[i - d + j] = f.sub(&r0[i - d + j], &f.mul(&q, c));
                }
            }
            quotient[i - d] = q;
        }
        r0.truncate(d);
        trim(&mut r0);
        std::mem::swap(&mut r0, &mut r1);
        // t = t0 - quotient t1
        t.clear();
        t.resize(quotient.len() + t1.len() - 1, f.zero());
        t[..t0.len()].copy_from_slice(&t0);
        for (i, q) in quotient.iter().enumerate() {
            if !f.is_zero(q) {
                for (j, c) in t1.iter().enumerate() {
                    t[i + j] = f.sub(&t[i + j], &f.mul(q, c));
                }
            }
        }
        trim(&mut t);
        std::mem::swap(&mut t0, &mut t1);
        std::mem::swap(&mut t1, &mut t);
    }
    t1
}

/// The recurrence `p_{k+1} = (x - alpha_k) p_k - beta_k p_{k-1}` of the
/// monic `p_k` of degree `k`, from the coefficients of `x^k`, `x^(k-1)` and
/// `x^(k-2)` (zero where absent) of a multiple of each, `denominators[k]`.
fn recurrence(f: &Zp64, denominators: &[[Element; 3]]) -> (Vec<Element>, Vec<Element>) {
    // The coefficients of x^(k-1) and x^(k-2) of p_k.
    let tops: Vec<[Element; 2]> = denominators
        .iter()
        .map(|[lc, a, b]| {
            let lc = f.inv(lc);
            [f.mul(a, &lc), f.mul(b, &lc)]
        })
        .collect();
    let levels = denominators.len() - 1;
    let mut alpha = Vec::with_capacity(levels);
    let mut beta = Vec::with_capacity(levels);
    for k in 0..levels {
        // x^k and x^(k-1) of p_{k+1} = x p_k - alpha_k p_k - beta_k p_{k-1}.
        let a = f.sub(&tops[k][0], &tops[k + 1][0]);
        let b = if k >= 1 {
            f.sub(
                &f.sub(&tops[k][1], &f.mul(&a, &tops[k][0])),
                &tops[k + 1][1],
            )
        } else {
            f.zero()
        };
        alpha.push(a);
        beta.push(b);
    }
    (alpha, beta)
}

/// The line `t -> point` with `point[variable] = t`.
pub(super) fn along(point: &[Element], variable: usize) -> impl Fn(Element) -> Vec<Element> + '_ {
    move |t| {
        let mut p = point.to_vec();
        p[variable] = t;
        p
    }
}

/// `dense` as a polynomial in `variable` of the template.
fn embed(template: &Polynomial, variable: usize, dense: UnivariatePolynomial<Zp64>) -> Polynomial {
    embed_times_power(template, variable, dense, 0)
}

/// `dense * variable^power` as a polynomial of the template.
fn embed_times_power(
    template: &Polynomial,
    variable: usize,
    dense: UnivariatePolynomial<Zp64>,
    power: u16,
) -> Polynomial {
    let mut p = template.zero();
    let mut ex = vec![0; p.nvars()];
    for (d, c) in dense.coefficients.into_iter().enumerate() {
        ex[variable] = d as u16 + power;
        p.append_monomial(c, &ex);
    }
    p
}

impl Context<'_> {
    /// Interpolate a row as in [`Self::degree_row`], but only on the exponents
    /// `powers` of an earlier row: one linear system with an unknown per
    /// exponent, checked at fresh points along the row. The checks continue
    /// the samples of the row's line.
    fn sparse_row(
        &mut self,
        variable: usize,
        point: &[Element],
        known: Element,
        powers: [&[u16]; 2],
        denominator: Option<&Polynomial>,
        reciprocal: bool,
    ) -> Result<Fraction> {
        let mut line = LineSamples::new(self, along(point, variable));
        let f = self.field.clone();
        let fixed_degree = powers[1].last().copied().ok_or(Error::Unlucky)?;
        let denominator_powers = if denominator.is_some() {
            &[][..]
        } else {
            &powers[1][..powers[1].len() - 1]
        };
        let n = powers[0].len() + denominator_powers.len();
        if n == 0 {
            return Err(Error::Unlucky);
        }
        let mut data = Vec::with_capacity(n * n);
        let mut rhs = Vec::with_capacity(n);
        let mut seen = HashSet::new();
        let draws = n * DRAWS_PER_SAMPLE + DRAWS_PER_SAMPLE;
        // The system reads the `n - 1` samples of the line after the known
        // point, and the checks the `verification_points` after them, one
        // more for each sample that either skips.
        let reads = (draws - 1 + self.verification_samples()) as u64;
        let mut announced = self.announce_line(
            &line,
            0,
            ((n - 1 + self.settings.verification_points) as u64).min(reads),
            Hook::SparseRow,
        );
        for _ in 0..draws {
            let (t, y) = if seen.is_empty() {
                (point[variable], known)
            } else {
                let t = line.next_t();
                if seen.contains(&t) {
                    announced = self.announce_one_more(&line, announced, reads, Hook::SparseRow);
                    continue;
                }
                let Some(y) = self.probe(&line.point(t))? else {
                    seen.insert(t);
                    announced = self.announce_one_more(&line, announced, reads, Hook::SparseRow);
                    continue;
                };
                (t, y)
            };
            seen.insert(t);
            if reciprocal && f.is_zero(&y) {
                announced = self.announce_one_more(&line, announced, reads, Hook::SparseRow);
                continue;
            }
            let y = if reciprocal { f.inv(&y) } else { y };
            data.extend(powers[0].iter().map(|d| f.pow(&t, u64::from(*d))));
            data.extend(
                denominator_powers
                    .iter()
                    .map(|d| f.neg(&f.mul(&y, &f.pow(&t, u64::from(*d))))),
            );
            let fixed = if let Some(denominator) = denominator {
                denominator.replace_all(&line.point(t))
            } else {
                f.pow(&t, u64::from(fixed_degree))
            };
            rhs.push(f.mul(&y, &fixed));
            if rhs.len() == n {
                break;
            }
        }
        if rhs.len() != n {
            return Err(Error::Unlucky);
        }
        self.stats.linear_solves += 1;
        let solution = Matrix::from_linear(data, n as u32, n as u32, f.clone())
            .unwrap()
            .solve(&Matrix::new_vec(rhs, f.clone()))
            .map_err(|_| Error::Unlucky)?;
        let mut num = self.template.zero();
        let mut den = denominator.cloned().unwrap_or_else(|| {
            let mut ex = vec![0; self.template.nvars()];
            ex[variable] = fixed_degree;
            self.template.monomial(f.one(), ex)
        });
        for (i, &d) in powers[0].iter().chain(denominator_powers).enumerate() {
            let mut ex = vec![0; self.template.nvars()];
            ex[variable] = d;
            if i < powers[0].len() {
                num.append_monomial(solution[(i as u32, 0)], &ex);
            } else {
                den.append_monomial(solution[(i as u32, 0)], &ex);
            }
        }
        let result = Fraction {
            numerator: num,
            denominator: den,
        };
        // This row may have exponents that the earlier row lacks; check it at
        // fresh points along the row before accepting it.
        let mut checked = 0;
        for _ in 0..self.verification_samples() {
            let t = line.next_t();
            let p = line.point(t);
            if seen.contains(&t) || self.has_cached_probe(&p) {
                announced = self.announce_one_more(&line, announced, reads, Hook::SparseRow);
                continue;
            }
            seen.insert(t);
            let Some(y) = self.probe(&p)? else {
                announced = self.announce_one_more(&line, announced, reads, Hook::SparseRow);
                continue;
            };
            if reciprocal && f.is_zero(&y) {
                announced = self.announce_one_more(&line, announced, reads, Hook::SparseRow);
                continue;
            }
            let y = if reciprocal { f.inv(&y) } else { y };
            if evaluate(&result, &p) != Some(y) {
                return Err(Error::Unlucky);
            }
            checked += 1;
            if checked == self.settings.verification_points {
                return Ok(result);
            }
        }
        Err(Error::Unlucky)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domains::finite_field::FiniteFieldCore;

    type Poly = UnivariatePolynomial<Zp64>;

    /// The degree race with the bounded extended Euclidean algorithm from
    /// scratch after every sample, as it was before the continued fraction,
    /// with candidates above the degree bound that end it as an overflow.
    struct Reference {
        interpolant: Poly,
        modulus: Poly,
        samples: Vec<(Element, Element)>,
        candidates: Vec<(Poly, Poly, usize)>,
        max_degree: usize,
        bound: usize,
    }

    impl Reference {
        fn new(template: &Poly, max_degree: usize, bound: usize) -> Self {
            Self {
                interpolant: template.zero(),
                modulus: template.one(),
                samples: Vec::new(),
                candidates: Vec::new(),
                max_degree,
                bound,
            }
        }

        fn needed(&self, checks: usize) -> usize {
            self.candidates
                .iter()
                .filter(|(_, _, good)| *good < checks)
                .map(|(_, _, good)| checks - good)
                .fold(checks + 1, usize::min)
        }

        fn add(&mut self, x: Element, y: Element, checks: usize) -> Option<Option<(Poly, Poly)>> {
            let f = self.interpolant.coefficient_ring().clone();
            self.candidates.retain_mut(|(p, q, good)| {
                let d = q.evaluate(&x);
                if f.is_zero(&d) || p.evaluate(&x) != f.mul(&y, &d) {
                    return false;
                }
                *good += 1;
                true
            });
            for (p, q, good) in &self.candidates {
                if *good >= checks
                    && self.samples.iter().all(|(t, v)| {
                        let d = q.evaluate(t);
                        !f.is_zero(&d) && p.evaluate(t) == f.mul(v, &d)
                    })
                {
                    return Some((p.degree() <= self.max_degree).then(|| (p.clone(), q.clone())));
                }
            }
            let c = f.div(
                &f.sub(&y, &self.interpolant.evaluate(&x)),
                &self.modulus.evaluate(&x),
            );
            if !f.is_zero(&c) {
                self.interpolant = &self.interpolant + &self.modulus.clone().mul_coeff(&c);
            }
            self.modulus =
                &self.modulus * &(self.modulus.monomial(f.one(), 1) - self.modulus.constant(x));
            self.samples.push((x, y));
            let (mut r0, mut r1) = (self.modulus.clone(), self.interpolant.clone());
            let (mut q0, mut q1) = (self.modulus.zero(), self.modulus.one());
            while !r1.is_zero() && q1.degree() <= self.bound {
                if r1.degree() > q1.degree() + 1
                    && r1.degree() + q1.degree() < self.samples.len()
                    && !self
                        .candidates
                        .iter()
                        .any(|(p, q, _)| p.degree() == r1.degree() && q.degree() == q1.degree())
                {
                    self.candidates.push((r1.clone(), q1.clone(), 0));
                }
                let (a, r) = r0.quot_rem(&r1);
                (r0, r1) = (r1, r);
                let q = q0 - &a * &q1;
                (q0, q1) = (q1, q);
            }
            None
        }
    }

    /// A deterministic stream of field elements.
    struct Stream(u64);

    impl Stream {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn element(&mut self, f: &Zp64) -> Element {
            f.to_element(self.next() % f.get_prime())
        }

        fn poly(&mut self, template: &Poly, degree: usize) -> Poly {
            let f = template.coefficient_ring();
            let mut cs: Vec<_> = (0..=degree).map(|_| self.element(f)).collect();
            if f.is_zero(&cs[degree]) {
                cs[degree] = f.one();
            }
            Poly::from_coefficients(f, cs, template.variable.clone())
        }
    }

    /// Feed the same samples of `value` to the race and to the reference and
    /// check that they agree after every sample: the same outcome, and the
    /// same samples still needed. Returns the samples and whether the race
    /// won, when it ended. Counts the samples added in the tight state, the
    /// tight state with a gap and the explicit state in `states`.
    fn compare(
        f: &Zp64,
        states: &mut [usize; 3],
        stream: &mut Stream,
        max_degree: usize,
        checks: usize,
        samples: usize,
        value: impl Fn(Element) -> Option<Element>,
    ) -> Option<(usize, bool)> {
        let bound = RACE_MAX_DENOMINATOR_DEGREE.min(max_degree);
        compare_bounded(
            f,
            states,
            stream,
            (max_degree, bound),
            checks,
            samples,
            value,
        )
    }

    /// [`compare`] with the denominator degree bound `degrees.1`.
    fn compare_bounded(
        f: &Zp64,
        states: &mut [usize; 3],
        stream: &mut Stream,
        (max_degree, bound): (usize, usize),
        checks: usize,
        samples: usize,
        value: impl Fn(Element) -> Option<Element>,
    ) -> Option<(usize, bool)> {
        let template = Poly::new(
            f,
            None,
            Arc::new(crate::poly::PolyVariable::from(crate::symbol!("x"))),
        );
        let mut race = DegreeRace::new(&template, max_degree, bound);
        let mut reference = Reference::new(&template, max_degree, bound);
        let mut seen = HashSet::new();
        let mut added = 0;
        for _ in 0..8 * samples {
            if added == samples {
                break;
            }
            let x = stream.element(f);
            if !seen.insert(x) {
                continue;
            }
            let Some(y) = value(x) else {
                continue;
            };
            added += 1;
            states[match race.state {
                RaceState::Tight { gap: false, .. } => 0,
                RaceState::Tight { gap: true, .. } => 1,
                RaceState::Exact { .. } => 2,
            }] += 1;
            let expected = reference.add(x, y, checks);
            let got = race.add(x, y, checks).map(|outcome| match outcome {
                RaceOutcome::Win(p, q) => Some((p, q)),
                RaceOutcome::Overflow => None,
            });
            assert_eq!(
                got.as_ref().map(|win| win
                    .as_ref()
                    .map(|(p, q)| (&p.coefficients, &q.coefficients))),
                expected.as_ref().map(|win| win
                    .as_ref()
                    .map(|(p, q)| (&p.coefficients, &q.coefficients))),
                "outcome after {added} samples"
            );
            if let Some(win) = got {
                return Some((added, win.is_some()));
            }
            for c in 0..=checks + 1 {
                assert_eq!(
                    race.needed(c),
                    reference.needed(c),
                    "needed({c}) after {added} samples, max degree {max_degree}, bound {bound}, \
                     checks {checks}"
                );
            }
        }
        None
    }

    fn rational(
        f: &Zp64,
        numerator: Poly,
        denominator: Poly,
    ) -> impl Fn(Element) -> Option<Element> {
        let f = f.clone();
        move |x| {
            let d = denominator.evaluate(&x);
            (!f.is_zero(&d)).then(|| f.div(&numerator.evaluate(&x), &d))
        }
    }

    /// The race ends exactly when and how the explicit algorithm ends, for
    /// rational functions of many degree pairs, degree bounds below and
    /// above their degrees, and noise.
    #[test]
    fn degree_race_matches_explicit_algorithm() {
        let f = Zp64::new(2305843009213693951);
        let template = Poly::new(
            &f,
            None,
            Arc::new(crate::poly::PolyVariable::from(crate::symbol!("x"))),
        );
        let mut stream = Stream(1);
        let mut states = [0; 3];
        let (mut wins, mut overflows) = (0, 0);
        for (numerator, denominator) in [
            (0, 0),
            (3, 0),
            (12, 0),
            (40, 0),
            (5, 1),
            (9, 2),
            (20, 3),
            (30, 7),
            (6, 6),
            (7, 6),
            (2, 9),
            (1, 30),
            (45, 33),
            (60, 2),
        ] {
            for max_degree in [3, 8, 25, 48, 128] {
                for checks in [0, 1, 3] {
                    let n = stream.poly(&template, numerator);
                    let d = stream.poly(&template, denominator);
                    let samples = (numerator + denominator + checks + 12).min(130);
                    for (n, d) in [(n.clone(), d.clone()), (d, n)] {
                        let end = compare(
                            &f,
                            &mut states,
                            &mut stream,
                            max_degree,
                            checks,
                            samples,
                            rational(&f, n, d),
                        );
                        wins += usize::from(end.is_some_and(|(_, win)| win));
                        overflows += usize::from(end.is_some_and(|(_, win)| !win));
                    }
                }
            }
        }
        assert!(
            wins > 40 && overflows > 40,
            "{wins} wins, {overflows} overflows"
        );
        // Noise, zero, and values with zeros.
        for max_degree in [5, 64] {
            compare(&f, &mut states, &mut stream, max_degree, 3, 110, |_| {
                Some(f.zero())
            });
            let mut noise = Stream(7);
            let values: Vec<_> = (0..1000).map(|_| noise.element(&f)).collect();
            let index = |x: Element| (f.from_element(&x) % 1000) as usize;
            compare(&f, &mut states, &mut stream, max_degree, 2, 110, |x| {
                Some(values[index(x)])
            });
            compare(&f, &mut states, &mut stream, max_degree, 2, 110, |x| {
                Some(if index(x) % 5 == 0 {
                    f.zero()
                } else {
                    values[index(x)]
                })
            });
        }
        assert!(
            states[0] > 1000 && states[1] > 1000 && states[2] > 100,
            "{states:?}"
        );
    }

    /// On small primes, rows that are not tight and denominators that vanish
    /// at samples are frequent: the explicit fallback keeps the race exact.
    #[test]
    fn degree_race_matches_explicit_algorithm_on_small_primes() {
        let mut states = [0; 3];
        for prime in [101, 257, 1009] {
            let f = Zp64::new(prime);
            let template = Poly::new(
                &f,
                None,
                Arc::new(crate::poly::PolyVariable::from(crate::symbol!("x"))),
            );
            let mut stream = Stream(prime);
            for _ in 0..40 {
                let numerator = (stream.next() % 20) as usize;
                let denominator = (stream.next() % 8) as usize;
                let max_degree = [4, 16, 40][(stream.next() % 3) as usize];
                let checks = (stream.next() % 4) as usize;
                let n = stream.poly(&template, numerator);
                let d = stream.poly(&template, denominator);
                let samples = (numerator + denominator + checks + 10).min(prime as usize / 2);
                compare(
                    &f,
                    &mut states,
                    &mut stream,
                    max_degree,
                    checks,
                    samples,
                    rational(&f, n, d),
                );
                let mut noise = Stream(stream.next());
                let values: Vec<_> = (0..prime).map(|_| noise.element(&f)).collect();
                compare(&f, &mut states, &mut stream, max_degree, checks, 45, |x| {
                    Some(values[f.from_element(&x) as usize])
                });
            }
        }
        assert!(states.iter().all(|&s| s > 250), "{states:?}");
    }

    /// Small denominator bounds, as for a polynomial output (bound 0), on
    /// polynomials, rational functions and noise.
    #[test]
    fn degree_race_matches_explicit_algorithm_with_small_bounds() {
        let mut states = [0; 3];
        let (mut wins, mut overflows) = (0, 0);
        for prime in [101, 1009, 2305843009213693951] {
            let f = Zp64::new(prime);
            let template = Poly::new(
                &f,
                None,
                Arc::new(crate::poly::PolyVariable::from(crate::symbol!("x"))),
            );
            let mut stream = Stream(prime ^ 5);
            for _ in 0..60 {
                let numerator = (stream.next() % 40) as usize;
                let denominator = [0, 0, 1, 2, 5][(stream.next() % 5) as usize];
                let max_degree = [3, 16, 64][(stream.next() % 3) as usize];
                let bound = [0, 0, 1, 2][(stream.next() % 4) as usize];
                let checks = (stream.next() % 4) as usize;
                let n = stream.poly(&template, numerator);
                let d = stream.poly(&template, denominator);
                let samples = (numerator + denominator + checks + 10).min(prime as usize / 2);
                let degrees = (max_degree, bound);
                let end = compare_bounded(
                    &f,
                    &mut states,
                    &mut stream,
                    degrees,
                    checks,
                    samples,
                    rational(&f, n, d),
                );
                wins += usize::from(end.is_some_and(|(_, win)| win));
                overflows += usize::from(end.is_some_and(|(_, win)| !win));
                let mut noise = Stream(stream.next());
                let values: Vec<_> = (0..1000).map(|_| noise.element(&f)).collect();
                let index = |x: Element| (f.from_element(&x) % 1000) as usize;
                compare_bounded(&f, &mut states, &mut stream, degrees, checks, 45, |x| {
                    Some(values[index(x)])
                });
            }
        }
        assert!(
            wins > 30 && overflows > 10,
            "{wins} wins, {overflows} overflows"
        );
        // Rows that are not tight are rarer with few rows.
        assert!(
            states[0] > 1000 && states[1] > 20 && states[2] > 50,
            "{states:?}"
        );
    }
}
