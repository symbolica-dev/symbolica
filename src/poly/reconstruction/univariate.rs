//! Univariate rational interpolation, the building block of every method:
//! Thiele interpolation with degree discovery (FireFly, arXiv:1904.00009,
//! Eqs. (22)-(25), in the division-free form of arXiv:2409.08757, Eqs. (6)-(7)),
//! the optional race against unbalanced approximants, rows at degrees learned
//! from an earlier row (`degree_row`), and sparse rows on the exponents of an
//! earlier row (`sparse_row`). Also embedding univariate results in the
//! multivariate template.
use super::context::{Context, DRAWS_PER_SAMPLE, evaluate, univariate_coefficient};
use super::*;
use crate::{
    domains::{
        Field, Ring, RingOps, finite_field::FiniteFieldCore,
        rational_polynomial::FromNumeratorAndDenominator,
    },
    poly::univariate::UnivariatePolynomial,
    tensors::matrix::Matrix,
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::{
    collections::HashSet,
    hash::{DefaultHasher, Hash, Hasher},
};

/// Salt of the per-interpolation sample streams of Thiele (ASCII "thielero").
const THIELE_SEED_SALT: u64 = 0x746869656c65726f;
/// Salt of the per-row sample streams of `degree_row` (ASCII "degreero").
const DEGREE_ROW_SEED_SALT: u64 = 0x646567726565726f;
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

impl Context<'_> {
    /// Reconstruct the univariate function `t -> oracle(map(t))` in `variable`
    /// by Thiele interpolation, with degrees up to the current degree bound.
    /// Fails with [`Error::Unlucky`] when a degree exceeds the bound or the
    /// samples run out.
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
        // Consume one structural seed, irrespective of the discovered degree.
        // Later anchors then agree between outputs with different row lengths.
        let mut sample_rng = StdRng::seed_from_u64(self.rng.random::<u64>() ^ THIELE_SEED_SALT);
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
        let mut race = self
            .settings
            .degree_race
            .then(|| DegreeRace::new(&dense, self.degree_bound as usize));
        let mut reciprocal_race = self
            .settings
            .degree_race
            .then(|| DegreeRace::new(&dense, self.degree_bound as usize));
        let samples = (self.degree_bound as usize)
            .saturating_add(self.settings.verification_points)
            .saturating_add(THIELE_EXTRA_SAMPLES)
            .saturating_mul(THIELE_DRAWS_PER_SAMPLE);
        for _ in 0..samples {
            // An already reconstructed slice supplies its intersection with
            // this row, so the first sample needs no oracle call.
            let sample = known.take();
            let t = sample.map_or_else(
                || f.to_element(sample_rng.random_range(1..f.get_prime())),
                |(t, _)| t,
            );
            if !seen.insert(t) {
                continue;
            }
            let Some(y) = (if let Some((_, y)) = sample {
                Some(y)
            } else {
                self.probe(&map(t))?
            }) else {
                continue;
            };
            if let Some((p, q)) = race
                .as_mut()
                .and_then(|race| race.add(t, y, self.settings.verification_points))
            {
                return Ok(Fraction::from_num_den(
                    embed(&self.template, variable, p),
                    embed(&self.template, variable, q),
                    &f,
                    true,
                ));
            }
            // The reciprocal covers large denominator degree with a small
            // numerator. Its poles are zeros of the original oracle; skip them
            // without extra calls.
            if !f.is_zero(&y)
                && let Some((p, q)) = reciprocal_race
                    .as_mut()
                    .and_then(|race| race.add(t, f.inv(&y), self.settings.verification_points))
            {
                return Ok(Fraction::from_num_den(
                    embed(&self.template, variable, q),
                    embed(&self.template, variable, p),
                    &f,
                    true,
                ));
            }
            let dv = q.evaluate(&t);
            if !nodes.is_empty() && !f.is_zero(&dv) && f.mul(&y, &dv) == p.evaluate(&t) {
                checks += 1;
                if checks == self.settings.verification_points {
                    return Ok(Fraction::from_num_den(
                        embed(&self.template, variable, p),
                        embed(&self.template, variable, q),
                        &f,
                        true,
                    ));
                }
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
                return Err(Error::Unlucky);
            }
        }
        Err(Error::Unlucky)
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
        // Key sampling to the geometric row rather than its position in the
        // control flow. Outputs may need different numbers of earlier rows.
        // Keep the enclosing stream independent for later anchors and checks.
        let mut key = DefaultHasher::new();
        (DEGREE_ROW_SEED_SALT, self.settings.seed, variable, point).hash(&mut key);
        let outer_rng = std::mem::replace(&mut self.rng, StdRng::seed_from_u64(key.finish()));
        let result = self.degree_row_inner(
            variable,
            point,
            known,
            degrees,
            min_degrees,
            denominator,
            reciprocal,
            powers,
        );
        self.rng = outer_rng;
        result
    }

    fn degree_row_inner(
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
        let ordered: [&[u16]; 2] = if reciprocal {
            [&powers[1], &powers[0]]
        } else {
            [&powers[0], &powers[1]]
        };
        let sparse_count = ordered[0].len()
            + if denominator.is_some() {
                0
            } else {
                ordered[1].len().saturating_sub(1)
            };
        let dense_count = usize::from(degrees.0 - min_degrees.0)
            + if denominator.is_some() {
                0
            } else {
                usize::from(degrees.1 - min_degrees.1)
            }
            + 1;
        // A sparse row pays off when it needs less than half the samples
        // (including its checks) of a dense one.
        if self.settings.reuse_row_support
            && 2 * (sparse_count + self.settings.verification_points) < dense_count
        {
            match self.sparse_row(variable, point, known, ordered, denominator, reciprocal) {
                Ok(row) => {
                    self.stats.sparse_rows += 1;
                    return Ok(row);
                }
                Err(error) if !error.is_retryable() => return Err(error),
                Err(_) => self.stats.sparse_row_fallbacks += 1,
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
        let count = degrees.0 as usize
            + if denominator.is_some() {
                0
            } else {
                degrees.1 as usize
            }
            + 1;
        let mut samples = Vec::with_capacity(count);
        let mut seen = HashSet::new();
        for _ in 0..count * DRAWS_PER_SAMPLE + DRAWS_PER_SAMPLE {
            let (t, y) = if samples.is_empty() {
                seen.insert(point[variable]);
                if reciprocal && f.is_zero(&known) {
                    return Err(Error::Unlucky);
                }
                (
                    point[variable],
                    if reciprocal { f.inv(&known) } else { known },
                )
            } else {
                let t = self.random_nonzero();
                if !seen.insert(t) {
                    continue;
                }
                let mut p = point.to_vec();
                p[variable] = t;
                let Some(y) = self.probe(&p)? else {
                    continue;
                };
                if reciprocal && f.is_zero(&y) {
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
/// degree, on the same samples. A winning candidate must fit every stored
/// sample and `checks` later ones.
struct DegreeRace {
    interpolant: UnivariatePolynomial<Zp64>,
    modulus: UnivariatePolynomial<Zp64>,
    samples: Vec<(Element, Element)>,
    candidates: Vec<(
        UnivariatePolynomial<Zp64>,
        UnivariatePolynomial<Zp64>,
        usize,
    )>,
    max_degree: usize,
}

impl DegreeRace {
    fn new(template: &UnivariatePolynomial<Zp64>, max_degree: usize) -> Self {
        Self {
            interpolant: template.zero(),
            modulus: template.one(),
            samples: Vec::new(),
            candidates: Vec::new(),
            max_degree,
        }
    }

    fn add(
        &mut self,
        x: Element,
        y: Element,
        checks: usize,
    ) -> Option<(UnivariatePolynomial<Zp64>, UnivariatePolynomial<Zp64>)> {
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
                return Some((p.clone(), q.clone()));
            }
        }
        let c = f.div(
            &f.sub(&y, &self.interpolant.evaluate(&x)),
            &self.modulus.evaluate(&x),
        );
        // mul_coeff(0) need not canonicalize the dense representation. Avoid
        // feeding an all-zero coefficient vector to Euclidean division.
        if !f.is_zero(&c) {
            self.interpolant = &self.interpolant + &self.modulus.clone().mul_coeff(&c);
        }
        self.modulus =
            &self.modulus * &(self.modulus.monomial(f.one(), 1) - self.modulus.constant(x));
        self.samples.push((x, y));
        let (mut r0, mut r1) = (self.modulus.clone(), self.interpolant.clone());
        let (mut q0, mut q1) = (self.modulus.zero(), self.modulus.one());
        // The bounded race targets polynomial-like rows without changing probes.
        while !r1.is_zero() && q1.degree() <= RACE_MAX_DENOMINATOR_DEGREE.min(self.max_degree) {
            if r1.degree() > q1.degree() + 1
                && r1.degree() <= self.max_degree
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
    /// exponent, checked at fresh points along the row.
    fn sparse_row(
        &mut self,
        variable: usize,
        point: &[Element],
        known: Element,
        powers: [&[u16]; 2],
        denominator: Option<&Polynomial>,
        reciprocal: bool,
    ) -> Result<Fraction> {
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
        for _ in 0..n * DRAWS_PER_SAMPLE + DRAWS_PER_SAMPLE {
            let (t, y) = if seen.is_empty() {
                (point[variable], known)
            } else {
                let t = self.random_nonzero();
                if seen.contains(&t) {
                    continue;
                }
                let mut p = point.to_vec();
                p[variable] = t;
                let Some(y) = self.probe(&p)? else {
                    seen.insert(t);
                    continue;
                };
                (t, y)
            };
            seen.insert(t);
            if reciprocal && f.is_zero(&y) {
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
                let mut p = point.to_vec();
                p[variable] = t;
                denominator.replace_all(&p)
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
            let t = self.random_nonzero();
            let mut p = point.to_vec();
            p[variable] = t;
            if seen.contains(&t) || self.has_cached_probe(&p) {
                continue;
            }
            seen.insert(t);
            let Some(y) = self.probe(&p)? else {
                continue;
            };
            if reciprocal && f.is_zero(&y) {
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
