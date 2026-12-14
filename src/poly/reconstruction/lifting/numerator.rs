//! Probe-free change of basis for a dense univariate numerator N. Once
//! the denominator has been removed, the ordinary CRT represents N itself.
//! Try Taylor and Newton expansions with small integer centers. Only the
//! prediction changes basis. The CRT and oracle stay in x.
//!
//! A large coefficient in powers of x can be an artifact of expansion.
//! For example, `17 + (x-3)^40 (x-5)^40` has a large constant term.
//! At 3 its value is 17. Subtracting 17 and dividing by x-3 repeatedly
//! leaves `(x-5)^40`, which is easy to lift at 5. Using one center at
//! every step gives the ordinary Taylor expansion.
//!
//! Rank the integers from -6 to 6 and a possible small integer mean of
//! the roots by the height of the lifted value. Keep the single-center
//! prediction unless switching centers leaves fewer unknowns. A short
//! lift is a hypothesis, checked on fresh points or verification primes.
use super::functions::GUESS_MARGIN_BITS;
use super::*;
use crate::{
    domains::{
        Field, Ring, RingOps,
        finite_field::{FiniteFieldCore, ToFiniteField},
        integer::{Integer, IntegerRing, Z},
        rational::{Q, Rational, RationalField},
    },
    poly::univariate::UnivariatePolynomial,
};

/// A Newton expansion of N(x)/x^power. Each (c, a) represents the step
/// P(x) = a + (x-c) Q(x). The unknown interval starts after the low steps.
pub(super) struct Expansion {
    power: u16,
    variable: Arc<PolyVariable>,
    steps: Vec<(i64, Rational)>,
    low: usize,
    pub(super) unknowns: u16,
}

/// A common denominator of stable coefficients also clears every integral
/// linear combination of them. Stop before unrelated denominators give a
/// disproportionately large product.
fn common_denominator(frozen: &[Option<Rational>], modulus: &Integer) -> Integer {
    let mut scale = Integer::one();
    for q in frozen.iter().flatten() {
        if !q.denominator_ref().is_one() && *q.denominator_ref() != scale {
            scale = scale.lcm(q.denominator_ref());
            if scale >= *modulus {
                return Integer::one();
            }
        }
    }
    scale
}

/// If b clears the unknown coefficient, b*r mod M is its integer
/// numerator. The usual margin and independent checks still apply.
fn scaled(r: &Integer, b: &Integer, modulus: &Integer, bound: &Integer) -> Option<Rational> {
    let n = (r * b).symmetric_mod(modulus);
    (n.abs() < *bound).then(|| Rational::from((n, b.clone())))
}

/// Reuse a possible scalar denominator without changing CRT coordinates.
pub(super) fn reuse_denominator(
    residues: &[Integer],
    frozen: &mut [Option<Rational>],
    guesses: &mut [Option<Rational>],
    modulus: &Integer,
    bound: &Integer,
) {
    let scale = common_denominator(frozen, modulus);
    if scale.is_one() {
        return;
    }
    for ((r, known), guess) in residues.iter().zip(frozen).zip(guesses) {
        if known.is_none()
            && let Some(q) = scaled(r, &scale, modulus, bound)
        {
            *known = Some(q.clone());
            *guess = Some(q);
        }
    }
}

/// Limit the number of candidate remainders tested at each Newton step.
const MAX_CENTERS: usize = 4;

#[derive(Clone)]
struct Coefficients<'a> {
    modulus: &'a Integer,
    bound: Integer,
    scale: Integer,
}

impl Coefficients<'_> {
    fn guess(&self, value: &Integer) -> Option<(Integer, Rational)> {
        if let Some(q) = scaled(value, &self.scale, self.modulus, &self.bound) {
            return Some((q.numerator_ref().abs() * q.denominator_ref(), q));
        }
        let residue = value % self.modulus;
        let q = Rational::maximal_quotient_reconstruction(&residue, self.modulus, None).ok()?;
        let height = q.numerator_ref().abs() * q.denominator_ref();
        (height < self.bound).then_some((height, q))
    }

    fn learn(&mut self, q: &Rational) {
        if !q.denominator_ref().is_one() && self.scale < *self.modulus {
            self.scale = self.scale.lcm(q.denominator_ref());
        }
    }
}

impl Expansion {
    /// The shift cancelling the next-to-leading coefficient of N is
    /// `-a[n-1]/(n a[n])`. For a power of a linear factor it is the root.
    /// Try its small integer representatives alongside the fixed centers.
    fn root_mean(numerator: &Polynomial, degree: usize) -> Option<i64> {
        let f = numerator.ring();
        let lc = f.mul(&f.to_element(degree as u64), &numerator.lcoeff());
        let mean = f.div(&f.neg(&numerator.coefficients[degree - 1]), &lc);
        let value = f.from_element(&mean);
        if value <= 64 {
            Some(value as i64)
        } else if f.get_prime() - value <= 64 {
            Some(-((f.get_prime() - value) as i64))
        } else {
            None
        }
    }

    /// Test small integer centers on the existing CRT. A center can even
    /// be a pole of the original function, since the denominator is gone.
    pub(super) fn predict(
        numerator: &Polynomial,
        residues: &[Integer],
        frozen: &[Option<Rational>],
        modulus: &Integer,
        budget: usize,
    ) -> Option<Self> {
        // Factor out the monomial x^power implicit in the support. Bound
        // the quadratic work and leave sparse inputs to support reuse.
        let degree = numerator.nterms().checked_sub(1)?;
        if !(16..=512).contains(&degree) || budget == 0 {
            return None;
        }
        let power = numerator.exponents(0)[0];
        if numerator.degree(0) - power != degree as u16 {
            return None;
        }
        let variable = Arc::new(numerator.variables()[0].clone());
        let poly = UnivariatePolynomial::from_coefficients(&Z, residues.to_vec(), variable);
        let lift = Coefficients {
            modulus,
            bound: modulus >> GUESS_MARGIN_BITS,
            scale: common_denominator(frozen, modulus),
        };
        let mean = Self::root_mean(numerator, degree);
        let mut choices: Vec<_> = mean
            .into_iter()
            .chain((-6..=6).filter(|&c| Some(c) != mean))
            .filter_map(|c| {
                let value = poly.evaluate(&Integer::from(c));
                lift.guess(&value).map(|(height, _)| (height, c, value))
            })
            .collect();
        choices.sort_by(|a, b| a.0.cmp(&b.0));
        choices.truncate(MAX_CENTERS);
        let center = choices.first()?.1;
        if center == 0 && choices.len() == 1 {
            return None;
        }

        let shifted = poly.shift_var(&Integer::from(center));
        let mut single = lift.clone();
        let mut steps = Vec::with_capacity(degree + 1);
        for c in &shifted.coefficients {
            let Some((_, q)) = single.guess(c) else { break };
            single.learn(&q);
            steps.push((center, q));
        }
        let low = steps.len();
        let mut best = Self::finish(
            power,
            center,
            steps,
            &shifted.coefficients[low..],
            poly.variable.clone(),
            &single,
        );
        if choices.len() > 1 && best.unknowns != 0 {
            let mixed = Self::newton(power, poly, choices, lift);
            if mixed.unknowns < best.unknowns {
                best = mixed;
            }
        }
        ((best.unknowns as usize) < budget).then_some(best)
    }

    /// After lifting a low prefix, read the remaining polynomial in powers
    /// of x-center from the high end. The gap costs one sample per degree.
    fn finish(
        power: u16,
        center: i64,
        mut steps: Vec<(i64, Rational)>,
        tail: &[Integer],
        variable: Arc<PolyVariable>,
        lift: &Coefficients<'_>,
    ) -> Self {
        let low = steps.len();
        steps.resize(low + tail.len(), (center, Rational::zero()));
        let mut unknowns = tail.len();
        for c in tail.iter().rev() {
            let Some((_, q)) = lift.guess(c) else { break };
            unknowns -= 1;
            steps[low + unknowns].1 = q;
        }
        Self {
            power,
            variable,
            steps,
            low,
            unknowns: unknowns as u16,
        }
    }

    /// Repeatedly divide P by x-c, choosing the smallest lift of P(c).
    /// All divisions use the integer representatives of the CRT coefficients.
    /// The guesses only enter the prediction, never the next quotient.
    fn newton(
        power: u16,
        mut poly: UnivariatePolynomial<IntegerRing>,
        choices: Vec<(Integer, i64, Integer)>,
        mut lift: Coefficients<'_>,
    ) -> Self {
        let center = choices[0].1;
        let mut values: Vec<_> = choices
            .into_iter()
            .map(|(_, c, value)| (c, value))
            .collect();
        let mut steps = Vec::with_capacity(poly.coefficients.len());
        while steps.len() < poly.coefficients.len() {
            let next = values
                .iter()
                .enumerate()
                .filter_map(|(i, (_, r))| lift.guess(r).map(|(height, q)| (height, i, q)))
                .min_by(|a, b| a.0.cmp(&b.0));
            let Some((_, i, q)) = next else { break };
            let c = values[i].0;
            lift.learn(&q);
            let tail = &mut poly.coefficients[steps.len()..];
            steps.push((c, q));
            let x = Integer::from(c);
            for j in (1..tail.len()).rev() {
                let (left, right) = tail.split_at_mut(j);
                Z.add_mul_assign(&mut left[j - 1], &right[0], &x);
            }
            // Synthetic division leaves P(c) in tail[0] and Q in tail[1..].
            // Re-evaluate only at c. All other Q(y) are divided differences
            // with exact integer division, including for negative y-c.
            for (y, value) in &mut values {
                *value = if *y == c {
                    tail[1..]
                        .iter()
                        .rev()
                        .fold(Integer::zero(), |v, a| v * &x + a)
                } else {
                    (&*value - &tail[0]) / Integer::from(*y - c)
                };
            }
        }
        poly.coefficients.drain(..steps.len());
        let shifted = poly.shift_var(&Integer::from(center));
        Self::finish(
            power,
            center,
            steps,
            &shifted.coefficients,
            poly.variable,
            &lift,
        )
    }

    pub(super) fn expand(&self) -> MultivariatePolynomial<RationalField, u16> {
        debug_assert_eq!(self.unknowns, 0);
        let mut offset = Vec::new();
        for (c, a) in self.steps.iter().rev() {
            nest(&Q, &mut offset, &Rational::from(*c), a.clone());
        }
        UnivariatePolynomial::from_coefficients(&Q, offset, self.variable.clone())
            .to_multivariate()
            .mul_exp(&[self.power])
    }

    /// N = offset + factor * U. The low steps give the product of
    /// linear factors. U ranges over all polynomials of degree < unknowns.
    pub(super) fn modular(&self, field: &Zp64) -> Option<[Polynomial; 2]> {
        let mut offset = Vec::new();
        let mut factor = vec![field.one()];
        for (i, (c, a)) in self.steps.iter().enumerate().rev() {
            if field.is_zero(&a.denominator_ref().to_finite_field(field)) {
                return None;
            }
            let root = Integer::from(*c).to_finite_field(field);
            nest(field, &mut offset, &root, a.to_finite_field(field));
            if i < self.low {
                nest(field, &mut factor, &root, field.zero());
            }
        }
        Some([offset, factor].map(|v| {
            UnivariatePolynomial::from_coefficients(field, v, self.variable.clone())
                .to_multivariate()
                .mul_exp(&[self.power])
        }))
    }
}

/// In place, replace P by a + (x-c) P in ascending coefficient order.
fn nest<R: Ring>(ring: &R, poly: &mut Vec<R::Element>, c: &R::Element, mut a: R::Element) {
    for v in poly.iter_mut() {
        ring.sub_mul_assign(&mut a, c, v);
        std::mem::swap(&mut a, v);
    }
    if !ring.is_zero(&a) {
        poly.push(a);
    }
}
