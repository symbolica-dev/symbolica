//! Probe-free change of basis for a dense univariate numerator N. Once
//! the denominator has been removed, the ordinary CRT represents N itself.
//! If N(c) is small, N(c+t) may have much shorter coefficients than N(x).
//! The shift is local to the prediction. The CRT and oracle stay in x.
use super::functions::GUESS_MARGIN_BITS;
use super::*;
use crate::{
    domains::{
        Field, Ring, RingOps,
        finite_field::{FiniteFieldCore, ToFiniteField},
        integer::{Integer, Z},
        rational::{Q, Rational, RationalField},
    },
    poly::univariate::UnivariatePolynomial,
};

pub(super) struct Taylor {
    center: i64,
    power: u16,
    known: UnivariatePolynomial<RationalField>,
    start: usize,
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

impl Taylor {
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

    /// Input residues are dense in ascending degree order. Try one
    /// quadratic-time shift only when a linear-time evaluation suggests
    /// a smaller constant term. No oracle values at these centers are needed,
    /// so a center can be a pole of the original function.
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
        let bound = modulus >> GUESS_MARGIN_BITS;
        let mut scale = common_denominator(frozen, modulus);
        let guess = |value: &Integer, scale: &Integer| {
            if let Some(q) = scaled(value, scale, modulus, &bound) {
                return Some((q.numerator_ref().abs() * q.denominator_ref(), q));
            }
            let residue = value % modulus;
            let q = Rational::maximal_quotient_reconstruction(&residue, modulus, None).ok()?;
            let height = q.numerator_ref().abs() * q.denominator_ref();
            (height < bound).then_some((height, q))
        };
        let mean = Self::root_mean(numerator, degree);
        let (_, center, constant) = mean
            .into_iter()
            .chain((-6..=6).filter(|&c| Some(c) != mean))
            .filter_map(|c| {
                guess(&poly.evaluate(&Integer::from(c)), &scale).map(|(height, q)| (height, c, q))
            })
            .min_by(|a, b| a.0.cmp(&b.0))?;
        if center == 0 {
            return None;
        }
        let shifted = poly.shift_var(&Integer::from(center));
        // Keep the low and high runs of known coefficients. One contiguous
        // middle interval can be recovered with Newton interpolation.
        let mut known = vec![Rational::zero(); degree + 1];
        scale = scale.lcm(constant.denominator_ref());
        known[0] = constant;
        let mut start = 1;
        let mut end = degree + 1;
        for c in &shifted.coefficients[1..] {
            let Some((_, q)) = guess(c, &scale) else {
                break;
            };
            if !q.denominator_ref().is_one() && scale < *modulus {
                scale = scale.lcm(q.denominator_ref());
            }
            known[start] = q;
            start += 1;
        }
        while end > start {
            let Some((_, q)) = guess(&shifted.coefficients[end - 1], &scale) else {
                break;
            };
            end -= 1;
            known[end] = q;
        }
        (end - start < budget).then(|| Self {
            center,
            power,
            known: UnivariatePolynomial::from_coefficients(&Q, known, shifted.variable),
            start,
            unknowns: (end - start) as u16,
        })
    }

    pub(super) fn expand(&self) -> MultivariatePolynomial<RationalField, u16> {
        debug_assert_eq!(self.unknowns, 0);
        self.known
            .shift_var(&Rational::from(-self.center))
            .to_multivariate()
            .mul_exp(&[self.power])
    }

    /// N(x) = offset(x) + x^power (x-c)^start U(x), deg U < unknowns.
    pub(super) fn modular(&self, field: &Zp64) -> Option<[Polynomial; 2]> {
        if self
            .known
            .coefficients
            .iter()
            .any(|c| field.is_zero(&c.denominator_ref().to_finite_field(field)))
        {
            return None;
        }
        let shift = Integer::from(-self.center).to_finite_field(field);
        let known = self
            .known
            .map_coeff(|c| c.to_finite_field(field), field.clone());
        let factor = UnivariatePolynomial::from_coefficients(
            field,
            vec![shift, field.one()],
            known.variable.clone(),
        )
        .pow(self.start);
        Some([
            known
                .shift_var(&shift)
                .to_multivariate()
                .mul_exp(&[self.power]),
            factor.to_multivariate().mul_exp(&[self.power]),
        ])
    }
}
