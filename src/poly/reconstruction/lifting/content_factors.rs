//! Removal of small univariate factors from the lifting over Q.
//!
//! When the coefficients of the images do not stabilize, large coefficients
//! can come from a factor in a single variable with small coefficients, such as
//! `(x^2 + 3x + 5)`. Such factors are read off one image, confirmed by exact
//! division of the next one, and then divided out of the oracle, so that only
//! the smaller quotient is lifted.
use super::*;
use crate::domains::{
    finite_field::{FiniteFieldCore, ToFiniteField},
    integer::{Integer, IntegerRing, Z},
    rational::{Q, Rational, RationalField},
    rational_polynomial::FromNumeratorAndDenominator,
};
use crate::poly::factor::Factorize;

/// The factor search needs at least this many terms in the image (tuned
/// empirically).
const FACTOR_SEARCH_MIN_TERMS: usize = 32;
/// A content is a candidate factor only when every coefficient reconstructs
/// from one prime with `|num| * den` below this bound (tuned empirically).
pub(super) const SMALL_FACTOR_COEFFICIENT: u64 = 1 << 32;
/// Factors are removed only when the quotient keeps at most this percentage of
/// the terms (tuned empirically).
const MAX_FACTORED_TERMS_PERCENT: usize = 75;

pub(super) type IntegerPolynomial = MultivariatePolynomial<IntegerRing, u16>;

/// Primitive integer factors `[numerator, denominator]` divided out of the
/// function.
pub(super) struct Factors([IntegerPolynomial; 2]);

impl Factors {
    pub(super) fn denominator(den: IntegerPolynomial) -> Self {
        Self([den.one(), den])
    }

    pub(super) fn extend_denominator(&mut self, other: Self) {
        self.0[1] = &self.0[1] * &other.0[1];
    }

    /// Candidate factors from one prime image: for each side and variable,
    /// lift the univariate content or its individual factors when their
    /// coefficients are small. Requires at least two variables.
    pub(super) fn discover(image: &Fraction) -> Option<Self> {
        let total = image.numerator.nterms() + image.denominator.nterms();
        if image.numerator.nvars() < 2 || total < FACTOR_SEARCH_MIN_TERMS {
            return None;
        }
        let field = image.numerator.ring();
        let modulus = Integer::from(field.get_prime());
        let template = IntegerPolynomial::new(&Z, None, image.numerator.variables().clone());
        let mut factors = [template.one(), template.one()];
        for (side, polynomial) in [&image.numerator, &image.denominator]
            .into_iter()
            .enumerate()
        {
            for variable in 0..polynomial.nvars() {
                let content = polynomial.multivariate_content(variable);
                // Monomial shifts already cost very little during interpolation.
                if content.nterms() < 2 {
                    continue;
                }
                if let Some(factor) = lift_small_factor(&content, &modulus) {
                    factors[side] = &factors[side] * &factor;
                } else {
                    // A product can have large coefficients even when its
                    // individual factors lift from a single prime.
                    for (part, multiplicity) in content.factor() {
                        if part.nterms() >= 2
                            && let Some(factor) = lift_small_factor(&part, &modulus)
                        {
                            factors[side] = &factors[side] * &factor.pow(multiplicity);
                        }
                    }
                }
            }
        }
        if factors.iter().all(|factor| factor.is_one()) {
            return None;
        }
        let candidate = Self(factors);
        let reduced = candidate.reduce(image)?;
        // Pay for a changed lifting representation only for substantial support
        // compression.
        (100 * (reduced.numerator.nterms() + reduced.denominator.nterms())
            <= MAX_FACTORED_TERMS_PERCENT * total)
            .then_some(candidate)
    }

    pub(super) fn denominator_degree(&self) -> u16 {
        self.0[1].degree(0)
    }

    pub(super) fn modular_denominator(&self, field: &Zp64) -> Polynomial {
        self.0[1].map_coeff(|c| c.to_finite_field(field), field.clone())
    }

    /// The factors modulo the prime of `field`.
    pub(super) fn modular(&self, field: &Zp64) -> [Polynomial; 2] {
        self.0
            .each_ref()
            .map(|p| p.map_coeff(|c| c.to_finite_field(field), field.clone()))
    }

    /// The image divided by the factors, if they divide it exactly.
    pub(super) fn reduce(&self, image: &Fraction) -> Option<Fraction> {
        let field = image.numerator.ring();
        let [numerator, denominator] = self.modular(field);
        if numerator.is_zero()
            || denominator.is_zero()
            || (denominator.nvars() == 1 && denominator.degree(0) != self.0[1].degree(0))
        {
            return None;
        }
        let numerator = image.numerator.try_div(&numerator)?;
        let denominator = image.denominator.try_div(&denominator)?;
        // Dividing the two coprime sides cannot introduce a common factor.
        Some(Fraction::from_num_den(numerator, denominator, field, false))
    }

    /// Multiply a candidate over Q by the factors.
    pub(super) fn restore(
        &self,
        numerator: &mut MultivariatePolynomial<RationalField, u16>,
        denominator: &mut MultivariatePolynomial<RationalField, u16>,
    ) {
        *numerator = &*numerator * &self.0[0].map_coeff(|c| Rational::from(c.clone()), Q);
        *denominator = &*denominator * &self.0[1].map_coeff(|c| Rational::from(c.clone()), Q);
    }
}

/// Lift a modular factor up to a scalar and make it primitive over Z.
pub(super) fn lift_small_factor(
    factor: &Polynomial,
    modulus: &Integer,
) -> Option<IntegerPolynomial> {
    let field = factor.ring();
    let mut lifted = MultivariatePolynomial::new(&Q, None, factor.variables().clone());
    for term in factor {
        let residue = Integer::from(field.from_element(term.coefficient));
        let coefficient =
            Rational::maximal_quotient_reconstruction(&residue, modulus, None).ok()?;
        if coefficient.numerator_ref().abs() * coefficient.denominator_ref()
            >= SMALL_FACTOR_COEFFICIENT
        {
            return None;
        }
        lifted.append_monomial(coefficient, term.exponents);
    }
    let denominator = lifted.one();
    Some(RationalPolynomial::from_num_den(lifted, denominator, &Z, true).numerator)
}
