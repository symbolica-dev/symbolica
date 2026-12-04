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

/// The factor search needs at least this many terms in the image (tuned
/// empirically).
const FACTOR_SEARCH_MIN_TERMS: usize = 32;
/// A content is a candidate factor only when every coefficient reconstructs
/// from one prime with `|num| * den` below this bound (tuned empirically).
const SMALL_FACTOR_COEFFICIENT: u64 = 1 << 32;
/// Factors are removed only when the quotient keeps at most this percentage of
/// the terms (tuned empirically).
const MAX_FACTORED_TERMS_PERCENT: usize = 75;

type IntegerPolynomial = MultivariatePolynomial<IntegerRing, u16>;

/// Primitive integer factors `[numerator, denominator]` divided out of the
/// function.
pub(super) struct Factors([IntegerPolynomial; 2]);

impl Factors {
    /// Candidate factors from one prime image: for each side and variable, the
    /// content in that variable when it has at least two terms and small
    /// rational coefficients. Requires at least two variables.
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
                let mut lifted =
                    MultivariatePolynomial::new(&Q, None, polynomial.variables().clone());
                let mut small = true;
                for term in &content {
                    let residue = Integer::from(field.from_element(term.coefficient));
                    let Ok(coefficient) =
                        Rational::maximal_quotient_reconstruction(&residue, &modulus, None)
                    else {
                        small = false;
                        break;
                    };
                    if coefficient.numerator_ref().abs() * coefficient.denominator_ref()
                        >= SMALL_FACTOR_COEFFICIENT
                    {
                        small = false;
                        break;
                    }
                    lifted.append_monomial(coefficient, term.exponents);
                }
                if small {
                    // Any fixed nonzero scalar multiple defines an equivalent
                    // factor-removal transform; use primitive integer factors.
                    let denominator = lifted.one();
                    let factor =
                        RationalPolynomial::from_num_den(lifted, denominator, &Z, true).numerator;
                    factors[side] = &factors[side] * &factor;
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
        if numerator.is_zero() || denominator.is_zero() {
            return None;
        }
        let numerator = image.numerator.try_div(&numerator)?;
        let denominator = image.denominator.try_div(&denominator)?;
        Some(Fraction::from_num_den(numerator, denominator, field, true))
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
