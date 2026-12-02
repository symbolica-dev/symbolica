//! Denominator hints: polynomials that may divide the denominator of the
//! function, each with a power, given to
//! [`Reconstructor::denominator_hint`].
//!
//! 1. Normalize: rearrange each hint to the variables of the call, reduce it
//!    modulo `p` over a prime field, factor it, drop constant factors, make
//!    every factor monic (over `Z_p`) or primitive with a positive leading
//!    coefficient (over Z), and merge equal factors with the larger power. The
//!    result is a list of distinct irreducible factors `h_i` with powers `k_i`.
//! 2. Wrap the oracle: `g(x) = f(x) * prod h_i(x)^k_i`. The oracle is called
//!    at every point; where some `h_i` vanishes the value is discarded (`None`),
//!    so `probes` counts the oracle calls exactly. Over Q the factors are
//!    reduced modulo each prime of the lifting.
//! 3. Reconstruct `g` with the settings of the call, whose degree bounds are
//!    raised by the degrees of `prod h_i^k_i` (see [`Hints::raise_bounds`]).
//!    Since `g` is a polynomial when the hints contain the whole denominator,
//!    a rational `Automatic` first probes for a sparse polynomial
//!    (`Context::hinted_polynomial_probe`), and over Q takes the smooth
//!    primes first; `PolynomialBma` accepts a rational output.
//! 4. Restore `f`: divide the numerator of `g` by each `h_i` as often as it
//!    divides, at most `k_i` times, and multiply the rest into the
//!    denominator. Since `g = N H / D` with coprime `N`, `D` and irreducible,
//!    pairwise coprime `h_i`, this gives exactly the canonical `N / D`: no gcd
//!    is needed, and no check beyond the verification of `g`, since the
//!    restoration is exact.
use super::driver::MAX_DEGREE_BOUND;
use super::*;
use crate::{
    domains::{
        EuclideanDomain, InternalOrdering, RingOps,
        factorized_rational_polynomial::FromNumeratorAndFactorizedDenominator,
        finite_field::ToFiniteField,
        integer::{IntegerRing, Z},
    },
    poly::{PositiveExponent, factor::Factorize},
    utils::resources,
};

/// A hint as given to [`Reconstructor::denominator_hint`], with exponents
/// widened to `u32` so that every exponent type is stored without loss.
pub(super) type RawHint = (MultivariatePolynomial<IntegerRing, u32>, usize);

/// `factor` with `u32` exponents.
pub(super) fn widen<E: PositiveExponent>(
    factor: MultivariatePolynomial<IntegerRing, E>,
) -> MultivariatePolynomial<IntegerRing, u32> {
    let mut widened = MultivariatePolynomial::new(&Z, None, factor.variables().clone());
    // The conversion keeps the exponents and hence the order of the terms.
    widened.exponents = factor.exponents.iter().map(|e| e.to_u32()).collect();
    widened.coefficients = factor.coefficients;
    widened
}

/// The normalized hints of one call over `R` (`Zp64`, or `IntegerRing` over
/// Q): distinct irreducible factors, monic over a prime field and primitive
/// with a positive leading coefficient over Z, with their powers.
pub(super) struct Hints<R: Ring> {
    factors: Vec<(MultivariatePolynomial<R, u16>, usize)>,
}

/// A reconstructed function `numerator / (denominator * prod h_i^m_i)`, with
/// the hint factors `h_i` that remain in the denominator and their powers
/// `m_i`. Without hints `factors` is empty and the fraction is as
/// reconstructed. The numerator is coprime with the whole denominator.
pub(super) struct HintedFraction<R: Ring> {
    numerator: MultivariatePolynomial<R, u16>,
    denominator: MultivariatePolynomial<R, u16>,
    factors: Vec<(MultivariatePolynomial<R, u16>, usize)>,
}

impl<R: Ring> From<RationalPolynomial<R, u16>> for HintedFraction<R> {
    fn from(r: RationalPolynomial<R, u16>) -> Self {
        Self {
            numerator: r.numerator,
            denominator: r.denominator,
            factors: Vec::new(),
        }
    }
}

/// An invalid hint: `InvalidSettings` naming the hint and the reason.
fn invalid(index: usize, factor: &MultivariatePolynomial<IntegerRing, u32>, why: &str) -> Error {
    Error::InvalidSettings(format!("denominator hint {factor} (index {index}) {why}"))
}

impl<R: Ring> Hints<R> {
    /// Normalize `raw` for a call in `variables` over `ring`: `reduce` maps a
    /// hint to `ring` and `associate` normalizes an irreducible factor.
    fn normalize(
        variables: &Arc<Vec<PolyVariable>>,
        raw: &[RawHint],
        reduce: impl Fn(&MultivariatePolynomial<IntegerRing, u16>) -> MultivariatePolynomial<R, u16>,
        associate: impl Fn(MultivariatePolynomial<R, u16>) -> MultivariatePolynomial<R, u16>,
        constant_reason: &str,
    ) -> Result<Self>
    where
        MultivariatePolynomial<R, u16>: Factorize,
    {
        let mut factors: Vec<(MultivariatePolynomial<R, u16>, usize)> = Vec::new();
        for (index, (factor, power)) in raw.iter().enumerate() {
            resources::checkpoint()?;
            let invalid = |why: &str| invalid(index, factor, why);
            if *power == 0 {
                return Err(invalid("has power 0"));
            }
            let arranged = factor
                .rearrange_with_growth(variables)
                .map_err(|_| invalid("depends on a variable that the call does not have"))?;
            if arranged.is_zero() {
                return Err(invalid("is zero"));
            }
            if arranged.is_constant() {
                return Err(invalid("is constant"));
            }
            // The degree of factor^power, which also bounds that of its factors.
            if (0..arranged.nvars()).any(|v| {
                u64::from(arranged.degree(v)).saturating_mul(*power as u64)
                    > u64::from(MAX_DEGREE_BOUND)
            }) {
                return Err(invalid(&format!(
                    "to the power {power} has a degree above {MAX_DEGREE_BOUND}"
                )));
            }
            let mut narrow = MultivariatePolynomial::new(&Z, None, variables.clone());
            // Every exponent is at most `MAX_DEGREE_BOUND`, checked above.
            narrow.exponents = arranged.exponents.iter().map(|&e| e as u16).collect();
            narrow.coefficients = arranged.coefficients;
            let reduced = reduce(&narrow);
            if reduced.is_constant() {
                return Err(invalid(constant_reason));
            }
            for (base, multiplicity) in reduced.factor() {
                if base.is_constant() {
                    continue;
                }
                // Bounded by the degree check above.
                let power = power * multiplicity;
                let base = associate(base);
                match factors.iter_mut().find(|(other, _)| *other == base) {
                    Some((_, previous)) => *previous = (*previous).max(power),
                    None => factors.push((base, power)),
                }
            }
        }
        let hints = Self { factors };
        for (v, degree) in hints.degrees(variables.len()).0.into_iter().enumerate() {
            if degree > u64::from(MAX_DEGREE_BOUND) {
                return Err(Error::InvalidSettings(format!(
                    "the denominator hints together have degree {degree} in {}, \
                     more than {MAX_DEGREE_BOUND}",
                    variables[v]
                )));
            }
        }
        resources::checkpoint()?;
        Ok(hints)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.factors.is_empty()
    }

    /// The degree of `prod h_i^k_i` in each of the `nvars` variables, and its
    /// total degree.
    fn degrees(&self, nvars: usize) -> (Vec<u64>, u64) {
        let mut per_variable = vec![0u64; nvars];
        let mut total = 0u64;
        for (factor, power) in &self.factors {
            let power = *power as u64;
            for (v, degree) in per_variable.iter_mut().enumerate() {
                *degree = degree.saturating_add(u64::from(factor.degree(v)).saturating_mul(power));
            }
            let factor_total = factor
                .into_iter()
                .map(|m| m.exponents.iter().map(|&e| u64::from(e)).sum::<u64>())
                .max()
                .unwrap_or(0);
            total = total.saturating_add(factor_total.saturating_mul(power));
        }
        (per_variable, total)
    }

    /// Raise the degree bounds of `settings`, which describe the function
    /// `f`, to bounds for the hinted function `g = f H` with
    /// `H = prod h_i^k_i`: the numerator of `g` has at most the degrees of `f`
    /// plus those of `H`, and its denominator at most those of `f`.
    ///
    /// The scalar bounds (`initial_degree_bound`, `max_degree`, which already
    /// holds the cap of the exponent type) grow by the total degree of `H` for
    /// the Cuyt–Lee methods, whose bound limits the total degree, and by the
    /// largest degree of `H` in one variable otherwise (`Automatic` selects
    /// pruned Cuyt–Lee only when the total degree fits its bound, and
    /// balanced Zippel otherwise). Each entry of `bma_degree_bounds` grows by
    /// the degree of `H` in its variable. Every bound stays at most
    /// [`MAX_DEGREE_BOUND`]; the caps of the field apply as without hints.
    pub(super) fn raise_bounds(&self, settings: &mut Settings) {
        use ReconstructionMethod::*;
        if self.is_empty() {
            return;
        }
        let nvars = self.factors[0].0.nvars();
        let (per_variable, total) = self.degrees(nvars);
        let shift = if matches!(settings.method, CuytLee | CuytLeePruned) {
            total
        } else {
            per_variable.iter().copied().max().unwrap_or(0)
        };
        let raise = |bound: u16, by: u64| {
            u64::from(bound)
                .saturating_add(by)
                .min(u64::from(MAX_DEGREE_BOUND)) as u16
        };
        settings.initial_degree_bound = raise(settings.initial_degree_bound, shift);
        settings.max_degree = settings.max_degree.map(|max| raise(max, shift));
        if let Some(bounds) = &mut settings.bma_degree_bounds {
            for (bound, &by) in bounds.iter_mut().zip(&per_variable) {
                *bound = raise(*bound, by);
            }
        }
    }
}

impl<R: EuclideanDomain> Hints<R> {
    /// Restore `f` from the reconstructed hinted function `g`.
    pub(super) fn restore(&self, g: RationalPolynomial<R, u16>) -> Result<HintedFraction<R>> {
        let mut numerator = g.numerator;
        let mut factors = Vec::new();
        if numerator.is_zero() {
            return Ok(HintedFraction {
                numerator,
                denominator: g.denominator,
                factors,
            });
        }
        for (factor, power) in &self.factors {
            let mut power = *power;
            while power > 0 {
                resources::checkpoint()?;
                let Some(quotient) = numerator.try_div(factor) else {
                    break;
                };
                numerator = quotient;
                power -= 1;
            }
            if power > 0 {
                factors.push((factor.clone(), power));
            }
        }
        Ok(HintedFraction {
            numerator,
            denominator: g.denominator,
            factors,
        })
    }
}

impl Hints<Zp64> {
    /// Normalize the hints of a call over the prime `field`.
    pub(super) fn in_field(
        field: &Zp64,
        variables: &Arc<Vec<PolyVariable>>,
        raw: &[RawHint],
    ) -> Result<Self> {
        Self::normalize(
            variables,
            raw,
            |p| p.map_coeff(|c| c.to_finite_field(field), field.clone()),
            |p| p.make_monic(),
            "is constant modulo the prime",
        )
    }

    /// `value * prod h_i(point)^k_i`, or `None` where some `h_i` vanishes.
    pub(super) fn scale(&self, field: &Zp64, point: &[Element], value: Element) -> Option<Element> {
        let mut scaled = value;
        for (factor, power) in &self.factors {
            let h = factor.replace_all(point);
            if field.is_zero(&h) {
                return None;
            }
            field.mul_assign(&mut scaled, &field.pow(&h, *power as u64));
        }
        Some(scaled)
    }
}

impl Hints<IntegerRing> {
    /// Normalize the hints of a call over Q.
    pub(super) fn over_z(variables: &Arc<Vec<PolyVariable>>, raw: &[RawHint]) -> Result<Self> {
        Self::normalize(
            variables,
            raw,
            |p| p.clone(),
            |p| {
                let p = p.make_primitive();
                if p.lcoeff().is_negative() { -p } else { p }
            },
            "is constant",
        )
    }

    /// The hints modulo the prime of `field`. A primitive factor is nonzero
    /// modulo every prime.
    pub(super) fn image(&self, field: &Zp64) -> Hints<Zp64> {
        Hints {
            factors: self
                .factors
                .iter()
                .map(|(factor, power)| {
                    (
                        factor.map_coeff(|c| c.to_finite_field(field), field.clone()),
                        *power,
                    )
                })
                .collect(),
        }
    }
}

impl<R: Ring> HintedFraction<R> {
    /// The function as a rational polynomial, in the canonical form of
    /// `from_num_den`: the remaining hint factors are multiplied into the
    /// denominator, whose leading coefficient stays one over a prime field and
    /// positive over Z.
    pub(super) fn into_fraction(self) -> RationalPolynomial<R, u16> {
        let mut denominator = self.denominator;
        for (factor, power) in &self.factors {
            denominator = &denominator * &factor.pow(*power);
        }
        RationalPolynomial {
            numerator: self.numerator,
            denominator,
        }
    }
}

impl<R: EuclideanDomain> HintedFraction<R>
where
    MultivariatePolynomial<R, u16>: Factorize,
    FactorizedRationalPolynomial<R, u16>: FromNumeratorAndFactorizedDenominator<R, R, u16>,
{
    /// The function with a factored denominator, as
    /// `from_num_den(numerator, [(denominator, 1)], ring, true)` constructs
    /// it. With remaining hint factors, which are irreducible and coprime with
    /// the numerator, only the rest of the denominator is factored, and the
    /// factors are put in the order of a factorization of the whole
    /// denominator.
    pub(super) fn into_factorized(self, ring: &R) -> FactorizedRationalPolynomial<R, u16> {
        if self.factors.is_empty() {
            return FactorizedRationalPolynomial::from_num_den(
                self.numerator,
                vec![(self.denominator, 1)],
                ring,
                true,
            );
        }
        let mut denominators = if self.denominator.is_constant() {
            vec![(self.denominator, 1)]
        } else {
            self.denominator.factor()
        };
        denominators.extend(self.factors);
        let mut f =
            FactorizedRationalPolynomial::from_num_den(self.numerator, denominators, ring, false);
        // `factor` sorts its factors so; they are distinct.
        f.denominators.sort_by(|a, b| a.0.internal_cmp(&b.0));
        f
    }
}
