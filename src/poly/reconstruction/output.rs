//! The output types of a reconstruction: the implementations of the sealed
//! traits [`ReconstructionOutput`] and [`OracleOutput`], and the associated
//! `reconstruct` functions of [`RationalPolynomial`],
//! [`FactorizedRationalPolynomial`] and [`MultivariatePolynomial`].
//!
//! Every output is first reconstructed as a rational function with `u16`
//! exponents, in the prime field or over Q. A factorized output then factors
//! its denominator, and a polynomial output requires a constant denominator.
//! For a polynomial output, `Automatic` uses `PolynomialBma` where it can run
//! (see `Settings::for_output` and `Context::attempt`). A rational output with
//! denominator hints reconstructs the function times the hints and divides
//! them out again (see `hints.rs`). Finally the result is
//! converted to the exponent type `E` of the caller: the degree bound of the
//! call is capped at the largest exponent of `E` (times the number of
//! variables for the total degree of Cuyt–Lee), and an exponent that still
//! does not fit fails with `DegreeLimit`.
use super::driver::{MAX_DEGREE_BOUND, degree_ceiling, reconstruct_in_field};
use super::hints::{HintedFraction, Hints};
use super::*;
use crate::{
    domains::{
        Field,
        finite_field::FiniteFieldCore,
        integer::{IntegerRing, Z},
        rational::{Q, Rational, RationalField},
    },
    poly::LexOrder,
};

impl sealed::Sealed for Option<Element> {}

impl OracleOutput for Option<Element> {
    type Error = Infallible;

    fn into_result(self, _: sealed::Token) -> std::result::Result<Option<Element>, Infallible> {
        Ok(self)
    }
}

impl<E> sealed::Sealed for std::result::Result<Option<Element>, E> {}

impl<E> OracleOutput for std::result::Result<Option<Element>, E> {
    type Error = E;

    fn into_result(self, _: sealed::Token) -> Self {
        self
    }
}

impl<R: Ring, E: PositiveExponent> RationalPolynomial<R, E> {
    /// Reconstruct a rational function from its values with the default
    /// settings: over the prime field `ring` (a [`Zp64`]), or over Q with
    /// `ring` = [`Z`](const@crate::domains::integer::Z).
    ///
    /// This is `Reconstructor::new().reconstruct(ring, variables, oracle)`; see
    /// [`Reconstructor::reconstruct`] for the oracle and the errors, and the
    /// [module documentation](crate::poly::reconstruction) for examples. Use a
    /// [`Reconstructor`] to change the settings or to read the statistics. The
    /// exponent type `E` is usually given by a type annotation.
    pub fn reconstruct<F, O>(
        ring: &R,
        variables: Arc<Vec<PolyVariable>>,
        oracle: F,
    ) -> std::result::Result<Self, ReconstructionError<O::Error>>
    where
        Self: ReconstructionOutput<Ring = R>,
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O,
        O: OracleOutput,
    {
        Reconstructor::new().reconstruct(ring, variables, oracle)
    }
}

impl<R: Ring, E: PositiveExponent> FactorizedRationalPolynomial<R, E> {
    /// Reconstruct a rational function from its values with the default
    /// settings, and factor its denominator: over the prime field `ring` (a
    /// [`Zp64`]), or over Q with `ring` = [`Z`](const@crate::domains::integer::Z).
    ///
    /// The result is the function of [`RationalPolynomial::reconstruct`] with
    /// its denominator factored. This is
    /// `Reconstructor::new().reconstruct(ring, variables, oracle)`; see
    /// [`Reconstructor::reconstruct`] for the oracle and the errors. Use a
    /// [`Reconstructor`] to change the settings or to read the statistics. The
    /// exponent type `E` is usually given by a type annotation.
    pub fn reconstruct<F, O>(
        ring: &R,
        variables: Arc<Vec<PolyVariable>>,
        oracle: F,
    ) -> std::result::Result<Self, ReconstructionError<O::Error>>
    where
        Self: ReconstructionOutput<Ring = R>,
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O,
        O: OracleOutput,
    {
        Reconstructor::new().reconstruct(ring, variables, oracle)
    }
}

impl<R: Ring, E: PositiveExponent> MultivariatePolynomial<R, E, LexOrder> {
    /// Reconstruct a polynomial from its values with the default settings:
    /// over the prime field `ring` (a [`Zp64`]), or over Q with `ring` =
    /// [`Q`](const@crate::domains::rational::Q).
    ///
    /// The polynomial is interpolated with
    /// [`PolynomialBma`](ReconstructionMethod::PolynomialBma) in turns with
    /// [`BalancedZippel`](ReconstructionMethod::BalancedZippel) where the field
    /// and the degree bound allow it, and with `BalancedZippel` otherwise,
    /// which reconstructs a rational function whose denominator must be
    /// constant (see [`ReconstructionMethod::Automatic`]). A function that is
    /// not a polynomial fails with [`ReconstructionError::NotAPolynomial`]
    /// after a few times as many probes as its reconstruction as a rational
    /// function. This is
    /// `Reconstructor::new().reconstruct(ring, variables, oracle)`; see
    /// [`Reconstructor::reconstruct`] for the oracle and the errors. Use a
    /// [`Reconstructor`] to change the settings or to read the statistics. The
    /// exponent type `E` is usually given by a type annotation.
    pub fn reconstruct<F, O>(
        ring: &R,
        variables: Arc<Vec<PolyVariable>>,
        oracle: F,
    ) -> std::result::Result<Self, ReconstructionError<O::Error>>
    where
        Self: ReconstructionOutput<Ring = R>,
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O,
        O: OracleOutput,
    {
        Reconstructor::new().reconstruct(ring, variables, oracle)
    }
}

impl<E: PositiveExponent> sealed::Sealed for RationalPolynomial<Zp64, E> {}

impl<E: PositiveExponent> ReconstructionOutput for RationalPolynomial<Zp64, E> {
    type Ring = Zp64;

    fn reconstruct_with<F, O>(
        reconstructor: &mut Reconstructor,
        field: &Zp64,
        variables: Arc<Vec<PolyVariable>>,
        oracle: F,
        _: sealed::Token,
    ) -> std::result::Result<Self, ReconstructionError<O::Error>>
    where
        F: FnMut(&Zp64, &[Element]) -> O,
        O: OracleOutput,
    {
        reconstructor.run(oracle, |black_box, settings, stats| {
            let r = rational_in_field::<E>(field, variables, black_box, settings, stats, false)?;
            fraction_with_exponents(r.into_fraction())
        })
    }
}

impl<E: PositiveExponent> sealed::Sealed for RationalPolynomial<IntegerRing, E> {}

impl<E: PositiveExponent> ReconstructionOutput for RationalPolynomial<IntegerRing, E> {
    type Ring = IntegerRing;

    fn reconstruct_with<F, O>(
        reconstructor: &mut Reconstructor,
        _: &IntegerRing,
        variables: Arc<Vec<PolyVariable>>,
        oracle: F,
        _: sealed::Token,
    ) -> std::result::Result<Self, ReconstructionError<O::Error>>
    where
        F: FnMut(&Zp64, &[Element]) -> O,
        O: OracleOutput,
    {
        reconstructor.run(oracle, |black_box, settings, stats| {
            let r = rational_over_q::<E>(variables, black_box, settings, stats, false)?;
            fraction_with_exponents(r.into_fraction())
        })
    }
}

impl<E: PositiveExponent> sealed::Sealed for FactorizedRationalPolynomial<Zp64, E> {}

impl<E: PositiveExponent> ReconstructionOutput for FactorizedRationalPolynomial<Zp64, E> {
    type Ring = Zp64;

    fn reconstruct_with<F, O>(
        reconstructor: &mut Reconstructor,
        field: &Zp64,
        variables: Arc<Vec<PolyVariable>>,
        oracle: F,
        _: sealed::Token,
    ) -> std::result::Result<Self, ReconstructionError<O::Error>>
    where
        F: FnMut(&Zp64, &[Element]) -> O,
        O: OracleOutput,
    {
        reconstructor.run(oracle, |black_box, settings, stats| {
            let r = rational_in_field::<E>(field, variables, black_box, settings, stats, false)?;
            factorized_with_exponents(r.into_factorized(field))
        })
    }
}

impl<E: PositiveExponent> sealed::Sealed for FactorizedRationalPolynomial<IntegerRing, E> {}

impl<E: PositiveExponent> ReconstructionOutput for FactorizedRationalPolynomial<IntegerRing, E> {
    type Ring = IntegerRing;

    fn reconstruct_with<F, O>(
        reconstructor: &mut Reconstructor,
        _: &IntegerRing,
        variables: Arc<Vec<PolyVariable>>,
        oracle: F,
        _: sealed::Token,
    ) -> std::result::Result<Self, ReconstructionError<O::Error>>
    where
        F: FnMut(&Zp64, &[Element]) -> O,
        O: OracleOutput,
    {
        reconstructor.run(oracle, |black_box, settings, stats| {
            let r = rational_over_q::<E>(variables, black_box, settings, stats, false)?;
            factorized_with_exponents(r.into_factorized(&Z))
        })
    }
}

impl<E: PositiveExponent> sealed::Sealed for MultivariatePolynomial<Zp64, E> {}

impl<E: PositiveExponent> ReconstructionOutput for MultivariatePolynomial<Zp64, E> {
    type Ring = Zp64;

    fn reconstruct_with<F, O>(
        reconstructor: &mut Reconstructor,
        field: &Zp64,
        variables: Arc<Vec<PolyVariable>>,
        oracle: F,
        _: sealed::Token,
    ) -> std::result::Result<Self, ReconstructionError<O::Error>>
    where
        F: FnMut(&Zp64, &[Element]) -> O,
        O: OracleOutput,
    {
        reconstructor.run(oracle, |black_box, settings, stats| {
            // A polynomial output takes no hints, so the fraction is as
            // reconstructed.
            let r = rational_in_field::<E>(field, variables, black_box, settings, stats, true)?
                .into_fraction();
            if !r.denominator.is_constant() {
                return Err(Error::NotAPolynomial);
            }
            // The denominator is monic, so it is one.
            with_exponents(r.numerator)
        })
    }
}

impl<E: PositiveExponent> sealed::Sealed for MultivariatePolynomial<RationalField, E> {}

impl<E: PositiveExponent> ReconstructionOutput for MultivariatePolynomial<RationalField, E> {
    type Ring = RationalField;

    fn reconstruct_with<F, O>(
        reconstructor: &mut Reconstructor,
        _: &RationalField,
        variables: Arc<Vec<PolyVariable>>,
        oracle: F,
        _: sealed::Token,
    ) -> std::result::Result<Self, ReconstructionError<O::Error>>
    where
        F: FnMut(&Zp64, &[Element]) -> O,
        O: OracleOutput,
    {
        reconstructor.run(oracle, |black_box, settings, stats| {
            let r =
                rational_over_q::<E>(variables, black_box, settings, stats, true)?.into_fraction();
            if !r.denominator.is_constant() {
                return Err(Error::NotAPolynomial);
            }
            let denominator = Rational::from(r.denominator.lcoeff());
            let p = r
                .numerator
                .map_coeff(|c| Q.div(&Rational::from(c), &denominator), Q);
            with_exponents(p)
        })
    }
}

/// Reconstruct over the prime `field` a rational function with `u16`
/// exponents, whose degrees fit in `E`. For a `polynomial` output, `Automatic`
/// uses `PolynomialBma` where it can run. With denominator hints, the hinted
/// function is reconstructed and the hints are divided out again (see
/// `hints.rs`).
fn rational_in_field<E: PositiveExponent>(
    field: &Zp64,
    variables: Arc<Vec<PolyVariable>>,
    black_box: &mut BlackBox<'_>,
    settings: &Settings,
    stats: &mut ReconstructionStats,
    polynomial: bool,
) -> Result<HintedFraction<Zp64>> {
    let mut settings = settings.for_output(
        polynomial,
        exponent_cap::<E>(),
        Some(field),
        variables.len(),
    )?;
    let hints = Hints::in_field(field, &variables, &settings.denominator_hints)?;
    settings.denominator_hints = Vec::new();
    hints.raise_bounds(&mut settings);
    // The field counts once it is accepted, as a prime over Q counts once it
    // is drawn.
    degree_ceiling(field, variables.len(), &settings)?;
    stats.primes = 1;
    if hints.is_empty() {
        return reconstruct_in_field(field, variables, black_box, &settings, stats).map(Into::into);
    }
    // The oracle is called first, also where a hint vanishes, so that every
    // probe is one oracle call.
    let mut hinted = |f: &Zp64, point: &[Element]| -> Result<Option<Element>> {
        Ok(black_box(f, point)?.and_then(|value| hints.scale(f, point, value)))
    };
    let g = reconstruct_in_field(field, variables, &mut hinted, &settings, stats)?;
    hints.restore(g)
}

/// Reconstruct over Q a rational function with `u16` exponents, whose degrees
/// fit in `E`. For a `polynomial` output, `Automatic` uses `PolynomialBma`
/// where it can run, and an image that is not a polynomial ends the call. With
/// denominator hints, the hinted function is lifted, with the hints reduced
/// modulo each prime, and the hints are divided out over Z.
fn rational_over_q<E: PositiveExponent>(
    variables: Arc<Vec<PolyVariable>>,
    black_box: &mut BlackBox<'_>,
    settings: &Settings,
    stats: &mut ReconstructionStats,
    polynomial: bool,
) -> Result<HintedFraction<IntegerRing>> {
    let mut settings =
        settings.for_output(polynomial, exponent_cap::<E>(), None, variables.len())?;
    let hints = Hints::over_z(&variables, &settings.denominator_hints)?;
    settings.denominator_hints = Vec::new();
    hints.raise_bounds(&mut settings);
    if hints.is_empty() {
        return over_q::reconstruct(variables, black_box, &settings, stats).map(Into::into);
    }
    // The images of the hints at the prime of the latest oracle call. The
    // lifting calls the oracle prime by prime.
    let mut images: Option<(u64, Hints<Zp64>)> = None;
    let mut hinted = |f: &Zp64, point: &[Element]| -> Result<Option<Element>> {
        let Some(value) = black_box(f, point)? else {
            return Ok(None);
        };
        let prime = f.get_prime();
        let image = match &mut images {
            Some((p, image)) if *p == prime => image,
            images => &images.insert((prime, hints.image(f))).1,
        };
        Ok(image.scale(f, point, value))
    };
    let g = over_q::reconstruct(variables, &mut hinted, &settings, stats)?;
    hints.restore(g)
}

/// The largest exponent of `E` when it is below [`MAX_DEGREE_BOUND`], the
/// largest degree bound of the reconstruction.
fn exponent_cap<E: PositiveExponent>() -> Option<u16> {
    let fits = |degree: u16| E::try_from(i32::from(degree)).is_ok();
    if fits(MAX_DEGREE_BOUND) {
        return None;
    }
    // Invariant: `fits(low)` and not `fits(high)`. Every exponent type holds one.
    let (mut low, mut high) = (1, MAX_DEGREE_BOUND);
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if fits(middle) {
            low = middle;
        } else {
            high = middle;
        }
    }
    Some(low)
}

/// `p` with exponents of type `E`, or [`Error::DegreeLimit`] when one does not
/// fit.
fn with_exponents<R: Ring, E: PositiveExponent>(
    p: MultivariatePolynomial<R, u16>,
) -> Result<MultivariatePolynomial<R, E>> {
    let exponents = p
        .exponents
        .iter()
        .map(|&e| E::try_from(i32::from(e)).map_err(|_| Error::DegreeLimit))
        .collect::<Result<Vec<_>>>()?;
    let mut converted = MultivariatePolynomial::new(p.ring(), None, p.variables().clone());
    // The conversion keeps the exponents and hence the order of the terms.
    converted.exponents = exponents;
    converted.coefficients = p.coefficients;
    Ok(converted)
}

fn fraction_with_exponents<R: Ring, E: PositiveExponent>(
    r: RationalPolynomial<R, u16>,
) -> Result<RationalPolynomial<R, E>> {
    Ok(RationalPolynomial {
        numerator: with_exponents(r.numerator)?,
        denominator: with_exponents(r.denominator)?,
    })
}

fn factorized_with_exponents<R: Ring, E: PositiveExponent>(
    f: FactorizedRationalPolynomial<R, u16>,
) -> Result<FactorizedRationalPolynomial<R, E>> {
    Ok(FactorizedRationalPolynomial {
        numerator: with_exponents(f.numerator)?,
        numer_coeff: f.numer_coeff,
        denom_coeff: f.denom_coeff,
        denominators: f
            .denominators
            .into_iter()
            .map(|(d, power)| Ok((with_exponents(d)?, power)))
            .collect::<Result<_>>()?,
    })
}
