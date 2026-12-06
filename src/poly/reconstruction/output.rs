//! The output types of a reconstruction: the implementations of the sealed
//! traits [`ReconstructionOutput`], and of [`OracleOutput`] and
//! [`OracleValues`] for the values of a per-point oracle (those for
//! [`Batched`] are next to it), the associated functions `reconstructor` and
//! `reconstruct` of [`RationalPolynomial`], [`FactorizedRationalPolynomial`]
//! and [`MultivariatePolynomial`], and the implementations of the sealed
//! traits `RationalRing` and `PolynomialRing`, which hold the work that
//! depends on the coefficient ring.
//!
//! The work is the same for one output and for several: a session (see
//! [`super::session`]) hands every output its own values, and each output is
//! converted on its own. Every output is first reconstructed as a rational function with `u16`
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
use super::driver::{FieldOutput, MAX_DEGREE_BOUND, degree_ceiling, field_round};
use super::hints::{HintedFraction, OutputHints};
use super::progress::{Report, Reporter};
use super::session::{Outcome, Session, check_hinted_outputs};
use super::*;
use crate::{
    domains::{
        Field,
        integer::{IntegerRing, Z},
        rational::{Q, Rational, RationalField},
    },
    poly::LexOrder,
};

/// The hidden method of [`OracleOutput`] for a value at one point: the oracle
/// is evaluated one point at a time, on this thread or on the threads of
/// `Reconstructor::cores`.
macro_rules! per_point_output {
    () => {
        fn reconstruct<T, F>(
            reconstructor: &mut Reconstructor<T>,
            black_box: F,
            _: sealed::Token,
        ) -> std::result::Result<T, ReconstructionError<Self::Error>>
        where
            T: ReconstructionOutput,
            F: FnMut(&Zp64, &[Element]) -> Self + Clone + Send,
            Self::Error: Send,
        {
            reconstructor.reconstruct_points(black_box)
        }
    };
}

/// The hidden method of [`OracleValues`] for the values at one point: the
/// oracle is evaluated one point at a time, on this thread or on the threads
/// of `Reconstructor::cores`.
macro_rules! per_point_values {
    () => {
        fn reconstruct_multiple<T, F>(
            reconstructor: &mut Reconstructor<T>,
            black_box: F,
            _: sealed::Token,
        ) -> std::result::Result<
            Vec<std::result::Result<T, ReconstructionError>>,
            ReconstructionError<Self::Error>,
        >
        where
            T: ReconstructionOutput,
            F: FnMut(&Zp64, &[Element]) -> Self + Clone + Send,
            Self::Error: Send,
        {
            reconstructor.reconstruct_multiple_points(black_box)
        }
    };
}

impl sealed::Sealed for Option<Element> {}

impl OracleOutput for Option<Element> {
    type Error = Infallible;
    per_point_output!();
}

impl sealed::PointOutput for Option<Element> {
    fn into_result(self) -> std::result::Result<OracleValue<Element>, Infallible> {
        Ok(self.map_or(OracleValue::Unusable, OracleValue::Value))
    }
}

impl<E> sealed::Sealed for std::result::Result<Option<Element>, E> {}

impl<E> OracleOutput for std::result::Result<Option<Element>, E> {
    type Error = E;
    per_point_output!();
}

impl<E> sealed::PointOutput for std::result::Result<Option<Element>, E> {
    fn into_result(self) -> std::result::Result<OracleValue<Element>, E> {
        self.map(|value| value.map_or(OracleValue::Unusable, OracleValue::Value))
    }
}

impl sealed::Sealed for OracleValue<Element> {}

impl OracleOutput for OracleValue<Element> {
    type Error = Infallible;
    per_point_output!();
}

impl sealed::PointOutput for OracleValue<Element> {
    fn into_result(self) -> std::result::Result<OracleValue<Element>, Infallible> {
        Ok(self)
    }
}

impl<E> sealed::Sealed for std::result::Result<OracleValue<Element>, E> {}

impl<E> OracleOutput for std::result::Result<OracleValue<Element>, E> {
    type Error = E;
    per_point_output!();
}

impl<E> sealed::PointOutput for std::result::Result<OracleValue<Element>, E> {
    fn into_result(self) -> Self {
        self
    }
}

impl sealed::Sealed for ValueVector {}

impl OracleValues for ValueVector {
    type Error = Infallible;
    per_point_values!();
}

impl sealed::PointValues for ValueVector {
    fn into_values(self) -> std::result::Result<OracleValue<ValueVector>, Infallible> {
        Ok(OracleValue::Value(self))
    }
}

impl<E> sealed::Sealed for std::result::Result<ValueVector, E> {}

impl<E> OracleValues for std::result::Result<ValueVector, E> {
    type Error = E;
    per_point_values!();
}

impl<E> sealed::PointValues for std::result::Result<ValueVector, E> {
    fn into_values(self) -> std::result::Result<OracleValue<ValueVector>, E> {
        self.map(OracleValue::Value)
    }
}

impl sealed::Sealed for Option<ValueVector> {}

impl OracleValues for Option<ValueVector> {
    type Error = Infallible;
    per_point_values!();
}

impl sealed::PointValues for Option<ValueVector> {
    fn into_values(self) -> std::result::Result<OracleValue<ValueVector>, Infallible> {
        Ok(self.map_or(OracleValue::Unusable, OracleValue::Value))
    }
}

impl<E> sealed::Sealed for std::result::Result<Option<ValueVector>, E> {}

impl<E> OracleValues for std::result::Result<Option<ValueVector>, E> {
    type Error = E;
    per_point_values!();
}

impl<E> sealed::PointValues for std::result::Result<Option<ValueVector>, E> {
    fn into_values(self) -> std::result::Result<OracleValue<ValueVector>, E> {
        self.map(|values| values.map_or(OracleValue::Unusable, OracleValue::Value))
    }
}

impl sealed::Sealed for OracleValue<ValueVector> {}

impl OracleValues for OracleValue<ValueVector> {
    type Error = Infallible;
    per_point_values!();
}

impl sealed::PointValues for OracleValue<ValueVector> {
    fn into_values(self) -> std::result::Result<OracleValue<ValueVector>, Infallible> {
        Ok(self)
    }
}

impl<E> sealed::Sealed for std::result::Result<OracleValue<ValueVector>, E> {}

impl<E> OracleValues for std::result::Result<OracleValue<ValueVector>, E> {
    type Error = E;
    per_point_values!();
}

impl<E> sealed::PointValues for std::result::Result<OracleValue<ValueVector>, E> {
    fn into_values(self) -> Self {
        self
    }
}

impl<R: Ring, E: PositiveExponent> RationalPolynomial<R, E> {
    /// Create a [`Reconstructor`] of a rational function in `variables` with
    /// the default settings: over the prime field `ring` (a [`Zp64`]), or over
    /// Q with `ring` = [`Z`](const@crate::domains::integer::Z).
    ///
    /// This is [`Reconstructor::new`], with the kind of output named here so
    /// that only the exponent type is left, as in
    /// `RationalPolynomial::<_, u16>::reconstructor(&Z, symbol!("x", "y"))`.
    pub fn reconstructor(ring: &R, variables: impl IntoVariableMap) -> Reconstructor<Self>
    where
        Self: ReconstructionOutput<Ring = R>,
    {
        Reconstructor::new(ring, variables)
    }

    /// Reconstruct a rational function from its values with the default
    /// settings: over the prime field `ring` (a [`Zp64`]), or over Q with
    /// `ring` = [`Z`](const@crate::domains::integer::Z).
    ///
    /// This is `Reconstructor::new(ring, variables).reconstruct(oracle)`; see
    /// [`Reconstructor::reconstruct`] for the oracle and the errors, and the
    /// [module documentation](crate::poly::reconstruction) for examples. Use a
    /// [`Reconstructor`] to change the settings or to read the statistics. The
    /// exponent type `E` is usually given by a type annotation.
    ///
    /// # Errors
    ///
    /// Those of [`Reconstructor::reconstruct`], with the default settings.
    ///
    /// # Panics
    ///
    /// As [`Reconstructor::reconstruct`]: when the oracle panics.
    pub fn reconstruct<F, O>(
        ring: &R,
        variables: impl IntoVariableMap,
        oracle: F,
    ) -> std::result::Result<Self, ReconstructionError<O::Error>>
    where
        Self: ReconstructionOutput<Ring = R>,
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O + Clone + Send,
        O: OracleOutput,
        O::Error: Send,
    {
        Reconstructor::new(ring, variables).reconstruct(oracle)
    }
}

impl<R: Ring, E: PositiveExponent> FactorizedRationalPolynomial<R, E> {
    /// Create a [`Reconstructor`] of a rational function with a factored
    /// denominator in `variables` with the default settings: over the prime
    /// field `ring` (a [`Zp64`]), or over Q with
    /// `ring` = [`Z`](const@crate::domains::integer::Z).
    ///
    /// This is [`Reconstructor::new`], with the kind of output named here so
    /// that only the exponent type is left, as in
    /// `FactorizedRationalPolynomial::<_, u16>::reconstructor(&Z, symbol!("x", "y"))`.
    pub fn reconstructor(ring: &R, variables: impl IntoVariableMap) -> Reconstructor<Self>
    where
        Self: ReconstructionOutput<Ring = R>,
    {
        Reconstructor::new(ring, variables)
    }

    /// Reconstruct a rational function from its values with the default
    /// settings, and factor its denominator: over the prime field `ring` (a
    /// [`Zp64`]), or over Q with `ring` = [`Z`](const@crate::domains::integer::Z).
    ///
    /// The result is the function of [`RationalPolynomial::reconstruct`] with
    /// its denominator factored. This is
    /// `Reconstructor::new(ring, variables).reconstruct(oracle)`; see
    /// [`Reconstructor::reconstruct`] for the oracle and the errors. Use a
    /// [`Reconstructor`] to change the settings or to read the statistics. The
    /// exponent type `E` is usually given by a type annotation.
    ///
    /// # Errors
    ///
    /// Those of [`Reconstructor::reconstruct`], with the default settings.
    ///
    /// # Panics
    ///
    /// As [`Reconstructor::reconstruct`]: when the oracle panics.
    pub fn reconstruct<F, O>(
        ring: &R,
        variables: impl IntoVariableMap,
        oracle: F,
    ) -> std::result::Result<Self, ReconstructionError<O::Error>>
    where
        Self: ReconstructionOutput<Ring = R>,
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O + Clone + Send,
        O: OracleOutput,
        O::Error: Send,
    {
        Reconstructor::new(ring, variables).reconstruct(oracle)
    }
}

impl<R: Ring, E: PositiveExponent> MultivariatePolynomial<R, E, LexOrder> {
    /// Create a [`Reconstructor`] of a polynomial in `variables` with the
    /// default settings: over the prime field `ring` (a [`Zp64`]), or over Q
    /// with `ring` = [`Q`](const@crate::domains::rational::Q).
    ///
    /// This is [`Reconstructor::new`], with the kind of output named here so
    /// that only the exponent type is left, as in
    /// `MultivariatePolynomial::<_, u16>::reconstructor(&Q, symbol!("x", "y"))`.
    pub fn reconstructor(ring: &R, variables: impl IntoVariableMap) -> Reconstructor<Self>
    where
        Self: ReconstructionOutput<Ring = R>,
    {
        Reconstructor::new(ring, variables)
    }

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
    /// `Reconstructor::new(ring, variables).reconstruct(oracle)`; see
    /// [`Reconstructor::reconstruct`] for the oracle and the errors. Use a
    /// [`Reconstructor`] to change the settings or to read the statistics. The
    /// exponent type `E` is usually given by a type annotation.
    ///
    /// # Errors
    ///
    /// Those of [`Reconstructor::reconstruct`], with the default settings.
    ///
    /// # Panics
    ///
    /// As [`Reconstructor::reconstruct`]: when the oracle panics.
    pub fn reconstruct<F, O>(
        ring: &R,
        variables: impl IntoVariableMap,
        oracle: F,
    ) -> std::result::Result<Self, ReconstructionError<O::Error>>
    where
        Self: ReconstructionOutput<Ring = R>,
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O + Clone + Send,
        O: OracleOutput,
        O::Error: Send,
    {
        Reconstructor::new(ring, variables).reconstruct(oracle)
    }
}

// One implementation of `ReconstructionOutput` per kind of output, generic in
// the ring, so that the ring argument determines the output's ring (see
// `sealed::RationalRing`). The ring-specific work follows below.

impl<R: sealed::RationalRing, E: PositiveExponent> sealed::Sealed for RationalPolynomial<R, E> {}

impl<R: sealed::RationalRing, E: PositiveExponent> ReconstructionOutput
    for RationalPolynomial<R, E>
{
    type Ring = R;

    fn reconstruct_session(
        ring: &R,
        session: Session<'_, Self>,
        token: sealed::Token,
    ) -> Outcome<Self> {
        R::reconstruct_rational(ring, session, token)
    }
}

impl<R: sealed::RationalRing, E: PositiveExponent> sealed::Sealed
    for FactorizedRationalPolynomial<R, E>
{
}

impl<R: sealed::RationalRing, E: PositiveExponent> ReconstructionOutput
    for FactorizedRationalPolynomial<R, E>
{
    type Ring = R;

    fn reconstruct_session(
        ring: &R,
        session: Session<'_, Self>,
        token: sealed::Token,
    ) -> Outcome<Self> {
        R::reconstruct_factorized(ring, session, token)
    }
}

impl<R: sealed::PolynomialRing, E: PositiveExponent> sealed::Sealed
    for MultivariatePolynomial<R, E>
{
}

impl<R: sealed::PolynomialRing, E: PositiveExponent> ReconstructionOutput
    for MultivariatePolynomial<R, E>
{
    type Ring = R;

    fn reconstruct_session(
        ring: &R,
        session: Session<'_, Self>,
        token: sealed::Token,
    ) -> Outcome<Self> {
        R::reconstruct_polynomial(ring, session, token)
    }
}

impl sealed::RationalRing for Zp64 {
    fn reconstruct_rational<E: PositiveExponent>(
        field: &Zp64,
        session: Session<'_, RationalPolynomial<Zp64, E>>,
        _: sealed::Token,
    ) -> Outcome<RationalPolynomial<Zp64, E>> {
        rational_in_field::<E, _>(field, session, false, |r| {
            fraction_with_exponents(r.into_fraction())
        })
    }

    fn reconstruct_factorized<E: PositiveExponent>(
        field: &Zp64,
        session: Session<'_, FactorizedRationalPolynomial<Zp64, E>>,
        _: sealed::Token,
    ) -> Outcome<FactorizedRationalPolynomial<Zp64, E>> {
        rational_in_field::<E, _>(field, session, false, |r| {
            factorized_with_exponents(r.into_factorized(field))
        })
    }
}

impl sealed::RationalRing for IntegerRing {
    fn reconstruct_rational<E: PositiveExponent>(
        _: &IntegerRing,
        session: Session<'_, RationalPolynomial<IntegerRing, E>>,
        _: sealed::Token,
    ) -> Outcome<RationalPolynomial<IntegerRing, E>> {
        rational_over_q::<E, _>(session, false, |r| {
            fraction_with_exponents(r.into_fraction())
        })
    }

    fn reconstruct_factorized<E: PositiveExponent>(
        _: &IntegerRing,
        session: Session<'_, FactorizedRationalPolynomial<IntegerRing, E>>,
        _: sealed::Token,
    ) -> Outcome<FactorizedRationalPolynomial<IntegerRing, E>> {
        rational_over_q::<E, _>(session, false, |r| {
            factorized_with_exponents(r.into_factorized(&Z))
        })
    }
}

impl sealed::PolynomialRing for Zp64 {
    fn reconstruct_polynomial<E: PositiveExponent>(
        field: &Zp64,
        session: Session<'_, MultivariatePolynomial<Zp64, E>>,
        _: sealed::Token,
    ) -> Outcome<MultivariatePolynomial<Zp64, E>> {
        rational_in_field::<E, _>(field, session, true, |r| {
            // A polynomial output takes no hints, so the fraction is as
            // reconstructed.
            let r = r.into_fraction();
            if !r.denominator.is_constant() {
                return Err(Error::NotAPolynomial);
            }
            // The denominator is monic, so it is one.
            with_exponents(r.numerator)
        })
    }
}

impl sealed::PolynomialRing for RationalField {
    fn reconstruct_polynomial<E: PositiveExponent>(
        _: &RationalField,
        session: Session<'_, MultivariatePolynomial<RationalField, E>>,
        _: sealed::Token,
    ) -> Outcome<MultivariatePolynomial<RationalField, E>> {
        rational_over_q::<E, _>(session, true, |r| {
            let r = r.into_fraction();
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

/// The settings with which every output of `session` is reconstructed, for an
/// output type with exponents `E` that is `polynomial` or not, over `field`
/// or over Q when it is `None`, and the hints of each output, normalized by
/// `normalize` (see [`OutputHints`]).
///
/// The settings are the same for all outputs, so that outputs with different
/// hints sample the same points: `hinted` is set when any output has hints,
/// and each degree bound is raised to the largest of its raised values over
/// the outputs (see [`OutputHints::raise_bounds`]). With one output, these
/// are its own settings. The hints of an output that the session does not
/// have are an error, here when the number of outputs is known in advance,
/// otherwise once the oracle has told it (see `MultipleOracle`).
fn prepare<R: Ring, E: PositiveExponent, T>(
    session: &Session<'_, T>,
    polynomial: bool,
    field: Option<&Zp64>,
    normalize: impl Fn(&Settings) -> Result<OutputHints<R>>,
) -> Result<(Settings, OutputHints<R>)> {
    let Session {
        variables,
        settings,
        values,
        ..
    } = session;
    let variables = variables.len();
    let mut settings = settings.for_output(polynomial, exponent_cap::<E>(), field, variables)?;
    if let Some(outputs) = values.outputs() {
        check_hinted_outputs(settings.last_hinted_output(), outputs)?;
    }
    let hints = normalize(&settings)?;
    // The kernel sees the hints only through `OutputHints`.
    settings.denominator_hints = Vec::new();
    settings.output_denominator_hints = BTreeMap::new();
    hints.raise_bounds(&mut settings);
    if let Some(field) = field {
        degree_ceiling(field, variables, &settings)?;
    }
    Ok((settings, hints))
}

/// Reconstruct the outputs of `session` over the prime `field` as rational
/// functions with `u16` exponents, whose degrees fit in `E`, and convert
/// each with `finish` to the output type `T`. For a `polynomial` output,
/// `Automatic` uses `PolynomialBma` where it can run. With denominator
/// hints, each output reconstructs its function times its hints, and they
/// are divided out again (see `hints.rs`).
fn rational_in_field<E: PositiveExponent, T>(
    field: &Zp64,
    session: Session<'_, T>,
    polynomial: bool,
    finish: impl Fn(HintedFraction<Zp64>) -> Result<T>,
) -> Outcome<T> {
    let prepared = prepare::<_, E, _>(&session, polynomial, Some(field), |settings| {
        OutputHints::in_field(field, &session.variables, settings)
    });
    let (settings, hints) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => return Outcome::failed(error),
    };
    let Session {
        variables,
        values,
        progress,
        ..
    } = session;
    let convert = |index, g| {
        hints
            .of(index)
            .restore(g, settings.deadline)
            .and_then(&finish)
    };
    let mut reporter =
        progress.map(|callback| Reporter::new(callback, &convert, settings.replay.clone()));
    let new_output = |index| {
        let hints = hints.of(index);
        FieldOutput::new(settings.for_hints(!hints.is_empty()), hints.clone())
    };
    let mut outputs = vec![new_output(0)];
    let session = field_round(
        field,
        &variables,
        &mut outputs,
        values,
        &new_output,
        reporter.as_mut().map(|r| r as &mut dyn Report<Fraction>),
    );
    Outcome::collect(
        session,
        outputs.into_iter().map(FieldOutput::into_parts),
        values.outputs(),
        0,
    )
    .map_indexed(|index, g| converted(&mut reporter, index, g, &convert))
}

/// The result of output `index`, `g`, converted by `convert`, or the result
/// that `reporter` converted when it reported the output.
fn converted<R, T>(
    reporter: &mut Option<Reporter<'_, T, impl Fn(usize, R) -> Result<T>>>,
    index: usize,
    g: R,
    convert: impl Fn(usize, R) -> Result<T>,
) -> Result<T> {
    match reporter.as_mut().and_then(|reporter| reporter.take(index)) {
        Some(result) => result,
        None => convert(index, g),
    }
}

/// Reconstruct the outputs of `session` over Q as rational functions with
/// `u16` exponents, whose degrees fit in `E`. For a `polynomial` output,
/// `Automatic` uses `PolynomialBma` where it can run, and an image that is not
/// a polynomial ends the lifting of that output. With denominator hints, each
/// output lifts its function times its hints, with the hints reduced modulo
/// each prime, and they are divided out over Z.
fn rational_over_q<E: PositiveExponent, T>(
    session: Session<'_, T>,
    polynomial: bool,
    finish: impl Fn(HintedFraction<IntegerRing>) -> Result<T>,
) -> Outcome<T> {
    let prepared = prepare::<_, E, _>(&session, polynomial, None, |settings| {
        OutputHints::over_z(&session.variables, settings)
    });
    let (settings, hints) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => return Outcome::failed(error),
    };
    let Session {
        variables,
        values,
        progress,
        ..
    } = session;
    let convert = |index, g| {
        hints
            .of(index)
            .restore(g, settings.deadline)
            .and_then(&finish)
    };
    let mut reporter =
        progress.map(|callback| Reporter::new(callback, &convert, settings.replay.clone()));
    lifting::reconstruct(
        variables,
        values,
        &settings,
        &hints,
        reporter
            .as_mut()
            .map(|r| r as &mut dyn Report<RationalPolynomial<IntegerRing, u16>>),
    )
    .map_indexed(|index, g| converted(&mut reporter, index, g, &convert))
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

impl sealed::Sealed for Rational {}

/// A rational number has no variables: its oracle receives an empty point,
/// or the point of [`Reconstructor::sample_point`], and the values modulo
/// primes are lifted to Q directly (see `lifting/number.rs`).
impl ReconstructionOutput for Rational {
    type Ring = RationalField;

    const NUMBER: bool = true;

    fn reconstruct_session(
        _: &RationalField,
        session: Session<'_, Self>,
        _: sealed::Token,
    ) -> Outcome<Self> {
        super::lifting::number::reconstruct(session)
    }
}

impl RationalReconstruction for Rational {
    fn reconstructor() -> Reconstructor<Self> {
        Reconstructor::new(&Q, ())
    }

    fn reconstruct<F, O>(oracle: F) -> std::result::Result<Self, ReconstructionError<O::Error>>
    where
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O + Clone + Send,
        O: OracleOutput,
        O::Error: Send,
    {
        Self::reconstructor().reconstruct(oracle)
    }
}

impl Reconstructor<Rational> {
    /// Give the black box of a number this point, reduced modulo each prime
    /// (default: none, an empty point). Unrelated to the random sample points
    /// of a function, which follow from the [`seed`](Self::seed): this point
    /// is fixed and given.
    ///
    /// The point turns a black box of a function into one of its value at
    /// the point: the oracle receives the coordinates modulo the prime, in
    /// the order given here, and returns the value of its function there, so
    /// the call reconstructs `f(point)`. Primes that divide the denominator
    /// of a coordinate are skipped without an oracle call, and do not count
    /// towards [`max_primes`](Self::max_primes).
    ///
    /// # Examples
    ///
    /// `f(1/2, 3)` for `f(x, y) = -(x^2 + y/3)`, from a black box with a
    /// state that it prepares once per prime (see [`BlackBox::with_state`]):
    ///
    /// ```
    /// use symbolica::{poly::reconstruction::BlackBox, prelude::*};
    ///
    /// let mut reconstructor = Rational::reconstructor().sample_point(&[(1, 2).into(), 3.into()]);
    /// let r = reconstructor.reconstruct(
    ///     BlackBox::with_state(|field: &Zp64| Some(field.inv(&field.to_element(3)))).points(
    ///         |third, field, p| {
    ///             let x2 = field.mul(&p[0], &p[0]);
    ///             Some(field.neg(&field.add(&x2, &field.mul(&p[1], third))))
    ///         },
    ///     ),
    /// )?;
    /// assert_eq!(r, (-5, 4));
    /// // One setup and one oracle call per prime: an image and a check.
    /// assert_eq!(reconstructor.stats().probes, 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn sample_point(mut self, point: &[Rational]) -> Self {
        self.settings.sample_point = Some(point.into());
        self
    }
}
