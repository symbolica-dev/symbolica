//! Methods related to series expansion.
//!
//! # Examples
//! ```
//! use symbolica::prelude::*;
//!
//! let x = symbol!("x");
//! let a = parse!("(1-cos(x))/sin(x)");
//!
//! let out = a.series(x, 0, 4).unwrap();
//! println!("{}", out);
//! assert_eq!(out.to_atom(), parse!("1/2*x+1/24*x^3"));
//! ```
use core::panic;
use std::{
    cmp::Ordering,
    ops::{Add, Div, Mul, Neg, Sub},
    sync::Arc,
};

use crate::{
    atom::{Atom, AtomCore, AtomView, FunctionBuilder, Symbol},
    coefficient::CoefficientView,
    domains::{
        EuclideanDomain, Field, InternalOrdering, PowerError, Ring, RootRing, SelfRing,
        atom::AtomField,
        integer::{Integer, gcd_unsigned},
        rational::Rational,
    },
    printer::legacy::{PrintOptions, PrintState},
};

use super::{
    NonZeroMask, PolyVariable,
    univariate::{Dense, PadeApproximant, UnivariatePolynomial},
};

mod rational;

/// Errors that can occur during series expansion.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SeriesError {
    /// The requested relative truncation depth is not positive.
    NonPositiveRelativeDepth {
        /// The rejected truncation depth.
        depth: SeriesDepth,
    },
    /// An `if` expression has a condition that cannot be resolved for expansion.
    NonConstantIf {
        /// The conditional expression.
        expression: Atom,
    },
    /// A function argument has a pole without a suitable series expansion rule.
    FunctionArgumentPole {
        /// The function call requiring an expansion rule.
        expression: Atom,
    },
    /// A power has a non-real exponent that this expansion does not support.
    UnsupportedComplexExponent {
        /// The power expression.
        expression: Atom,
    },
    /// An exponent exceeds the supported size for series expansion.
    UnsupportedLargeExponent {
        /// The power expression.
        expression: Atom,
    },
    /// A power of the expansion variable does not have a rational exponent.
    NonRationalPower {
        /// The expression containing the unsupported power.
        expression: Atom,
    },
    /// Simplifying exponentials and logarithms produced an unsupported form.
    UnexpectedExpLogSimplification {
        /// The expression that could not be converted back to a series.
        expression: Atom,
    },
    /// Applying the function to a pole would produce an essential singularity.
    EssentialSingularity {
        /// The function being expanded.
        function: Symbol,
    },
    /// The logarithm requires a known nonzero leading coefficient.
    MissingLogCoefficient,
    /// A coefficient treated as constant still depends on the expansion variable.
    ConstantTermDependsOnExpansionVariable {
        /// The function being expanded.
        function: Symbol,
        /// The supposedly constant coefficient.
        constant: Atom,
        /// The expansion variable that still occurs in the coefficient.
        variable: PolyVariable,
    },
    /// The requested expansion variable is not an indeterminate.
    NonIndeterminateSeriesVariable {
        /// The rejected expansion variable.
        variable: PolyVariable,
    },
    /// Raising the series to zero would require representing one at infinite precision.
    ZeroPowerRequiresInfinitePrecision,
    /// A series inversion or division has a zero divisor.
    DivisionByZero,
}

impl std::error::Error for SeriesError {}

impl std::fmt::Display for SeriesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SeriesError::NonPositiveRelativeDepth { depth } => {
                write!(f, "relative series depth must be positive, got {depth:?}")
            }
            SeriesError::NonConstantIf { expression } => {
                write!(
                    f,
                    "cannot series expand non-constant if function {expression}"
                )
            }
            SeriesError::FunctionArgumentPole { expression } => write!(
                f,
                "cannot series expand {expression} since an argument has poles; define a 'series' attribute on the symbol that extracts the principal part"
            ),
            SeriesError::UnsupportedComplexExponent { expression } => {
                write!(
                    f,
                    "cannot series expand {expression} with a complex exponent"
                )
            }
            SeriesError::UnsupportedLargeExponent { expression } => {
                write!(
                    f,
                    "cannot series expand {expression} with a large exponent yet"
                )
            }
            SeriesError::NonRationalPower { expression } => {
                write!(f, "power of variable in {expression} must be rational")
            }
            SeriesError::UnexpectedExpLogSimplification { expression } => write!(
                f,
                "unexpected term {expression} in exp-log series simplification"
            ),
            SeriesError::EssentialSingularity { function } => write!(
                f,
                "cannot series expand {function} of a series with poles; this would create an essential singularity"
            ),
            SeriesError::MissingLogCoefficient => {
                f.write_str("log argument needs to have a coefficient")
            }
            SeriesError::ConstantTermDependsOnExpansionVariable {
                function,
                constant,
                variable,
            } => write!(
                f,
                "cannot compute {function} of a series whose constant term {constant} depends on {variable}"
            ),
            SeriesError::NonIndeterminateSeriesVariable { variable } => {
                write!(f, "series variable {variable} is not an indeterminate")
            }
            SeriesError::ZeroPowerRequiresInfinitePrecision => f.write_str(
                "cannot raise series to the power of zero, as this generates infinite precision 1",
            ),
            SeriesError::DivisionByZero => {
                f.write_str("cannot invert a series with no known nonzero coefficient")
            }
        }
    }
}

/// Errors from rational function expansion, checked series arithmetic,
/// rescaling and Padé reconstruction.
///
/// Shared expansion failures retain their original [`SeriesError`] so that
/// callers can propagate both kinds of errors with `?`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SeriesOperationError {
    /// An error shared with symbolic series expansion.
    Expansion(SeriesError),
    /// The variable index is outside the polynomial's variable list.
    InvalidVariableIndex(usize),
    /// The rational function depends on other polynomial variables.
    NotUnivariateIn(PolyVariable),
    /// The expansion point depends on the variable being expanded.
    VariableExpansionPoint(PolyVariable),
    /// The shift or truncation order does not fit in the series representation.
    OrderOverflow,
    /// Padé reconstruction requires an unramified series.
    RamifiedPadeReconstruction {
        /// The ramification of the input series.
        ramification: usize,
    },
    /// Arithmetic requires a common coefficient field, variable and expansion point.
    IncompatibleSeries,
    /// A change of variable requires a nonzero scale.
    ZeroScale,
    /// Rescaling the nonzero terms requires a root of the given degree.
    ScaleRootRequired(u64),
    /// The coefficient ring could not compute a required power of the scale.
    Rescale(PowerError),
}

impl From<SeriesError> for SeriesOperationError {
    fn from(error: SeriesError) -> Self {
        Self::Expansion(error)
    }
}

impl std::error::Error for SeriesOperationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Expansion(error) => Some(error),
            Self::Rescale(error) => Some(error),
            _ => None,
        }
    }
}

impl std::fmt::Display for SeriesOperationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Expansion(error) => std::fmt::Display::fmt(error, f),
            Self::InvalidVariableIndex(i) => {
                write!(f, "invalid polynomial variable index {i}")
            }
            Self::NotUnivariateIn(v) => write!(
                f,
                "rational function is not univariate in {v}, use series_with_parameters"
            ),
            Self::VariableExpansionPoint(v) => write!(f, "expansion point depends on {v}"),
            Self::OrderOverflow => f.write_str("series order is too large"),
            Self::RamifiedPadeReconstruction { ramification } => write!(
                f,
                "Padé reconstruction requires integer powers on a unit grid, got ramification {ramification}"
            ),
            Self::IncompatibleSeries => {
                f.write_str("series have different fields, variables or expansion points")
            }
            Self::ZeroScale => f.write_str("variable scale must be nonzero"),
            Self::ScaleRootRequired(degree) => write!(
                f,
                "fractional powers require a root of degree {degree} of the scale. Use rescale_with_roots"
            ),
            Self::Rescale(error) => write!(f, "cannot rescale series because {error}"),
        }
    }
}

/// The requested truncation depth of a series expansion.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SeriesDepth {
    /// Truncate at an absolute power of the expansion variable.
    Absolute(Rational),
    /// Truncate relative to the lowest order that appears in the expansion.
    Relative(Rational),
}

impl SeriesDepth {
    /// Truncate at an absolute power of the expansion variable.
    pub fn absolute<T: Into<Rational>>(depth: T) -> Self {
        Self::Absolute(depth.into())
    }

    /// Truncate relative to the lowest order that appears in the expansion.
    pub fn relative<T: Into<Rational>>(depth: T) -> Self {
        Self::Relative(depth.into())
    }

    pub(crate) fn order(&self) -> &Rational {
        match self {
            SeriesDepth::Absolute(depth) | SeriesDepth::Relative(depth) => depth,
        }
    }

    pub(crate) fn is_absolute(&self) -> bool {
        matches!(self, SeriesDepth::Absolute(_))
    }
}

impl<T: Into<Rational>> From<T> for SeriesDepth {
    fn from(depth: T) -> Self {
        Self::absolute(depth.into())
    }
}

/// A Puiseux series. The truncation order is
/// relative to the lowest degree: i.e., a series in `x` with depth `d` is viewed as
/// `a*x^n*(1+bx+.. + O(x^(d+1)))`.
///
/// # Examples
///
/// A series can be constructed from an [Atom]:
/// ```
/// use symbolica::prelude::*;
///
/// let x = symbol!("x");
/// let a = parse!("(1-cos(x))/sin(x)");
///
/// let out = a.series(x, 0, 4).unwrap();
/// println!("{}", out);
/// assert_eq!(out.to_atom(), parse!("1/2*x+1/24*x^3"));
/// ```
#[derive(Clone)]
pub struct Series<F: Ring> {
    coefficients: Vec<F::Element>,
    variable: Arc<PolyVariable>,
    expansion_point: F::Element,
    field: F,
    shift: isize, // a shift in units of the ramification that indicates the starting power of the series
    order: usize, // the order of truncation in units of the ramification
    ramification: usize, // the factor that makes the exponents integer
}

impl<F: Ring + std::fmt::Debug> std::fmt::Debug for Series<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if self.order == 0 {
            return write!(f, "[]");
        }
        let mut first = true;
        write!(f, "[ ")?;
        for c in self.coefficients.iter() {
            if first {
                first = false;
            } else {
                write!(f, ", ")?;
            }
            write!(f, "{{ {c:?} }}")?;
        }
        write!(f, " ]")
    }
}

impl<F: Ring + std::fmt::Display> std::fmt::Display for Series<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        crate::printer::AlgebraicSource::fmt_display(self, f)
    }
}

impl<F: Ring> Series<F> {
    /// Add owned series, batching coefficient additions at each power.
    ///
    /// The result uses a common ramification grid and is known up to the smallest
    /// absolute order of the inputs. Coefficients are moved into one batch per
    /// power and summed with [`Ring::sum`]. In particular, symbolic
    /// coefficients use [`Atom::sum`] instead of repeated binary merges.
    ///
    /// # Panics
    ///
    /// Panics if the iterator is empty, or if the coefficient fields, variables,
    /// or expansion points differ. An empty sum has no field or precision to inherit.
    pub fn sum<I>(series: I) -> Self
    where
        I: IntoIterator<Item = Self>,
    {
        let mut series = series.into_iter().collect::<Vec<_>>().into_iter();
        let mut sum = series
            .next()
            .expect("cannot add an empty iterator of series");
        if series.len() == 0 {
            return sum;
        }

        let mut ramification = sum.ramification;
        for s in series.as_slice() {
            assert_eq!(sum.field, s.field);
            assert_eq!(sum.variable, s.variable);
            assert_eq!(sum.expansion_point, s.expansion_point);
            if ramification % s.ramification != 0 {
                ramification = Integer::from(ramification as i64)
                    .lcm(&Integer::from(s.ramification as i64))
                    .to_i64()
                    .expect("series ramification is too large")
                    as usize;
            }
        }

        // Two already aligned series need only one binary coefficient merge.
        if series.len() == 1
            && sum.shift == series.as_slice()[0].shift
            && sum.ramification == series.as_slice()[0].ramification
        {
            return sum + series.next().unwrap();
        }

        // Use wider intermediates so refining an infinite-precision identity's
        // grid does not overflow before the finite common order is selected.
        let mut shift = i128::MAX;
        let mut end = i128::MAX;
        let mut stored_end = i128::MIN;
        for s in std::iter::once(&sum).chain(series.as_slice()) {
            let stride = (ramification / s.ramification) as i128;
            let start = s.shift as i128 * stride;
            shift = shift.min(start);
            end = end.min((s.shift as i128 + s.order as i128) * stride);
            if !s.coefficients.is_empty() {
                stored_end =
                    stored_end.max(start + (s.coefficients.len() - 1) as i128 * stride + 1);
            }
        }

        let order = usize::try_from(end - shift).expect("series order is too large");
        let len = usize::try_from(stored_end.min(end).max(shift) - shift)
            .expect("series coefficient span is too large");
        let mut coefficients = Vec::with_capacity(len);
        coefficients.resize_with(len, Vec::new);
        let first = (
            sum.shift,
            sum.ramification,
            std::mem::take(&mut sum.coefficients),
        );
        for (input_shift, input_ramification, input_coefficients) in
            std::iter::once(first).chain(series.map(|s| (s.shift, s.ramification, s.coefficients)))
        {
            let stride = ramification / input_ramification;
            let offset = usize::try_from(input_shift as i128 * stride as i128 - shift)
                .expect("series shift is too large");
            for (i, coefficient) in input_coefficients.into_iter().enumerate() {
                let index = offset + i * stride;
                if index >= len {
                    break;
                }
                coefficients[index].push(coefficient);
            }
        }

        sum.shift = isize::try_from(shift).expect("series shift is too large");
        sum.ramification = ramification;
        sum.order = order;
        sum.coefficients = coefficients.into_iter().map(|c| sum.field.sum(c)).collect();
        sum.truncate();
        sum
    }

    /// Constructs a zero series with fixed order. Instead of using this constructor,
    /// prefer to create new series from existing ones, so that the
    /// variable map and field are inherited.
    #[inline]
    pub fn new(
        field: &F,
        cap: Option<usize>,
        variable: Arc<PolyVariable>,
        expansion_point: F::Element,
        order: Rational,
    ) -> Self {
        if order.is_negative() {
            panic!("The order of the series must be positive.");
        }

        Self {
            coefficients: Vec::with_capacity(cap.unwrap_or(0)),
            expansion_point,
            field: field.clone(),
            variable,
            shift: 0,
            order: order.numerator().to_i64().unwrap() as usize,
            ramification: order.denominator().to_i64().unwrap() as usize,
        }
    }

    /// Constructs a finite-precision zero series, inheriting the field and variable from `self`.
    #[inline]
    pub fn zero(&self) -> Self {
        Self {
            coefficients: vec![],
            field: self.field.clone(),
            variable: self.variable.clone(),
            expansion_point: self.expansion_point.clone(),
            shift: 0,
            order: self.order,
            ramification: self.ramification,
        }
    }

    /// Constructs a finite-precision constant series,
    /// inheriting the field and variable from `self`.
    #[inline]
    pub fn constant(&self, coeff: F::Element) -> Self {
        if self.field.is_zero(&coeff) {
            return self.zero();
        }

        Self {
            coefficients: vec![coeff],
            field: self.field.clone(),
            variable: self.variable.clone(),
            expansion_point: self.expansion_point.clone(),
            shift: 0,
            order: self.order,
            ramification: self.ramification,
        }
    }

    /// Constructs a finite-precision series that is one, inheriting the field and variable from `self`.
    #[inline]
    pub fn one(&self) -> Self {
        Self {
            coefficients: vec![self.field.one()],
            field: self.field.clone(),
            variable: self.variable.clone(),
            expansion_point: self.expansion_point.clone(),
            shift: 0,
            order: self.order,
            ramification: self.ramification,
        }
    }

    /// Constructs a series that is one with infinite digits.
    /// Must be added or multiplied with another finite series.
    #[inline]
    fn one_inf_prec(&self) -> Self {
        Self {
            coefficients: vec![self.field.one()],
            field: self.field.clone(),
            variable: self.variable.clone(),
            expansion_point: self.expansion_point.clone(),
            shift: 0,
            order: i64::MAX as usize, // considered infinity
            ramification: 1,
        }
    }

    /// Constructs a constant series with infinite precision, for a nonzero constant that is
    /// known exactly. Must be added or multiplied with another finite series.
    #[inline]
    pub(crate) fn constant_inf_prec(&self, coeff: F::Element) -> Self {
        Self {
            coefficients: vec![coeff],
            field: self.field.clone(),
            variable: self.variable.clone(),
            expansion_point: self.expansion_point.clone(),
            shift: 0,
            order: i64::MAX as usize, // considered infinity
            ramification: 1,
        }
    }

    /// Constructs a series with a single term that is known exactly, with infinite precision.
    /// Must be added or multiplied with another finite series.
    #[inline]
    fn monomial_inf_prec(&self, coeff: F::Element, exponent: Rational) -> Self {
        let mut monomial = self.monomial(coeff, exponent);
        monomial.order = i64::MAX as usize; // considered infinity
        monomial
    }

    /// Return the powers `self, self^2, ..., self^n` of a series without a constant term.
    ///
    /// A function of `self` is known up to the absolute order of `self`, so the powers
    /// are truncated at that order and their higher terms are never computed. The
    /// powers stop early when one vanishes below that order, as all higher powers do too.
    fn truncated_powers(&self, n: usize) -> Vec<Self> {
        let max_order = self.absolute_order();
        let mut powers = Vec::with_capacity(n);
        let mut power = self.clone();
        for i in 1..=n {
            let next = (i < n && !power.is_zero()).then(|| power.mul_up_to(self, Some(&max_order)));
            powers.push(power);
            match next {
                Some(next) => power = next,
                None => break,
            }
        }
        powers
    }

    /// Constructs a series with a single term.
    #[inline]
    pub fn monomial(&self, coeff: F::Element, exponent: Rational) -> Self {
        if self.field.is_zero(&coeff) {
            return self.zero();
        }

        let n = exponent.numerator().to_i64().unwrap() as isize;
        let d = exponent.denominator().to_i64().unwrap() as usize;

        let ram = Integer::from(self.ramification as i64)
            .lcm(exponent.denominator_ref())
            .to_i64()
            .unwrap() as usize;

        Self {
            coefficients: vec![coeff],
            field: self.field.clone(),
            variable: self.variable.clone(),
            expansion_point: self.expansion_point.clone(),
            shift: n * (ram / d) as isize,
            order: self.order * (ram / self.ramification),
            ramification: ram,
        }
    }

    /// Constructs a series that is `x+a`, where `a` is a constant.
    #[inline]
    pub fn shifted_variable(&self, coeff: F::Element) -> Self {
        if self.field.is_zero(&coeff) {
            return self.monomial(self.field.one(), (1, 1).into());
        }

        self.constant(coeff) + self.monomial(self.field.one(), (1, 1).into())
    }

    /// Get the field of the series coefficients.
    #[inline]
    pub fn get_field(&self) -> &F {
        &self.field
    }

    // Map an index in the coefficient array to its power.
    #[inline]
    pub(crate) fn get_exponent(&self, index: usize) -> Rational {
        Self::get_exponent_from_shift_ram(index, self.shift, self.ramification)
    }

    /// Map an index in the coefficient array to its power, given a shift and ramification.
    fn get_exponent_from_shift_ram(index: usize, shift: isize, ram: usize) -> Rational {
        // The ordinary (unramified) case only needs one integer conversion.
        // Keep the arbitrary-precision path for sums outside the small range.
        if ram == 1
            && let Some(power) = (index as i64).checked_add(shift as i64)
        {
            return Rational::from(power);
        }
        (Rational::from(index as i64) + Rational::from(shift as i64)) / Rational::from(ram as i64)
    }

    // Map a power to an index in the coefficient array.
    #[inline]
    fn get_index(&self, p: Rational) -> usize {
        let r = p * &Rational::from(self.ramification as i64);
        debug_assert!(r.is_integer());

        let i = r.numerator().to_i64().unwrap() - self.shift as i64;
        debug_assert!(i >= 0);
        i as usize
    }

    /// Get the relative order of the series expansion.
    #[inline]
    pub fn relative_order(&self) -> Rational {
        assert!(self.order < i64::MAX as usize);
        (self.order as i64, self.ramification as i64).into()
    }

    /// Get the absolute order of the series expansion.
    #[inline]
    pub fn absolute_order(&self) -> Rational {
        assert!(self.order < i64::MAX as usize);
        (
            self.order as i64 + self.shift as i64,
            self.ramification as i64,
        )
            .into()
    }

    /// Get the expansion point.
    #[inline]
    pub fn get_expansion_point(&self) -> F::Element {
        self.expansion_point.clone()
    }

    fn change_ramification(&mut self, ram: usize) {
        let ram = Integer::from(self.ramification as i64)
            .lcm(&Integer::from(ram as i64))
            .to_i64()
            .unwrap() as usize;

        if ram == self.ramification {
            return;
        }

        let mut s = Self {
            coefficients: vec![
                self.field.zero();
                self.coefficients.len() * ram / self.ramification
            ],
            field: self.field.clone(),
            variable: self.variable.clone(),
            expansion_point: self.expansion_point.clone(),
            shift: self.shift * (ram / self.ramification) as isize,
            order: self.order * (ram / self.ramification),
            ramification: ram,
        };

        for (i, c) in std::mem::take(&mut self.coefficients)
            .into_iter()
            .enumerate()
        {
            let index = s.get_index(self.get_exponent(i));
            s.coefficients[index] = c;
        }

        *self = s;
    }

    /// Truncate the series to the desired relative order.
    /// If the new order is larger, nothing happens.
    #[inline]
    pub fn truncate_relative_order(&mut self, order: Rational) {
        if self.relative_order() < order {
            return;
        }

        if order.is_negative() {
            panic!("Cannot series expand to negative depth");
        }

        let ram = order.denominator().to_i64().unwrap() as usize;
        self.change_ramification(ram);
        let new_order = (order.numerator().to_i64().unwrap() as usize) * self.ramification / ram;

        self.coefficients.truncate(new_order);
        self.order = new_order;
        self.truncate();
    }

    /// Truncate the series to the desired absolute order.
    /// If the new order is larger, nothing happens.
    /// An empty series retains its known order since no terms need to be removed.
    #[inline]
    pub fn truncate_absolute_order(&mut self, order: Rational) {
        if self.coefficients.is_empty() || self.absolute_order() < order {
            return;
        }

        self.change_ramification(order.denominator().to_i64().unwrap() as usize);

        for i in (0..self.coefficients.len()).rev() {
            if self.get_exponent(i) >= order {
                self.coefficients.pop();
            } else {
                break;
            }
        }

        if self.coefficients.is_empty() {
            self.order = 0;
        } else {
            self.order = self.get_index(order);
        }
    }

    #[inline]
    fn joint_ramification(&self, other: &Self) -> usize {
        Integer::from(self.ramification as i64)
            .lcm(&Integer::from(other.ramification as i64))
            .to_i64()
            .unwrap() as usize
    }

    #[inline]
    /// Return whether no nonzero terms are stored. This tests the known terms,
    /// not whether the unknown remainder is identically zero.
    pub fn is_zero(&self) -> bool {
        self.coefficients.is_empty()
    }

    #[inline]
    /// Return whether the stored terms consist only of the constant one.
    /// The unknown remainder is not tested.
    pub fn is_one(&self) -> bool {
        self.coefficients.len() == 1 && self.field.is_one(&self.coefficients[0]) && self.shift == 0
    }

    /// Returns true if the series is constant.
    #[inline]
    pub fn is_constant(&self) -> bool {
        self.coefficients.len() <= 1 && self.shift == 0
    }

    #[inline]
    /// Return the coefficient of the lowest stored power, or zero when no terms
    /// are stored.
    pub fn get_trailing_coefficient(&self) -> F::Element {
        if self.coefficients.is_empty() {
            self.field.zero()
        } else {
            self.coefficients[0].clone()
        }
    }

    #[inline]
    /// Return the lowest exponent represented by the series storage, including
    /// the shift and ramification.
    pub fn get_trailing_exponent(&self) -> Rational {
        self.get_exponent(0)
    }

    #[inline]
    /// Return the common denominator used to represent fractional exponents.
    /// Adjacent coefficient slots differ in exponent by its reciprocal.
    pub fn get_ramification(&self) -> usize {
        self.ramification
    }

    // Form the signed shift at most once, even for a large symbolic point.
    pub(crate) fn display_offset(&self) -> Option<F::Element> {
        (!self.field.is_zero(&self.expansion_point)).then(|| self.field.neg(&self.expansion_point))
    }

    pub(crate) fn coefficients(&self) -> &[F::Element] {
        &self.coefficients
    }

    /// Substitute `x = p + scale*t` in a series about `p`. The result is
    /// centered at zero and retains the original variable name for `t`.
    /// Use [`Self::with_variable`] to rename it. Each coefficient of power
    /// `k` is multiplied by `scale^k` and the absolute order is preserved.
    ///
    /// The scale and coefficients must be independent of the indeterminate.
    /// The scale must be nonzero and, for a pole, invertible in the ring.
    /// Unless the scale is one, all nonzero terms must have integer powers.
    /// A fractional truncation order is fine. For fractional powers, use
    /// [`Self::rescale_with_roots`].
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// let f: RationalPolynomial<Z> = parse!("d/(d-4)").to_rational_polynomial(&Q, &Z, None);
    /// let s = f.series(0, 4, 2).unwrap().rescale(-2).unwrap()
    ///     .with_variable(symbol!("eps"));
    /// assert_eq!(s.get_expansion_point(), 0);
    /// assert_eq!(s.coefficient((-1).into()), Some((-2).into()));
    /// assert_eq!(s.coefficient(0.into()), Some(1.into()));
    /// ```
    pub fn rescale(self, scale: impl Into<F::Element>) -> Result<Self, SeriesOperationError> {
        self.rescale_impl(scale.into(), |_, _, n| {
            Err(SeriesOperationError::ScaleRootRequired(n))
        })
    }

    /// Like [`Self::rescale`], also allowing nonzero terms with fractional powers.
    ///
    /// Use a single root of the scale chosen by [`RootRing::try_root`] so that
    /// the choices for different terms are consistent. Its degree is the least
    /// common denominator of the nonzero terms' exponents.
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// let x = symbol!("x");
    /// let s = parse!("x^(1/2)").series(x, 0, 2).unwrap();
    /// let t = s.rescale_with_roots(Atom::num(4)).unwrap();
    /// assert_eq!(t.coefficient((1, 2).into()), Some(Atom::num(2)));
    /// ```
    pub fn rescale_with_roots(
        self,
        scale: impl Into<F::Element>,
    ) -> Result<Self, SeriesOperationError>
    where
        F: RootRing,
    {
        self.rescale_impl(scale.into(), |ring, a, n| {
            ring.try_root(a, n).map_err(SeriesOperationError::Rescale)
        })
    }

    fn rescale_impl(
        mut self,
        scale: F::Element,
        root: impl FnOnce(&F, &F::Element, u64) -> Result<F::Element, SeriesOperationError>,
    ) -> Result<Self, SeriesOperationError> {
        if self.field.is_zero(&scale) {
            return Err(SeriesOperationError::ZeroScale);
        }
        self.expansion_point = self.field.zero();
        if self.is_zero() || self.field.is_one(&scale) {
            return Ok(self);
        }

        // A fractional depth can refine the grid beyond the powers in use.
        let mut stride = gcd_unsigned(self.ramification as u64, self.shift.unsigned_abs() as u64);
        if stride > 1 {
            for (i, c) in self.coefficients.iter().enumerate().skip(1) {
                if !(i as u64).is_multiple_of(stride) && !self.field.is_zero(c) {
                    stride = gcd_unsigned(stride, i as u64);
                    if stride == 1 {
                        break;
                    }
                }
            }
        }
        let degree = self.ramification as u64 / stride;
        let step = if degree == 1 {
            scale
        } else {
            root(&self.field, &scale, degree)?
        };
        let first = u32::try_from(self.shift.unsigned_abs() as u64 / stride)
            .map_err(|_| SeriesOperationError::Rescale(PowerError::ExponentOverflow))?;
        let mut power = if self.shift < 0 {
            let inverse = self
                .field
                .try_inv(&step)
                .ok_or(SeriesOperationError::Rescale(PowerError::NonInvertible))?;
            self.field.pow(&inverse, first.into())
        } else {
            self.field.pow(&step, first.into())
        };
        for (i, c) in self
            .coefficients
            .iter_mut()
            .step_by(stride as usize)
            .enumerate()
        {
            if i != 0 {
                self.field.mul_assign(&mut power, &step);
            }
            if !self.field.is_zero(c) {
                self.field.mul_assign(c, &power);
            }
        }
        self.truncate();
        Ok(self)
    }

    /// Rename the indeterminate, leaving the coefficients and center unchanged.
    /// The new name should be independent of both.
    pub fn with_variable(mut self, variable: impl Into<PolyVariable>) -> Self {
        self.variable = Arc::new(variable.into());
        self
    }

    /// Get a copy of the variable/
    pub fn get_variable(&self) -> Arc<PolyVariable> {
        self.variable.clone()
    }

    /// Get a reference to the variables
    pub fn get_vars_ref(&self) -> &PolyVariable {
        self.variable.as_ref()
    }

    /// Get the leading coefficient.
    pub fn lcoeff(&self) -> F::Element {
        self.coefficients
            .last()
            .unwrap_or(&self.field.zero())
            .clone()
    }

    /// Return the highest stored exponent, or zero when the series has no
    /// known coefficients. This differs from the truncation order.
    pub fn degree(&self) -> Rational {
        if self.order == 0 {
            return 0.into();
        }

        self.get_exponent(self.coefficients.len() - 1)
    }

    /// Compute `self^pow`. `pow` must be a positive integer.
    pub fn npow(&self, mut pow: usize) -> Self {
        if pow == 0 {
            panic!("Cannot create one with infinite precision");
        }

        let mut x = self.clone();
        let mut y = self.one_inf_prec();
        while pow != 1 {
            if pow % 2 == 1 {
                y = &y * &x;
                pow -= 1;
            }

            x = &x * &x;
            pow /= 2;
        }

        x * &y
    }

    /// Multiply the exponents `exp` units of the ramification.
    pub fn mul_exp_units(mut self, exp: isize) -> Self {
        self.shift += exp;
        self
    }

    /// Multiply the series by the exact monomial `(x-p)^exponent`, which keeps the
    /// relative order and the coefficients.
    pub(crate) fn mul_monomial(mut self, exponent: &Rational) -> Self {
        let d = exponent.denominator().to_i64().unwrap() as usize;
        let n = exponent.numerator().to_i64().unwrap() as isize;

        let ramification = self.ramification;
        let len = self.coefficients.len();
        self.change_ramification(d);
        // drop the zeros that the finer grid appends after the last coefficient
        let stride = self.ramification / ramification;
        self.coefficients
            .truncate(len.saturating_sub(1) * stride + 1);

        self.shift += n * (self.ramification / d) as isize;
        self
    }

    /// Multiply every stored coefficient by `coeff`, preserving the truncation
    /// information.
    pub fn mul_coeff(mut self, coeff: &F::Element) -> Self {
        for c in &mut self.coefficients {
            if !self.field.is_zero(c) {
                self.field.mul_assign(c, coeff);
            }
        }

        self.truncate(); // zeros may have occurred

        self
    }

    /// Truncate the leading and trailing non-zeroes.
    fn truncate(&mut self) {
        if self.coefficients.is_empty() {
            return;
        }

        let d = self
            .coefficients
            .iter()
            .rev()
            .position(|c| !self.field.is_zero(c))
            .unwrap_or(self.coefficients.len());

        self.coefficients.truncate(self.coefficients.len() - d);

        if self.coefficients.is_empty() {
            self.shift += self.order as isize;
            self.order = 0;
            return;
        }

        // The last retained coefficient was already found to be nonzero above.
        let last = self.coefficients.len() - 1;
        let d = self
            .coefficients
            .iter()
            .take(last)
            .position(|c| !self.field.is_zero(c))
            .unwrap_or(last);

        self.shift += d as isize;
        self.order -= d;
        self.coefficients.drain(0..d);
    }

    /// Remove the constant term, if it is first and it exists.
    fn remove_constant(mut self) -> Self {
        if self.order > 0 && self.shift == 0 {
            self.coefficients[0] = self.field.zero();
            self.truncate();
        }

        self
    }

    /// Get the coefficient of `(variable - expansion_point)^exponent`.
    ///
    /// Returns `None` at or above [`Self::absolute_order`], where the remainder
    /// is unknown. Below that order, absent terms (including exponents outside
    /// the ramification grid) have coefficient `Some(0)`.
    pub fn coefficient(&self, exponent: Rational) -> Option<F::Element> {
        if exponent >= self.absolute_order() {
            return None;
        }
        let r = exponent * &Rational::from(self.ramification as i64);
        if !r.is_integer() {
            return Some(self.field.zero());
        }

        let i = r - Rational::from(self.shift as i64);
        if i >= 0 && i < Rational::from(self.coefficients.len() as i64) {
            Some(self.coefficients[i.numerator().to_i64().unwrap() as usize].clone())
        } else {
            Some(self.field.zero())
        }
    }

    /// Iterate over the terms of the series, yielding the exponent and its coefficient.
    pub fn terms(&self) -> impl Iterator<Item = (Rational, &F::Element)> {
        self.coefficients
            .iter()
            .enumerate()
            .map(|(i, c)| (self.get_exponent(i), c))
    }

    /// Convert the point and coefficients together, preserving the precision
    /// and the variable of a series computed over an exact coefficient field.
    #[cfg(any(feature = "python_api", feature = "python_export"))]
    pub(crate) fn into_atom_series(
        self,
        convert: impl Fn(F::Element) -> Atom,
    ) -> Series<AtomField> {
        Series {
            variable: self.variable,
            expansion_point: convert(self.expansion_point),
            coefficients: self.coefficients.into_iter().map(convert).collect(),
            field: AtomField {
                statistical_zero_test: false,
                ..Default::default()
            },
            shift: self.shift,
            order: self.order,
            ramification: self.ramification,
        }
    }

    /// Map the coefficients of the series using a function `f`.
    pub fn map_coeff<M: Fn(&F::Element) -> F::Element>(&self, f: M) -> Series<F> {
        let mut s = Series {
            coefficients: self.coefficients.iter().map(f).collect(),
            variable: self.variable.clone(),
            expansion_point: self.expansion_point.clone(),
            shift: self.shift,
            ramification: self.ramification,
            field: self.field.clone(),
            order: self.order,
        };

        s.truncate();
        s
    }
}

impl<'a, R: Ring> IntoIterator for Series<R> {
    type Item = (Rational, R::Element);
    type IntoIter = std::vec::IntoIter<(Rational, R::Element)>;

    /// Create an iterator over the terms of the series, yielding the exponent and its coefficient.
    fn into_iter(self) -> Self::IntoIter {
        let shift = self.shift;
        let ram = self.ramification;
        let v: Vec<_> = self
            .coefficients
            .into_iter()
            .enumerate()
            .map(|(i, c)| (Self::get_exponent_from_shift_ram(i, shift, ram), c))
            .collect();

        v.into_iter()
    }
}

impl<'a, R: Ring> IntoIterator for &'a Series<R> {
    type Item = (Rational, &'a R::Element);
    type IntoIter = std::vec::IntoIter<(Rational, &'a R::Element)>;

    /// Create an iterator over the terms of the series, yielding the exponent and its coefficient.
    fn into_iter(self) -> Self::IntoIter {
        let v: Vec<_> = self
            .coefficients
            .iter()
            .enumerate()
            .map(|(i, c)| (self.get_exponent(i), c))
            .collect();

        v.into_iter()
    }
}

impl<F: Ring> SelfRing for Series<F> {
    fn is_zero(&self) -> bool {
        self.is_zero()
    }

    fn is_one(&self) -> bool {
        self.is_one()
    }

    fn format<W: std::fmt::Write>(
        &self,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        crate::printer::AlgebraicSource::legacy_format(self, opts, state, f)
    }
}

impl<F: Ring> InternalOrdering for Series<F> {
    fn internal_cmp(&self, other: &Self) -> Ordering {
        if self.variable != other.variable {
            return self.variable.cmp(&other.variable);
        }

        if self.shift != other.shift {
            return self.shift.cmp(&other.shift);
        }

        if self.ramification != other.ramification {
            return self.ramification.cmp(&other.ramification);
        }

        if self.order != other.order {
            return self.order.cmp(&other.order);
        }

        self.coefficients.internal_cmp(&other.coefficients)
    }
}

impl<F: Ring> PartialEq for Series<F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.variable != other.variable {
            if self.is_constant() != other.is_constant() {
                return false;
            }

            if self.order != other.order {
                // TODO: compare the common orders?
                return false;
            }

            if self.order == 0 {
                return true;
            }

            if self.is_constant() {
                return self.coefficients[0] == other.coefficients[0];
            }

            // TODO: what is expected here?
            unimplemented!("Cannot compare non-constant series with different variable maps yet");
        }

        if self.degree() != other.degree() {
            return false;
        }
        self.coefficients.eq(&other.coefficients)
    }
}

impl<F: Ring> std::hash::Hash for Series<F> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.coefficients.hash(state);
        self.variable.hash(state);
    }
}

impl<F: Ring> Eq for Series<F> {}

impl<R: Ring> PartialOrd for Series<R> {
    /// An ordering of series that has no intuitive meaning.
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.coefficients.internal_cmp(&other.coefficients))
    }
}

impl<F: Ring> Add for Series<F> {
    type Output = Self;

    fn add(mut self, mut other: Self) -> Self::Output {
        assert_eq!(self.field, other.field);
        assert_eq!(self.variable, other.variable);

        if self.shift == other.shift && self.ramification == other.ramification {
            if self.coefficients.len() < other.coefficients.len() {
                std::mem::swap(&mut self, &mut other);
            }

            self.order = self.order.min(other.order);
            self.coefficients.truncate(self.order);

            for (i, c) in other.coefficients.iter().enumerate() {
                if i < self.coefficients.len() {
                    self.field.add_assign(&mut self.coefficients[i], c);
                }
            }

            self.truncate();
            self
        } else {
            let r = self.joint_ramification(&other);
            let r_d_s = r / self.ramification;
            let r_d_o = r / other.ramification;

            let shift = (self.shift * r_d_s as isize).min(other.shift * r_d_o as isize);
            let order_s = (self.order * r_d_s) as isize + self.shift * r_d_s as isize;
            let order_o = (other.order * r_d_o) as isize + other.shift * r_d_o as isize;

            let mut s = Self {
                coefficients: vec![],
                variable: self.variable.clone(),
                expansion_point: self.expansion_point.clone(),
                field: self.field.clone(),
                shift,
                order: (order_s.min(order_o) - shift) as usize,
                ramification: r,
            };

            s.coefficients =
                vec![self.field.zero(); self.coefficients.len().max(other.coefficients.len())];
            for (i, c) in self.coefficients.iter().enumerate() {
                let index = s.get_index(self.get_exponent(i));
                if index < s.order {
                    if index >= s.coefficients.len() {
                        s.coefficients.resize(index * 2, self.field.zero());
                    }
                    s.coefficients[index] = c.clone(); // TODO: prevent copy
                }
            }
            for (i, c) in other.coefficients.iter().enumerate() {
                let index = s.get_index(other.get_exponent(i));
                if index < s.order {
                    if index >= s.coefficients.len() {
                        s.coefficients.resize(index * 2, self.field.zero());
                    }

                    s.field.add_assign(&mut s.coefficients[index], c);
                }
            }

            s.truncate();
            s
        }
    }
}

impl<'a, F: Ring> Add<&'a Series<F>> for &Series<F> {
    type Output = Series<F>;

    fn add(self, other: &'a Series<F>) -> Self::Output {
        (self.clone()).add(other.clone())
    }
}

impl<F: Ring> Sub for Series<F> {
    type Output = Self;

    fn sub(self, other: Self) -> Self::Output {
        self.add(other.neg())
    }
}

impl<'a, F: Ring> Sub<&'a Series<F>> for &Series<F> {
    type Output = Series<F>;

    fn sub(self, other: &'a Series<F>) -> Self::Output {
        (self.clone()).add(other.clone().neg())
    }
}

impl<F: Ring> Neg for Series<F> {
    type Output = Self;
    fn neg(mut self) -> Self::Output {
        // Negate coefficients of all terms.
        for c in &mut self.coefficients {
            *c = self.field.neg(&*c);
        }
        self
    }
}

impl<'a, F: Ring> Mul<&'a Series<F>> for &Series<F> {
    type Output = Series<F>;

    #[inline]
    fn mul(self, rhs: &'a Series<F>) -> Self::Output {
        self.mul_up_to(rhs, None)
    }
}

impl<F: Ring> Series<F> {
    /// Multiply two series. If `max_order` is given, the product is truncated at
    /// that absolute order and its terms at or above it are not computed, which saves
    /// work when the product only contributes to a result that is known to a lower order.
    fn mul_up_to(&self, rhs: &Series<F>, max_order: Option<&Rational>) -> Series<F> {
        assert_eq!(self.field, rhs.field);
        assert_eq!(self.variable, rhs.variable);

        let r = self.joint_ramification(rhs);
        let r_d_s = r / self.ramification;
        let r_d_o = r / rhs.ramification;
        let mut res = Series {
            coefficients: vec![],
            field: self.field.clone(),
            variable: self.variable.clone(),
            expansion_point: self.expansion_point.clone(),
            shift: self.shift * r_d_s as isize + rhs.shift * r_d_o as isize,
            // The infinite-precision identity can overflow when its grid is refined.
            order: self
                .order
                .saturating_mul(r_d_s)
                .min(rhs.order.saturating_mul(r_d_o)),
            ramification: r,
        };

        if let Some(max_order) = max_order {
            // the number of grid points from the shift up to `max_order`
            let end =
                (max_order * &Rational::from(r as i64)).ceil() - Integer::from(res.shift as i64);
            let end = if end.is_negative() {
                0
            } else {
                end.to_i64().map_or(usize::MAX, |e| e as usize)
            };
            res.order = res.order.min(end);
        }

        if self.is_zero() || rhs.is_zero() {
            // A zero product inherits the truncation endpoint. Keep the
            // relative precision representation when both inputs are empty.
            if !self.is_zero() || !rhs.is_zero() {
                res.shift += res.order as isize;
                res.order = 0;
            }
            return res;
        }

        let len = (self.coefficients.len() - 1)
            .saturating_mul(r_d_s)
            .saturating_add((rhs.coefficients.len() - 1).saturating_mul(r_d_o))
            .saturating_add(1)
            .min(res.order);
        res.coefficients = vec![self.field.zero(); len];

        // Compute each output coefficient from all of its products at once, so that
        // domains such as `AtomField` can add them in one bulk operation instead of
        // growing the coefficient one product at a time.
        let lhs_nonzero = NonZeroMask::new(&self.field, &self.coefficients);
        let rhs_nonzero = NonZeroMask::new(&self.field, &rhs.coefficients);
        let lhs_last = self.coefficients.len() - 1;
        let rhs_span = (rhs.coefficients.len() - 1) * r_d_o;
        for (k, coefficient) in res.coefficients.iter_mut().enumerate() {
            // The pairs (i, j) with i * r_d_s + j * r_d_o = k.
            let i_min = k.saturating_sub(rhs_span).div_ceil(r_d_s);
            let i_max = (k / r_d_s).min(lhs_last);
            if i_min > i_max {
                continue;
            }

            let products = (i_min..=i_max).filter_map(|i| {
                let rest = k - i * r_d_s;
                if rest % r_d_o != 0 {
                    return None;
                }
                let j = rest / r_d_o;
                (!lhs_nonzero.is_zero(i) && !rhs_nonzero.is_zero(j))
                    .then(|| (&self.coefficients[i], &rhs.coefficients[j]))
            });
            self.field.add_mul_assign_many(coefficient, products);
        }

        res.truncate();
        res
    }
}

impl<'a, F: Ring> Mul<&'a Series<F>> for Series<F> {
    type Output = Series<F>;

    #[inline]
    fn mul(self, rhs: &'a Series<F>) -> Self::Output {
        (&self) * rhs
    }
}

impl<F: Field> Div<&Series<F>> for &Series<F> {
    type Output = Series<F>;

    /// Panics if division fails. Use [`Series::try_div`] to handle errors.
    fn div(self, other: &Series<F>) -> Self::Output {
        self.try_div(other).expect("series division failed")
    }
}

impl<F: Field> Div<&Series<F>> for Series<F> {
    type Output = Series<F>;

    fn div(self, other: &Series<F>) -> Self::Output {
        (&self).div(other)
    }
}

impl<F: Field> Div<Series<F>> for &Series<F> {
    type Output = Series<F>;

    fn div(self, other: Series<F>) -> Self::Output {
        self / &other
    }
}

impl<F: Field> Div for Series<F> {
    type Output = Self;

    fn div(self, other: Self) -> Self::Output {
        self / &other
    }
}

impl<F: EuclideanDomain> Series<F> {
    /// Get the content from the coefficients.
    pub fn content(&self) -> F::Element {
        if self.coefficients.is_empty() {
            return self.field.zero();
        }
        let mut c = self.coefficients.first().unwrap().clone();
        for cc in self.coefficients.iter().skip(1) {
            // early return if possible (not possible for rationals)
            if F::one_is_gcd_unit() && self.field.is_one(&c) {
                break;
            }

            c = self.field.gcd(&c, cc);
        }
        c
    }

    /// Divide every coefficient with `other`.
    pub fn div_coeff(mut self, other: &F::Element) -> Self {
        for c in &mut self.coefficients {
            let (quot, rem) = self.field.quot_rem(c, other);
            debug_assert!(self.field.is_zero(&rem));
            *c = quot;
        }
        self
    }

    /// Make the series primitive by removing the content.
    pub fn make_primitive(self) -> Self {
        let c = self.content();
        self.div_coeff(&c)
    }
}

impl<F: Field> Series<F> {
    /// Invert a Laurent or Puiseux series, negating its lowest exponent and
    /// keeping its relative precision. A pure remainder cannot be inverted.
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// let f: RationalPolynomial<Z> = parse!("x*(2-x)").to_rational_polynomial(&Q, &Z, None);
    /// let s = f.series(0, 0, 4).unwrap();
    /// let inverse = s.inv().unwrap();
    /// assert_eq!(inverse.coefficient((-1).into()), Some((1, 2).into()));
    /// assert_eq!(inverse.absolute_order(), 3);
    /// ```
    pub fn inv(&self) -> Result<Self, SeriesOperationError> {
        self.one().try_div(self)
    }

    /// Divide series over the same field, variable and expansion point.
    /// The quotient uses the common exponent grid, the difference of the
    /// valuations and the smaller relative precision. A zero numerator
    /// retains its known absolute order shifted by the divisor's valuation.
    /// Returns [`SeriesError::DivisionByZero`] wrapped in
    /// [`SeriesOperationError::Expansion`] for a divisor with no known nonzero term.
    /// The `/` operator panics on errors.
    pub fn try_div(&self, rhs: &Self) -> Result<Self, SeriesOperationError> {
        if self.field != rhs.field
            || self.variable != rhs.variable
            || self.expansion_point != rhs.expansion_point
        {
            return Err(SeriesOperationError::IncompatibleSeries);
        }
        self.div_compatible(rhs, || SeriesOperationError::OrderOverflow)
    }

    // The mixed Atom/Series operators already share an expansion context
    // and report overflow through the original expansion error type.
    fn div_compatible<E: From<SeriesError>>(
        &self,
        rhs: &Self,
        overflow: impl Fn() -> E,
    ) -> Result<Self, E> {
        // A symbolic leading coefficient can vanish after exact cancellation.
        let (start, inverse) = rhs
            .coefficients
            .iter()
            .take(rhs.order)
            .enumerate()
            .find_map(|(i, c)| self.field.try_inv(c).map(|inv| (i, inv)))
            .ok_or(SeriesError::DivisionByZero)?;
        let ram = Integer::from(self.ramification as i64)
            .lcm(&Integer::from(rhs.ramification as i64))
            .to_i64()
            .and_then(|r| usize::try_from(r).ok())
            .ok_or_else(&overflow)?;
        let a = ram / self.ramification;
        let b = ram / rhs.ramification;
        // Refine in wide units before selecting the common precision.
        let mut shift =
            self.shift as i128 * a as i128 - (rhs.shift as i128 + start as i128) * b as i128;
        let mut order = self.order as i128 * a as i128;
        if self.is_zero() {
            shift += order;
            order = 0;
        } else {
            order = order.min((rhs.order - start) as i128 * b as i128);
        }
        if order >= i64::MAX as i128 || i64::try_from(shift + order).is_err() {
            return Err(overflow());
        }
        let order = usize::try_from(order).map_err(|_| overflow())?;
        let mut result = Self {
            coefficients: Vec::new(),
            variable: self.variable.clone(),
            expansion_point: self.expansion_point.clone(),
            field: self.field.clone(),
            shift: shift.try_into().map_err(|_| overflow())?,
            order,
            ramification: ram,
        };
        if order == 0 {
            return Ok(result);
        }
        let tail: Vec<_> = rhs.coefficients[start..]
            .iter()
            .take(order.div_ceil(b))
            .enumerate()
            .skip(1)
            .filter(|(_, c)| !self.field.is_zero(c))
            .map(|(i, c)| (i * b, c))
            .collect();
        let len = if tail.is_empty() {
            (self.coefficients.len() - 1).min((order - 1) / a) * a + 1
        } else {
            order
        };
        result
            .coefficients
            .try_reserve_exact(len)
            .map_err(|_| overflow())?;
        for (i, c) in self.coefficients.iter().take(order.div_ceil(a)).enumerate() {
            result.coefficients.resize_with(i * a, || self.field.zero());
            result.coefficients.push(c.clone());
        }
        Dense { field: &self.field }.divide_series_unit(
            &mut result.coefficients,
            order,
            (!self.field.is_one(&inverse)).then_some(&inverse),
            &tail,
        );
        result.truncate();
        Ok(result)
    }

    /// Reconstruct a rational function in the original variable `x`. In the
    /// local coordinate `t = x - expansion_point`, MQRR uses the relative
    /// order after factoring out `t^shift`. The surplus refers to this prefix.
    ///
    /// The denominator's lowest nonzero Taylor coefficient at the expansion
    /// point is one, including when there is a pole there. An empty prefix
    /// with no known orders or a ramification other than one gives an error.
    pub fn rational_reconstruct(
        &self,
    ) -> Result<PadeApproximant<UnivariatePolynomial<F>>, SeriesOperationError> {
        self.rational_reconstruct_with(&self.field, Clone::clone)
    }

    /// Use the given coefficient normalization on inputs and the supplied
    /// field for arithmetic during reconstruction.
    pub(crate) fn rational_reconstruct_with(
        &self,
        field: &F,
        normalize: impl Fn(&F::Element) -> F::Element,
    ) -> Result<PadeApproximant<UnivariatePolynomial<F>>, SeriesOperationError> {
        if self.ramification != 1 {
            return Err(SeriesOperationError::RamifiedPadeReconstruction {
                ramification: self.ramification,
            });
        }
        // Normalizing a series whose coefficients cancel stores O(t^N) as
        // an empty vector with shift N and relative order zero.
        let order = if self.is_zero() && self.order == 0 {
            self.shift.max(0) as usize
        } else {
            self.order
        };
        let prefix = self
            .coefficients
            .iter()
            .take(order)
            .map(&normalize)
            .collect();
        let mut result =
            UnivariatePolynomial::pade_from_prefix(field, &self.variable, prefix, order, None)
                .ok_or_else(|| SeriesError::NonPositiveRelativeDepth {
                    depth: SeriesDepth::relative(0),
                })?;
        if result.numerator.is_zero() {
            return Ok(result);
        }
        if self.shift < 0 {
            let pole = self.shift.unsigned_abs();
            let cancel = result
                .numerator
                .coefficients
                .iter()
                .take(pole)
                .take_while(|c| field.is_zero(c))
                .count();
            result.numerator.coefficients.drain(..cancel);
            result.denominator = result.denominator.mul_exp(pole - cancel);
        } else if self.shift > 0 {
            result.numerator = result.numerator.mul_exp(self.shift as usize);
        }
        let point = normalize(&self.expansion_point);
        if !field.is_zero(&point) {
            let shift = field.neg(&point);
            result.numerator = result.numerator.shift_var(&shift);
            result.denominator = result.denominator.shift_var(&shift);
        }
        Ok(result)
    }
}

impl Series<AtomField> {
    pub(crate) fn div_for_expansion(&self, rhs: &Self) -> Result<Self, SeriesError> {
        self.div_compatible(rhs, || match self.variable.as_ref() {
            variable @ (PolyVariable::Temporary(_) | PolyVariable::Power(_)) => {
                SeriesError::NonIndeterminateSeriesVariable {
                    variable: variable.clone(),
                }
            }
            variable => SeriesError::UnsupportedLargeExponent {
                expression: (variable.to_atom() - &self.expansion_point)
                    .pow(self.get_trailing_exponent() - rhs.get_trailing_exponent()),
            },
        })
    }

    /// Remove coefficients at the lowest powers that the zero test proves zero.
    pub(crate) fn normalize_trailing_coefficient(&mut self) {
        let zeros = self
            .coefficients
            .iter()
            .take_while(|c| c.check_zero().is_true())
            .count();
        if zeros == 0 {
            return;
        }

        if zeros == self.coefficients.len() {
            self.coefficients.clear();
            self.shift += self.order as isize;
            self.order = 0;
        } else {
            self.coefficients.drain(..zeros);
            self.shift += zeros as isize;
            self.order -= zeros;
        }
    }

    /// Extract powers of `x` from an expression that comes from simplifying an exponential with logs
    /// i.e.: `exp(c + 3 log(x^5)) = exp(c)*x^15`. The result is exact and has infinite precision.
    fn extract_exp_log(&self, e: AtomView, s: AtomView) -> Result<Self, SeriesError> {
        if !e.contains(s) {
            return Ok(self.constant_inf_prec(e.to_owned()));
        }

        match e {
            AtomView::Pow(p) => {
                let (b, exp) = p.get_base_exp();

                if b == s {
                    if let AtomView::Num(n) = exp {
                        if let CoefficientView::Natural(n, d, ni, _di) = n.get_coeff_view() {
                            if ni == 0 {
                                Ok(self.monomial_inf_prec(self.field.one(), (n, d).into()))
                            } else {
                                Err(SeriesError::UnsupportedComplexExponent {
                                    expression: e.to_owned(),
                                })
                            }
                        } else {
                            Err(SeriesError::UnsupportedLargeExponent {
                                expression: e.to_owned(),
                            })
                        }
                    } else {
                        Err(SeriesError::NonRationalPower {
                            expression: e.to_owned(),
                        })
                    }
                } else {
                    Err(SeriesError::UnexpectedExpLogSimplification {
                        expression: e.to_owned(),
                    })
                }
            }
            AtomView::Var(_) => Ok(self.monomial_inf_prec(self.field.one(), (1, 1).into())),
            AtomView::Mul(m) => {
                let mut shift_series = self.one_inf_prec();
                for a in m {
                    shift_series = &shift_series * &self.extract_exp_log(a, s)?;
                }

                Ok(shift_series)
            }
            _ => Err(SeriesError::UnexpectedExpLogSimplification {
                expression: e.to_owned(),
            }),
        }
    }

    /// Expand the exponential of this series to the available order.
    /// Returns an error for a pole that would produce an essential singularity
    /// or an unsupported exponential-logarithmic constant term.
    pub fn exp(&self) -> Result<Self, SeriesError> {
        if self.shift < 0 {
            return Err(SeriesError::EssentialSingularity {
                function: Symbol::EXP,
            });
        }

        // exp(O(x^a)) = 1 + O(x^a)
        if self.is_zero() {
            return Ok(Series::sum([
                self.one_inf_prec(),
                Series::new(
                    &self.field,
                    Some(1),
                    self.variable.clone(),
                    self.expansion_point.clone(),
                    self.absolute_order(),
                ),
            ]));
        }

        let c = if self.shift == 0 && self.order > 0 {
            self.coefficients[0].clone()
        } else {
            Atom::new()
        };

        // construct the constant term, log(x) in the argument will be turned into x
        let e = FunctionBuilder::new(Symbol::EXP).add_arg(&c).finish();

        // split the true constant part and the x-dependent part. The constant part is exact,
        // so that the result is known up to the absolute order of the series.
        let var = self.variable.to_atom() - &self.expansion_point;
        let shift_series = self.extract_exp_log(e.as_view(), var.as_view())?;

        let p = self.clone().remove_constant();

        let mut terms = Vec::with_capacity(self.order + 1);
        terms.push(self.one_inf_prec());
        for (i, sp) in (1..).zip(p.truncated_powers(self.order)) {
            terms.push(sp.div_coeff(&Atom::num(Integer::factorial(i))));
        }

        Ok(Series::sum(terms) * &shift_series)
    }

    /// Compose a function `f` with this series, which must not have a pole, using the
    /// Taylor expansion of `f` around the constant term `c` of the series:
    /// `f(c + p) = sum_k a_k p^k`, where `p` is the series without its constant term and
    /// `a_k = f^(k)(c)/k!`.
    ///
    /// `taylor_coefficient(k)` must return `a_k`. It is called for increasing `k`, and only
    /// for the powers `p^k` that have terms below the absolute order of the series, i.e.
    /// for `k * v < order` with `v` the lowest exponent of `p`. `a_0` is treated as exact,
    /// so the result is known up to the absolute order of the series.
    pub(crate) fn compose_taylor(&self, mut taylor_coefficient: impl FnMut(usize) -> Atom) -> Self {
        let p = if self.coefficients.is_empty() {
            self.clone()
        } else {
            self.clone().remove_constant()
        };

        // the number of powers of p that have terms below the absolute order, which is
        // at most the number of grid points below it
        let n = if p.is_zero() {
            1
        } else {
            let k = (p.absolute_order() / p.get_trailing_exponent()).ceil() - Integer::one();
            let grid = p.shift as usize + p.order;
            k.to_i64().map_or(grid, |k| (k.max(1) as usize).min(grid))
        };

        let mut terms = Vec::with_capacity(n + 1);
        let constant = taylor_coefficient(0);
        if !constant.is_zero() {
            terms.push(self.constant_inf_prec(constant));
        }
        for (k, pk) in (1..).zip(p.truncated_powers(n)) {
            if pk.is_zero() {
                // keep the order of the empty remainder
                terms.push(pk);
            } else {
                terms.push(pk.mul_coeff(&taylor_coefficient(k)));
            }
        }

        Series::sum(terms)
    }

    /// Expand the logarithm using the leading monomial and the remaining
    /// positive-order terms. Returns an error if no leading coefficient is known.
    pub fn log(&self) -> Result<Self, SeriesError> {
        if self.is_zero() {
            return Err(SeriesError::MissingLogCoefficient);
        }

        // construct the log argument, which may contain x
        let c = (self.variable.to_atom() - &self.expansion_point).pow(self.get_exponent(0))
            * &self.coefficients[0];
        // normalize the series to 1 + ..
        let p = self
            .clone()
            .div_coeff(&self.coefficients[0])
            .mul_exp_units(-self.shift)
            - self.one();

        let mut terms = Vec::with_capacity(self.order + 1);
        terms.push(self.constant(FunctionBuilder::new(Symbol::LOG).add_arg(&c).finish()));
        for (i, sp) in (1..).zip(p.truncated_powers(self.order)) {
            let s = sp.div_coeff(&Atom::num(i));
            terms.push(if i % 2 == 0 { s.neg() } else { s });
        }

        Ok(Series::sum(terms))
    }

    /// Expand the sine of this series to the available order. Returns an error
    /// for poles or a constant coefficient that still depends on the expansion variable.
    pub fn sin(&self) -> Result<Self, SeriesError> {
        if self.shift < 0 {
            return Err(SeriesError::EssentialSingularity {
                function: Symbol::SIN,
            });
        }

        // sin(O(x^a)) = O(x^a)
        if self.is_zero() {
            return Ok(Series::new(
                &self.field,
                Some(1),
                self.variable.clone(),
                self.expansion_point.clone(),
                self.absolute_order(),
            ));
        }

        let c = if self.shift == 0 {
            self.coefficients[0].clone()
        } else {
            Atom::new()
        };

        if c.contains(self.variable.to_atom()) {
            return Err(SeriesError::ConstantTermDependsOnExpansionVariable {
                function: Symbol::SIN,
                constant: c,
                variable: self.variable.as_ref().clone(),
            });
        }

        let p = self.clone().remove_constant();

        // The constant term is exact, so that the result is known up to the
        // absolute order of the series.
        let mut terms = Vec::with_capacity(self.order + 1);
        let constant = FunctionBuilder::new(Symbol::SIN).add_arg(&c).finish();
        if !constant.is_zero() {
            terms.push(self.constant_inf_prec(constant));
        }
        for (i, sp) in (1..).zip(p.truncated_powers(self.order)) {
            let mut b = if i % 2 == 1 {
                FunctionBuilder::new(Symbol::COS).add_arg(&c).finish()
            } else {
                FunctionBuilder::new(Symbol::SIN).add_arg(&c).finish()
            };

            if i % 4 >= 2 {
                b = b.neg();
            }

            terms.push(
                sp.mul_coeff(&b)
                    .div_coeff(&Atom::num(Integer::factorial(i))),
            );
        }

        Ok(Series::sum(terms))
    }

    /// Expand the cosine of this series to the available order. Returns an error
    /// for poles or a constant coefficient that still depends on the expansion variable.
    pub fn cos(&self) -> Result<Self, SeriesError> {
        if self.shift < 0 {
            return Err(SeriesError::EssentialSingularity {
                function: Symbol::COS,
            });
        }

        // cos(O(x^a)) = 1 + O(x^(2a))
        if self.is_zero() {
            return Ok(Series::sum([
                self.one_inf_prec(),
                Series::new(
                    &self.field,
                    Some(1),
                    self.variable.clone(),
                    self.expansion_point.clone(),
                    self.absolute_order() * &Rational::from(2),
                ),
            ]));
        }

        let c = if self.shift == 0 {
            self.coefficients[0].clone()
        } else {
            Atom::new()
        };

        if c.contains(self.variable.to_atom()) {
            return Err(SeriesError::ConstantTermDependsOnExpansionVariable {
                function: Symbol::COS,
                constant: c,
                variable: self.variable.as_ref().clone(),
            });
        }

        let p = self.clone().remove_constant();

        // The constant term is exact, so that the result is known up to the
        // absolute order of the series.
        let mut terms = Vec::with_capacity(self.order + 1);
        let constant = FunctionBuilder::new(Symbol::COS).add_arg(&c).finish();
        if !constant.is_zero() {
            terms.push(self.constant_inf_prec(constant));
        }
        for (i, sp) in (1..).zip(p.truncated_powers(self.order)) {
            let mut b = if i % 2 == 1 {
                FunctionBuilder::new(Symbol::SIN).add_arg(&c).finish()
            } else {
                -FunctionBuilder::new(Symbol::COS).add_arg(&c).finish()
            };

            if i % 4 < 2 {
                b = b.neg();
            }

            terms.push(
                sp.mul_coeff(&b)
                    .div_coeff(&Atom::num(Integer::factorial(i))),
            );
        }

        Ok(Series::sum(terms))
    }

    /// Take the series to the power of another series.
    pub fn pow(&self, pow: &Self) -> Result<Self, SeriesError> {
        (self.log()? * pow).exp()
    }

    /// Take the series to the power of a rational number.
    pub fn rpow(&self, pow: Rational) -> Result<Self, SeriesError> {
        if pow.is_zero() {
            return Err(SeriesError::ZeroPowerRequiresInfinitePrecision);
        }

        if pow.is_integer() && !pow.is_negative() {
            return Ok(self.npow(pow.numerator().to_i64().unwrap() as usize));
        }

        let mut base = self.clone();
        base.normalize_trailing_coefficient();
        if base.is_zero() {
            if pow.is_negative() {
                return Err(SeriesError::DivisionByZero);
            }

            base.shift *= pow.numerator().to_i64().unwrap() as isize;
            base.order *= pow.numerator().to_i64().unwrap() as usize;
            base.ramification *= pow.denominator().to_i64().unwrap() as usize;
            return Ok(base);
        }

        let c = base.coefficients[0].clone();
        let order = base.order;
        let shift = base.shift;
        let p = Rational::from((base.shift as i64, base.ramification as i64)) * &pow;
        let mut terms = Vec::with_capacity(order + 1);
        terms.push(base.one());

        // normalize the series to 1 + ...
        let cc = base.div_coeff(&c).mul_exp_units(-shift) - terms[0].one();

        let mut num = Rational::one();

        for (i, x) in (1..).zip(cc.truncated_powers(order)) {
            num = &num * &(&pow - &(i as i64 - 1).into());

            terms.push(
                x.mul_coeff(&Atom::num(num.clone()))
                    .div_coeff(&Atom::num(Integer::factorial(i))),
            );
        }

        let mut r = Series::sum(terms);
        r.change_ramification(p.denominator().to_i64().unwrap() as usize);

        let shift = p.numerator().to_i64().unwrap() as isize
            * (r.ramification / p.denominator().to_i64().unwrap() as usize) as isize;

        Ok(r.mul_coeff(&c.pow(pow)).mul_exp_units(shift))
    }

    /// Return the stored terms as an expression, discarding the unknown remainder.
    pub fn to_atom(&self) -> Atom {
        let mut a = Atom::new();
        self.to_atom_into(&mut a);
        a
    }

    /// Write the stored terms as an expression into `out`, replacing its previous
    /// contents and discarding the unknown remainder.
    pub fn to_atom_into(&self, out: &mut Atom) {
        out.to_num(0);

        if self.order == 0 {
            return;
        }

        let v = self.variable.to_atom() - &self.expansion_point;
        let terms = self
            .coefficients
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_zero())
            .map(|(e, c)| v.pow(self.get_exponent(e)) * c)
            .collect::<Vec<_>>();
        *out = Atom::sum(terms);
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        atom::{Atom, AtomCore},
        domains::rational::{Q, Rational},
        parse,
        poly::series::{Series, SeriesDepth},
        symbol,
    };
    use std::sync::Arc;

    #[test]
    fn rescale_finite_field_roots() {
        use super::{PowerError, SeriesOperationError};
        use crate::domains::{Ring, finite_field::Zp};

        let field = Zp::new(19);
        let base = Series::new(
            &field,
            None,
            Arc::new(symbol!("x").into()),
            field.zero(),
            4.into(),
        );
        let s = base.monomial(field.one(), (1, 3).into());
        assert_eq!(
            s.clone().rescale_with_roots(field.nth(2.into())),
            Err(SeriesOperationError::Rescale(PowerError::NoRoot))
        );
        // 8 is a cube, but cubing is not invertible on the cubes modulo 19.
        assert_eq!(
            s.rescale_with_roots(field.nth(8.into())),
            Err(SeriesOperationError::Rescale(PowerError::Unsupported))
        );
        let t = base
            .monomial(field.one(), (1, 2).into())
            .rescale_with_roots(field.nth(4.into()))
            .unwrap();
        assert_eq!(
            field.pow(&t.coefficient((1, 2).into()).unwrap(), 2),
            field.nth(4.into())
        );
    }

    #[test]
    fn rescale_over_integers() {
        use super::{PowerError, SeriesOperationError};
        use crate::domains::integer::Z;

        let base = Series::new(
            &Z,
            None,
            Arc::new(symbol!("rescale_x").into()),
            3.into(),
            4.into(),
        );
        // A finer grid does not require a root if only integral powers occur.
        fn scale<R: crate::domains::Ring>(s: Series<R>, a: R::Element) -> Series<R> {
            s.rescale(a).unwrap()
        }
        let mut integral = base.monomial(3.into(), 2.into());
        integral.change_ramification(6);
        let s = scale(integral, (-2).into());
        assert_eq!(s.get_expansion_point(), 0);
        assert_eq!(s.coefficient(2.into()), Some(12.into()));
        assert_eq!(s.absolute_order(), 6);

        let pole = base.monomial(3.into(), (-1).into());
        assert_eq!(
            pole.clone().rescale(2),
            Err(SeriesOperationError::Rescale(PowerError::NonInvertible))
        );
        assert_eq!(
            pole.rescale(-1).unwrap().coefficient((-1).into()),
            Some((-3).into())
        );
        assert_eq!(base.zero().rescale(0), Err(SeriesOperationError::ZeroScale));
        let fractional = base.monomial(1.into(), (-1, 2).into());
        assert_eq!(
            fractional.clone().rescale_with_roots(2),
            Err(SeriesOperationError::Rescale(PowerError::NoRoot))
        );
        assert_eq!(
            fractional.clone().rescale_with_roots(4),
            Err(SeriesOperationError::Rescale(PowerError::NonInvertible))
        );
        let cube = base
            .monomial(3.into(), (2, 3).into())
            .rescale_with_roots(-8)
            .unwrap();
        assert_eq!(cube.coefficient((2, 3).into()), Some(12.into()));
        let shifted = fractional.rescale(1).unwrap();
        assert_eq!(shifted.get_expansion_point(), 0);
        assert_eq!(shifted.get_trailing_exponent(), (-1, 2));
    }

    #[test]
    fn rescale_uses_the_denominators_of_nonzero_powers() {
        let base = Series::new(
            &Q,
            None,
            Arc::new(symbol!("root_x").into()),
            3.into(),
            4.into(),
        );
        let mut s = base.monomial(1.into(), (-1, 2).into())
            + base.monomial(2.into(), 0.into())
            + base.monomial(3.into(), (3, 2).into());
        // A square root suffices even though 4 has no rational sixth root.
        s.change_ramification(6);
        let order = s.absolute_order();
        assert_eq!(
            s.clone().rescale(4),
            Err(super::SeriesOperationError::ScaleRootRequired(2))
        );
        let t = s.rescale_with_roots(4).unwrap();
        assert_eq!(t.absolute_order(), order);
        assert_eq!(t.coefficient((-1, 2).into()), Some((1, 2).into()));
        assert_eq!(t.coefficient(0.into()), Some(2.into()));
        assert_eq!(t.coefficient((3, 2).into()), Some(24.into()));

        let mixed = base.monomial(1.into(), (1, 2).into()) + base.monomial(1.into(), (1, 3).into());
        assert!(mixed.clone().rescale_with_roots(4).is_err());
        let t = mixed.rescale_with_roots(64).unwrap();
        assert_eq!(t.coefficient((1, 3).into()), Some(4.into()));
        assert_eq!(t.coefficient((1, 2).into()), Some(8.into()));
    }

    #[test]
    fn division_aligns_puiseux_grids_and_laurent_orders() {
        let base = Series::new(
            &Q,
            None,
            Arc::new(symbol!("division_x").into()),
            2.into(),
            4.into(),
        );
        let num = base.monomial(2.into(), (-1, 2).into()) + base.monomial(3.into(), 0.into());
        let mut den =
            base.monomial(2.into(), (1, 3).into()) + base.monomial(1.into(), (2, 3).into());
        den.truncate_relative_order((5, 3).into());
        let q = &num / &den;
        assert_eq!(q.get_ramification(), 6);
        assert_eq!(q.get_expansion_point(), 2);
        assert_eq!(q.get_trailing_exponent(), (-5, 6));
        assert_eq!(q.absolute_order(), (5, 6));
        assert_eq!(q.coefficient((-5, 6).into()), Some(1.into()));
        assert_eq!(q.coefficient((-1, 2).into()), Some((-1, 2).into()));
        assert_eq!(q.coefficient((-1, 3).into()), Some((3, 2).into()));
        let product = &q * &den;
        assert_eq!(product.absolute_order(), (7, 6));
        for k in -5..7 {
            let exp = Rational::from((k, 6));
            assert_eq!(product.coefficient(exp.clone()), num.coefficient(exp));
        }
        assert_eq!(num.clone() / den.clone(), q);
        let inverse = den.inv().unwrap();
        assert_eq!(inverse.relative_order(), den.relative_order());
        assert!((&inverse * &den).is_one());
        let zero = base.zero().try_div(&den).unwrap();
        assert!(zero.is_zero());
        assert_eq!(zero.absolute_order(), (11, 3));
    }

    #[test]
    fn division_rejects_invalid_series() {
        use super::SeriesOperationError;
        let v: Arc<super::PolyVariable> = Arc::new(symbol!("division_x").into());
        let s = Series::new(&Q, None, v.clone(), 0.into(), 5.into()).one();
        assert_eq!(
            s.zero().inv(),
            Err(super::SeriesError::DivisionByZero.into())
        );
        assert_eq!(
            s.try_div(&s.zero()),
            Err(super::SeriesError::DivisionByZero.into())
        );
        let t = Series::new(&Q, None, v, 1.into(), 5.into()).one();
        assert_eq!(s.try_div(&t), Err(SeriesOperationError::IncompatibleSeries));
        assert_eq!(
            s.try_div(&s.clone().with_variable(symbol!("division_y"))),
            Err(SeriesOperationError::IncompatibleSeries)
        );
        assert_eq!(
            s.mul_exp_units(isize::MIN).inv(),
            Err(SeriesOperationError::OrderOverflow)
        );
    }

    #[test]
    fn division_handles_symbolic_zero_leading_coefficient() {
        let x = symbol!("division_x");
        let c = parse!("(a+1)^2-a^2-2*a-1");
        let den = (c + parse!("division_x")).series(x, 0, 4).unwrap();
        let inverse = den.inv().unwrap();
        assert_eq!(inverse.to_atom(), parse!("1/division_x"));
        assert_eq!(inverse.absolute_order(), 3);
    }

    #[test]
    fn pade_restores_laurent_powers_and_expansion_point() {
        use crate::poly::{PolyVariable, univariate::UnivariatePolynomial};

        let var: Arc<PolyVariable> = PolyVariable::Temporary(0).into();
        let poly = |coeffs: &[i64]| {
            UnivariatePolynomial::from_coefficients(
                &Q,
                coeffs.iter().copied().map(Into::into).collect(),
                var.clone(),
            )
        };
        let base = Series::new(&Q, None, var.clone(), 5.into(), 8.into());
        for (shift, local_value) in [
            (-2, Rational::from((-3, 4))),
            (0, (-3).into()),
            (3, (-24).into()),
        ] {
            let mut series = base.clone();
            // (1 + t)/(1 - t) about x = 5.
            series.coefficients = vec![2.into(); 8];
            series.coefficients[0] = 1.into();
            series.shift = shift;
            let p = series.rational_reconstruct().unwrap();
            let mut a = poly(&[-4, 1]);
            let mut b = poly(&[6, -1]);
            let power = poly(&[-5, 1]).pow(shift.unsigned_abs());
            if shift < 0 {
                b = b * &power;
            } else {
                a = a * &power;
            }
            assert_eq!((&p.numerator, &p.denominator, p.surplus), (&a, &b, 5));
            let x = 7.into();
            assert_eq!(
                p.numerator.evaluate(&x) / p.denominator.evaluate(&x),
                local_value
            );
        }

        // A numerator with leading zeros can cancel part of the Laurent pole.
        let mut untrimmed = base.clone();
        untrimmed.shift = -3;
        untrimmed.coefficients = vec![0.into(), 1.into()];
        let p = untrimmed.rational_reconstruct().unwrap();
        assert_eq!(
            (p.numerator, p.denominator),
            (poly(&[1]), poly(&[25, -10, 1]))
        );
        assert_eq!(base.rational_reconstruct().unwrap().surplus, 7);
        let mut empty = base.clone();
        empty.coefficients.push(0.into());
        empty.truncate();
        assert_eq!(empty.rational_reconstruct(), base.rational_reconstruct());
        empty.shift = 0;
        assert!(matches!(
            empty.rational_reconstruct(),
            Err(super::SeriesOperationError::Expansion(
                super::SeriesError::NonPositiveRelativeDepth { .. }
            ))
        ));
        let ramified = base.monomial(1.into(), (1, 2).into());
        assert_eq!(
            ramified.rational_reconstruct(),
            Err(super::SeriesOperationError::RamifiedPadeReconstruction { ramification: 2 })
        );
    }

    #[test]
    fn sum_batches_symbolic_coefficients() {
        let x = symbol!("series_sum_x");
        let coefficients = (0..129)
            .map(|i| crate::function!(symbol!("series_sum_c"), i))
            .collect::<Vec<_>>();
        let expected = Atom::sum(&coefficients);
        let kernel = parse!("series_sum_x^-2+sqrt(series_sum_x)-3*series_sum_x^2");
        let partials = coefficients
            .iter()
            .map(|c| {
                (c * &kernel)
                    .series(x, 0, SeriesDepth::absolute(2))
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let expression = Atom::sum(coefficients.iter().map(|c| c * &kernel));
        for result in [
            Series::sum(partials),
            expression.series(x, 0, SeriesDepth::absolute(2)).unwrap(),
        ] {
            assert_eq!(result.coefficient((-2).into()), Some(expected.clone()));
            assert_eq!(result.coefficient((1, 2).into()), Some(expected.clone()));
            assert_eq!(
                result.coefficient(2.into()).unwrap().expand(),
                (-&expected * Atom::num(3)).expand()
            );
            assert_eq!(result.coefficient(0.into()), Some(Atom::Zero));
            assert_eq!(result.absolute_order(), Rational::from(3));
            assert_eq!(result.coefficient(3.into()), None);
        }
    }

    #[test]
    fn sum_aligns_grids_and_preserves_precision_after_cancellation() {
        let prototype = Series::new(
            &Q,
            None,
            Arc::new(symbol!("series_sum_grid_x").into()),
            0.into(),
            4.into(),
        );
        let inputs = vec![
            prototype.monomial(2.into(), (-3, 2).into()),
            prototype.monomial((-2).into(), (-3, 2).into()),
            prototype.monomial(3.into(), (1, 3).into()),
            prototype.monomial(4.into(), 1.into()),
            // This zero bounds the common precision at 3/2, even though the
            // first two terms cancel and the other series are known further.
            Series::new(
                &Q,
                None,
                prototype.variable.clone(),
                0.into(),
                (3, 2).into(),
            ),
        ];
        let result = Series::sum(inputs.clone());
        assert_eq!(result.absolute_order(), (3, 2));
        assert_eq!(result.coefficient((-3, 2).into()), Some(0.into()));
        assert_eq!(result.coefficient((1, 3).into()), Some(3.into()));
        assert_eq!(result.coefficient(1.into()), Some(4.into()));
        assert_eq!(result.coefficient((3, 2).into()), None);
        assert_eq!(result.ramification, 6);

        // Compare every known grid point against binary addition, rather than
        // Series::eq, which does not compare the precision metadata.
        let binary = inputs.into_iter().reduce(|a, b| a + b).unwrap();
        assert_eq!(result.absolute_order(), binary.absolute_order());
        for numerator in -12..9 {
            let exponent: Rational = (numerator, 6).into();
            assert_eq!(
                result.coefficient(exponent.clone()),
                binary.coefficient(exponent)
            );
        }

        let cancelled = Series::sum([
            prototype.monomial(2.into(), (-1, 2).into()),
            prototype.monomial((-2).into(), (-1, 2).into()),
        ]);
        assert!(cancelled.is_zero());
        assert_eq!(cancelled.absolute_order(), (7, 2));
        assert_eq!(cancelled.coefficient(3.into()), Some(0.into()));
        assert_eq!(cancelled.coefficient((7, 2).into()), None);
    }

    #[test]
    fn sum_matches_exact_coefficient_oracle_on_mixed_grids() {
        use std::collections::BTreeMap;

        let variable: Arc<crate::poly::PolyVariable> =
            Arc::new(symbol!("series_sum_oracle_x").into());
        for case in 0..32 {
            let mut inputs = Vec::new();
            let mut expected = BTreeMap::<Rational, Rational>::new();
            let mut end = Rational::from(100);
            for term in 0..9 {
                let order = 1 + (case + 3 * term) % 8;
                let mut s = Series {
                    coefficients: (0..order)
                        .map(|i| Rational::from(((case + term + i * 3) % 7) as i64 - 3))
                        .collect(),
                    variable: variable.clone(),
                    expansion_point: Rational::from(0),
                    field: Q,
                    shift: ((case + term * 7) % 11) as isize - 5,
                    order,
                    ramification: [1, 2, 3, 4][(case + term) % 4],
                };
                s.truncate();
                end = end.min(s.absolute_order());
                for (i, c) in s.coefficients.iter().enumerate() {
                    *expected.entry(s.get_exponent(i)).or_default() += c;
                }
                inputs.push(s);
            }
            let result = Series::sum(inputs);
            assert_eq!(result.absolute_order(), end, "case {case}");
            // 12 is the common denominator of all input grids; also check
            // powers outside the retained interval and the unknown boundary.
            for numerator in -72..156 {
                let exponent = Rational::from((numerator, 12));
                let coefficient = if exponent < end {
                    Some(expected.get(&exponent).cloned().unwrap_or_default())
                } else {
                    None
                };
                assert_eq!(result.coefficient(exponent), coefficient, "case {case}");
            }
        }
    }

    #[test]
    fn sum_handles_zero_singleton_and_infinite_identity() {
        let prototype = Series::new(
            &Q,
            None,
            Arc::new(symbol!("series_sum_zero_x").into()),
            0.into(),
            (5, 2).into(),
        );
        let zero = Series::sum([prototype.zero(), prototype.zero()]);
        assert!(zero.is_zero());
        assert_eq!(zero.absolute_order(), (5, 2));
        let single = prototype.monomial(7.into(), (-1, 3).into());
        let result = Series::sum([single.clone()]);
        assert_eq!(result.coefficients, single.coefficients);
        assert_eq!(result.absolute_order(), single.absolute_order());
        let result = Series::sum([prototype.one_inf_prec(), single.clone()]);
        assert_eq!(result.absolute_order(), single.absolute_order());
        assert_eq!(result.coefficient(0.into()), Some(1.into()));
        assert_eq!(result.coefficient((-1, 3).into()), Some(7.into()));
    }

    #[test]
    #[should_panic(expected = "cannot add an empty iterator of series")]
    fn sum_rejects_empty_input() {
        Series::<Q>::sum([]);
    }

    #[test]
    #[should_panic(expected = "assertion `left == right` failed")]
    fn sum_rejects_different_expansion_points() {
        let x: Arc<crate::poly::PolyVariable> = Arc::new(symbol!("series_sum_centre_x").into());
        Series::sum([
            Series::new(&Q, None, x.clone(), 0.into(), 4.into()),
            Series::new(&Q, None, x, 1.into(), 4.into()),
        ]);
    }

    #[test]
    fn sum_applies_custom_coefficient_normalization() {
        use crate::domains::{Ring, atom::AtomField};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let calls = Arc::new(AtomicUsize::new(0));
        let counter = calls.clone();
        let field = AtomField {
            statistical_zero_test: false,
            custom_normalization: Some(Box::new(move |a, out| {
                counter.fetch_add(1, Ordering::Relaxed);
                *out = a.expand();
                true
            })),
            ..AtomField::new()
        };
        assert_eq!(field.sum([]), Atom::Zero);
        let coefficient = parse!("(series_sum_a+1)^2");
        assert_eq!(field.sum([coefficient.clone()]), coefficient);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        let prototype = Series::new(
            &field,
            None,
            Arc::new(symbol!("series_sum_normalize_x").into()),
            Atom::Zero,
            3.into(),
        );
        let result = Series::sum([
            prototype.constant(coefficient),
            prototype.constant(parse!("-series_sum_a^2-2*series_sum_a-1")),
        ]);
        assert!(result.is_zero());
        assert_eq!(result.absolute_order(), Rational::from(3));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn absolute_truncation_preserves_finite_zero_precision() {
        let x = symbol!("absolute_zero_precision_x");
        for known_order in [Rational::from(6), (3, 2).into()] {
            let prototype =
                Series::new(&Q, None, Arc::new(x.into()), 0.into(), known_order.clone());
            for requested in [
                known_order.clone(),
                (1, 3).into(),
                0.into(),
                (-2).into(),
                7.into(),
            ] {
                let mut zero = prototype.zero();
                zero.truncate_absolute_order(requested.clone());
                assert_eq!(zero.absolute_order(), known_order);
                assert_eq!(
                    zero.coefficient(known_order.clone() - Rational::from(1)),
                    Some(0.into())
                );
                assert_eq!(zero.coefficient(known_order.clone()), None);
                zero.truncate_absolute_order(requested);
                assert_eq!(zero.absolute_order(), known_order);
            }
        }
    }

    #[test]
    fn absolute_truncation_keeps_leading_zero_information() {
        let x = symbol!("absolute_last_term_x");
        let prototype = Series::new(&Q, None, Arc::new(x.into()), 0.into(), 6.into());
        for (exponent, order) in [
            (Rational::from(4), Rational::from(2)),
            ((-1).into(), (-2).into()),
            ((1, 2).into(), (1, 3).into()),
        ] {
            let mut series = prototype.monomial(1.into(), exponent.clone());
            series.truncate_absolute_order(order);
            assert!(series.is_zero());
            assert_eq!(series.absolute_order(), exponent);
            assert_eq!(
                series.coefficient(exponent.clone() - Rational::from(1)),
                Some(0.into())
            );
            assert_eq!(series.coefficient(exponent), None);
        }
    }

    #[test]
    fn absolute_truncation_after_cancellation_preserves_known_zeros() {
        let x = symbol!("absolute_cancelled_x");
        let series = parse!("absolute_cancelled_x^2").series(x, 0, 6).unwrap();
        let mut zero = &series - &series;
        let known_order = zero.absolute_order();
        zero.truncate_absolute_order(3.into());
        assert_eq!(zero.absolute_order(), known_order);
        assert_eq!(zero.coefficient(6.into()), Some(Atom::Zero));
        assert_eq!(zero.coefficient(known_order), None);

        let mut nonzero = parse!("1+absolute_cancelled_x^4").series(x, 0, 6).unwrap();
        nonzero.truncate_absolute_order(3.into());
        assert_eq!(nonzero.coefficient(0.into()), Some(Atom::num(1)));
        assert_eq!(nonzero.coefficient(2.into()), Some(Atom::Zero));
        assert_eq!(nonzero.coefficient(3.into()), None);
    }

    #[test]
    fn coefficient_distinguishes_unknown_from_zero() {
        let x = symbol!("coefficient_range_x");
        let s = parse!("exp(coefficient_range_x)").series(x, 0, 2).unwrap();
        assert_eq!(s.coefficient(2.into()), Some(Atom::num((1, 2))));
        assert_eq!(s.coefficient(3.into()), None);
        assert_eq!(s.coefficient((7, 2).into()), None);
        assert_eq!(s.coefficient((-1).into()), Some(Atom::Zero));
        assert_eq!(s.coefficient((1, 2).into()), Some(Atom::Zero));
        let huge: crate::domains::rational::Rational = parse!("1000000000000000000000000000000000")
            .try_into()
            .unwrap();
        assert_eq!(s.coefficient(huge.clone()), None);
        assert_eq!(s.coefficient(-huge), Some(Atom::Zero));

        let sparse = parse!("coefficient_range_x^2").series(x, 0, 4).unwrap();
        assert_eq!(sparse.coefficient(0.into()), Some(Atom::Zero));
        assert_eq!(sparse.coefficient(4.into()), Some(Atom::Zero));
        assert_eq!(sparse.coefficient(5.into()), None);
        let zero = &sparse - &sparse;
        assert_eq!(zero.coefficient(4.into()), Some(Atom::Zero));
        assert_eq!(zero.coefficient(5.into()), None);
    }

    #[test]
    fn coefficient_handles_laurent_and_puiseux_remainders() {
        let x = symbol!("coefficient_fraction_x");
        let s = parse!("1/coefficient_fraction_x+sqrt(coefficient_fraction_x)")
            .series(x, 0, SeriesDepth::absolute((3, 2)))
            .unwrap();
        assert_eq!(s.coefficient((-1).into()), Some(Atom::num(1)));
        assert_eq!(s.coefficient((1, 2).into()), Some(Atom::num(1)));
        assert_eq!(s.coefficient((1, 3).into()), Some(Atom::Zero));
        assert_eq!(s.coefficient((3, 2).into()), Some(Atom::Zero));
        assert_eq!(s.coefficient(s.absolute_order()), None);
        let pole = parse!("1/coefficient_fraction_x^3")
            .series(x, 0, -2)
            .unwrap();
        assert_eq!(pole.coefficient((-3).into()), Some(Atom::num(1)));
        assert_eq!(pole.coefficient((-2).into()), Some(Atom::Zero));
        assert_eq!(pole.coefficient(0.into()), None);
    }

    #[test]
    fn map_coeff() {
        let a = parse!("((v1+1)^2 - (v1^2 + 2v1 + 1))/v2")
            .series(symbol!("v2"), Atom::Zero, SeriesDepth::absolute(0))
            .unwrap();
        assert_eq!(a.get_trailing_exponent(), -1);

        let b = a.map_coeff(|x| x.expand());
        assert_eq!(b.get_trailing_exponent(), 1);
    }

    #[test]
    fn reciprocal_retries_after_exact_coefficient_cancellation() {
        let x = parse!("series_cancellation_x");
        for text in [
            "(a+1)^2-a^2-2*a-1",
            "1/a-1/(a+1)-1/(a*(a+1))",
            "(a+1i*b)^2-a^2-2i*a*b+b^2",
            "sin(a)^2+cos(a)^2-1",
            "sqrt(2)*sqrt(3)-sqrt(6)",
        ] {
            let c = parse!(text);
            assert!(!c.is_zero(), "{text}");
            assert!(c.check_zero().is_true(), "{text}");
            for power in [1, 2, 4, 10] {
                // Start with the original 1/(c+x) regression, then cancel two
                // coefficients and force deeper expansion to find a nonzero one.
                let zeros = if power == 1 { c.clone() } else { &c * (&x + 1) };
                let input = (zeros + x.pow(power)).pow(-1);
                let result = input
                    .series(
                        symbol!("series_cancellation_x"),
                        0,
                        SeriesDepth::absolute(1),
                    )
                    .unwrap();
                assert_eq!(result.to_atom(), x.pow(-power), "{input}");
                assert_eq!(result.get_trailing_exponent(), -power, "{input}");
            }
        }
    }

    #[test]
    fn rational_powers_remove_exact_zero_leading_coefficients() {
        let x = symbol!("series_rpow_cancellation_x");
        let c = parse!("1/a-1/(a+1)-1/(a*(a+1))");
        let vanishing = &c * parse!("1+sqrt(series_rpow_cancellation_x)");
        for text in [
            "series_rpow_cancellation_x^2*(1+series_rpow_cancellation_x)",
            "series_rpow_cancellation_x^(3/2)*(1+sqrt(series_rpow_cancellation_x))",
        ] {
            let clean = parse!(text).series(x, 0, SeriesDepth::absolute(4)).unwrap();
            let base = (parse!(text) + &vanishing)
                .series(x, 0, SeriesDepth::absolute(4))
                .unwrap();
            for power in [(-1, 1), (1, 2), (-1, 2)] {
                let actual = base.rpow(power.into()).unwrap();
                let expected = clean.rpow(power.into()).unwrap();
                assert_eq!(actual.to_atom(), expected.to_atom(), "{text}, {power:?}");
                assert_eq!(actual.absolute_order(), expected.absolute_order());
            }
        }

        let zero = vanishing.series(x, 0, SeriesDepth::absolute(4)).unwrap();
        assert!(matches!(
            zero.rpow((-1, 1).into()),
            Err(super::SeriesError::DivisionByZero)
        ));
        let root = zero.rpow((1, 2).into()).unwrap();
        assert!(root.is_zero());
        assert_eq!(
            root.absolute_order(),
            zero.absolute_order() / super::Rational::from(2)
        );
    }

    #[test]
    fn coefficient_cleanup_preserves_nonzero_and_unresolved_terms() {
        for text in ["(a+1)^2-a^2-2*a-1+1/10^100", "log(2)+log(3)-log(6)"] {
            let coefficient = parse!(text);
            assert!(!coefficient.together().is_zero());
            let mut series = (coefficient.clone() + parse!("series_cleanup_x"))
                .series(symbol!("series_cleanup_x"), 0, SeriesDepth::absolute(2))
                .unwrap();
            let original = series.to_atom();
            let order = series.absolute_order();
            series.normalize_trailing_coefficient();
            assert_eq!(series.get_trailing_coefficient(), coefficient);
            assert_eq!(series.to_atom(), original);
            assert_eq!(series.absolute_order(), order);
        }
    }
}

#[cfg(test)]
mod puiseux_tests {
    use crate::{
        atom::{Atom, AtomCore},
        parse,
        poly::series::SeriesDepth,
        symbol,
    };

    #[test]
    fn fractional_product_and_laurent_series_have_correct_coefficients() {
        let x = symbol!("puiseux_precision::x");
        let s = parse!("puiseux_precision::x^(1/3)*(1+puiseux_precision::x)^(1/2)")
            .series(x, 0, SeriesDepth::absolute((7, 3)))
            .unwrap();
        for (exponent, coefficient) in [((1, 3), (1, 1)), ((4, 3), (1, 2)), ((7, 3), (-1, 8))] {
            assert_eq!(s.coefficient(exponent.into()), Some(Atom::num(coefficient)));
        }
        let square = (&s * &s).map_coeff(|a| a.expand());
        assert_eq!(square.coefficient((2, 3).into()), Some(Atom::num(1)));
        assert_eq!(square.coefficient((5, 3).into()), Some(Atom::num(1)));
        assert_eq!(square.coefficient((8, 3).into()), Some(Atom::Zero));
        let pole = parse!("puiseux_precision::x^(-1/3)*(1+puiseux_precision::x)")
            .series(x, 0, SeriesDepth::absolute((2, 3)))
            .unwrap();
        assert_eq!(pole.coefficient((-1, 3).into()), Some(Atom::num(1)));
        assert_eq!(pole.coefficient((2, 3).into()), Some(Atom::num(1)));
    }

    #[test]
    fn fractional_depth_at_nonzero_centre_and_integer_control() {
        let x = symbol!("puiseux_precision::x");
        for depth in [SeriesDepth::absolute((7, 3)), SeriesDepth::absolute(3)] {
            let s = parse!("puiseux_precision::x^2")
                .series(x, 2, depth)
                .unwrap();
            assert_eq!(s.coefficient(0.into()), Some(Atom::num(4)));
            assert_eq!(s.coefficient(1.into()), Some(Atom::num(4)));
            assert_eq!(s.coefficient(2.into()), Some(Atom::num(1)));
            assert_eq!(s.coefficient((1, 3).into()), Some(Atom::Zero));
        }
    }
}

#[cfg(test)]
mod order_tests {
    use std::sync::Arc;

    use crate::{
        atom::{Atom, AtomCore},
        parse,
        poly::series::{Series, SeriesDepth},
        symbol,
    };

    #[test]
    fn functions_keep_the_absolute_order_of_a_series_without_constant_term() {
        use crate::domains::atom::AtomField;

        let x = symbol!("series_order::x");
        let field = AtomField {
            statistical_zero_test: false,
            ..AtomField::new()
        };
        let info = Series::new(&field, None, Arc::new(x.into()), Atom::num(0), 6.into());
        // x + a*x^2 + O(x^7)
        let s = info.monomial(Atom::num(1), 1.into())
            + info.monomial(parse!("series_order::a"), 2.into());
        assert_eq!(s.absolute_order(), 7);

        for (f, result) in [
            ("exp", s.exp().unwrap()),
            ("sin", s.sin().unwrap()),
            ("cos", s.cos().unwrap()),
        ] {
            // the constant term of the function is exact, so it does not limit the order
            assert_eq!(result.absolute_order(), 7, "{f}");
            let expected =
                parse!(format!("{f}(series_order::x+series_order::a*series_order::x^2)").as_str())
                    .series(x, 0, SeriesDepth::absolute(6))
                    .unwrap();
            assert_eq!(
                result.to_atom().expand(),
                expected.to_atom().expand(),
                "{f}"
            );
        }
    }

    #[test]
    fn truncated_powers_match_truncated_full_powers() {
        let x = symbol!("series_order::x");
        let p = parse!(
            "series_order::a*series_order::x+series_order::b*series_order::x^2+series_order::x^(5/2)"
        )
        .series(x, 0, SeriesDepth::absolute(6))
        .unwrap();
        let max_order = p.absolute_order();
        assert_eq!(max_order, 7);

        let powers = p.truncated_powers(10);
        // p^7 vanishes below x^7, and the higher powers are not computed
        assert_eq!(powers.len(), 7);
        assert!(powers.last().unwrap().is_zero());

        let mut full = p.clone();
        for (i, power) in powers.iter().enumerate() {
            if i > 0 {
                full = &full * &p;
            }
            let mut expected = full.clone();
            expected.truncate_absolute_order(max_order.clone());
            assert_eq!(
                power.to_atom().expand(),
                expected.to_atom().expand(),
                "p^{}",
                i + 1
            );
            if !power.is_zero() {
                assert_eq!(power.absolute_order(), max_order, "p^{}", i + 1);
            }
        }
    }

    #[test]
    fn reciprocal_with_symbolic_coefficients_matches_recurrence() {
        // The powers in the reciprocal used to be computed far beyond the order of
        // the result, which made the unexpanded coefficients grow exponentially faster.
        let x = symbol!("series_order::x");
        let depth = 14;
        let s = parse!(
            "1/(1-series_order::a*series_order::x-series_order::b*series_order::x^2-series_order::c*series_order::x^3)"
        )
        .series(x, 0, SeriesDepth::absolute(depth))
        .unwrap();

        // g_n = a g_{n-1} + b g_{n-2} + c g_{n-3}
        let f = ["a", "b", "c"].map(|v| parse!(format!("series_order::{v}").as_str()));
        let mut g = vec![Atom::num(1)];
        for n in 1..=depth as usize {
            let terms = (1..=3.min(n))
                .map(|k| &f[k - 1] * &g[n - k])
                .collect::<Vec<_>>();
            g.push(Atom::sum(terms).expand());
        }
        for (n, gn) in g.iter().enumerate() {
            let coefficient = s.coefficient((n as i64).into()).unwrap();
            assert_eq!(coefficient.expand(), *gn, "x^{n}");
        }
    }

    #[test]
    fn powers_of_laurent_series_keep_their_relative_order() {
        // The powers in rpow are truncated at the absolute order of the normalized
        // series 1 + cc, which is the relative order of the base, not its absolute order.
        let x = symbol!("series_order::x");
        let base = parse!("series_order::x^-1+series_order::a+series_order::b*series_order::x")
            .series(x, 0, SeriesDepth::absolute(6))
            .unwrap();
        for (power, equivalent) in [
            (
                (-1, 1),
                "series_order::x/(1+series_order::a*series_order::x+series_order::b*series_order::x^2)",
            ),
            (
                (1, 2),
                "series_order::x^(-1/2)*(1+series_order::a*series_order::x+series_order::b*series_order::x^2)^(1/2)",
            ),
        ] {
            let result = base.rpow(power.into()).unwrap();
            assert_eq!(result.relative_order(), base.relative_order(), "{power:?}");
            let mut expected = parse!(equivalent)
                .series(x, 0, SeriesDepth::absolute(10))
                .unwrap();
            expected.truncate_absolute_order(result.absolute_order());
            assert_eq!(
                result.to_atom().expand(),
                expected.to_atom().expand(),
                "{power:?}"
            );
        }
    }
}
