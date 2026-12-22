use std::{
    fmt::{self, Display, Formatter},
    hash::Hash,
};

use xprec::Df64;

use crate::{
    domains::{RealEmbedding, RingOps, Set, integer::Integer},
    printer::{self, NumberLayout, NumberOptions, NumberState, PrintMode, Printed},
};

use super::{
    Complex, DoubleFloat, ErrorPropagatingFloat, F64, FixedFloat, Float, Numeric, RealBall, Scalar,
};
use crate::domains::{
    EuclideanDomain, Field, InternalOrdering, Ring, RingPrinter, SampleableRing, SelfRing,
};

/// An error encountered while comparing floating-point values through their
/// real embedding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatComparisonError {
    /// At least one value is NaN or infinite.
    NonFinite,
    /// At least one value has a nonzero imaginary component.
    NonReal,
    /// The available enclosures overlap, so their order cannot be certified.
    OverlappingIntervals,
}

impl Display for FloatComparisonError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => f.write_str("cannot compare a non-finite floating-point value"),
            Self::NonReal => f.write_str("cannot compare a non-real floating-point value"),
            Self::OverlappingIntervals => {
                f.write_str("cannot certify the order of overlapping intervals")
            }
        }
    }
}

impl std::error::Error for FloatComparisonError {}

impl printer::legacy::PrintOptions {
    fn write_float(
        &self,
        value: &impl Scalar,
        state: printer::legacy::PrintState,
        out: &mut impl fmt::Write,
    ) -> Result<bool, fmt::Error> {
        self.write_float_literal(state, out, |opts, _, out| {
            opts.write_float(value, self.mode, state.into(), out)
        })
    }

    fn write_float_literal(
        &self,
        state: printer::legacy::PrintState,
        out: &mut impl fmt::Write,
        write: impl FnOnce(
            &NumberOptions,
            NumberLayout,
            &mut dyn fmt::Write,
        ) -> Result<Printed<()>, fmt::Error>,
    ) -> Result<bool, fmt::Error> {
        let power = state.in_exp || state.in_exp_base;
        let layout = NumberLayout {
            group_sum: state.in_product || power,
            group_product: power,
            color: self.color_builtin_symbols,
        };
        let digits = |out: &mut dyn fmt::Write| {
            write(&NumberOptions::from(self), layout, out).map(|r| r.suppressed_unit)
        };
        if self.mode.is_mathml() {
            state.write_mathml_literal(out, |text| digits(text))
        } else {
            digits(out)
        }
    }
}

impl NumberOptions {
    pub(crate) fn write_float(
        &self,
        value: &impl Scalar,
        mode: PrintMode,
        state: NumberState,
        out: &mut dyn fmt::Write,
    ) -> Result<Printed<()>, fmt::Error> {
        if state.suppress_one && !value.has_error() {
            // For dual numbers is_one only tests the primal component.
            if value.is_one() && *value == value.one() {
                return state.write_unit(false, out);
            }
            if value.real_sign().is_none_or(|s| s.is_lt()) && *value == -value.one() {
                return state.write_unit(true, out);
            }
        }
        let digits = |f: &mut dyn fmt::Write| match (self.precision, state.signed) {
            (Some(p), true) => write!(f, "{value:+.p$}"),
            (Some(p), false) => write!(f, "{value:.p$}"),
            (None, true) => write!(f, "{value:+}"),
            (None, false) => write!(f, "{value}"),
        };
        let (open, close) = match mode {
            PrintMode::Mathematica => ("*^", ""),
            PrintMode::Latex => (r"\cdot 10^{", "}"),
            PrintMode::Typst => (" dot 10^(", ")"),
            _ => return digits(out).map(|_| Printed::shown(())),
        };
        let mut text = String::new();
        digits(&mut text)?;
        if let Some((mantissa, power)) = text.split_once('e') {
            write!(out, "{mantissa}{open}{power}{close}")?;
        } else {
            out.write_str(&text)?;
        }
        Ok(Printed::shown(()))
    }
}

/// A field of floating point type `T`. For `f64` fields, use [`FloatField<F64>`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "bincode", derive(bincode::Encode, bincode::Decode))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FloatField<T> {
    rep: T,
}

impl<T> FloatField<T> {
    pub fn from_rep(rep: T) -> Self {
        FloatField { rep }
    }

    pub fn get_rep(&self) -> &T {
        &self.rep
    }
}

impl Default for FloatField<F64> {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for FloatField<DoubleFloat> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> Default for FloatField<FixedFloat<N>> {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for FloatField<Complex<F64>> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> Default for FloatField<Complex<FixedFloat<N>>> {
    fn default() -> Self {
        Self::new()
    }
}

impl FloatField<F64> {
    pub const fn new() -> Self {
        FloatField { rep: F64(0.) }
    }
}

impl FloatField<DoubleFloat> {
    pub const fn new() -> Self {
        FloatField {
            rep: DoubleFloat(Df64::new(0.)),
        }
    }
}

impl<const N: usize> FloatField<FixedFloat<N>> {
    pub const fn new() -> Self {
        FloatField {
            rep: FixedFloat::ZERO,
        }
    }
}

impl FloatField<Complex<F64>> {
    pub const fn new() -> Self {
        FloatField {
            rep: Complex::new(F64(0.), F64(0.)),
        }
    }
}

impl<const N: usize> FloatField<Complex<FixedFloat<N>>> {
    pub const fn new() -> Self {
        FloatField {
            rep: Complex::new(FixedFloat::ZERO, FixedFloat::ZERO),
        }
    }
}

impl FloatField<Float> {
    pub fn new(prec: u32) -> Self {
        FloatField {
            rep: Float::new(prec),
        }
    }
}

impl<T> Display for FloatField<T> {
    fn fmt(&self, _: &mut Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

impl<T: Scalar + Hash + Eq + InternalOrdering> Set for FloatField<T> {
    type Element = T;

    #[inline(always)]
    fn size(&self) -> Option<Integer> {
        None
    }
}

impl<T: Scalar + Hash + Eq + InternalOrdering> RingOps<T> for FloatField<T> {
    #[inline(always)]
    fn add(&self, a: T, b: T) -> Self::Element {
        a + b
    }

    #[inline(always)]
    fn sub(&self, a: T, b: T) -> Self::Element {
        a - b
    }

    #[inline(always)]
    fn mul(&self, a: T, b: T) -> Self::Element {
        a * b
    }

    #[inline(always)]
    fn add_assign(&self, a: &mut Self::Element, b: T) {
        *a += b;
    }

    #[inline(always)]
    fn sub_assign(&self, a: &mut Self::Element, b: T) {
        *a -= b;
    }

    #[inline(always)]
    fn mul_assign(&self, a: &mut Self::Element, b: T) {
        *a *= b;
    }

    #[inline(always)]
    fn add_mul_assign(&self, a: &mut Self::Element, b: T, c: T) {
        // a += b * c
        *a = b.mul_add(&c, a);
    }

    #[inline(always)]
    fn sub_mul_assign(&self, a: &mut Self::Element, b: T, c: T) {
        // a -= b * c
        *a = b.mul_add(&(-c), a);
    }

    #[inline(always)]
    fn neg(&self, a: T) -> Self::Element {
        -a
    }
}

impl<T: Scalar + Hash + Eq + InternalOrdering> RingOps<&T> for FloatField<T> {
    #[inline(always)]
    fn add(&self, a: &T, b: &T) -> Self::Element {
        a.clone() + b.clone()
    }

    #[inline(always)]
    fn sub(&self, a: &T, b: &T) -> Self::Element {
        a.clone() - b.clone()
    }

    #[inline(always)]
    fn mul(&self, a: &Self::Element, b: &T) -> Self::Element {
        a.clone() * b.clone()
    }

    #[inline(always)]
    fn add_assign(&self, a: &mut Self::Element, b: &T) {
        *a += b;
    }

    #[inline(always)]
    fn sub_assign(&self, a: &mut Self::Element, b: &T) {
        *a -= b;
    }

    #[inline(always)]
    fn mul_assign(&self, a: &mut Self::Element, b: &T) {
        *a *= b;
    }

    #[inline(always)]
    fn add_mul_assign(&self, a: &mut Self::Element, b: &T, c: &T) {
        // a += b * c
        *a = b.mul_add(c, a);
    }

    #[inline(always)]
    fn sub_mul_assign(&self, a: &mut Self::Element, b: &T, c: &T) {
        // a -= b * c
        *a = b.mul_add(&-c.clone(), a);
    }

    #[inline(always)]
    fn neg(&self, a: &Self::Element) -> Self::Element {
        -a.clone()
    }
}

impl<T: Scalar + Hash + Eq + InternalOrdering> Ring for FloatField<T> {
    #[inline(always)]
    fn zero(&self) -> Self::Element {
        self.rep.zero()
    }

    #[inline(always)]
    fn one(&self) -> Self::Element {
        self.rep.one()
    }

    #[inline(always)]
    fn nth(&self, n: impl Into<Integer>) -> Self::Element {
        self.rep.from_rational(&super::Rational::from(n))
    }

    #[inline(always)]
    fn pow(&self, b: &Self::Element, e: u64) -> Self::Element {
        b.pow(e)
    }

    #[inline(always)]
    fn is_zero(&self, a: &Self::Element) -> bool {
        a.is_exact_zero()
    }

    #[inline(always)]
    fn is_one(&self, a: &Self::Element) -> bool {
        a.is_one() && !a.has_error()
    }

    #[inline(always)]
    fn one_is_gcd_unit() -> bool {
        true
    }

    #[inline(always)]
    fn characteristic(&self) -> Integer {
        0.into()
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        if a.is_zero() { None } else { Some(a.inv()) }
    }

    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        Some(a.clone() / b)
    }

    #[inline(always)]
    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &printer::legacy::PrintOptions,
        state: printer::legacy::PrintState,
        f: &mut W,
    ) -> Result<bool, fmt::Error> {
        opts.write_float(element, state, f)
    }

    #[inline(always)]
    fn printer<'a>(&'a self, element: &'a Self::Element) -> RingPrinter<'a, Self> {
        RingPrinter::new(self, element)
    }
}

impl<T: Scalar + Hash + Eq + InternalOrdering> SampleableRing for FloatField<T> {
    type SamplingPolicy = std::ops::RangeInclusive<i64>;

    #[inline(always)]
    fn sample<R: rand::RngCore + ?Sized>(
        &self,
        rng: &mut R,
        policy: &Self::SamplingPolicy,
    ) -> Self::Element {
        self.sample_small_integer(rng, policy.clone())
    }
}

macro_rules! impl_real_embedding_for_float {
    ($($(const $n:ident =>)? $t:ty),* $(,)?) => {
        $(
            impl $(<const $n: usize>)? RealEmbedding for FloatField<$t> {
                type Error = FloatComparisonError;

                fn try_sign(
                    &self,
                    a: &Self::Element,
                ) -> Result<std::cmp::Ordering, Self::Error> {
                    if !a.is_finite() {
                        return Err(FloatComparisonError::NonFinite);
                    }
                    a.partial_cmp(&a.zero())
                        .ok_or(FloatComparisonError::NonFinite)
                }

                fn try_cmp(
                    &self,
                    a: &Self::Element,
                    b: &Self::Element,
                ) -> Result<std::cmp::Ordering, Self::Error> {
                    if !a.is_finite() || !b.is_finite() {
                        return Err(FloatComparisonError::NonFinite);
                    }
                    a.partial_cmp(b).ok_or(FloatComparisonError::NonFinite)
                }
            }
        )*
    };
}

impl_real_embedding_for_float!(F64, DoubleFloat, const N => FixedFloat<N>, Float);

macro_rules! impl_real_embedding_for_complex_float {
    ($($(const $n:ident =>)? $t:ty),* $(,)?) => {
        $(
            impl $(<const $n: usize>)? RealEmbedding for FloatField<Complex<$t>> {
                type Error = FloatComparisonError;

                fn try_sign(
                    &self,
                    a: &Self::Element,
                ) -> Result<std::cmp::Ordering, Self::Error> {
                    if !a.is_finite() {
                        return Err(FloatComparisonError::NonFinite);
                    }
                    let Some(real) = a.to_real() else {
                        return Err(FloatComparisonError::NonReal);
                    };
                    real.partial_cmp(&real.zero())
                        .ok_or(FloatComparisonError::NonFinite)
                }

                fn try_cmp(
                    &self,
                    a: &Self::Element,
                    b: &Self::Element,
                ) -> Result<std::cmp::Ordering, Self::Error> {
                    if !a.is_finite() || !b.is_finite() {
                        return Err(FloatComparisonError::NonFinite);
                    }
                    let (Some(a), Some(b)) = (a.to_real(), b.to_real()) else {
                        return Err(FloatComparisonError::NonReal);
                    };
                    a.partial_cmp(b).ok_or(FloatComparisonError::NonFinite)
                }
            }
        )*
    };
}

impl_real_embedding_for_complex_float!(F64, DoubleFloat, const N => FixedFloat<N>, Float);

fn try_cmp_real_balls(
    a: &RealBall,
    b: &RealBall,
) -> Result<std::cmp::Ordering, FloatComparisonError> {
    if !a.is_finite() || !b.is_finite() {
        return Err(FloatComparisonError::NonFinite);
    }
    if a.upper_bound() < b.lower_bound() {
        return Ok(std::cmp::Ordering::Less);
    }
    if a.lower_bound() > b.upper_bound() {
        return Ok(std::cmp::Ordering::Greater);
    }
    if Scalar::is_zero(&a.radius) && Scalar::is_zero(&b.radius) && a.center == b.center {
        return Ok(std::cmp::Ordering::Equal);
    }
    Err(FloatComparisonError::OverlappingIntervals)
}

impl RealEmbedding for FloatField<RealBall> {
    type Error = FloatComparisonError;

    fn try_sign(&self, a: &Self::Element) -> Result<std::cmp::Ordering, Self::Error> {
        try_cmp_real_balls(a, &a.zero())
    }

    fn try_cmp(
        &self,
        a: &Self::Element,
        b: &Self::Element,
    ) -> Result<std::cmp::Ordering, Self::Error> {
        try_cmp_real_balls(a, b)
    }
}

impl RealEmbedding for FloatField<Complex<RealBall>> {
    type Error = FloatComparisonError;

    fn try_sign(&self, a: &Self::Element) -> Result<std::cmp::Ordering, Self::Error> {
        if !a.is_finite() {
            return Err(FloatComparisonError::NonFinite);
        }
        let Some(real) = a.to_real() else {
            return Err(FloatComparisonError::NonReal);
        };
        try_cmp_real_balls(real, &real.zero())
    }

    fn try_cmp(
        &self,
        a: &Self::Element,
        b: &Self::Element,
    ) -> Result<std::cmp::Ordering, Self::Error> {
        if !a.is_finite() || !b.is_finite() {
            return Err(FloatComparisonError::NonFinite);
        }
        let (Some(a), Some(b)) = (a.to_real(), b.to_real()) else {
            return Err(FloatComparisonError::NonReal);
        };
        try_cmp_real_balls(a, b)
    }
}

impl SelfRing for F64 {
    #[inline(always)]
    fn is_zero(&self) -> bool {
        Scalar::is_zero(self)
    }

    #[inline(always)]
    fn is_one(&self) -> bool {
        Scalar::is_one(self)
    }

    #[inline(always)]
    fn format<W: std::fmt::Write>(
        &self,
        opts: &printer::legacy::PrintOptions,
        state: printer::legacy::PrintState,
        f: &mut W,
    ) -> Result<bool, fmt::Error> {
        opts.write_float(self, state, f)
    }
}

impl SelfRing for DoubleFloat {
    #[inline(always)]
    fn is_zero(&self) -> bool {
        Scalar::is_zero(self)
    }

    #[inline(always)]
    fn is_one(&self) -> bool {
        Scalar::is_one(self)
    }

    #[inline(always)]
    fn format<W: std::fmt::Write>(
        &self,
        opts: &printer::legacy::PrintOptions,
        state: printer::legacy::PrintState,
        f: &mut W,
    ) -> Result<bool, fmt::Error> {
        opts.write_float(&Float::from(*self), state, f)
    }
}

impl<const N: usize> SelfRing for FixedFloat<N> {
    #[inline(always)]
    fn is_zero(&self) -> bool {
        Scalar::is_zero(self)
    }

    #[inline(always)]
    fn is_one(&self) -> bool {
        Scalar::is_one(self)
    }

    #[inline(always)]
    fn format<W: std::fmt::Write>(
        &self,
        opts: &printer::legacy::PrintOptions,
        state: printer::legacy::PrintState,
        f: &mut W,
    ) -> Result<bool, fmt::Error> {
        opts.write_float(&self.to_float(), state, f)
    }
}

impl SelfRing for Float {
    #[inline(always)]
    fn is_zero(&self) -> bool {
        Scalar::is_zero(self)
    }

    #[inline(always)]
    fn is_one(&self) -> bool {
        Scalar::is_one(self)
    }

    #[inline(always)]
    fn format<W: std::fmt::Write>(
        &self,
        opts: &printer::legacy::PrintOptions,
        state: printer::legacy::PrintState,
        f: &mut W,
    ) -> Result<bool, fmt::Error> {
        opts.write_float(self, state, f)
    }
}

impl NumberOptions {
    fn complex_parts<T>(
        &self,
        real_zero: bool,
        imag_zero: bool,
        value: &Complex<T>,
        mode: PrintMode,
        layout: NumberLayout,
        mut state: NumberState,
        out: &mut dyn fmt::Write,
        write: impl Fn(&T, NumberState, &mut dyn fmt::Write) -> fmt::Result,
    ) -> Result<Printed<()>, fmt::Error> {
        let group = !imag_zero && (layout.group_product || layout.group_sum && !real_zero);
        state.suppress_one = false;
        if group {
            if state.signed {
                out.write_char('+')?;
            }
            out.write_char('(')?;
            state.signed = false;
        }
        if !real_zero || imag_zero {
            write(&value.re, state, out)?;
            state.signed = true;
        }
        if !imag_zero {
            write(&value.im, state, out)?;
            out.write_str(match mode {
                PrintMode::Symbolica if layout.color => "\x1b[35m𝑖\x1b[0m",
                PrintMode::Mathematica => "I",
                _ => "𝑖",
            })?;
        }
        if group {
            out.write_char(')')?;
        }
        Ok(Printed::shown(()))
    }
}

impl Complex<Float> {
    pub(crate) fn write_complex(
        &self,
        opts: &NumberOptions,
        mode: PrintMode,
        layout: NumberLayout,
        state: NumberState,
        out: &mut dyn fmt::Write,
    ) -> Result<Printed<()>, fmt::Error> {
        opts.complex_parts(
            Scalar::is_zero(&self.re),
            Scalar::is_zero(&self.im),
            self,
            mode,
            layout,
            state,
            out,
            |v, s, f| opts.write_float(v, mode, s, f).map(|_| ()),
        )
    }
}

impl Complex<ErrorPropagatingFloat<Float>> {
    pub(crate) fn write_complex(
        &self,
        opts: &NumberOptions,
        mode: PrintMode,
        layout: NumberLayout,
        state: NumberState,
        mut out: &mut dyn fmt::Write,
    ) -> Result<Printed<()>, fmt::Error> {
        if opts.lossless_floats && mode.is_symbolica() {
            if state.signed {
                out.write_char('+')?;
            }
            out.write_str("0f[")?;
            self.re.write_lossless_component(&mut out)?;
            out.write_char(';')?;
            self.im.write_lossless_component(&mut out)?;
            out.write_char(']')?;
            return Ok(Printed::shown(()));
        }
        opts.complex_parts(
            self.re.is_exact_zero(),
            self.im.is_exact_zero(),
            self,
            mode,
            layout,
            state,
            out,
            |v, s, f| {
                if v.get_num().is_fully_zero() {
                    f.write_str(if v.get_num().is_sign_negative() {
                        "-0."
                    } else if s.signed {
                        "+0."
                    } else {
                        "0."
                    })?;
                } else {
                    opts.write_float(v.get_num(), mode, s, f)?;
                }
                if opts.print_precision {
                    if let Some(p) = v.get_precision() {
                        write!(f, "`{p:.2}")?;
                    } else if v.get_error_magnitude().is_zero() {
                        f.write_char('`')?;
                    } else {
                        write!(f, "``{:.2}", v.get_accuracy())?;
                    }
                }
                Ok(())
            },
        )
    }
}

impl SelfRing for Complex<Float> {
    #[inline(always)]
    fn is_zero(&self) -> bool {
        Scalar::is_zero(&self.re) && Scalar::is_zero(&self.im)
    }

    #[inline(always)]
    fn is_one(&self) -> bool {
        Scalar::is_one(&self.re) && Scalar::is_zero(&self.im)
    }

    #[inline(always)]
    fn format<W: std::fmt::Write>(
        &self,
        opts: &printer::legacy::PrintOptions,
        state: printer::legacy::PrintState,
        f: &mut W,
    ) -> Result<bool, fmt::Error> {
        opts.write_float_literal(state, f, |numbers, layout, out| {
            self.write_complex(numbers, opts.mode, layout, state.into(), out)
        })
    }
}

impl SelfRing for Complex<ErrorPropagatingFloat<Float>> {
    #[inline(always)]
    fn is_zero(&self) -> bool {
        self.re.is_exact_zero() && self.im.is_exact_zero()
    }

    #[inline(always)]
    fn is_one(&self) -> bool {
        Scalar::is_one(&self.re) && !self.re.has_error() && self.im.is_exact_zero()
    }

    #[inline(always)]
    fn format<W: std::fmt::Write>(
        &self,
        opts: &crate::printer::legacy::PrintOptions,
        state: printer::legacy::PrintState,
        f: &mut W,
    ) -> Result<bool, fmt::Error> {
        opts.write_float_literal(state, f, |numbers, layout, out| {
            self.write_complex(numbers, opts.mode, layout, state.into(), out)
        })
    }
}

impl<T: Scalar + Hash + Eq + InternalOrdering> EuclideanDomain for FloatField<T> {
    #[inline(always)]
    fn rem(&self, a: &Self::Element, _: &Self::Element) -> Self::Element {
        a.zero()
    }

    #[inline(always)]
    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        (a.clone() / b, a.zero())
    }

    #[inline(always)]
    fn gcd(&self, a: &Self::Element, _: &Self::Element) -> Self::Element {
        a.one()
    }
}

impl<T: Scalar + Hash + Eq + InternalOrdering> Field for FloatField<T> {
    #[inline(always)]
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a.clone() / b
    }

    #[inline(always)]
    fn div_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a /= b;
    }

    #[inline(always)]
    fn inv(&self, a: &Self::Element) -> Self::Element {
        a.inv()
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use super::*;

    #[test]
    fn tracked_field_identities_require_exact_values() {
        let zero = ErrorPropagatingFloat::<Float>::exact_zero(100);
        let field = FloatField::from_rep(zero.clone());
        let uncertain_zero = ErrorPropagatingFloat::new_with_absolute_error(Float::new(100), 1e-10);
        let uncertain_unit =
            ErrorPropagatingFloat::new_with_absolute_error(Float::with_val(100, 1), 1e-10);
        assert!(field.is_zero(&zero));
        assert!(field.is_one(&field.one()));
        assert!(!field.is_zero(&uncertain_zero));
        assert!(!field.is_one(&uncertain_unit));
        assert!(field.try_inv(&uncertain_zero).is_none());

        let uncertain_complex_zero = Complex::new(zero.clone(), uncertain_zero.clone());
        let uncertain_complex_unit = Complex::new(uncertain_unit, zero.clone());
        let uncertain_imaginary_unit = Complex::new(field.one(), uncertain_zero);
        assert!(!SelfRing::is_zero(&uncertain_complex_zero));
        assert!(!SelfRing::is_one(&uncertain_complex_unit));
        assert!(!SelfRing::is_one(&uncertain_imaginary_unit));
        assert!(SelfRing::is_one(&Complex::new(field.one(), zero)));
    }

    #[test]
    fn real_float_embeddings_compare_finite_values() {
        let f64_field = FloatField::<F64>::new();
        assert_eq!(f64_field.try_cmp(&F64(1.0), &F64(2.0)), Ok(Ordering::Less));
        assert_eq!(
            f64_field.try_sign(&F64(f64::NAN)),
            Err(FloatComparisonError::NonFinite)
        );

        let double_field = FloatField::<DoubleFloat>::new();
        assert_eq!(
            double_field.try_sign(&double_field.nth(1)),
            Ok(Ordering::Greater)
        );

        let float_field = FloatField::<Float>::new(128);
        assert_eq!(
            float_field.try_sign(&float_field.nth(-1)),
            Ok(Ordering::Less)
        );
    }

    #[test]
    fn complex_float_embeddings_require_real_values() {
        let field = FloatField::<Complex<F64>>::new();
        let real = Complex::new(F64(1.0), F64(0.0));
        let non_real = Complex::new(F64(1.0), F64(1.0));

        assert_eq!(field.try_sign(&real), Ok(Ordering::Greater));
        assert_eq!(
            field.try_sign(&non_real),
            Err(FloatComparisonError::NonReal)
        );
    }

    #[test]
    fn real_ball_embedding_requires_disjoint_enclosures() {
        let precision = 128;
        let field = FloatField::from_rep(RealBall::exact(Float::new(precision)));
        let a = RealBall::from_bounds(Float::with_val(precision, 0), Float::with_val(precision, 2));
        let b = RealBall::from_bounds(Float::with_val(precision, 1), Float::with_val(precision, 3));
        let negative = RealBall::from_bounds(
            Float::with_val(precision, -2),
            Float::with_val(precision, -1),
        );

        assert_eq!(
            field.try_cmp(&a, &b),
            Err(FloatComparisonError::OverlappingIntervals)
        );
        assert_eq!(field.try_sign(&negative), Ok(Ordering::Less));
    }
}
