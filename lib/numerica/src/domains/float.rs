//! Floating-point numbers and traits.

use std::{
    fmt::{Debug, Display, LowerExp},
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Sub, SubAssign},
};

use rand::Rng;

use super::{integer::Integer, rational::Rational};

mod complex;
mod double;
mod error;
mod field;
mod fixed;
mod interval;
mod limbs;
mod magnitude;
mod multiprecision;
mod native;
#[cfg(feature = "python")]
mod python;
mod rational;
mod serialization;
mod simd;
mod tracked;

#[cfg(test)]
mod complex_tests;
#[cfg(test)]
mod tests;

pub use super::backend::float::RoundingDirection;
pub use complex::Complex;
pub use double::DoubleFloat;
pub use error::ErrorPropagatingFloat;
pub use field::{FloatComparisonError, FloatField};
pub use fixed::{FixedFloat, FixedFloatError, Float128, Float192, Float256, Float256Error};
pub use interval::{ComplexBall, RealBall};
pub use magnitude::Magnitude;
pub use multiprecision::Float;
pub use native::F64;
#[cfg(feature = "python")]
pub use python::{
    PythonComplexFloat, PythonFloat, PythonMultiPrecisionComplex, PythonMultiPrecisionFloat,
    register_python_floats,
};
pub use tracked::{ErrorQuality, TrackedComplex, TrackedComponentPrecision, TrackedPrecision};

#[deprecated(note = "Use Numeric instead")]
pub use Numeric as FloatLike;

/// Arithmetic and precision operations for exact and approximate numeric values.
///
/// Supports exact values such as [Rational] and `Complex<Rational>`, floating-point
/// numbers such as [Float], and composite domains including dual numbers, intervals,
/// and SIMD vectors.
pub trait Numeric:
    PartialEq
    + Clone
    + Debug
    + LowerExp
    + Display
    + std::ops::Neg<Output = Self>
    + Add<Self, Output = Self>
    + Sub<Self, Output = Self>
    + Mul<Self, Output = Self>
    + Div<Self, Output = Self>
    + for<'a> Add<&'a Self, Output = Self>
    + for<'a> Sub<&'a Self, Output = Self>
    + for<'a> Mul<&'a Self, Output = Self>
    + for<'a> Div<&'a Self, Output = Self>
    + for<'a> AddAssign<&'a Self>
    + for<'a> SubAssign<&'a Self>
    + for<'a> MulAssign<&'a Self>
    + for<'a> DivAssign<&'a Self>
    + AddAssign<Self>
    + SubAssign<Self>
    + MulAssign<Self>
    + DivAssign<Self>
{
    /// Compare ordered scalar values. Non-scalar types may return `None`.
    #[inline]
    fn real_cmp(&self, _other: &Self) -> Option<std::cmp::Ordering> {
        None
    }

    /// Return true if conjugation leaves every represented value unchanged. False may mean unknown.
    #[inline]
    fn is_self_conjugate(&self) -> bool {
        false
    }

    /// Return a known real sign, or `None` when it cannot be established.
    #[inline]
    fn real_sign(&self) -> Option<std::cmp::Ordering> {
        None
    }

    /// Classify a scalar float for exceptional-value handling.
    /// Return `None` for domains without a scalar floating-point classification,
    /// such as complex numbers, SIMD vectors, or exact types.
    #[inline]
    fn real_classify(&self) -> Option<std::num::FpCategory> {
        None
    }

    /// Request scaled arithmetic for zero, subnormal or non-finite intermediates.
    /// The default opts out of scalar range guards (for example for exact types
    /// or types with multiple independently scaled components).
    #[inline]
    fn needs_rescaling(&self) -> bool {
        false
    }

    /// Whether this value carries an explicit nonzero uncertainty estimate.
    /// Ordinary floating point values do not store such an estimate.
    fn has_error(&self) -> bool {
        false
    }

    /// Whether this value is zero without any explicitly tracked uncertainty.
    fn is_exact_zero(&self) -> bool {
        self.is_fully_zero() && !self.has_error()
    }

    /// Whether arithmetic is known to be exact, so that products with a zero factor can be skipped.
    /// This is never true for floats, where zeros are signed and `0 * inf` is NaN.
    #[inline]
    fn has_exact_arithmetic() -> bool {
        false
    }

    /// Set this value from another value. May reuse memory.
    fn set_from(&mut self, other: &Self);

    /// Perform `(self * a) + b`.
    fn mul_add(&self, a: &Self, b: &Self) -> Self;
    /// Return the additive inverse of this value.
    fn neg(&self) -> Self;
    /// Construct zero using this value as a precision and shape template.
    fn zero(&self) -> Self;
    /// Construct a NaN, preserving this value's precision and component shape.
    /// Returns `None` for exact types, such as rationals, that cannot represent NaN.
    fn nan(&self) -> Option<Self> {
        None
    }
    /// Create a zero that should only be used as a temporary value,
    /// as for some types it may have wrong precision information.
    fn new_zero() -> Self;
    /// Construct one using this value as a precision and shape template.
    fn one(&self) -> Self;
    /// Raise this value to the nonnegative integer power `e`.
    fn pow(&self, e: u64) -> Self {
        pow_by_squaring(self, e)
    }

    /// Compute the algebraic square, without conjugation.
    #[inline]
    fn square(&self) -> Self {
        self.clone() * self
    }

    /// Raise this value to a signed integer power, inverting first for negative powers.
    #[inline]
    fn pow_signed(&self, e: i64) -> Self {
        if e < 0 {
            self.inv().pow(e.unsigned_abs())
        } else {
            self.pow(e as u64)
        }
    }

    /// Compute the multiplicative inverse, `1 / self`.
    fn inv(&self) -> Self;

    /// Convert `a` using this value's precision and shape, rounding if needed.
    fn from_usize(&self, a: usize) -> Self;
    /// Convert `a` using this value's precision and shape, rounding if needed.
    fn from_i64(&self, a: i64) -> Self;

    /// Get the number of precise binary digits.
    fn get_precision(&self) -> u32;
    /// Set the working precision to `precision` binary digits. Types that loosely track
    /// their precision discard the tracked loss, whereas certified enclosures stay valid.
    /// The value is rounded when the precision is lowered. Types with a fixed precision
    /// ignore this call.
    fn set_precision(&mut self, precision: u32);
    /// Return the relative roundoff scale, typically `2^-precision`, or zero for exact types.
    fn get_epsilon(&self) -> f64;
    /// Return true iff the precision is fixed, or false
    /// if the precision is changed dynamically.
    fn fixed_precision(&self) -> bool;

    /// Sample a point on the interval [0, 1].
    fn sample_unit<R: Rng + ?Sized>(&self, rng: &mut R) -> Self;

    /// Return true if the number is exactly equal to zero (in all components).
    fn is_fully_zero(&self) -> bool;
}

/// Conjugation for numeric types, including exact values without elementary functions.
///
/// For dual numbers, conjugate every coefficient, including the derivatives.
pub trait Conjugate: Numeric {
    /// Return the complex conjugate.
    fn conjugate(&self) -> Self;

    /// Compute `self * conjugate(self)`, preserving the numeric domain.
    /// Use [ElementaryFunctions::norm] for the magnitude to avoid overflow in the square.
    #[inline]
    fn norm_squared(&self) -> Self {
        self.clone() * self.conjugate()
    }
}

fn pow_by_squaring<T: Numeric>(base: &T, mut e: u64) -> T {
    if e == 0 {
        return base.one();
    }

    // Start with the first selected power to preserve precision and signed zeros.
    let mut power = base.clone();
    while e & 1 == 0 {
        power = power.square();
        e >>= 1;
    }
    if e == 1 {
        return power;
    }
    let mut result = power.clone();
    while e > 1 {
        power = power.square();
        e >>= 1;
        if e & 1 != 0 {
            result *= &power;
        }
    }
    result
}

#[deprecated(note = "Use Scalar instead")]
pub use Scalar as SingleFloat;

/// A number that behaves like a single number (excluding simd-like types).
pub trait Scalar: Numeric {
    /// Test whether the value is zero; dual numbers check only their primal component.
    fn is_zero(&self) -> bool;
    /// Test whether the value is one; dual numbers check only their primal component.
    fn is_one(&self) -> bool;
    /// Test whether the value is finite; dual numbers check only their primal component.
    fn is_finite(&self) -> bool;
    /// Convert a rational to a float with the same precision as the current float.
    fn from_rational(&self, rat: &Rational) -> Self;
}

#[deprecated(note = "Use RealScalar instead")]
pub use RealScalar as RealLike;

/// A number that can be converted to a `usize`, `f64`, or rounded to the nearest integer (excluding complex numbers).
pub trait RealScalar: Scalar {
    /// Convert to `usize`, clamping to the range of `usize` if necessary.
    fn to_usize_clamped(&self) -> usize;
    /// Convert to `f64`, rounding to the nearest representable value.
    fn to_f64(&self) -> f64;

    /// Estimate the absolute value as a nonnegative, upward-rounded magnitude.
    ///
    /// The default bounds the result of conversion to `f64`. Custom types with
    /// greater precision or a wider exponent range must override it to avoid
    /// losing low bits or underflowing to zero during that conversion. Built-in
    /// `Float` reads its backend representation directly; `RealBall` bounds the
    /// absolute value of every point in the ball, including its radius.
    #[inline]
    fn absolute_magnitude(&self) -> Magnitude {
        Magnitude::from_f64(self.to_f64())
    }

    /// Bound the absolute value from below for use in denominators.
    ///
    /// The default assumes `absolute_magnitude` rounds a point value upward
    /// once. Types returning a looser upper bound must override this method.
    /// For intervals, this bounds the absolute value of the closest point to zero.
    #[inline]
    fn absolute_magnitude_lower(&self) -> Magnitude {
        self.absolute_magnitude().next_down()
    }

    /// Absolute rounding floor for operations that produce a nonzero value.
    /// Domains with subnormal numbers override this with half their smallest
    /// positive spacing; relative epsilon alone is insufficient near underflow.
    #[inline]
    fn minimum_roundoff(&self) -> Magnitude {
        Magnitude::ZERO
    }

    /// Round the exact value to the nearest integer. The floating-point types
    /// break ties to even, like MPFR; [`Rational`] breaks them away from zero.
    fn round_to_nearest_integer(&self) -> Integer;

    /// Construct zero with a binary precision hint, where supported.
    fn zero_with_prec_hint(prec: u32) -> Self {
        let mut zero = Self::new_zero();
        zero.set_precision(prec);
        zero
    }

    /// Multiply by `rhs`, using `coefficient` as a hint for the integer value
    /// represented by `self`. The value and precision match `self.clone() * rhs`,
    /// including when converting the coefficient to `self` rounded its value.
    fn mul_integer_coefficient(&self, rhs: &Self, _coefficient: &Integer) -> Self {
        self.clone() * rhs
    }

    /// Divide and round to the nearest integer, with the same precision and
    /// rounding convention as `(self.clone() / rhs).round_to_nearest_integer()`.
    /// Implementations may avoid computing fractional digits that cannot affect
    /// the rounded integer.
    fn div_round_to_nearest_integer(&self, rhs: &Self) -> Integer {
        (self.clone() / rhs).round_to_nearest_integer()
    }
}

/// A float that can be constructed without any parameters, such as `f64` (excluding multi-precision floats).
pub trait Constructible: Numeric {
    /// Construct one without a precision or shape template.
    fn new_one() -> Self;
    /// Convert `a` without a precision or shape template, rounding if needed.
    fn new_from_usize(a: usize) -> Self;
    /// Convert `a` without a precision or shape template, rounding if needed.
    fn new_from_i64(a: i64) -> Self;
    /// Sample a point on the interval [0, 1].
    fn new_sample_unit<R: Rng + ?Sized>(rng: &mut R) -> Self;
}

/// A float that has a fixed finite precision, such as `f64` (excluding multi-precision floats).
pub trait FixedPrecision {
    /// The number of binary digits in the mantissa.
    const BINARY_PRECISION: usize;
    /// The (rounded) number of decimal digits in the mantissa.
    const DECIMAL_PRECISION: usize = Self::BINARY_PRECISION
        .saturating_mul(30103)
        .saturating_add(99999)
        / 100000;
}

#[deprecated(note = "Use ElementaryFunctions instead")]
pub use ElementaryFunctions as Real;

/// Elementary functions, mathematical constants, and magnitudes
/// for real, complex, and composite numeric types.
pub trait ElementaryFunctions: Numeric {
    /// The constant π, 3.1415926535...
    fn pi(&self) -> Self;
    /// Euler's number, 2.7182818...
    fn e(&self) -> Self;
    /// The Euler-Mascheroni constant, 0.5772156649...
    fn euler(&self) -> Self;
    /// The golden ratio, 1.6180339887...
    fn phi(&self) -> Self;
    /// The imaginary unit, if it exists.
    fn i(&self) -> Option<Self>;

    /// Return the complex conjugate. Retained for existing implementations.
    #[deprecated(note = "Use Conjugate::conjugate instead")]
    fn conj(&self) -> Self;

    /// The absolute value, or magnitude, of a number.
    fn norm(&self) -> Self;

    /// Magnitude of a pair, avoiding unnecessary overflow and underflow.
    #[inline]
    fn hypot(&self, other: &Self) -> Self {
        let (mut a, mut b) = (self.norm(), other.norm());

        match a.real_cmp(&b) {
            Some(std::cmp::Ordering::Less) => std::mem::swap(&mut a, &mut b),
            Some(_) => {}
            None => return (self.clone() * self + other.clone() * other).sqrt(),
        }

        if b.is_fully_zero() {
            return a;
        }

        let one = if a.get_precision() >= b.get_precision() {
            a.one()
        } else {
            b.one()
        };

        let r = b / &a;
        a * (one + r.clone() * r).sqrt()
    }

    /// Absolute value with the sign of `sign`, including signed zero where supported.
    #[inline]
    fn copy_sign(&self, sign: &Self) -> Self {
        if sign.real_cmp(&sign.zero()) == Some(std::cmp::Ordering::Less) {
            -self.norm()
        } else {
            self.norm()
        }
    }

    /// Compute log(1 + self), retaining small increments lost when adding one.
    #[inline]
    fn log1p(&self) -> Self {
        if self.is_fully_zero() {
            return self.clone();
        }
        if self.needs_rescaling() && self.real_cmp(&self.one()) == Some(std::cmp::Ordering::Greater)
        {
            return self.log();
        }
        // log(1+x) = 2 asinh(x / (2 sqrt(1+x))). This also avoids
        // cancellation-induced precision loss in dynamically sized floats.
        let two = self.from_usize(2);
        (self.clone() / (self.one() + self).sqrt() / &two).asinh() * two
    }

    /// Optional component-uncertainty handling for the principal complex square
    /// root near its branch cut. Return replacement real and imaginary components,
    /// or `None` to use the ordinary complex formula. Scalar domains without
    /// explicit uncertainty need not override this hook.
    #[inline]
    fn sqrt_complex_branch_cut(&self, _imaginary: &Self) -> Option<(Self, Self)> {
        None
    }

    /// Compute the square root.
    fn sqrt(&self) -> Self;
    /// Compute the natural logarithm.
    fn log(&self) -> Self;
    /// Compute the exponential, `e^self`.
    fn exp(&self) -> Self;
    /// Compute `exp(self) - 1`; override the default to retain accuracy near zero.
    #[inline]
    fn expm1(&self) -> Self {
        self.exp() - self.one()
    }

    /// Compute the sine, with angles in radians.
    fn sin(&self) -> Self;
    /// Compute the cosine, with angles in radians.
    fn cos(&self) -> Self;
    /// Compute the sine and cosine, in that order, with angles in radians.
    #[inline]
    fn sin_cos(&self) -> (Self, Self) {
        (self.sin(), self.cos())
    }

    /// Compute the tangent, with angles in radians.
    fn tan(&self) -> Self;
    /// Compute the inverse sine, returning an angle in radians.
    fn asin(&self) -> Self;
    /// Compute the inverse cosine, returning an angle in radians.
    fn acos(&self) -> Self;
    /// Compute the arctangent of `self / x` in radians, with quadrant correction for real scalars.
    fn atan2(&self, x: &Self) -> Self;
    /// Compute the hyperbolic sine.
    fn sinh(&self) -> Self;
    /// Compute the hyperbolic cosine.
    fn cosh(&self) -> Self;
    /// Compute the hyperbolic tangent.
    fn tanh(&self) -> Self;
    /// Reciprocal hyperbolic cosine, without overflowing an intermediate cosh.
    #[inline]
    fn sech(&self) -> Self {
        // Split the exponential so that rounding exp(-|x|) to zero does not
        // discard a representable subnormal value of 2 exp(-|x|).
        let e = (-self.norm() / self.from_usize(2)).exp();
        let e2 = e.clone() * &e;
        (e.clone() + &e) * e / (e2.one() + e2.clone() * e2)
    }

    /// Reciprocal hyperbolic sine, retaining accuracy near zero and at infinity.
    #[inline]
    fn csch(&self) -> Self {
        self.sech() / self.tanh()
    }

    /// Compute the inverse hyperbolic sine.
    fn asinh(&self) -> Self;
    /// Compute the inverse hyperbolic cosine.
    fn acosh(&self) -> Self;
    /// Compute the inverse hyperbolic tangent.
    fn atanh(&self) -> Self;
    /// Compute `self` raised to the power of `e`, where `e` is a float of the same type.
    fn powf(&self, e: &Self) -> Self;
}
