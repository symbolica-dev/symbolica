//! Defines polynomials and series.

#[cfg(feature = "polynomial_benchmark_capture")]
mod benchmark_capture;
#[cfg(test)]
mod coefficient_group_tests;
pub mod factor;
pub mod gcd;
pub mod groebner;
pub mod polynomial;
mod resultant;
pub use resultant::PolynomialResultant;
pub mod series;
pub mod univariate;

use std::borrow::Cow;
use std::cmp::Ordering::{self, Equal};
use std::fmt::{Debug, Display};
use std::hash::Hash;
use std::iter::Sum;
use std::ops::{Add as OpAdd, AddAssign, DerefMut, Div, Mul as OpMul, Neg, Rem, Sub};
use std::sync::Arc;

use ahash::HashMap;
use smallvec::{SmallVec, smallvec};
use smartstring::{LazyCompact, SmartString};

use crate::atom::{Atom, AtomCore, AtomView, Indeterminate, Symbol};
use crate::coefficient::{Coefficient, CoefficientView, ConvertToRing};
use crate::domains::atom::AtomField;
use crate::domains::factorized_rational_polynomial::{
    FactorizedRationalPolynomial, FromNumeratorAndFactorizedDenominator,
};
use crate::domains::integer::{Integer, gcd_signed, gcd_unsigned};
use crate::domains::rational::Rational;
use crate::domains::rational_polynomial::{FromNumeratorAndDenominator, RationalPolynomial};
use crate::domains::{EuclideanDomain, Ring, SelfRing};
use crate::parser::{Operator, Token};
use crate::printer::{PrintOptions, PrintState};
use crate::state::Workspace;

use self::factor::Factorize;
use self::gcd::PolynomialGCD;
use self::polynomial::MultivariatePolynomial;

pub(crate) const INLINED_EXPONENTS: usize = 6;

/// Zero-test cache, with one inline word for up to 64 coefficients.
struct NonZeroMask {
    words: SmallVec<[u64; 1]>,
}

impl NonZeroMask {
    fn new<F: Ring>(ring: &F, coefficients: &[F::Element]) -> Self {
        Self {
            words: coefficients
                .chunks(64)
                .map(|chunk| {
                    chunk.iter().enumerate().fold(0, |mask, (bit, c)| {
                        mask | (u64::from(!ring.is_zero(c)) << bit)
                    })
                })
                .collect(),
        }
    }

    /// Query the cached zero test for a coefficient slot.
    fn is_zero(&self, index: usize) -> bool {
        self.words[index / 64] & (1u64 << (index % 64)) == 0
    }
}

/// A polynomial coefficient that can be converted to a Symbolica expression using its ring.
pub trait CoefficientToExpression<R: Ring> {
    /// Write this coefficient as an expression to `out`.
    fn coefficient_to_expression(&self, ring: &R, out: &mut Atom);
}

impl<R: Ring, T> CoefficientToExpression<R> for T
where
    T: Clone + Into<Coefficient>,
{
    fn coefficient_to_expression(&self, _ring: &R, out: &mut Atom) {
        out.to_num(self.clone().into());
    }
}

/// Errors that can occur while converting expressions to polynomial representations.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum PolynomialConversionError {
    /// The requested polynomial variables are invalid, with an explanation.
    InvalidVariableMap(String),
    /// A negative power has an identically zero base after polynomial conversion.
    ZeroDenominator {
        /// The expression containing the zero denominator.
        expression: Atom,
    },
    /// An expression cannot be represented as a polynomial in the requested ring.
    PolynomialConversionFailed {
        /// The expression that could not be converted.
        expression: Atom,
        /// The underlying conversion failure.
        reason: String,
    },
    /// An expression cannot be represented as a rational polynomial.
    RationalPolynomialConversionFailed {
        /// The expression that could not be converted.
        expression: Atom,
        /// The underlying conversion failure.
        reason: String,
    },
    /// Conversion to a rational polynomial with a factorized denominator failed.
    FactorizedRationalPolynomialConversionFailed {
        /// The expression that could not be converted.
        expression: Atom,
        /// The underlying conversion failure.
        reason: String,
    },
}

/// Extract the signed integer content of an exponent, rewriting `base^exponent` as `base^(exponent/content)`.
/// The denominators are deliberately ignored: for example, the content of `2/3`
/// and `2/3+4/5*i` is `2`.
fn extract_integer_content_from_exponent<'a>(
    base: AtomView<'a>,
    exponent: AtomView<'_>,
) -> Option<(Atom, i64)> {
    let coefficient = match exponent {
        AtomView::Num(n) => n.get_coeff_view(),
        AtomView::Mul(m) => {
            let AtomView::Num(n) = m.get_coefficient()? else {
                return None;
            };
            n.get_coeff_view()
        }
        _ => return None,
    };

    let CoefficientView::Natural(nr, _dr, ni, _di) = coefficient else {
        return None;
    };

    let content = gcd_signed(nr, ni);
    if content == 0 || content > i64::MAX as u64 {
        return None;
    }

    let sign = if nr < 0 || nr == 0 && ni < 0 { -1 } else { 1 };
    let content = sign * content as i64;
    if content == 1 {
        return None;
    }

    let content_atom = Atom::num(content);
    Some((base.pow(exponent / content_atom.as_view()), content))
}

impl std::error::Error for PolynomialConversionError {}

impl std::fmt::Display for PolynomialConversionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PolynomialConversionError::InvalidVariableMap(e) => {
                write!(f, "invalid variable map: {e}")
            }
            PolynomialConversionError::ZeroDenominator { expression } => {
                write!(f, "zero denominator in {expression}")
            }
            PolynomialConversionError::PolynomialConversionFailed { expression, reason } => {
                write!(
                    f,
                    "could not convert {expression} to a polynomial: {reason}"
                )
            }
            PolynomialConversionError::RationalPolynomialConversionFailed {
                expression,
                reason,
            } => write!(
                f,
                "could not convert {expression} to a rational polynomial: {reason}"
            ),
            PolynomialConversionError::FactorizedRationalPolynomialConversionFailed {
                expression,
                reason,
            } => write!(
                f,
                "could not convert {expression} to a factorized rational polynomial: {reason}"
            ),
        }
    }
}

/// Describes an exponent of a variable in a polynomial.
///
/// The recommended type is `u16` for polynomials
/// and `i16` for negative exponents. For size optimizations
/// `u8` can be used.
pub trait Exponent:
    Hash
    + Debug
    + Display
    + Ord
    + OpMul<Output = Self>
    + Div<Output = Self>
    + Rem<Output = Self>
    + Sub<Output = Self>
    + OpAdd<Output = Self>
    + Sum<Self>
    + AddAssign
    + Clone
    + Copy
    + PartialEq
    + Eq
    + TryFrom<i32>
{
    /// Return exponent zero.
    fn zero() -> Self;
    /// Return exponent one.
    fn one() -> Self;
    /// Convert the exponent to `i32`. This is always possible, as `i32` is the largest supported exponent type.
    fn to_i32(&self) -> i32;
    /// Convert from `i32`. This function may panic if the exponent is too large.
    fn from_i32(n: i32) -> Self;
    /// Return whether the exponent is zero.
    fn is_zero(&self) -> bool;
    /// Add two exponents, returning `None` if the result cannot be represented.
    fn checked_add(&self, other: &Self) -> Option<Self>;
    /// Return the greatest common divisor of two exponents.
    fn gcd(&self, other: &Self) -> Self;

    /// Pack a list of exponents into a number, such that arithmetic and
    /// comparisons can be performed. The caller must guarantee that:
    /// - the list is no longer than 8 entries
    /// - each entry is not larger than 255
    fn pack(list: &[Self]) -> u64;
    /// Unpack exponents produced by [`Self::pack`] into `out`. The output
    /// must have the original list length, at most eight entries.
    fn unpack(n: u64, out: &mut [Self]);

    /// Pack a list of exponents into a number, such that arithmetic and
    /// comparisons can be performed. The caller must guarantee that:
    /// - the list is no longer than 4 entries
    /// - each entry is not larger than 2^16 - 1
    fn pack_u16(list: &[Self]) -> u64;
    /// Unpack exponents produced by [`Self::pack_u16`] into `out`. The output
    /// must have the original list length, at most four entries.
    fn unpack_u16(n: u64, out: &mut [Self]);
}

impl Exponent for u32 {
    #[inline]
    fn zero() -> Self {
        0
    }

    #[inline]
    fn one() -> Self {
        1
    }

    #[inline]
    fn to_i32(&self) -> i32 {
        *self as i32
    }

    #[inline]
    fn from_i32(n: i32) -> Self {
        if n < 0 {
            panic!("Exponent {n} is negative");
        }
        n as u32
    }

    #[inline]
    fn is_zero(&self) -> bool {
        *self == 0
    }

    #[inline]
    fn checked_add(&self, other: &Self) -> Option<Self> {
        i32::checked_add(*self as i32, *other as i32).map(|x| x as u32)
    }

    #[inline]
    fn gcd(&self, other: &Self) -> Self {
        gcd_unsigned(*self as u64, *other as u64) as Self
    }

    fn pack(list: &[Self]) -> u64 {
        let mut num: u64 = 0;
        for x in list.iter().rev() {
            num = (num << 8) + (*x as u8 as u64);
        }
        num.swap_bytes()
    }

    fn unpack(mut n: u64, out: &mut [Self]) {
        n = n.swap_bytes();
        let s = unsafe { std::slice::from_raw_parts(&n as *const u64 as *const u8, out.len()) };
        for (o, ss) in out.iter_mut().zip(s) {
            *o = *ss as u32;
        }
    }

    fn pack_u16(list: &[Self]) -> u64 {
        let mut num: u64 = 0;
        for x in list.iter().rev() {
            num = (num << 16) + ((*x as u16).to_be() as u64);
        }
        num.swap_bytes()
    }

    fn unpack_u16(mut n: u64, out: &mut [Self]) {
        n = n.swap_bytes();
        let s = unsafe { std::slice::from_raw_parts(&n as *const u64 as *const u16, out.len()) };
        for (o, ss) in out.iter_mut().zip(s) {
            *o = ss.swap_bytes() as u32;
        }
    }
}

impl Exponent for i32 {
    #[inline]
    fn zero() -> Self {
        0
    }

    #[inline]
    fn one() -> Self {
        1
    }

    #[inline]
    fn to_i32(&self) -> i32 {
        *self
    }

    #[inline]
    fn from_i32(n: i32) -> Self {
        n
    }

    #[inline]
    fn is_zero(&self) -> bool {
        *self == 0
    }

    #[inline]
    fn checked_add(&self, other: &Self) -> Option<Self> {
        i32::checked_add(*self, *other)
    }

    #[inline]
    fn gcd(&self, other: &Self) -> Self {
        gcd_signed(*self as i64, *other as i64) as Self
    }

    // Pack a list of positive exponents.
    fn pack(list: &[Self]) -> u64 {
        let mut num: u64 = 0;
        for x in list.iter().rev() {
            num = (num << 8) + (*x as u8 as u64);
        }
        num.swap_bytes()
    }

    fn unpack(mut n: u64, out: &mut [Self]) {
        n = n.swap_bytes();
        let s = unsafe { std::slice::from_raw_parts(&n as *const u64 as *const u8, out.len()) };
        for (o, ss) in out.iter_mut().zip(s) {
            *o = *ss as i32;
        }
    }

    // Pack a list of positive exponents.
    fn pack_u16(list: &[Self]) -> u64 {
        let mut num: u64 = 0;
        for x in list.iter().rev() {
            num = (num << 16) + ((*x as u16).to_be() as u64);
        }
        num.swap_bytes()
    }

    fn unpack_u16(mut n: u64, out: &mut [Self]) {
        n = n.swap_bytes();
        let s = unsafe { std::slice::from_raw_parts(&n as *const u64 as *const u16, out.len()) };
        for (o, ss) in out.iter_mut().zip(s) {
            *o = ss.swap_bytes() as i32;
        }
    }
}

impl Exponent for u16 {
    #[inline]
    fn zero() -> Self {
        0
    }

    #[inline]
    fn one() -> Self {
        1
    }

    #[inline]
    fn to_i32(&self) -> i32 {
        *self as i32
    }

    #[inline]
    fn from_i32(n: i32) -> Self {
        if n >= 0 && n <= u16::MAX as i32 {
            n as u16
        } else {
            panic!("Exponent {n} too large for u16");
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        *self == 0
    }

    #[inline]
    fn checked_add(&self, other: &Self) -> Option<Self> {
        u16::checked_add(*self, *other)
    }

    #[inline]
    fn gcd(&self, other: &Self) -> Self {
        gcd_unsigned(*self as u64, *other as u64) as Self
    }

    fn pack(list: &[Self]) -> u64 {
        let mut num: u64 = 0;
        for x in list.iter().rev() {
            num = (num << 8) + (*x as u8 as u64);
        }
        num.swap_bytes()
    }

    #[inline]
    fn unpack(n: u64, out: &mut [Self]) {
        assert!(out.len() <= 8);
        let bytes = n.swap_bytes().to_ne_bytes();
        // Indexed loads avoid iterator setup in the packed multiplication hot loop.
        for i in 0..out.len() {
            out[i] = bytes[i] as u16;
        }
    }

    fn pack_u16(list: &[Self]) -> u64 {
        let mut num: u64 = 0;
        for x in list.iter().rev() {
            num = (num << 16) + x.to_be() as u64;
        }
        num.swap_bytes()
    }

    #[inline]
    fn unpack_u16(n: u64, out: &mut [Self]) {
        assert!(out.len() <= 4);
        let bytes = n.swap_bytes().to_ne_bytes();
        for i in 0..out.len() {
            out[i] = u16::from_ne_bytes([bytes[2 * i], bytes[2 * i + 1]]).swap_bytes();
        }
    }
}

impl Exponent for i16 {
    #[inline]
    fn zero() -> Self {
        0
    }

    #[inline]
    fn one() -> Self {
        1
    }

    #[inline]
    fn to_i32(&self) -> i32 {
        *self as i32
    }

    #[inline]
    fn from_i32(n: i32) -> Self {
        if n >= i16::MIN as i32 && n <= i16::MAX as i32 {
            n as i16
        } else {
            panic!("Exponent {n} too large for i16");
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        *self == 0
    }

    #[inline]
    fn checked_add(&self, other: &Self) -> Option<Self> {
        i16::checked_add(*self, *other)
    }

    #[inline]
    fn gcd(&self, other: &Self) -> Self {
        gcd_signed(*self as i64, *other as i64) as Self
    }

    // Pack a list of positive exponents.
    fn pack(list: &[Self]) -> u64 {
        let mut num: u64 = 0;
        for x in list.iter().rev() {
            num = (num << 8) + (*x as u8 as u64);
        }
        num.swap_bytes()
    }

    fn unpack(mut n: u64, out: &mut [Self]) {
        n = n.swap_bytes();
        let s = unsafe { std::slice::from_raw_parts(&n as *const u64 as *const u8, out.len()) };
        for (o, ss) in out.iter_mut().zip(s) {
            *o = *ss as i16;
        }
    }

    // Pack a list of positive exponents.
    fn pack_u16(list: &[Self]) -> u64 {
        let mut num: u64 = 0;
        for x in list.iter().rev() {
            num = (num << 16) + ((*x as u16).to_be() as u64);
        }
        num.swap_bytes()
    }

    fn unpack_u16(mut n: u64, out: &mut [Self]) {
        n = n.swap_bytes();
        let s = unsafe { std::slice::from_raw_parts(&n as *const u64 as *const u16, out.len()) };
        for (o, ss) in out.iter_mut().zip(s) {
            *o = ss.swap_bytes() as i16;
        }
    }
}

/// An exponent limited to 255 for efficiency
impl Exponent for u8 {
    #[inline]
    fn zero() -> Self {
        0
    }

    #[inline]
    fn one() -> Self {
        1
    }

    #[inline]
    fn to_i32(&self) -> i32 {
        *self as i32
    }

    #[inline]
    fn from_i32(n: i32) -> Self {
        if n >= 0 && n <= u8::MAX as i32 {
            n as u8
        } else {
            panic!("Exponent {n} too large for u8");
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        *self == 0
    }

    #[inline]
    fn checked_add(&self, other: &Self) -> Option<Self> {
        u8::checked_add(*self, *other)
    }

    #[inline]
    fn gcd(&self, other: &Self) -> Self {
        gcd_unsigned(*self as u64, *other as u64) as Self
    }

    fn pack(list: &[Self]) -> u64 {
        let mut num: u64 = 0;
        for x in list.iter().rev() {
            num = (num << 8) + (*x as u64);
        }
        num.swap_bytes()
    }

    fn unpack(mut n: u64, out: &mut [Self]) {
        n = n.swap_bytes();
        let s = unsafe { std::slice::from_raw_parts(&n as *const u64 as *const u8, out.len()) };
        out.copy_from_slice(s);
    }

    fn pack_u16(list: &[Self]) -> u64 {
        let mut num: u64 = 0;
        for x in list.iter().rev() {
            num = (num << 16) + ((*x as u16).to_be() as u64);
        }
        num.swap_bytes()
    }

    fn unpack_u16(mut n: u64, out: &mut [Self]) {
        n = n.swap_bytes();
        let s = unsafe { std::slice::from_raw_parts(&n as *const u64 as *const u16, out.len()) };
        for (o, ss) in out.iter_mut().zip(s) {
            *o = ss.swap_bytes() as u8;
        }
    }
}

impl Exponent for i8 {
    #[inline]
    fn zero() -> Self {
        0
    }

    #[inline]
    fn one() -> Self {
        1
    }

    #[inline]
    fn to_i32(&self) -> i32 {
        *self as i32
    }

    #[inline]
    fn from_i32(n: i32) -> Self {
        if n >= i8::MIN as i32 && n <= i8::MAX as i32 {
            n as i8
        } else {
            panic!("Exponent {n} too large for i8");
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        *self == 0
    }

    #[inline]
    fn checked_add(&self, other: &Self) -> Option<Self> {
        i8::checked_add(*self, *other)
    }

    #[inline]
    fn gcd(&self, other: &Self) -> Self {
        gcd_signed(*self as i64, *other as i64) as Self
    }

    // Pack a list of positive exponents.
    fn pack(list: &[Self]) -> u64 {
        let mut num: u64 = 0;
        for x in list.iter().rev() {
            num = (num << 8) + (*x as u8 as u64);
        }
        num.swap_bytes()
    }

    fn unpack(mut n: u64, out: &mut [Self]) {
        n = n.swap_bytes();
        let s = unsafe { std::slice::from_raw_parts(&n as *const u64 as *const u8, out.len()) };
        for (o, ss) in out.iter_mut().zip(s) {
            *o = *ss as i8;
        }
    }

    // Pack a list of positive exponents.
    fn pack_u16(list: &[Self]) -> u64 {
        let mut num: u64 = 0;
        for x in list.iter().rev() {
            num = (num << 16) + ((*x as u16).to_be() as u64);
        }
        num.swap_bytes()
    }

    fn unpack_u16(mut n: u64, out: &mut [Self]) {
        n = n.swap_bytes();
        let s = unsafe { std::slice::from_raw_parts(&n as *const u64 as *const u16, out.len()) };
        for (o, ss) in out.iter_mut().zip(s) {
            *o = ss.swap_bytes() as i8;
        }
    }
}

/// An exponent that must be zero or higher.
pub trait PositiveExponent: Exponent {
    /// Convert from `u32`. Panics if `n` exceeds `i32::MAX` or cannot be
    /// represented by this exponent type.
    fn from_u32(n: u32) -> Self {
        if n > i32::MAX as u32 {
            panic!("Exponent {n} too large for i32");
        }
        Self::from_i32(n as i32)
    }
    /// Convert this nonnegative exponent to `u32`.
    fn to_u32(&self) -> u32;
}

impl PositiveExponent for u8 {
    #[inline]
    fn to_u32(&self) -> u32 {
        *self as u32
    }
}
impl PositiveExponent for u16 {
    #[inline]
    fn to_u32(&self) -> u32 {
        *self as u32
    }
}
impl PositiveExponent for u32 {
    #[inline]
    fn to_u32(&self) -> u32 {
        *self
    }
}

macro_rules! to_positive {
    ($neg: ty, $pos: ty) => {
        impl<R: Ring> MultivariatePolynomial<R, $neg> {
            /// Convert a polynomial with positive exponents to its unsigned type equivalent
            /// by a safe and almost zero-cost cast.
            ///
            /// Panics if the polynomial has negative exponents.
            pub fn to_positive(self) -> MultivariatePolynomial<R, $pos> {
                if !self.is_polynomial() {
                    panic!("Polynomial has negative exponent");
                }

                unsafe { std::mem::transmute_copy(&std::mem::ManuallyDrop::new(self)) }
            }
        }

        impl<R: Ring> MultivariatePolynomial<R, $pos> {
            /// Convert a polynomial with positive exponents to its signed type equivalent
            /// by a safe and almost zero-cost cast.
            ///
            /// Panics if the polynomial has exponents that are too large.
            pub fn to_signed(self) -> MultivariatePolynomial<R, $neg> {
                if self
                    .exponents
                    .iter()
                    .any(|x| x.to_i32() > <$neg>::MAX as i32)
                {
                    panic!("Polynomial has exponents that are too large");
                }

                unsafe { std::mem::transmute_copy(&std::mem::ManuallyDrop::new(self)) }
            }
        }
    };
}

to_positive!(i8, u8);
to_positive!(i16, u16);
to_positive!(i32, u32);

/// A well-order of monomials.
pub trait MonomialOrder: Clone {
    /// Compare two exponent vectors in this monomial ordering. Both vectors
    /// must use the same variables in the same order.
    fn cmp<E: Exponent>(a: &[E], b: &[E]) -> Ordering;
}

/// Graded reverse lexicographic ordering of monomials.
#[derive(Clone)]
pub struct GrevLexOrder {}

impl MonomialOrder for GrevLexOrder {
    #[inline]
    fn cmp<E: Exponent>(a: &[E], b: &[E]) -> Ordering {
        let deg: E = a.iter().cloned().sum();
        let deg2: E = b.iter().cloned().sum();

        match deg.cmp(&deg2) {
            Equal => {}
            x => {
                return x;
            }
        }

        for (a1, a2) in a.iter().rev().zip(b.iter().rev()) {
            match a1.cmp(a2) {
                Equal => {}
                x => {
                    return x.reverse();
                }
            }
        }

        Equal
    }
}

/// Lexicographic ordering of monomials.
#[derive(Clone)]
pub struct LexOrder {}

impl MonomialOrder for LexOrder {
    #[inline]
    fn cmp<E: Exponent>(a: &[E], b: &[E]) -> Ordering {
        a.cmp(b)
    }
}

/// A polynomial variable. It is either a (global) symbol
/// a temporary variable (for internal use), an array entry,
/// a function or any non-polynomial power.
///
/// Variables should be constructed using [From] or [Into] on
/// symbols and atoms. Variables can be
/// converted into an atom using [PolyVariable::to_atom].
#[derive(Clone, Hash, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[cfg_attr(
    feature = "bincode",
    derive(bincode_trait_derive::Encode),
    derive(bincode_trait_derive::Decode),
    derive(bincode_trait_derive::BorrowDecodeFromDecode),
    trait_decode(trait = crate::state::HasStateMap)
)]
pub enum PolyVariable {
    /// A symbol, for example x, y, z, etc.
    Symbol(Symbol),
    /// A function, for example f(x), sin(x), etc.
    Function(Symbol, Atom),
    /// A non-polynomial power, for example x^-1, x^y, etc.
    Power(Atom),
    /// A temporary variable, for internal use.
    #[doc(hidden)]
    Temporary(usize),
}

impl std::fmt::Display for PolyVariable {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            PolyVariable::Symbol(v) => f.write_str(v.get_stripped_name()),
            PolyVariable::Temporary(t) => f.write_fmt(format_args!("_TMP_{}", *t)),
            PolyVariable::Function(_, a) | PolyVariable::Power(a) => std::fmt::Display::fmt(a, f),
        }
    }
}

impl From<Symbol> for PolyVariable {
    fn from(i: Symbol) -> PolyVariable {
        PolyVariable::Symbol(i)
    }
}

impl From<Indeterminate> for PolyVariable {
    fn from(i: Indeterminate) -> PolyVariable {
        match i {
            Indeterminate::Symbol(s, _) => PolyVariable::Symbol(s),
            Indeterminate::Function(_, a) => PolyVariable::Function(a.get_symbol().unwrap(), a),
        }
    }
}

impl PartialEq<Symbol> for PolyVariable {
    fn eq(&self, other: &Symbol) -> bool {
        match self {
            PolyVariable::Symbol(s) => *s == *other,
            _ => false,
        }
    }
}

impl<T: AtomCore> PartialEq<T> for PolyVariable {
    fn eq(&self, other: &T) -> bool {
        match self {
            PolyVariable::Symbol(s) => match other.as_atom_view() {
                AtomView::Var(v) => *s == v.get_symbol(),
                _ => false,
            },
            PolyVariable::Function(_, a) | PolyVariable::Power(a) => {
                a.as_view() == other.as_atom_view()
            }
            PolyVariable::Temporary(_) => false,
        }
    }
}

impl TryFrom<Atom> for PolyVariable {
    type Error = String;

    fn try_from(a: Atom) -> Result<PolyVariable, Self::Error> {
        match a {
            Atom::Var(v) => Ok(PolyVariable::Symbol(v.get_symbol())),
            Atom::Fun(f) => Ok(PolyVariable::Function(f.get_symbol(), Atom::Fun(f))),
            Atom::Pow(p) => {
                let (_, exp) = p.to_pow_view().get_base_exp();
                if matches!(exp, AtomView::Num(_))
                    && exp.is_integer().is_true()
                    && exp.is_nonnegative().is_true()
                {
                    Err(format!(
                        "Cannot convert {} to a variable as it can be decomposed into a polynomial part",
                        Atom::Pow(p)
                    ))
                } else {
                    Ok(PolyVariable::Power(Atom::Pow(p)))
                }
            }
            _ => Err(format!(
                "Cannot convert {a} to a variable as it can be decomposed into a polynomial part"
            )),
        }
    }
}

impl From<PolyVariable> for Atom {
    fn from(val: PolyVariable) -> Self {
        match val {
            PolyVariable::Symbol(s) => Atom::var(s),
            PolyVariable::Function(_, a) | PolyVariable::Power(a) => a.as_ref().clone(),
            PolyVariable::Temporary(x) => {
                panic!("Cannot convert a temporary variable {x} to an atom")
            }
        }
    }
}

impl PolyVariable {
    /// Get the symbol if this variable is a symbol.
    pub fn get_id(&self) -> Option<Symbol> {
        match self {
            PolyVariable::Symbol(s) => Some(*s),
            _ => None,
        }
    }

    fn format_string(&self, opts: &PrintOptions, state: PrintState) -> String {
        match self {
            PolyVariable::Symbol(v) if opts.mode.is_mathml() => {
                let mut text = String::new();
                v.format(opts, state, &mut text).unwrap();
                text
            }
            PolyVariable::Symbol(v) => v.get_stripped_name().to_string(),
            PolyVariable::Temporary(t) if opts.mode.is_mathml() => {
                format!("<msub><mi>T</mi><mn>{t}</mn></msub>")
            }
            PolyVariable::Temporary(t) => format!("_TMP_{}", *t),
            PolyVariable::Function(_, a) | PolyVariable::Power(a) => a.format_string(opts, state),
        }
    }

    /// Convert this polynomial variable back to its expression.
    ///
    /// # Panics
    ///
    /// Panics for temporary variables, which have no associated expression.
    pub fn to_atom(&self) -> Atom {
        match self {
            PolyVariable::Symbol(s) => Atom::var(*s),
            PolyVariable::Function(_, a) | PolyVariable::Power(a) => a.as_ref().clone(),
            PolyVariable::Temporary(_) => panic!("Cannot convert a temporary variable to an atom"),
        }
    }

    /// Check if the symbol `symbol` appears at most once in the variable map.
    /// For example, `[x,f(x)]` is not independent in `x`, but `[x,y]` is.
    pub fn is_independent_symbol(variables: &[PolyVariable], symbol: Symbol) -> bool {
        let mut seen = false;

        for v in variables {
            match v {
                PolyVariable::Symbol(s) => {
                    if *s == symbol {
                        if seen {
                            return false;
                        }
                        seen = true;
                    }
                }
                PolyVariable::Function(_, f) | PolyVariable::Power(f) => {
                    if f.contains_symbol(symbol) {
                        if seen {
                            return false;
                        }
                        seen = true;
                    }
                }
                PolyVariable::Temporary(_) => {}
            }
        }

        true
    }
}

/// Convert common variable-list shapes to the internal polynomial variable map.
/// Use `None` if the list is unknown.
///
/// This accepts `Arc<Vec<PolyVariable>>` forms, as well as
/// direct variable lists such as `vec![symbol!("x"), symbol!("y")]`, arrays, slices,
/// tuples from `symbol!("x", "y")`, `Vec<PolyVariable>`, and `Vec<Atom>` when every
/// atom can be used as one polynomial variable.
pub trait IntoVariableMap {
    /// Convert to an ordered variable map. `None` leaves variable discovery
    /// to the caller; an error indicates an invalid variable expression.
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String>;
}

impl IntoVariableMap for Option<Arc<Vec<PolyVariable>>> {
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        Ok(self)
    }
}

impl IntoVariableMap for Arc<Vec<PolyVariable>> {
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        Ok(Some(self))
    }
}

impl IntoVariableMap for &Arc<Vec<PolyVariable>> {
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        Ok(Some(self.clone()))
    }
}

impl IntoVariableMap for () {
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        Ok(None)
    }
}

impl IntoVariableMap for Symbol {
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        collect_variable_map([self])
    }
}

impl IntoVariableMap for &Symbol {
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        collect_variable_map([*self])
    }
}

impl IntoVariableMap for PolyVariable {
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        collect_variable_map([self])
    }
}

impl IntoVariableMap for &PolyVariable {
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        collect_variable_map([self.clone()])
    }
}

impl IntoVariableMap for Indeterminate {
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        collect_variable_map([self])
    }
}

impl IntoVariableMap for Atom {
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        collect_variable_map([self])
    }
}

impl IntoVariableMap for &Atom {
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        collect_variable_map([self.clone()])
    }
}

fn collect_variable_map<I, V>(vars: I) -> Result<Option<Arc<Vec<PolyVariable>>>, String>
where
    I: IntoIterator<Item = V>,
    V: TryInto<PolyVariable>,
    V::Error: Display,
{
    let mut var_map = vec![];
    for v in vars {
        var_map.push(
            v.try_into()
                .map_err(|e| format!("Could not convert variable: {e}"))?,
        );
    }
    Ok(Some(Arc::new(var_map)))
}

macro_rules! impl_into_variable_map_for_tuple {
    ($($var:ident),+) => {
        impl<$($var),+> IntoVariableMap for ($($var,)+)
        where
            $($var: TryInto<PolyVariable>, <$var as TryInto<PolyVariable>>::Error: Display),+
        {
            #[allow(non_snake_case)]
            fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
                let ($($var,)+) = self;
                let mut var_map = vec![];
                $(
                    var_map.push(
                        $var.try_into()
                            .map_err(|e| format!("Could not convert variable: {e}"))?,
                    );
                )+
                Ok(Some(Arc::new(var_map)))
            }
        }
    };
}

impl_into_variable_map_for_tuple!(A);
impl_into_variable_map_for_tuple!(A, B);
impl_into_variable_map_for_tuple!(A, B, C);
impl_into_variable_map_for_tuple!(A, B, C, D);
impl_into_variable_map_for_tuple!(A, B, C, D, E);
impl_into_variable_map_for_tuple!(A, B, C, D, E, F);
impl_into_variable_map_for_tuple!(A, B, C, D, E, F, G);
impl_into_variable_map_for_tuple!(A, B, C, D, E, F, G, H);

impl<V> IntoVariableMap for Vec<V>
where
    V: TryInto<PolyVariable>,
    V::Error: Display,
{
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        collect_variable_map(self)
    }
}

impl<V> IntoVariableMap for &[V]
where
    V: Clone + TryInto<PolyVariable>,
    V::Error: Display,
{
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        collect_variable_map(self.iter().cloned())
    }
}

impl<V> IntoVariableMap for &Vec<V>
where
    V: Clone + TryInto<PolyVariable>,
    V::Error: Display,
{
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        self.as_slice().into_var_map()
    }
}

impl<V, const N: usize> IntoVariableMap for [V; N]
where
    V: TryInto<PolyVariable>,
    V::Error: Display,
{
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        collect_variable_map(self)
    }
}

impl<V, const N: usize> IntoVariableMap for &[V; N]
where
    V: Clone + TryInto<PolyVariable>,
    V::Error: Display,
{
    fn into_var_map(self) -> Result<Option<Arc<Vec<PolyVariable>>>, String> {
        self.as_slice().into_var_map()
    }
}

/// Whether the bulk conversion takes built-in calls and powers with non-numeric
/// exponents as variables. Tests compare it with the full conversion routines.
#[inline]
fn opaque_fast_path_enabled() -> bool {
    #[cfg(test)]
    {
        opaque_fast_path_tests::ENABLED.with(|enabled| enabled.get())
    }
    #[cfg(not(test))]
    {
        true
    }
}

impl AtomView<'_> {
    /// Convert an expanded expression to a polynomial.
    fn to_polynomial_expanded<R: Ring + ConvertToRing, E: Exponent>(
        &self,
        field: &R,
        var_map: Option<&Arc<Vec<PolyVariable>>>,
        allow_new_vars: bool,
    ) -> Result<MultivariatePolynomial<R, E>, &'static str> {
        /// A power with a non-numeric exponent is a variable with a multiplicity,
        /// exactly as the full conversion routines make it: `x^(4*y)` is `(x^y)^4`
        /// and `x^y` is itself. Returns the variable when it differs from `factor`.
        /// Exponent sums are split into factors by the callers. Negative content is
        /// inverted by the full routines, which also resolve a power with content
        /// that is itself a map variable in different ways.
        fn opaque_power(
            factor: AtomView<'_>,
            base: AtomView<'_>,
            exponent: AtomView<'_>,
            vars: &[PolyVariable],
        ) -> Result<(Option<Atom>, i64), &'static str> {
            if matches!(exponent, AtomView::Add(_)) {
                return Err("Exponent sum requires full conversion");
            }
            match extract_integer_content_from_exponent(base, exponent) {
                None => Ok((None, 1)),
                Some((_, content)) if content < 0 => Err("Negative power requires full conversion"),
                Some(_) if vars.iter().any(|v| v == &factor) => {
                    Err("Mapped power with integer content requires full conversion")
                }
                Some((primitive, _)) if !matches!(primitive.as_view(), AtomView::Pow(_)) => {
                    Err("Power simplifies and requires full conversion")
                }
                Some((primitive, content)) => Ok((Some(primitive), content)),
            }
        }

        fn check_variable(
            variable: AtomView<'_>,
            vars: &mut Arc<Vec<PolyVariable>>,
            allow_new_vars: bool,
        ) -> Result<(), &'static str> {
            if !vars.iter().any(|v| v == &variable) {
                if !allow_new_vars {
                    return Err("Expression contains variable that is not in variable map");
                }
                Arc::make_mut(vars).push(PolyVariable::try_from(variable.to_owned()).unwrap());
            }
            Ok(())
        }

        fn check_factor<R: ConvertToRing>(
            factor: &AtomView<'_>,
            vars: &mut Arc<Vec<PolyVariable>>,
            allow_new_vars: bool,
            field: &R,
        ) -> Result<(), &'static str> {
            match factor {
                AtomView::Num(n) => match n.get_coeff_view() {
                    CoefficientView::FiniteField(_, _) => {
                        Err("Finite field not supported in conversion routine")
                    }
                    _ => Ok(()),
                },
                AtomView::Var(_) | AtomView::Fun(_) => {
                    // A built-in call that the coefficient field represents, such as
                    // an algebraic root, becomes a coefficient on the full path.
                    // Every other call is a variable there as well.
                    if let AtomView::Fun(f) = factor
                        && f.get_symbol().is_builtin()
                        && (!opaque_fast_path_enabled()
                            || field.try_element_from_root(*factor).is_some())
                    {
                        return Err("Function requires full conversion");
                    }
                    check_variable(*factor, vars, allow_new_vars)
                }
                AtomView::Pow(p) if !matches!(p.get_base_exp().1, AtomView::Num(_)) => {
                    if !opaque_fast_path_enabled() {
                        return Err("Non-numeric exponent requires full conversion");
                    }
                    let (base, exp) = p.get_base_exp();
                    if let AtomView::Add(sum) = exp {
                        // x^(a+b) is x^a*x^b, as the full routines split it. The
                        // rational routine first takes a whole power of the map.
                        if vars.iter().any(|v| v == factor) {
                            return Err(
                                "Mapped power with an exponent sum requires full conversion",
                            );
                        }
                        for term in sum {
                            let part = base.pow(term);
                            match part.as_view() {
                                AtomView::Mul(m) => {
                                    for f in m {
                                        check_factor(&f, vars, allow_new_vars, field)?;
                                    }
                                }
                                part => check_factor(&part, vars, allow_new_vars, field)?,
                            }
                        }
                        return Ok(());
                    }
                    let (primitive, _) = opaque_power(*factor, base, exp, vars)?;
                    let variable = primitive.as_ref().map_or(*factor, |p| p.as_view());
                    check_variable(variable, vars, allow_new_vars)
                }
                AtomView::Pow(p) => {
                    let (base, exp) = p.get_base_exp();
                    match base {
                        AtomView::Var(_) | AtomView::Fun(_) => {
                            check_factor(&base, vars, allow_new_vars, field)?;
                        }
                        _ => return Err("base must be a variable"),
                    }

                    match exp {
                        AtomView::Num(n) => match n.get_coeff_view() {
                            CoefficientView::Natural(n, d, ni, _di) => {
                                if d == 1 && ni == 0 && n >= 0 && n <= u32::MAX as i64 {
                                    Ok(())
                                } else {
                                    Err("Exponent negative or a fraction")
                                }
                            }
                            CoefficientView::Large(r, ri) => {
                                let r = r.to_rat();
                                if ri.is_zero()
                                    && r.is_integer()
                                    && !r.is_negative()
                                    && r.numerator_ref() <= &u32::MAX
                                {
                                    Ok(())
                                } else {
                                    Err("Exponent too large or negative or a fraction")
                                }
                            }
                            CoefficientView::Indeterminate => Err("Indeterminate exponent"),
                            CoefficientView::Infinity(_) => Err("Infinite exponent"),
                            CoefficientView::Float(_, _) => {
                                Err("Float is not supported in conversion routine")
                            }
                            CoefficientView::FiniteField(_, _) => {
                                Err("Finite field not supported in conversion routine")
                            }
                            CoefficientView::RationalPolynomial(_) => {
                                Err("Rational polynomial not supported in conversion routine")
                            }
                        },
                        _ => Err("base must be a variable"),
                    }
                }
                AtomView::Add(_) => Err("Expression may not contain subexpressions"),
                AtomView::Mul(_) => unreachable!("Mul inside mul found"),
            }
        }

        fn check_term<R: ConvertToRing>(
            term: &AtomView<'_>,
            vars: &mut Arc<Vec<PolyVariable>>,
            allow_new_vars: bool,
            field: &R,
        ) -> Result<(), &'static str> {
            match term {
                AtomView::Mul(m) => {
                    for factor in m {
                        check_factor(&factor, vars, allow_new_vars, field)?;
                    }
                    Ok(())
                }
                _ => check_factor(term, vars, allow_new_vars, field),
            }
        }

        // Reuse the existing map; copy only when a new variable is discovered.
        let mut vars = var_map.cloned().unwrap_or_default();
        let mut n_terms = 0;
        match self {
            AtomView::Add(a) => {
                for term in a {
                    check_term(&term, &mut vars, allow_new_vars, field)?;
                    n_terms += 1;
                }
            }
            _ => {
                check_term(self, &mut vars, allow_new_vars, field)?;
                n_terms += 1;
            }
        }

        fn parse_factor<R: Ring + ConvertToRing, E: Exponent>(
            factor: &AtomView<'_>,
            vars: &[PolyVariable],
            coefficient: &mut R::Element,
            exponents: &mut [E],
            field: &R,
        ) -> Result<(), &'static str> {
            match factor {
                AtomView::Num(n) => {
                    field.mul_assign(
                        coefficient,
                        &field
                            .try_element_from_coefficient_view(n.get_coeff_view())
                            .map_err(|_| "Conversion error")?,
                    );

                    Ok(())
                }
                AtomView::Var(_) | AtomView::Fun(_) => {
                    let index = vars.iter().position(|v| v == factor).unwrap();
                    exponents[index] = exponents[index]
                        .checked_add(&E::one())
                        .ok_or("Exponent sum does not fit the exponent type")?;
                    Ok(())
                }
                AtomView::Pow(p) if !matches!(p.get_base_exp().1, AtomView::Num(_)) => {
                    let (base, exp) = p.get_base_exp();
                    if let AtomView::Add(sum) = exp {
                        for term in sum {
                            let part = base.pow(term);
                            match part.as_view() {
                                AtomView::Mul(m) => {
                                    for f in m {
                                        parse_factor(&f, vars, coefficient, exponents, field)?;
                                    }
                                }
                                part => parse_factor(&part, vars, coefficient, exponents, field)?,
                            }
                        }
                        return Ok(());
                    }
                    let (primitive, content) = opaque_power(*factor, base, exp, vars)?;
                    let variable = primitive.as_ref().map_or(*factor, |p| p.as_view());
                    let index = vars.iter().position(|v| v == &variable).unwrap();
                    let exponent =
                        E::try_from(i32::try_from(content).map_err(|_| "Exponent too large")?)
                            .map_err(|_| "Exponent does not fit the exponent type")?;
                    exponents[index] = exponents[index]
                        .checked_add(&exponent)
                        .ok_or("Exponent sum does not fit the exponent type")?;
                    Ok(())
                }
                AtomView::Pow(p) => {
                    let (base, exp) = p.get_base_exp();
                    let var_index = vars.iter().position(|v| v == &base).unwrap();

                    let value = match exp {
                        AtomView::Num(n) => match n.get_coeff_view() {
                            CoefficientView::Natural(r, _, _, _) => r,
                            CoefficientView::Large(r, _) => r
                                .to_rat()
                                .numerator_ref()
                                .to_i64()
                                .ok_or("Exponent too large")?,
                            _ => unreachable!(),
                        },
                        _ => unreachable!(),
                    };
                    let exponent =
                        E::try_from(i32::try_from(value).map_err(|_| "Exponent too large")?)
                            .map_err(|_| "Exponent does not fit the exponent type")?;
                    exponents[var_index] = exponents[var_index]
                        .checked_add(&exponent)
                        .ok_or("Exponent sum does not fit the exponent type")?;

                    Ok(())
                }
                _ => unreachable!("Unsupported expression"),
            }
        }

        fn parse_term<R: Ring + ConvertToRing, E: Exponent>(
            term: &AtomView<'_>,
            vars: &[PolyVariable],
            poly: &mut MultivariatePolynomial<R, E>,
            field: &R,
        ) -> Result<(), &'static str> {
            let mut coefficient = poly.ring().one();
            let mut exponents = vec![E::zero(); vars.len()];

            match term {
                AtomView::Mul(m) => {
                    for factor in m {
                        parse_factor(&factor, vars, &mut coefficient, &mut exponents, field)?;
                    }
                }
                _ => parse_factor(term, vars, &mut coefficient, &mut exponents, field)?,
            }

            poly.append_monomial(coefficient, &exponents);
            Ok(())
        }

        match self {
            AtomView::Add(a) => {
                let mut coefficients = vec![field.one(); n_terms];
                let mut exponents = vec![E::zero(); vars.len() * n_terms];
                for ((term, coefficient), exponent) in a
                    .iter()
                    .zip(coefficients.iter_mut())
                    .zip(exponents.chunks_mut(vars.len()))
                {
                    match term {
                        AtomView::Mul(m) => {
                            for factor in m {
                                parse_factor(&factor, &vars, coefficient, exponent, field)?;
                            }
                        }
                        _ => {
                            parse_factor(&term, &vars, coefficient, exponent, field)?;
                        }
                    }
                }

                Ok(MultivariatePolynomial::from_coefficient_list(
                    coefficients,
                    exponents,
                    vars,
                    field,
                ))
            }
            _ => {
                let mut poly =
                    MultivariatePolynomial::<R, E>::new(field, Some(n_terms), vars.clone());

                parse_term(self, &vars, &mut poly, field)?;
                Ok(poly)
            }
        }
    }

    /// Convert the atom to a polynomial, optionally in the variable ordering
    /// specified by `var_map`. If new variables are encountered, they are
    /// added to the variable map. Similarly, non-polynomial parts are automatically
    /// defined as a new independent variable in the polynomial.
    pub(crate) fn try_to_polynomial<R: EuclideanDomain + ConvertToRing, E: Exponent>(
        &self,
        field: &R,
        var_map: Option<Arc<Vec<PolyVariable>>>,
    ) -> Result<MultivariatePolynomial<R, E>, PolynomialConversionError> {
        let mut polynomial =
            self.to_polynomial_impl(field, var_map.as_ref().unwrap_or(&Arc::new(Vec::new())))?;
        polynomial.reduce_rational_power_variable_basis();
        if var_map.is_none() {
            polynomial.sort_variables();
        }
        Ok(polynomial)
    }

    pub(crate) fn to_polynomial_impl<R: EuclideanDomain + ConvertToRing, E: Exponent>(
        &self,
        field: &R,
        var_map: &Arc<Vec<PolyVariable>>,
    ) -> Result<MultivariatePolynomial<R, E>, PolynomialConversionError> {
        // see if the current term can be cast into a polynomial using a fast routine
        if let Ok(num) = self.to_polynomial_expanded(field, Some(var_map), true) {
            return Ok(num);
        }

        match self {
            AtomView::Num(n) => {
                field
                    .try_element_from_coefficient_view(n.get_coeff_view())
                    .map_err(
                        |reason| PolynomialConversionError::PolynomialConversionFailed {
                            expression: self.to_owned(),
                            reason,
                        },
                    )?; // must fail
                unreachable!("This case should have been handled by the fast routine")
            }
            AtomView::Var(_) => {
                unreachable!("This case should have been handled by the fast routine")
            }
            AtomView::Pow(p) => {
                // the case var^exp is already treated, so there must be a non-integer power, or a non-polynomial base
                let (base, exp) = p.get_base_exp();

                if let Ok(exponent) = Rational::try_from(exp)
                    && let Some(coefficient) = field.try_element_from_pow(base, exponent)
                {
                    return Ok(MultivariatePolynomial::new(field, None, var_map.clone())
                        .constant(coefficient));
                }

                // split x^(a+b) into x^a * x^b
                if let AtomView::Add(add) = exp {
                    let mut result = MultivariatePolynomial::new(field, None, var_map.clone())
                        .constant(field.one());
                    for term in add {
                        let factor = base.pow(term);
                        let mut factor = factor
                            .as_view()
                            .to_polynomial_impl(field, &result.variables())?;
                        result.unify_variables(&mut factor);
                        result = &result * &factor;
                    }
                    return Ok(result);
                }

                // rewrite x^(2y) as (x^y)^2
                if let Some((base, nn)) = extract_integer_content_from_exponent(base, exp) {
                    if nn > 0 && nn < i32::MAX as i64 {
                        return Ok(base
                            .as_view()
                            .to_polynomial_impl(field, var_map)?
                            .pow(nn as usize));
                    } else if nn < 0
                        && nn > i32::MIN as i64
                        && let Ok(e) = (nn as i32).try_into()
                    {
                        // allow x^-2 as a term if supported by the exponent
                        if let Some(id) = var_map.iter().position(|v| v == &base) {
                            let mut exp = vec![E::zero(); var_map.len()];
                            exp[id] = e;
                            return Ok(MultivariatePolynomial::new(field, None, var_map.clone())
                                .monomial(field.one(), exp));
                        } else if let Ok(var) = PolyVariable::try_from(base) {
                            let mut var_map = var_map.as_ref().clone();
                            var_map.push(var);
                            let mut exp = vec![E::zero(); var_map.len()];
                            exp[var_map.len() - 1] = e;

                            return Ok(MultivariatePolynomial::new(field, None, Arc::new(var_map))
                                .monomial(field.one(), exp));
                        }
                    }
                }

                // check if we have seen this variable before
                if let Some(id) = var_map.iter().position(|v| match v {
                    PolyVariable::Power(vv) => vv.as_view() == *self,
                    _ => false,
                }) {
                    let mut exp = vec![E::zero(); var_map.len()];
                    exp[id] = E::one();
                    Ok(MultivariatePolynomial::new(field, None, var_map.clone())
                        .monomial(field.one(), exp))
                } else {
                    let mut var_map = var_map.as_ref().clone();
                    var_map.push(PolyVariable::Power(self.to_owned()));
                    let mut exp = vec![E::zero(); var_map.len()];
                    exp[var_map.len() - 1] = E::one();

                    Ok(MultivariatePolynomial::new(field, None, Arc::new(var_map))
                        .monomial(field.one(), exp))
                }
            }
            AtomView::Fun(f) => {
                // TODO: make sure that this coefficient does not depend on any of the variables in var_map

                if let Some(coefficient) = field.try_element_from_root(*self) {
                    return Ok(MultivariatePolynomial::new(field, None, var_map.clone())
                        .constant(coefficient));
                }

                // check if we have seen this variable before
                if let Some(id) = var_map.iter().position(|v| match v {
                    PolyVariable::Function(_, vv) => vv.as_view() == *self,
                    _ => false,
                }) {
                    let mut exp = vec![E::zero(); var_map.len()];
                    exp[id] = E::one();
                    Ok(MultivariatePolynomial::new(field, None, var_map.clone())
                        .monomial(field.one(), exp))
                } else {
                    let mut var_map = var_map.as_ref().clone();
                    var_map.push(PolyVariable::Function(f.get_symbol(), self.to_owned()));
                    let mut exp = vec![E::zero(); var_map.len()];
                    exp[var_map.len() - 1] = E::one();

                    Ok(MultivariatePolynomial::new(field, None, Arc::new(var_map))
                        .monomial(field.one(), exp))
                }
            }
            AtomView::Mul(m) => {
                let mut r =
                    MultivariatePolynomial::new(field, None, var_map.clone()).constant(field.one());
                for arg in m {
                    let mut arg_r = arg.to_polynomial_impl(field, &r.variables())?;
                    r.unify_variables(&mut arg_r);
                    r = &r * &arg_r;
                }
                Ok(r)
            }
            AtomView::Add(a) => {
                // Convert each term in the variables found so far, and add all
                // of them at once instead of accumulating a growing sum.
                let mut vars = var_map.clone();
                let mut terms = Vec::with_capacity(a.get_nargs());
                for arg in a {
                    let term = arg.to_polynomial_impl(field, &vars)?;
                    vars = term.variables().clone();
                    terms.push(term);
                }
                Ok(MultivariatePolynomial::sum(terms)
                    .unwrap_or_else(|| MultivariatePolynomial::new(field, None, var_map.clone())))
            }
        }
    }

    /// Convert the atom to a polynomial in specific variables.
    /// All other parts will be collected into the coefficient, which
    /// is a general expression.
    ///
    /// This routine does not perform expansions.
    pub(crate) fn to_polynomial_in_vars<E: Exponent>(
        &self,
        var_map: &Arc<Vec<PolyVariable>>,
    ) -> MultivariatePolynomial<AtomField, E> {
        self.to_polynomial_in_vars_with_field(var_map, &AtomField::new())
    }

    pub(crate) fn to_polynomial_in_vars_with_field<E: Exponent>(
        &self,
        var_map: &Arc<Vec<PolyVariable>>,
        field: &AtomField,
    ) -> MultivariatePolynomial<AtomField, E> {
        let poly = MultivariatePolynomial::<_, E>::new(field, None, var_map.clone());
        let mut polynomial = self.to_polynomial_in_vars_impl(var_map, &poly);
        polynomial.reduce_rational_power_variable_basis();
        polynomial
    }

    /// Convert the atom to a polynomial in specific variables.
    /// All other parts will be collected into the coefficient, which
    /// is a general expression.
    ///
    /// This routine does not perform expansions.
    fn to_polynomial_in_vars_impl<E: Exponent>(
        &self,
        var_map: &Arc<Vec<PolyVariable>>,
        poly: &MultivariatePolynomial<AtomField, E>,
    ) -> MultivariatePolynomial<AtomField, E> {
        let field = poly.ring();
        // see if the current term can be cast into a polynomial using a fast routine
        if let Ok(num) = self.to_polynomial_expanded(field, Some(var_map), false) {
            return num;
        }

        match self {
            AtomView::Num(_) | AtomView::Var(_) => poly.constant(self.to_owned()),
            AtomView::Pow(p) => {
                let (base, exp) = p.get_base_exp();

                if let AtomView::Add(add) = exp {
                    let mut result = poly.one();
                    for term in add {
                        let factor = base.pow(term);
                        let factor = factor
                            .as_view()
                            .to_polynomial_in_vars_impl(&result.variables(), poly);
                        result = &result * &factor;
                    }
                    return result;
                }

                if let Some((base, nn)) = extract_integer_content_from_exponent(base, exp) {
                    if nn > 0 && nn < i32::MAX as i64 {
                        return base
                            .as_view()
                            .to_polynomial_in_vars_impl(var_map, poly)
                            .pow(nn as usize);
                    } else if nn < 0
                        && nn > i32::MIN as i64
                        && let Ok(e) = (nn as i32).try_into()
                    {
                        // allow x^-2 as a term if supported by the exponent
                        if let Some(id) = var_map.iter().position(|v| v == &base) {
                            let mut exp = vec![E::zero(); var_map.len()];
                            exp[id] = e;
                            return poly.monomial(field.one(), exp);
                        } else {
                            return poly.constant(self.to_owned());
                        }
                    }
                }

                if let Some(id) = var_map.iter().position(|v| match v {
                    PolyVariable::Power(vv) => vv.as_view() == *self,
                    _ => false,
                }) {
                    let mut exp = vec![E::zero(); var_map.len()];
                    exp[id] = E::one();
                    poly.monomial(field.one(), exp)
                } else {
                    poly.constant(self.to_owned())
                }
            }
            AtomView::Fun(_) => {
                if let Some(id) = var_map.iter().position(|v| match v {
                    PolyVariable::Function(_, vv) => vv.as_view() == *self,
                    _ => false,
                }) {
                    let mut exp = vec![E::zero(); var_map.len()];
                    exp[id] = E::one();
                    poly.monomial(field.one(), exp)
                } else {
                    poly.constant(self.to_owned())
                }
            }
            AtomView::Mul(m) => {
                let mut r = poly.one();
                for arg in m {
                    let arg_r = arg.to_polynomial_in_vars_impl(&r.variables(), poly);
                    r = &r * &arg_r;
                }
                r
            }
            AtomView::Add(a) => {
                let mut coefficients = Vec::new();
                let mut exponents = Vec::new();
                for arg in a {
                    let arg_r = arg.to_polynomial_in_vars_impl(var_map, poly);
                    coefficients.extend(arg_r.coefficients);
                    exponents.extend(arg_r.exponents);
                }
                if coefficients.is_empty() {
                    poly.zero()
                } else if !field.statistical_zero_test
                    && field.custom_normalization.is_none()
                    && coefficients.iter().all(|coefficient| {
                        let mut exact = true;
                        coefficient.visitor(&mut |atom| {
                            if let AtomView::Num(number) = atom {
                                exact &= matches!(
                                    number.get_coeff_view(),
                                    CoefficientView::Natural(..) | CoefficientView::Large(..)
                                );
                            }
                            exact
                        });
                        exact
                    })
                {
                    // These child polynomials already contain nonzero literal
                    // coefficients. Batch each equal-exponent group rather than
                    // repeatedly copying a growing Atom sum. Preserve the old
                    // path for heuristic zeros, custom normalization and other domains.
                    let nvars = var_map.len();
                    let mut indices = (0..coefficients.len()).collect::<Vec<_>>();
                    indices.sort_unstable_by(|&i, &j| {
                        LexOrder::cmp(
                            &exponents[i * nvars..(i + 1) * nvars],
                            &exponents[j * nvars..(j + 1) * nvars],
                        )
                    });
                    let mut collected = MultivariatePolynomial::new(
                        field,
                        Some(coefficients.len()),
                        var_map.clone(),
                    );
                    for group in indices.chunk_by(|&i, &j| {
                        exponents[i * nvars..(i + 1) * nvars]
                            == exponents[j * nvars..(j + 1) * nvars]
                    }) {
                        let first = group[0];
                        let coefficient = if group.len() == 1 {
                            std::mem::replace(&mut coefficients[first], Atom::Zero)
                        } else {
                            field.sum(
                                group
                                    .iter()
                                    .map(|&i| std::mem::replace(&mut coefficients[i], Atom::Zero)),
                            )
                        };
                        collected.append_monomial_back(
                            coefficient,
                            &exponents[first * nvars..(first + 1) * nvars],
                        );
                    }
                    collected
                } else {
                    MultivariatePolynomial::from_coefficient_list(
                        coefficients,
                        exponents,
                        var_map.clone(),
                        field,
                    )
                }
            }
        }
    }

    /// Convert the atom to a rational polynomial, optionally in the variable ordering
    /// specified by `var_map`. If new variables are encountered, they are
    /// added to the variable map. Similarly, non-rational polynomial parts are automatically
    /// defined as a new independent variable in the rational polynomial.
    pub(crate) fn try_to_rational_polynomial<
        R: EuclideanDomain + ConvertToRing,
        RO: EuclideanDomain + PolynomialGCD<E>,
        E: PositiveExponent,
    >(
        &self,
        field: &R,
        out_field: &RO,
        var_map: Option<Arc<Vec<PolyVariable>>>,
    ) -> Result<RationalPolynomial<RO, E>, PolynomialConversionError>
    where
        RationalPolynomial<RO, E>:
            FromNumeratorAndDenominator<R, RO, E> + FromNumeratorAndDenominator<RO, RO, E>,
    {
        let sort_variables = var_map.is_none();
        let mut polynomial =
            self.try_to_rational_polynomial_preserve_power_variables(field, out_field, var_map)?;
        polynomial.numerator.reduce_rational_power_variable_basis();
        polynomial
            .denominator
            .reduce_rational_power_variable_basis();
        polynomial
            .numerator
            .unify_variables(&mut polynomial.denominator);
        if sort_variables {
            polynomial.sort_variables();
        }
        Ok(polynomial)
    }

    /// Convert to a rational polynomial without changing the supplied
    /// rational-power variables to a different basis.
    ///
    /// This is used by equation lifting, where every power variable has a
    /// defining relation and therefore must retain its original identity.
    pub(crate) fn try_to_rational_polynomial_preserve_power_variables<
        R: EuclideanDomain + ConvertToRing,
        RO: EuclideanDomain + PolynomialGCD<E>,
        E: PositiveExponent,
    >(
        &self,
        field: &R,
        out_field: &RO,
        var_map: Option<Arc<Vec<PolyVariable>>>,
    ) -> Result<RationalPolynomial<RO, E>, PolynomialConversionError>
    where
        RationalPolynomial<RO, E>:
            FromNumeratorAndDenominator<R, RO, E> + FromNumeratorAndDenominator<RO, RO, E>,
    {
        let mut polynomial = self.to_rational_polynomial_impl(
            field,
            out_field,
            var_map.as_ref().unwrap_or(&Arc::new(Vec::new())),
        )?;
        polynomial
            .numerator
            .unify_variables(&mut polynomial.denominator);
        if var_map.is_none() {
            polynomial.sort_variables();
        }
        Ok(polynomial)
    }

    fn to_rational_polynomial_impl<
        R: EuclideanDomain + ConvertToRing,
        RO: EuclideanDomain + PolynomialGCD<E>,
        E: PositiveExponent,
    >(
        &self,
        field: &R,
        out_field: &RO,
        var_map: &Arc<Vec<PolyVariable>>,
    ) -> Result<RationalPolynomial<RO, E>, PolynomialConversionError>
    where
        RationalPolynomial<RO, E>:
            FromNumeratorAndDenominator<R, RO, E> + FromNumeratorAndDenominator<RO, RO, E>,
    {
        // see if the current term can be cast into a polynomial using a fast routine
        if let Ok(num) = self.to_polynomial_expanded(field, Some(var_map), true) {
            let den = num.one();
            return Ok(RationalPolynomial::from_num_den(num, den, out_field, false));
        }

        match self {
            AtomView::Num(n) => {
                field
                    .try_element_from_coefficient_view(n.get_coeff_view())
                    .map_err(|reason| {
                        PolynomialConversionError::RationalPolynomialConversionFailed {
                            expression: self.to_owned(),
                            reason,
                        }
                    })?; // must fail
                unreachable!("This case should have been handled by the fast routine")
            }
            AtomView::Var(_) => {
                unreachable!("This case should have been handled by the fast routine")
            }
            AtomView::Pow(p) => {
                let (base, exp) = p.get_base_exp();

                if let Ok(exponent) = Rational::try_from(exp)
                    && let Some(coefficient) = field.try_element_from_pow(base, exponent)
                {
                    let numerator = MultivariatePolynomial::new(field, None, var_map.clone())
                        .constant(coefficient);
                    let denominator = numerator.one();
                    return Ok(RationalPolynomial::from_num_den(
                        numerator,
                        denominator,
                        out_field,
                        false,
                    ));
                }

                // An explicitly supplied power variable may carry a defining
                // relation in the caller. Preserve that exact variable before
                // decomposing negative powers such as x^(-1/2) into
                // (x^(1/2))^-1.
                if let Some(id) = var_map.iter().position(|v| match v {
                    PolyVariable::Power(vv) => vv.as_view() == *self,
                    _ => false,
                }) {
                    let mut exp = vec![E::zero(); var_map.len()];
                    exp[id] = E::one();
                    let numerator = MultivariatePolynomial::new(field, None, var_map.clone())
                        .monomial(field.one(), exp);
                    let denominator = numerator.one();
                    return Ok(RationalPolynomial::from_num_den(
                        numerator,
                        denominator,
                        out_field,
                        false,
                    ));
                }

                if let AtomView::Add(add) = exp {
                    let mut result = RationalPolynomial::new(out_field, var_map.clone());
                    result.numerator = result.numerator.add_constant(out_field.one());
                    for term in add {
                        let factor = base.pow(term);
                        let mut factor = factor.as_view().to_rational_polynomial_impl(
                            field,
                            out_field,
                            &result.numerator.variables(),
                        )?;
                        result.unify_variables(&mut factor);
                        result = &result * &factor;
                    }
                    return Ok(result);
                }

                if let Some((base, nn)) = extract_integer_content_from_exponent(base, exp) {
                    let b = base
                        .as_view()
                        .to_rational_polynomial_impl(field, out_field, var_map)?;

                    return if nn < 0 {
                        if b.is_zero() {
                            return Err(PolynomialConversionError::ZeroDenominator {
                                expression: self.to_owned(),
                            });
                        }
                        let b_inv = b.inv();
                        Ok(b_inv.pow(-nn as u64))
                    } else {
                        Ok(b.pow(nn as u64))
                    };
                }

                // non-integer exponent, convert to new variable
                if let Some(id) = var_map.iter().position(|v| match v {
                    PolyVariable::Power(vv) => vv.as_view() == *self,
                    _ => false,
                }) {
                    let mut exp = vec![E::zero(); var_map.len()];
                    exp[id] = E::one();
                    let r = MultivariatePolynomial::new(field, None, var_map.clone())
                        .monomial(field.one(), exp);
                    let den = r.one();
                    Ok(RationalPolynomial::from_num_den(r, den, out_field, false))
                } else {
                    let mut var_map = var_map.as_ref().clone();
                    var_map.push(PolyVariable::Power(self.to_owned()));
                    let mut exp = vec![E::zero(); var_map.len()];
                    exp[var_map.len() - 1] = E::one();

                    let r = MultivariatePolynomial::new(field, None, Arc::new(var_map))
                        .monomial(field.one(), exp);
                    let den = r.one();
                    Ok(RationalPolynomial::from_num_den(r, den, out_field, false))
                }
            }
            AtomView::Fun(f) => {
                if let Some(coefficient) = field.try_element_from_root(*self) {
                    let numerator = MultivariatePolynomial::new(field, None, var_map.clone())
                        .constant(coefficient);
                    let denominator = numerator.one();
                    return Ok(RationalPolynomial::from_num_den(
                        numerator,
                        denominator,
                        out_field,
                        false,
                    ));
                }

                // check if we have seen this variable before
                if let Some(id) = var_map.iter().position(|v| match v {
                    PolyVariable::Function(_, vv) => vv.as_view() == *self,
                    _ => false,
                }) {
                    let mut exp = vec![E::zero(); var_map.len()];
                    exp[id] = E::one();
                    let r = MultivariatePolynomial::new(field, None, var_map.clone())
                        .monomial(field.one(), exp);
                    let den = r.one();
                    Ok(RationalPolynomial::from_num_den(r, den, out_field, false))
                } else {
                    let mut var_map = var_map.as_ref().clone();
                    var_map.push(PolyVariable::Function(f.get_symbol(), self.to_owned()));
                    let mut exp = vec![E::zero(); var_map.len()];
                    exp[var_map.len() - 1] = E::one();

                    let r = MultivariatePolynomial::new(field, None, Arc::new(var_map))
                        .monomial(field.one(), exp);

                    let den = r.one();
                    Ok(RationalPolynomial::from_num_den(r, den, out_field, false))
                }
            }
            AtomView::Mul(m) => {
                let mut r = RationalPolynomial::new(out_field, var_map.clone());
                r.numerator = r.numerator.add_constant(out_field.one());
                for arg in m {
                    let mut arg_r = arg.to_rational_polynomial_impl(
                        field,
                        out_field,
                        &r.numerator.variables(),
                    )?;
                    r.unify_variables(&mut arg_r);
                    r = &r * &arg_r;
                }
                Ok(r)
            }
            AtomView::Add(a) => {
                // Convert each term in the variables found so far, and add all
                // of them at once instead of accumulating a growing sum.
                let mut vars = var_map.clone();
                let mut terms = Vec::with_capacity(a.get_nargs());
                for arg in a {
                    let term = arg.to_rational_polynomial_impl(field, out_field, &vars)?;
                    vars = term.numerator.variables().clone();
                    terms.push(term);
                }
                Ok(RationalPolynomial::sum(terms)
                    .unwrap_or_else(|| RationalPolynomial::new(out_field, var_map.clone())))
            }
        }
    }

    /// Convert the atom to a rational polynomial with factorized denominators, optionally in the variable ordering
    /// specified by `var_map`. If new variables are encountered, they are
    /// added to the variable map. Similarly, non-rational polynomial parts are automatically
    /// defined as a new independent variable in the rational polynomial.
    pub(crate) fn try_to_factorized_rational_polynomial<
        R: EuclideanDomain + ConvertToRing,
        RO: EuclideanDomain + PolynomialGCD<E>,
        E: PositiveExponent,
    >(
        &self,
        field: &R,
        out_field: &RO,
        var_map: Option<Arc<Vec<PolyVariable>>>,
    ) -> Result<FactorizedRationalPolynomial<RO, E>, PolynomialConversionError>
    where
        FactorizedRationalPolynomial<RO, E>: FromNumeratorAndFactorizedDenominator<R, RO, E>
            + FromNumeratorAndFactorizedDenominator<RO, RO, E>,
        MultivariatePolynomial<RO, E>: Factorize,
    {
        let mut polynomial = self.to_factorized_rational_polynomial_impl(
            field,
            out_field,
            var_map.as_ref().unwrap_or(&Arc::new(Vec::new())),
        )?;
        polynomial.numerator.reduce_rational_power_variable_basis();
        for (denominator, _) in &mut polynomial.denominators {
            denominator.reduce_rational_power_variable_basis();
        }
        let mut polys = vec![&mut polynomial.numerator];
        polys.extend(polynomial.denominators.iter_mut().map(|(d, _)| d));
        MultivariatePolynomial::unify_variables_mut(&mut polys);

        if var_map.is_none() {
            polynomial.sort_variables();
        }
        Ok(polynomial)
    }

    /// Convert using an explicit, complete variable map and factor the denominator.
    /// Coefficients are first interpreted in `field` and converted to `out_field`.
    /// Returns an error if an expression or coefficient cannot be represented.
    pub fn to_factorized_rational_polynomial_impl<
        R: EuclideanDomain + ConvertToRing,
        RO: EuclideanDomain + PolynomialGCD<E>,
        E: PositiveExponent,
    >(
        &self,
        field: &R,
        out_field: &RO,
        var_map: &Arc<Vec<PolyVariable>>,
    ) -> Result<FactorizedRationalPolynomial<RO, E>, PolynomialConversionError>
    where
        FactorizedRationalPolynomial<RO, E>: FromNumeratorAndFactorizedDenominator<R, RO, E>
            + FromNumeratorAndFactorizedDenominator<RO, RO, E>,
        MultivariatePolynomial<RO, E>: Factorize,
    {
        // see if the current term can be cast into a polynomial using a fast routine
        if let Ok(num) = self.to_polynomial_expanded(field, Some(var_map), true) {
            let den = vec![(num.one(), 1)];
            return Ok(FactorizedRationalPolynomial::from_num_den(
                num, den, out_field, false,
            ));
        }

        match self {
            AtomView::Num(n) => {
                field
                    .try_element_from_coefficient_view(n.get_coeff_view())
                    .map_err(|reason| {
                        PolynomialConversionError::FactorizedRationalPolynomialConversionFailed {
                            expression: self.to_owned(),
                            reason,
                        }
                    })?; // must fail
                unreachable!("This case should have been handled by the fast routine")
            }
            AtomView::Var(_) => {
                unreachable!("This case should have been handled by the fast routine")
            }
            AtomView::Pow(p) => {
                let (base, exp) = p.get_base_exp();

                if let AtomView::Add(add) = exp {
                    let mut result = FactorizedRationalPolynomial::new(out_field, var_map.clone());
                    result.numerator = result.numerator.add_constant(out_field.one());
                    result.numer_coeff = out_field.one();
                    for term in add {
                        let factor = base.pow(term);
                        let mut factor = factor.as_view().to_factorized_rational_polynomial_impl(
                            field,
                            out_field,
                            &result.numerator.variables(),
                        )?;
                        result.unify_variables(&mut factor);
                        result = &result * &factor;
                    }
                    return Ok(result);
                }

                if let Some((base, nn)) = extract_integer_content_from_exponent(base, exp) {
                    let b = base
                        .as_view()
                        .to_factorized_rational_polynomial_impl(field, out_field, var_map)?;

                    return if nn < 0 {
                        if b.is_zero() {
                            return Err(PolynomialConversionError::ZeroDenominator {
                                expression: self.to_owned(),
                            });
                        }
                        // invert first to prevent expansion of b^|nn|
                        let b_inv = b.inv();
                        Ok(b_inv.pow(nn.unsigned_abs()))
                    } else {
                        Ok(b.pow(nn as u64))
                    };
                }

                // non-integer exponent, convert to new variable
                if let Some(id) = var_map.iter().position(|v| match v {
                    PolyVariable::Power(vv) => vv.as_view() == *self,
                    _ => false,
                }) {
                    let mut exp = vec![E::zero(); var_map.len()];
                    exp[id] = E::one();
                    let r = MultivariatePolynomial::new(field, None, var_map.clone())
                        .monomial(field.one(), exp);
                    Ok(FactorizedRationalPolynomial::from_num_den(
                        r,
                        vec![],
                        out_field,
                        false,
                    ))
                } else {
                    let mut var_map = var_map.as_ref().clone();
                    var_map.push(PolyVariable::Power(self.to_owned()));
                    let mut exp = vec![E::zero(); var_map.len()];
                    exp[var_map.len() - 1] = E::one();

                    let r = MultivariatePolynomial::new(field, None, Arc::new(var_map))
                        .monomial(field.one(), exp);
                    Ok(FactorizedRationalPolynomial::from_num_den(
                        r,
                        vec![],
                        out_field,
                        false,
                    ))
                }
            }
            AtomView::Fun(f) => {
                // check if we have seen this variable before
                if let Some(id) = var_map.iter().position(|v| match v {
                    PolyVariable::Function(_, vv) => vv.as_view() == *self,
                    _ => false,
                }) {
                    let mut exp = vec![E::zero(); var_map.len()];
                    exp[id] = E::one();
                    let r = MultivariatePolynomial::new(field, None, var_map.clone())
                        .monomial(field.one(), exp);
                    Ok(FactorizedRationalPolynomial::from_num_den(
                        r,
                        vec![],
                        out_field,
                        false,
                    ))
                } else {
                    let mut var_map = var_map.as_ref().clone();
                    var_map.push(PolyVariable::Function(f.get_symbol(), self.to_owned()));
                    let mut exp = vec![E::zero(); var_map.len()];
                    exp[var_map.len() - 1] = E::one();

                    let r = MultivariatePolynomial::new(field, None, Arc::new(var_map))
                        .monomial(field.one(), exp);
                    Ok(FactorizedRationalPolynomial::from_num_den(
                        r,
                        vec![],
                        out_field,
                        false,
                    ))
                }
            }
            AtomView::Mul(m) => {
                let mut r = FactorizedRationalPolynomial::new(out_field, var_map.clone());
                r.numerator = r.numerator.add_constant(out_field.one());
                r.numer_coeff = out_field.one();
                for arg in m {
                    let mut arg_r = arg.to_factorized_rational_polynomial_impl(
                        field,
                        out_field,
                        &r.numerator.variables(),
                    )?;
                    r.unify_variables(&mut arg_r);
                    r = &r * &arg_r;
                }
                Ok(r)
            }
            AtomView::Add(a) => {
                // Convert each term in the variables found so far, and add all
                // of them at once instead of accumulating a growing sum.
                let mut vars = var_map.clone();
                let mut terms = Vec::with_capacity(a.get_nargs());
                for arg in a {
                    let term =
                        arg.to_factorized_rational_polynomial_impl(field, out_field, &vars)?;
                    vars = term.numerator.variables().clone();
                    terms.push(term);
                }
                Ok(
                    FactorizedRationalPolynomial::sum(terms).unwrap_or_else(|| {
                        FactorizedRationalPolynomial::new(out_field, var_map.clone())
                    }),
                )
            }
        }
    }
}

impl<E: Exponent, O: MonomialOrder> MultivariatePolynomial<AtomField, E, O> {
    /// Convert the polynomial to an expression, optionally distributing the polynomial variables over coefficient sums.
    pub fn flatten(&self, distribute: bool) -> Atom {
        let mut out = Atom::default();
        Workspace::get_local().with(|ws| self.flatten_impl(distribute, ws, &mut out));
        out
    }

    fn flatten_impl(&self, expand: bool, ws: &Workspace, out: &mut Atom) {
        if self.is_zero() {
            out.set_from_view(&ws.new_num(0).as_view());
            return;
        }

        let add = out.to_add();

        let mut mul_h = ws.new_atom();
        let mut num_h = ws.new_atom();
        let mut pow_h = ws.new_atom();

        let vars: Vec<Atom> = self.variables().iter().map(|v| v.clone().into()).collect();

        let mut sorted_vars = (0..vars.len()).collect::<Vec<_>>();
        sorted_vars.sort_by_key(|&i| vars[i].clone());

        for monomial in self {
            let mul = mul_h.to_mul();

            for i in &sorted_vars {
                let var = &vars[*i];
                let pow = monomial.exponents[*i];
                if pow != E::zero() {
                    if pow != E::one() {
                        num_h.to_num(pow.to_i32());
                        pow_h.to_pow(var.as_view(), num_h.as_view());
                        mul.extend(pow_h.as_view());
                    } else {
                        mul.extend(var.as_view());
                    }
                }
            }

            if expand {
                if let AtomView::Add(a) = monomial.coefficient.as_view() {
                    let mut tmp = ws.new_atom();
                    for term in a {
                        term.mul_with_ws_into(ws, mul_h.as_view(), &mut tmp);
                        add.extend(tmp.as_view());
                    }
                } else {
                    mul.extend(monomial.coefficient.as_view());
                    add.extend(mul_h.as_view());
                }
            } else {
                mul.extend(monomial.coefficient.as_view());
                add.extend(mul_h.as_view());
            }
        }

        let mut norm = ws.new_atom();
        out.as_view().normalize(ws, &mut norm);
        std::mem::swap(norm.deref_mut(), out);
    }
}

impl<R: Ring, E: Exponent, O: MonomialOrder> MultivariatePolynomial<R, E, O> {
    /// Replace rational powers with a primitive common-root basis. For example,
    /// variables `x^(1/2)` and `x^(1/3)` are replaced by `x^(1/6)`, with
    /// polynomial exponents of 3 and 2 respectively.
    fn reduce_rational_power_variable_basis(&mut self) {
        if self.variables().len() < 2 {
            return;
        }

        let mut groups: Vec<(Atom, Rational, usize)> = Vec::new();

        for variable in self.variables().iter() {
            let PolyVariable::Power(power) = variable else {
                continue;
            };
            let AtomView::Pow(power) = power.as_view() else {
                continue;
            };
            let (base, exponent) = power.get_base_exp();
            let AtomView::Num(exponent) = exponent else {
                continue;
            };
            let CoefficientView::Natural(numerator, denominator, 0, _) = exponent.get_coeff_view()
            else {
                continue;
            };
            if numerator <= 0 || denominator <= 0 {
                continue;
            }

            let base = base.to_owned();
            let exponent = Rational::new(numerator, denominator);
            if let Some((_, exponent_gcd, count)) = groups
                .iter_mut()
                .find(|(candidate, _, _)| *candidate == base)
            {
                *exponent_gcd = exponent_gcd.gcd(&exponent);
                *count += 1;
            } else {
                let has_base = self.variables().iter().any(|variable| variable == &base);
                let exponent_gcd = if has_base {
                    exponent.gcd(&Rational::one())
                } else {
                    exponent
                };
                groups.push((base, exponent_gcd, 1 + has_base as usize));
            }
        }

        if groups.is_empty() {
            return;
        }

        let mut replacements: Vec<Option<(PolyVariable, i32)>> = vec![None; self.variables().len()];

        for (base, exponent_gcd, count) in groups {
            if count < 2 {
                continue;
            }

            let Ok(var) = PolyVariable::try_from(base.pow(exponent_gcd.clone())) else {
                continue;
            };

            let relative_exponent = |variable: &PolyVariable| {
                if let PolyVariable::Power(power) = variable
                    && let AtomView::Pow(power) = power.as_view()
                {
                    let (candidate_base, exponent) = power.get_base_exp();
                    if candidate_base == base
                        && let AtomView::Num(exponent) = exponent
                        && let CoefficientView::Natural(numerator, denominator, 0, _) =
                            exponent.get_coeff_view()
                        && numerator > 0
                        && denominator > 0
                    {
                        return Some(Rational::new(numerator, denominator));
                    }
                }

                (Atom::from(variable.clone()) == base).then(Rational::one)
            };

            if self.variables().iter().any(|variable| {
                relative_exponent(variable).is_some_and(|exponent| {
                    let multiplier = exponent / &exponent_gcd;
                    !multiplier.is_integer() || i32::try_from(multiplier.numerator()).is_err()
                })
            }) {
                continue;
            }

            for (index, variable) in self.variables().iter().enumerate() {
                if let Some(exponent) = relative_exponent(variable) {
                    let multiplier = exponent / &exponent_gcd;
                    replacements[index] = Some((
                        var.clone(),
                        i32::try_from(multiplier.numerator())
                            .expect("power multiplier was range-checked above"),
                    ));
                }
            }
        }

        if replacements.iter().all(Option::is_none) {
            return;
        }

        let mut new_variables = Vec::with_capacity(self.variables().len());
        let mut variable_map = Vec::with_capacity(self.variables().len());
        for (index, variable) in self.variables().iter().enumerate() {
            let (variable, multiplier) = replacements[index]
                .as_ref()
                .map(|(variable, multiplier)| (variable.clone(), *multiplier))
                .unwrap_or_else(|| (variable.clone(), 1));
            let position = if let Some(position) = new_variables.iter().position(|v| v == &variable)
            {
                position
            } else {
                let position = new_variables.len();
                new_variables.push(variable);
                position
            };
            variable_map.push((position, multiplier));
        }

        let mut new_exponents = vec![E::zero(); self.nterms() * new_variables.len()];
        for (old, new) in self
            .exponents_iter()
            .zip(new_exponents.chunks_mut(new_variables.len()))
        {
            for (index, exponent) in old.iter().enumerate() {
                if exponent.is_zero() {
                    continue;
                }
                let (position, multiplier) = variable_map[index];
                let Some(value) = exponent.to_i32().checked_mul(multiplier) else {
                    return;
                };
                let Ok(value) = E::try_from(value) else {
                    return;
                };
                let Some(value) = new[position].checked_add(&value) else {
                    return;
                };
                new[position] = value;
            }
        }

        if self.is_zero() {
            self.set_variables(Arc::new(new_variables));
            self.exponents.clear();
        } else {
            *self = Self::from_coefficient_list(
                self.coefficients.clone(),
                new_exponents,
                Arc::new(new_variables),
                &self.ring(),
            );
        }
    }

    /// Convert the polynomial to a normalized expression using its stored variables
    /// and the coefficient ring's expression conversion.
    ///
    /// # Panics
    ///
    /// Panics if an occurring variable is temporary and has no expression mapping.
    pub fn to_expression(&self) -> Atom
    where
        R::Element: CoefficientToExpression<R>,
    {
        let mut out = Atom::default();
        self.to_expression_into(&mut out);
        out
    }

    /// Replace `out` with the normalized expression represented by this polynomial.
    /// Occurring variables must have expression representations; temporary
    /// variables cannot be converted by this method.
    pub fn to_expression_into(&self, out: &mut Atom)
    where
        R::Element: CoefficientToExpression<R>,
    {
        Workspace::get_local().with(|ws| self.to_expression_with_map(ws, &HashMap::default(), out));
    }

    pub(crate) fn to_expression_with_map(
        &self,
        workspace: &Workspace,
        map: &HashMap<PolyVariable, AtomView>,
        out: &mut Atom,
    ) where
        R::Element: CoefficientToExpression<R>,
    {
        if self.is_zero() {
            out.set_from_view(&workspace.new_num(0).as_view());
            return;
        }

        let add = out.to_add();

        let mut mul_h = workspace.new_atom();
        let mut num_h = workspace.new_atom();
        let mut pow_h = workspace.new_atom();

        let vars: Vec<_> = self
            .variables()
            .iter()
            .enumerate()
            .map(|(index, v)| {
                if !self.contains(index) {
                    return None;
                }

                if let PolyVariable::Temporary(_) = v {
                    let a = map.get(v).expect("Variable missing from map");
                    Some(a.to_owned())
                } else {
                    Some(v.clone().into())
                }
            })
            .collect();

        let mut sorted_vars = (0..vars.len()).collect::<Vec<_>>();

        sorted_vars.sort_by(|&i, &j| match (&vars[i], &vars[j]) {
            (Some(a), Some(b)) => a.as_view().cmp_factors(&b.as_view()),
            (None, Some(_)) => Ordering::Less,
            (Some(_), None) => Ordering::Greater,
            (None, None) => Ordering::Equal,
        });

        for monomial in self {
            let mul = mul_h.to_mul();

            if !self.ring().is_one(monomial.coefficient) {
                monomial
                    .coefficient
                    .coefficient_to_expression(&self.ring(), &mut num_h);
                mul.extend(num_h.as_view());
            }

            for i in &sorted_vars {
                let pow = monomial.exponents[*i];
                if pow != E::zero() {
                    let var = vars[*i]
                        .as_ref()
                        .expect("an active polynomial variable must have an expression");
                    if pow != E::one() {
                        num_h.to_num(pow.to_i32());
                        pow_h.to_pow(var.as_view(), num_h.as_view());
                        mul.extend(pow_h.as_view());
                    } else {
                        mul.extend(var.as_view());
                    }
                }
            }

            add.extend(mul_h.as_view());
        }

        let mut norm = workspace.new_atom();
        out.as_view().normalize(workspace, &mut norm);
        std::mem::swap(norm.deref_mut(), out);
    }

    /// Convert to an expression using `f` to write each coefficient as an atom.
    /// The callback receives the coefficient ring, the coefficient, and reusable
    /// output storage that it must overwrite. Temporary variables are unsupported.
    pub fn to_expression_with_coeff_map<F: Fn(&R, &R::Element, &mut Atom)>(&self, f: F) -> Atom {
        let mut out = Atom::default();
        self.to_expression_with_coeff_map_into(f, &mut out);
        out
    }

    /// Replace `out` with the polynomial's expression, using `f` to write each
    /// coefficient into reusable atom storage. Temporary variables are unsupported.
    pub fn to_expression_with_coeff_map_into<F: Fn(&R, &R::Element, &mut Atom)>(
        &self,
        f: F,
        out: &mut Atom,
    ) {
        Workspace::get_local().with(|ws| self.to_expression_coeff_map_impl(ws, f, out));
    }

    pub(crate) fn to_expression_coeff_map_impl<F: Fn(&R, &R::Element, &mut Atom)>(
        &self,
        workspace: &Workspace,
        f: F,
        out: &mut Atom,
    ) {
        if self.is_zero() {
            out.set_from_view(&workspace.new_num(0).as_view());
            return;
        }

        let add = out.to_add();

        let mut mul_h = workspace.new_atom();
        let mut var_h = workspace.new_atom();
        let mut num_h = workspace.new_atom();
        let mut pow_h = workspace.new_atom();

        let mut coeff = workspace.new_atom();
        for monomial in self {
            let mul = mul_h.to_mul();

            for (var_id, &pow) in self.variables().iter().zip(monomial.exponents) {
                if pow != E::zero() {
                    match var_id {
                        PolyVariable::Symbol(v) => {
                            var_h.to_var(*v);
                        }
                        PolyVariable::Temporary(_) => {
                            unreachable!("Temporary variables not supported");
                        }
                        PolyVariable::Function(_, a) | PolyVariable::Power(a) => {
                            var_h.set_from_view(&a.as_view());
                        }
                    }

                    if pow != E::one() {
                        num_h.to_num(pow.to_i32());
                        pow_h.to_pow(var_h.as_view(), num_h.as_view());
                        mul.extend(pow_h.as_view());
                    } else {
                        mul.extend(var_h.as_view());
                    }
                }
            }

            f(&self.ring(), monomial.coefficient, &mut coeff);
            mul.extend(coeff.as_view());
            add.extend(mul_h.as_view());
        }

        let mut norm = workspace.new_atom();
        out.as_view().normalize(workspace, &mut norm);
        std::mem::swap(norm.deref_mut(), out);
    }
}

impl<R: Ring, E: PositiveExponent> RationalPolynomial<R, E> {
    /// Convert the numerator and denominator to expressions and form their quotient.
    /// Occurring variables must have expression representations; temporary
    /// variables cannot be converted by this method.
    pub fn to_expression(&self) -> Atom
    where
        R::Element: CoefficientToExpression<R>,
    {
        let mut out = Atom::default();
        self.to_expression_into(&mut out);
        out
    }

    /// Replace `out` with the rational function's normalized expression.
    /// Temporary variables must first be mapped to ordinary expression variables.
    pub fn to_expression_into(&self, out: &mut Atom)
    where
        R::Element: CoefficientToExpression<R>,
    {
        Workspace::get_local().with(|ws| self.to_expression_with_map(ws, &HashMap::default(), out));
    }

    /// Convert the rational function to an expression using `f` to write the
    /// coefficients of both numerator and denominator into reusable atom storage.
    /// Temporary variables are unsupported.
    pub fn to_expression_with_coeff_map<F: Fn(&R, &R::Element, &mut Atom) + Clone>(
        &self,
        f: F,
    ) -> Atom {
        let mut num = Atom::default();
        self.numerator
            .to_expression_with_coeff_map_into(f.clone(), &mut num);
        let mut den = Atom::default();
        self.denominator
            .to_expression_with_coeff_map_into(f, &mut den);
        num / den
    }

    /// Convert from a rational polynomial to an atom. The `map` maps all
    /// temporary variables back to atoms.
    pub(crate) fn to_expression_with_map(
        &self,
        workspace: &Workspace,
        map: &HashMap<PolyVariable, AtomView>,
        out: &mut Atom,
    ) where
        R::Element: CoefficientToExpression<R>,
    {
        if self.denominator.is_one() {
            self.numerator.to_expression_with_map(workspace, map, out);
            return;
        }

        let mul = out.to_mul();

        let mut poly = workspace.new_atom();
        self.numerator
            .to_expression_with_map(workspace, map, &mut poly);
        mul.extend(poly.as_view());

        self.denominator
            .to_expression_with_map(workspace, map, &mut poly);

        let mut pow_h = workspace.new_atom();
        pow_h.to_pow(poly.as_view(), workspace.new_num(-1).as_view());
        mul.extend(pow_h.as_view());

        let mut norm = workspace.new_atom();
        out.as_view().normalize(workspace, &mut norm);
        std::mem::swap(norm.deref_mut(), out);
    }
}

impl<R: Ring, E: PositiveExponent> FactorizedRationalPolynomial<R, E> {
    /// Convert the rational function to an expression: the numerator and its
    /// scalar factor, divided by the scalar denominator and every denominator
    /// factor raised to its multiplicity. Occurring variables must have
    /// expression representations; temporary variables cannot be converted.
    pub fn to_expression(&self) -> Atom
    where
        R::Element: CoefficientToExpression<R>,
    {
        let mut out = Atom::default();
        self.to_expression_into(&mut out);
        out
    }

    /// Replace `out` with the rational function's normalized expression.
    /// Temporary variables must first be mapped to ordinary expression variables.
    pub fn to_expression_into(&self, out: &mut Atom)
    where
        R::Element: CoefficientToExpression<R>,
    {
        Workspace::get_local().with(|ws| self.to_expression_with_map(ws, &HashMap::default(), out));
    }

    /// Convert from a factorized rational polynomial to an atom. The `map` maps
    /// all temporary variables back to atoms.
    pub(crate) fn to_expression_with_map(
        &self,
        workspace: &Workspace,
        map: &HashMap<PolyVariable, AtomView>,
        out: &mut Atom,
    ) where
        R::Element: CoefficientToExpression<R>,
    {
        let ring = self.numerator.ring();
        let mul = out.to_mul();

        let mut part = workspace.new_atom();
        if !ring.is_one(&self.numer_coeff) {
            self.numer_coeff.coefficient_to_expression(ring, &mut part);
            mul.extend(part.as_view());
        }

        self.numerator
            .to_expression_with_map(workspace, map, &mut part);
        mul.extend(part.as_view());

        let mut pow_h = workspace.new_atom();
        if !ring.is_one(&self.denom_coeff) {
            self.denom_coeff.coefficient_to_expression(ring, &mut part);
            pow_h.to_pow(part.as_view(), workspace.new_num(-1).as_view());
            mul.extend(pow_h.as_view());
        }

        for (denominator, power) in &self.denominators {
            denominator.to_expression_with_map(workspace, map, &mut part);
            pow_h.to_pow(
                part.as_view(),
                workspace.new_num(-(*power as i64)).as_view(),
            );
            mul.extend(pow_h.as_view());
        }

        let mut norm = workspace.new_atom();
        out.as_view().normalize(workspace, &mut norm);
        std::mem::swap(norm.deref_mut(), out);
    }
}

impl Token {
    /// Parse this token tree directly as a polynomial over `field`.
    /// `var_name_map` gives the accepted input names in the same order as
    /// `var_map`. Returns an error for unknown names, unsupported syntax,
    /// or coefficients that cannot be converted to the ring.
    pub fn to_polynomial<R: Ring + ConvertToRing, E: Exponent>(
        &self,
        field: &R,
        var_map: &Arc<Vec<PolyVariable>>,
        var_name_map: &[SmartString<LazyCompact>],
    ) -> Result<MultivariatePolynomial<R, E>, Cow<'static, str>> {
        fn parse_factor<R: Ring + ConvertToRing, E: Exponent>(
            factor: &Token,
            var_name_map: &[SmartString<LazyCompact>],
            coefficient: &mut R::Element,
            exponents: &mut SmallVec<[E; INLINED_EXPONENTS]>,
            field: &R,
        ) -> Result<(), Cow<'static, str>> {
            match factor {
                Token::Number(n, false) => match n.parse::<Integer>() {
                    Ok(x) => {
                        field.mul_assign(coefficient, &field.element_from_integer(x));
                    }
                    Err(e) => Err(format!("Could not parse number: {e}"))?,
                },
                Token::ID(x) => {
                    let Some(index) = var_name_map.iter().position(|v| v == x) else {
                        Err(format!("Variable {x} not specified in variable map"))?
                    };
                    exponents[index] += E::one();
                }
                Token::Op(_, _, Operator::Neg, args) => {
                    if args.len() != 1 {
                        Err("Wrong args for neg")?;
                    }

                    *coefficient = field.neg(&*coefficient);
                    parse_factor(&args[0], var_name_map, coefficient, exponents, field)?;
                }
                Token::Op(_, _, Operator::Pow, args) => {
                    if args.len() != 2 {
                        Err("Wrong args for pow")?;
                    }

                    let var_index = match &args[0] {
                        Token::ID(v) => match var_name_map.iter().position(|v1| v == v1) {
                            Some(p) => p,
                            None => Err(format!("Variable {v} not specified in variable map"))?,
                        },
                        _ => Err("Unsupported base")?,
                    };

                    match &args[1] {
                        Token::Number(n, false) => {
                            // a negative exponent or one that does not fit in `E` is
                            // an error, so that the caller can fall back to a
                            // rational polynomial
                            let Some(e) = n.parse::<i32>().ok().and_then(|x| E::try_from(x).ok())
                            else {
                                Err("Invalid exponent")?
                            };
                            exponents[var_index] = exponents[var_index]
                                .checked_add(&e)
                                .ok_or("Exponent overflow")?;
                        }
                        _ => Err("Unsupported exponent")?,
                    }
                }
                _ => Err("Unsupported expression")?,
            }

            Ok(())
        }

        fn parse_term<R: Ring + ConvertToRing, E: Exponent>(
            term: &Token,
            var_name_map: &[SmartString<LazyCompact>],
            coefficients: &mut Vec<R::Element>,
            all_exponents: &mut Vec<E>,
            field: &R,
        ) -> Result<(), Cow<'static, str>> {
            let mut coefficient = field.one();
            let mut exponents = smallvec![E::zero(); var_name_map.len()];

            match term {
                Token::Op(_, _, Operator::Mul, args) => {
                    for factor in args {
                        parse_factor(
                            factor,
                            var_name_map,
                            &mut coefficient,
                            &mut exponents,
                            field,
                        )?;
                    }
                }
                Token::Op(_, _, Operator::Neg, args) => {
                    if args.len() != 1 {
                        Err("Wrong args for neg")?;
                    }

                    coefficient = field.neg(&coefficient);

                    match &args[0] {
                        Token::Op(_, _, Operator::Mul, args) => {
                            for factor in args {
                                parse_factor(
                                    factor,
                                    var_name_map,
                                    &mut coefficient,
                                    &mut exponents,
                                    field,
                                )?;
                            }
                        }
                        _ => parse_factor(
                            &args[0],
                            var_name_map,
                            &mut coefficient,
                            &mut exponents,
                            field,
                        )?,
                    }
                }
                _ => parse_factor(term, var_name_map, &mut coefficient, &mut exponents, field)?,
            }

            coefficients.push(coefficient);
            all_exponents.extend_from_slice(&exponents);
            Ok(())
        }

        if var_name_map.len() != var_map.len() {
            Err("The variable map and the variable name map have different lengths")?;
        }

        let terms = match self {
            Token::Op(_, _, Operator::Add, args) => args.as_slice(),
            _ => std::slice::from_ref(self),
        };

        // the terms can be in any order, so sort them once
        let mut coefficients = Vec::with_capacity(terms.len());
        let mut exponents = Vec::with_capacity(terms.len() * var_name_map.len());
        for term in terms {
            parse_term(term, var_name_map, &mut coefficients, &mut exponents, field)?;
        }

        Ok(MultivariatePolynomial::from_coefficient_list(
            coefficients,
            exponents,
            var_map.clone(),
            field,
        ))
    }

    /// Parse the contents of Symbolica's fast rational polynomial format
    /// `[n]`, `[n,d]` or `[n,d1,p1,d2,p2,...]`, which stands for `n/(d1^p1*d2^p2*...)`,
    /// with [Token::parse_polynomial]. Whitespace around the parts is ignored.
    ///
    /// Returns the numerator and the denominators with their powers, leaving out
    /// denominators that are one or have power zero, and all denominators if the
    /// numerator is zero.
    fn parse_fast_rational_polynomial<R: Ring + ConvertToRing, E: PositiveExponent>(
        input: &str,
        var_map: &Arc<Vec<PolyVariable>>,
        var_name_map: &[SmartString<LazyCompact>],
        field: &R,
    ) -> Result<
        (
            MultivariatePolynomial<R, E>,
            Vec<(MultivariatePolynomial<R, E>, usize)>,
        ),
        Cow<'static, str>,
    > {
        let parse_poly = |part: &str| -> Result<MultivariatePolynomial<R, E>, Cow<'static, str>> {
            let part = part.trim();
            if part.is_empty() {
                Err(format!("Empty polynomial in [{input}]"))?;
            }

            let (rest, poly) =
                Token::parse_polynomial(part.as_bytes(), var_map, var_name_map, field);
            if !rest.is_empty() {
                let rest = String::from_utf8_lossy(rest);
                let rest = if rest.chars().count() > 40 {
                    format!("{}...", rest.chars().take(40).collect::<String>())
                } else {
                    rest.into_owned()
                };
                Err(format!(
                    "Could not parse polynomial in []: unexpected input '{rest}'"
                ))?;
            }

            Ok(poly)
        };

        let parse_power = |part: &str| -> Result<usize, Cow<'static, str>> {
            part.trim()
                .parse::<usize>()
                .map_err(|e| format!("Could not parse power '{}' in []: {e}", part.trim()).into())
        };

        let mut iter = input.split(',');
        let num = parse_poly(iter.next().unwrap_or_default())?;

        let mut dens = vec![];
        if let Some(den) = iter.next() {
            let den = parse_poly(den)?;
            let pow = match iter.next() {
                Some(p) => parse_power(p)?,
                None => 1,
            };
            dens.push((den, pow));

            while let Some(den) = iter.next() {
                let den = parse_poly(den)?;
                let pow = parse_power(iter.next().ok_or("Missing power in []")?)?;
                dens.push((den, pow));
            }
        }

        if dens.iter().any(|(d, _)| d.is_zero()) {
            Err("Zero denominator in []")?;
        }

        if num.is_zero() {
            dens.clear();
        }

        dens.retain(|(d, p)| *p > 0 && !d.is_one());
        Ok((num, dens))
    }

    /// Convert a parsed expression to a rational polynomial if possible,
    /// skipping the conversion to a Symbolica expression. This method
    /// is faster if the parsed expression is already in the same format
    /// i.e. the ordering is the same
    pub fn to_rational_polynomial<
        R: EuclideanDomain + ConvertToRing,
        RO: EuclideanDomain + ConvertToRing + PolynomialGCD<E>,
        E: PositiveExponent,
    >(
        &self,
        field: &R,
        out_field: &RO,
        var_map: &Arc<Vec<PolyVariable>>,
        var_name_map: &[SmartString<LazyCompact>],
    ) -> Result<RationalPolynomial<RO, E>, Cow<'static, str>>
    where
        RationalPolynomial<RO, E>:
            FromNumeratorAndDenominator<R, RO, E> + FromNumeratorAndDenominator<RO, RO, E>,
    {
        // use a faster routine to parse the rational polynomial
        if let Token::RationalPolynomial(r) = self {
            let (num, dens) =
                Self::parse_fast_rational_polynomial::<R, E>(r, var_map, var_name_map, field)?;

            // the exponents of the expanded denominator must fit in E
            for var in 0..num.nvars() {
                let mut degree = 0u64;
                for (d, p) in &dens {
                    degree = (d.degree(var).to_u32() as u64)
                        .checked_mul(*p as u64)
                        .and_then(|x| x.checked_add(degree))
                        .ok_or("Denominator power in [] is too large")?;
                }
                if i32::try_from(degree)
                    .ok()
                    .and_then(|x| E::try_from(x).ok())
                    .is_none()
                {
                    Err("Denominator power in [] does not fit in the exponent type")?;
                }
            }

            let mut den: Option<MultivariatePolynomial<R, E>> = None;
            for (d, p) in dens {
                let p = u32::try_from(p).map_err(|_| "Denominator power in [] is too large")?;
                let d = if p == 1 { d } else { d.pow(p as usize) };
                den = Some(match den {
                    Some(den) => &den * &d,
                    None => d,
                });
            }
            let den = den.unwrap_or_else(|| num.one());

            // in the fast format [a,b], the gcd of a and b should always be 1
            return Ok(RationalPolynomial::from_num_den(num, den, out_field, false));
        }

        // see if the current term can be cast into a polynomial using a fast routine
        if let Ok(num) = self.to_polynomial(field, var_map, var_name_map) {
            let den = num.one();
            return Ok(RationalPolynomial::from_num_den(num, den, out_field, false));
        }

        match self {
            Token::Number(_, false) | Token::ID(_) => {
                let num = self.to_polynomial(field, var_map, var_name_map)?;
                let den = num.one();
                Ok(RationalPolynomial::from_num_den(num, den, out_field, false))
            }
            Token::Op(_, _, Operator::Inv, args) => {
                assert!(args.len() == 1);
                let r = args[0].to_rational_polynomial(field, out_field, var_map, var_name_map)?;
                if r.is_zero() {
                    Err("Zero denominator")?;
                }
                Ok(r.inv())
            }
            Token::Op(_, _, Operator::Pow, args) => {
                // we have a pow that could not be parsed by to_polynomial
                // if the exponent is not a negative integer, we pass the
                // subexpression to the general routine
                let negative_exponent = match &args[1] {
                    Token::Number(n, false) => n.parse::<i32>().ok().filter(|e| *e < 0),
                    _ => None,
                };
                if let Some(e) = negative_exponent {
                    let r =
                        args[0].to_rational_polynomial(field, out_field, var_map, var_name_map)?;
                    if r.is_zero() {
                        Err("Zero denominator")?;
                    }
                    let r = r.inv();
                    if e == -1 {
                        Ok(r)
                    } else {
                        Ok(r.pow(e.unsigned_abs() as u64))
                    }
                } else {
                    Workspace::get_local().with(|ws| {
                        let mut atom = ws.new_atom();
                        self.to_atom_with_output_and_var_map(ws, var_map, var_name_map, &mut atom)?;
                        atom.as_view()
                            .to_rational_polynomial_impl(field, out_field, var_map)
                            .map_err(|e| Cow::Owned(e.to_string()))
                    })
                }
            }
            Token::Op(_, _, Operator::Mul, args) => {
                let mut r = RationalPolynomial::new(out_field, var_map.clone());
                r.numerator = r.numerator.add_constant(out_field.one());
                for arg in args {
                    let mut arg_r =
                        arg.to_rational_polynomial(field, out_field, var_map, var_name_map)?;
                    r.unify_variables(&mut arg_r);
                    r = &r * &arg_r;
                }
                Ok(r)
            }
            Token::Op(_, _, Operator::Add, args) => {
                // Add all terms at once instead of accumulating a growing sum.
                let terms = args
                    .iter()
                    .map(|arg| arg.to_rational_polynomial(field, out_field, var_map, var_name_map))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(RationalPolynomial::sum(terms)
                    .unwrap_or_else(|| RationalPolynomial::new(out_field, var_map.clone())))
            }
            Token::Op(_, _, Operator::Neg, args) => {
                let r = args[0].to_rational_polynomial(field, out_field, var_map, var_name_map)?;

                Ok(r.neg())
            }
            _ => Workspace::get_local().with(|ws| {
                let mut atom = ws.new_atom();
                self.to_atom_with_output_and_var_map(ws, var_map, var_name_map, &mut atom)?;
                atom.as_view()
                    .to_rational_polynomial_impl(field, out_field, var_map)
                    .map_err(|e| Cow::Owned(e.to_string()))
            }),
        }
    }

    /// Convert a parsed expression to a rational polynomial if possible,
    /// skipping the conversion to a Symbolica expression. This method
    /// is faster if the parsed expression is already in the same format
    /// i.e. the ordering is the same
    pub fn to_factorized_rational_polynomial<
        R: EuclideanDomain + ConvertToRing,
        RO: EuclideanDomain + ConvertToRing + PolynomialGCD<E>,
        E: PositiveExponent,
    >(
        &self,
        field: &R,
        out_field: &RO,
        var_map: &Arc<Vec<PolyVariable>>,
        var_name_map: &[SmartString<LazyCompact>],
    ) -> Result<FactorizedRationalPolynomial<RO, E>, Cow<'static, str>>
    where
        FactorizedRationalPolynomial<RO, E>: FromNumeratorAndFactorizedDenominator<R, RO, E>
            + FromNumeratorAndFactorizedDenominator<RO, RO, E>,
        MultivariatePolynomial<RO, E>: Factorize,
    {
        // use a faster routine to parse the rational polynomial
        if let Token::RationalPolynomial(r) = self {
            let (num, dens) =
                Self::parse_fast_rational_polynomial(r, var_map, var_name_map, field)?;

            // in the fast format [n,d1,p1,d2,p2,...] every denominator is irreducible and unique
            // TODO: set do_factor to true for [n,d] as this may have just the gcd being 1
            return Ok(FactorizedRationalPolynomial::from_num_den(
                num, dens, out_field, false,
            ));
        }

        // see if the current term can be cast into a polynomial using a fast routine
        if let Ok(num) = self.to_polynomial(field, var_map, var_name_map) {
            let den = vec![(num.one(), 1)];
            return Ok(FactorizedRationalPolynomial::from_num_den(
                num, den, out_field, false,
            ));
        }

        match self {
            Token::Number(_, false) | Token::ID(_) => {
                let num = self.to_polynomial(field, var_map, var_name_map)?;
                let den = vec![(num.one(), 1)];
                Ok(FactorizedRationalPolynomial::from_num_den(
                    num, den, out_field, false,
                ))
            }
            Token::Op(_, _, Operator::Inv, args) => {
                assert!(args.len() == 1);
                let r = args[0].to_factorized_rational_polynomial(
                    field,
                    out_field,
                    var_map,
                    var_name_map,
                )?;
                Ok(r.inv())
            }
            Token::Op(_, _, Operator::Pow, args) => {
                // we have a pow that could not be parsed by to_polynomial
                // if the exponent is not -1, we pass the subexpression to
                // the general routine
                if Token::Number("-1".into(), false) == args[1] {
                    let r = args[0].to_factorized_rational_polynomial(
                        field,
                        out_field,
                        var_map,
                        var_name_map,
                    )?;
                    Ok(r.inv())
                } else {
                    Workspace::get_local().with(|ws| {
                        let mut atom = ws.new_atom();
                        self.to_atom_with_output_and_var_map(ws, var_map, var_name_map, &mut atom)?;
                        atom.as_view()
                            .to_factorized_rational_polynomial_impl(field, out_field, var_map)
                            .map_err(|e| Cow::Owned(e.to_string()))
                    })
                }
            }
            Token::Op(_, _, Operator::Mul, args) => {
                let mut r = FactorizedRationalPolynomial::new(out_field, var_map.clone());
                r.numerator = r.numerator.add_constant(out_field.one());
                r.numer_coeff = out_field.one();
                for arg in args {
                    if let Token::Op(_, _, Operator::Inv, inv_args) = arg {
                        debug_assert!(inv_args.len() == 1);
                        let mut arg_r = inv_args[0].to_factorized_rational_polynomial(
                            field,
                            out_field,
                            var_map,
                            var_name_map,
                        )?;

                        r.unify_variables(&mut arg_r);
                        r = &r / &arg_r;
                    } else {
                        let mut arg_r = arg.to_factorized_rational_polynomial(
                            field,
                            out_field,
                            var_map,
                            var_name_map,
                        )?;
                        r.unify_variables(&mut arg_r);
                        r = &r * &arg_r;
                    }
                }
                Ok(r)
            }
            Token::Op(_, _, Operator::Add, args) => {
                // Add all terms at once instead of accumulating a growing sum.
                let terms = args
                    .iter()
                    .map(|arg| {
                        arg.to_factorized_rational_polynomial(
                            field,
                            out_field,
                            var_map,
                            var_name_map,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(FactorizedRationalPolynomial::sum(terms).unwrap_or_else(|| {
                    FactorizedRationalPolynomial::new(out_field, var_map.clone())
                }))
            }
            Token::Op(_, _, Operator::Neg, args) => {
                let r = args[0].to_factorized_rational_polynomial(
                    field,
                    out_field,
                    var_map,
                    var_name_map,
                )?;

                Ok(r.neg())
            }
            _ => Workspace::get_local().with(|ws| {
                let mut atom = ws.new_atom();
                self.to_atom_with_output_and_var_map(ws, var_map, var_name_map, &mut atom)?;
                atom.as_view()
                    .to_factorized_rational_polynomial_impl(field, out_field, var_map)
                    .map_err(|e| Cow::Owned(e.to_string()))
            }),
        }
    }
}

#[test]
fn expanded_opaque_functions() {
    use crate::domains::rational::Q;

    let parse = |s| Atom::parse(s, "poly_test", Default::default()).unwrap();
    let input = parse("f(x)^2+f(exp(x))+3*f(x)+sin(x)*exp(2*y)^2+x^(2*y)+x^y+exp(x+y)+x^(y+2)");
    let polynomial = input
        .as_view()
        .to_polynomial_expanded::<_, u8>(&Q, None, true)
        .unwrap();
    // f(x), f(exp(x)), sin(x), exp(y), x^y, exp(x) and x
    assert_eq!(polynomial.nvars(), 7);
    assert_eq!(polynomial.to_expression(), input);

    // Negative and fractional powers, also as parts of an exponent sum, keep
    // the full conversion.
    for special in ["x^(-y)", "x^(-2*y)", "x^(y-1)", "x^(y+1/2)", "(x+1)^(y+1)"] {
        assert!(
            parse(special)
                .as_view()
                .to_polynomial_expanded::<_, u8>(&Q, None, true)
                .is_err()
        );
    }
}

#[cfg(test)]
mod opaque_fast_path_tests {
    use std::cell::Cell;
    use std::sync::Arc;

    use crate::atom::{Atom, AtomCore};
    use crate::domains::algebraic::AlgebraicExtension;
    use crate::domains::factorized_rational_polynomial::FactorizedRationalPolynomial;
    use crate::domains::integer::Z;
    use crate::domains::rational::Q;
    use crate::poly::PolyVariable;

    thread_local! {
        /// Test switch: send built-in calls and powers with non-numeric exponents
        /// through the full conversion routines.
        pub(super) static ENABLED: Cell<bool> = const { Cell::new(true) };
    }

    fn parse(source: &str) -> Atom {
        Atom::parse(source, "opaque_fast_path_tests", Default::default()).unwrap()
    }

    /// Evaluate `convert` with the opaque bulk route and with the full routines.
    fn fast_and_full<T>(convert: impl Fn() -> T) -> (T, T) {
        let fast = convert();
        ENABLED.with(|enabled| enabled.set(false));
        let full = convert();
        ENABLED.with(|enabled| enabled.set(true));
        (fast, full)
    }

    fn sum(n: usize, factor: impl Fn(usize) -> String) -> String {
        (0..n)
            .map(|k| {
                format!(
                    "{}/{}*ep^{}*f({})^{}*{}",
                    k + 1,
                    k % 5 + 2,
                    k % 7,
                    k % 3,
                    k / 21,
                    factor(k)
                )
            })
            .collect::<Vec<_>>()
            .join("+")
    }

    fn assert_same_factorized<R: crate::domains::EuclideanDomain + std::fmt::Debug>(
        fast: &FactorizedRationalPolynomial<R, u32>,
        full: &FactorizedRationalPolynomial<R, u32>,
        context: &str,
    ) where
        R::Element: std::fmt::Debug,
    {
        assert_eq!(
            fast.numerator.variables(),
            full.numerator.variables(),
            "{context}"
        );
        assert_eq!(fast.numerator, full.numerator, "{context}");
        assert_eq!(fast.numer_coeff, full.numer_coeff, "{context}");
        assert_eq!(fast.denom_coeff, full.denom_coeff, "{context}");
        let mut left = fast.denominators.clone();
        let mut right = full.denominators.clone();
        left.sort_by_key(|(factor, power)| (format!("{factor}"), *power));
        right.sort_by_key(|(factor, power)| (format!("{factor}"), *power));
        assert_eq!(left, right, "{context}");
    }

    /// Every conversion routine gives the same result with and without the
    /// opaque bulk route, for an empty map, the complete map and a map with a
    /// redundant entry for a whole power with integer content.
    fn assert_same(source: &str, bulk: bool) {
        let expression = parse(source);
        let view = expression.as_view();
        let empty = Arc::new(Vec::<PolyVariable>::new());

        assert_eq!(
            view.to_polynomial_expanded::<_, u32>(&Q, Some(&empty), true)
                .is_ok(),
            bulk,
            "{source}"
        );

        let (_, complete) =
            fast_and_full(|| view.to_polynomial_impl::<_, u32>(&Q, &empty).unwrap());
        let complete = complete.variables();
        let mut redundant = complete.as_ref().clone();
        redundant.push(PolyVariable::Power(parse("x^(4*ep)")));
        redundant.push(PolyVariable::Power(parse("x^(ep+1)")));
        let redundant = Arc::new(redundant);

        for (name, map) in [
            ("empty", &empty),
            ("complete", &complete),
            ("redundant", &redundant),
        ] {
            let context = format!("{source} with the {name} map");

            let (fast, full) =
                fast_and_full(|| view.to_polynomial_impl::<_, u32>(&Q, map).unwrap());
            assert_eq!(fast.variables(), full.variables(), "{context}");
            assert_eq!(fast, full, "{context}");

            let (fast, full) = fast_and_full(|| {
                view.to_rational_polynomial_impl::<_, _, u32>(&Q, &Z, map)
                    .unwrap()
            });
            assert_eq!(
                fast.numerator.variables(),
                full.numerator.variables(),
                "{context}"
            );
            assert_eq!(fast.numerator, full.numerator, "{context}");
            assert_eq!(fast.denominator, full.denominator, "{context}");

            let (fast, full) = fast_and_full(|| {
                view.to_factorized_rational_polynomial_impl::<_, _, u32>(&Q, &Z, map)
                    .unwrap()
            });
            assert_same_factorized(&fast, &full, &context);

            let (fast, full) = fast_and_full(|| view.to_polynomial_in_vars::<u32>(map));
            assert_eq!(fast.variables(), full.variables(), "{context}");
            assert_eq!(fast, full, "{context}");

            let field = AlgebraicExtension::complex(Q);
            let gaussian = &parse("𝑖") * &expression;
            let (fast, full) = fast_and_full(|| {
                gaussian
                    .as_view()
                    .to_factorized_rational_polynomial_impl::<_, _, u32>(&field, &field, map)
                    .unwrap()
            });
            assert_same_factorized(&fast, &full, &context);
            let (fast, full) = fast_and_full(|| {
                gaussian
                    .as_view()
                    .to_polynomial_impl::<_, u32>(&field, map)
                    .unwrap()
            });
            assert_eq!(fast.variables(), full.variables(), "{context}");
            assert_eq!(fast, full, "{context}");
        }
    }

    #[test]
    fn opaque_powers_convert_in_bulk_like_the_full_routines() {
        // a primitive power, its integer multiples and a power of a power
        assert_same(&sum(60, |k| format!("x^({}*ep)", k % 4 + 1)), true);
        assert_same(
            &sum(60, |k| format!("(m^(-2))^({}*ep)", 4 * (k % 2 + 1))),
            true,
        );
        assert_same(
            &sum(30, |k| {
                format!("x^(ep/{})*y^({}*ep/3)", k % 3 + 1, k % 4 + 1)
            }),
            true,
        );
        assert_same(
            &sum(30, |k| {
                format!("(1+x)^({}*ep)*2^({}*g)", k % 2 + 1, k % 3 + 1)
            }),
            true,
        );
        assert_same(&sum(20, |k| format!("x^({}*𝑖*ep)", k % 2 + 1)), true);
        // a redundant whole power, negative content and sums in the exponent
        assert_same(&sum(20, |k| format!("x^({}*ep)*x^(4*ep)", k % 4 + 1)), true);
        assert_same("x^(4*ep)", true);
        assert_same(
            &sum(40, |k| format!("𝑒^(-{}*g)*x^(ep+{})", k % 3 + 1, k % 2)),
            false,
        );
        assert_same(&sum(20, |k| format!("x^(-{}*ep)", k % 3 + 1)), false);
        // exponent sums are products of their parts
        assert_same(
            &sum(40, |k| {
                format!("x^(ep+{})*y^({}*ep+{}*g+1)", k % 3, k % 2 + 1, k % 3 + 2)
            }),
            true,
        );
        assert_same(
            &sum(30, |k| format!("2^(g+{})*(x*y)^(ep+{})", k % 3, k % 2)),
            true,
        );
        assert_same(
            &sum(30, |k| format!("exp(x+{}*y)*f(z)^(ep+g)", k % 3 + 1)),
            true,
        );
        assert_same(&sum(20, |k| format!("x^(ep+1)*x^(ep+{})", k % 3)), true);
        // ... unless a part is a negative or fractional power or a sum
        assert_same(&sum(20, |k| format!("x^(ep-{})", k % 2 + 1)), false);
        assert_same(&sum(20, |k| format!("x^(ep+{}/2)", 2 * (k % 2) + 1)), false);
        assert_same(&sum(20, |k| format!("(1+x)^(ep+{})", k % 2 + 1)), false);
        // numeric fractional exponents keep the full routines
        assert_same(&sum(20, |k| format!("x^({}/2)", 2 * (k % 3) + 1)), false);
    }

    #[test]
    fn builtin_calls_convert_in_bulk_like_the_full_routines() {
        assert_same(
            &sum(40, |k| format!("exp(y)^{}*log(z)*h({k})", k % 3)),
            true,
        );
        assert_same(
            &sum(30, |k| {
                format!("sin(x)^{}*exp({}*y)*cos({k})", k % 4, k % 3 + 1)
            }),
            true,
        );
        assert_same(
            &sum(30, |k| format!("root(1-10*x^2+x^4,3)^{}*x^ep", k % 3)),
            true,
        );
        assert_same(&sum(30, |k| format!("𝑒^({}*log(x))", k % 3 + 1)), true);
        // exp(x+y) is the exponent sum 𝑒^(x+y), so 𝑒^x*𝑒^y
        assert_same(&sum(30, |k| format!("exp(x+y)*sin(x)^{}", k % 3)), true);
    }

    #[test]
    fn coefficient_field_roots_keep_the_full_routines() {
        // The field Q(a) with a^4-10*a^2+1 represents root(1-10*x^2+x^4,3), so
        // the polynomial routines make it a coefficient there; over the
        // rationals it is a variable like any other call.
        let expression = parse(&sum(30, |k| {
            format!("root(1-10*x^2+x^4,3)^{}*x^({}*ep)", k % 3, k % 2 + 1)
        }));
        let view = expression.as_view();
        let field =
            AlgebraicExtension::new(parse("a^4-10*a^2+1").to_polynomial::<_, u16>(&Q, None));
        let empty = Arc::new(Vec::<PolyVariable>::new());
        assert!(
            view.to_polynomial_expanded::<_, u32>(&field, Some(&empty), true)
                .is_err()
        );
        assert!(
            view.to_polynomial_expanded::<_, u32>(&Q, Some(&empty), true)
                .is_ok()
        );

        let (fast, full) =
            fast_and_full(|| view.to_polynomial_impl::<_, u32>(&field, &empty).unwrap());
        assert_eq!(fast.variables(), full.variables());
        assert_eq!(fast, full);
        // the root is a coefficient of the field, not a variable
        assert!(fast.variables().iter().all(
            |v| !matches!(v, PolyVariable::Function(s, _) if *s == crate::transcendental::root())
        ));

        let (fast, full) = fast_and_full(|| {
            view.to_factorized_rational_polynomial_impl::<_, _, u32>(&field, &field, &empty)
                .unwrap()
        });
        assert_same_factorized(&fast, &full, "quartic field");
    }
}

#[cfg(test)]
mod bulk_sum_tests {
    use std::sync::Arc;

    use crate::atom::{Atom, AtomCore, AtomView};
    use crate::domains::algebraic::AlgebraicExtension;
    use crate::domains::factorized_rational_polynomial::FactorizedRationalPolynomial;
    use crate::domains::integer::Z;
    use crate::domains::rational::Q;
    use crate::domains::rational_polynomial::RationalPolynomial;
    use crate::poly::PolyVariable;
    use crate::poly::polynomial::MultivariatePolynomial;

    fn parse(source: &str) -> Atom {
        Atom::parse(source, "bulk_sum_tests", Default::default()).unwrap()
    }

    fn sorted_denominators<R: crate::domains::Ring, E: crate::poly::PositiveExponent>(
        f: &FactorizedRationalPolynomial<R, E>,
    ) -> Vec<(String, usize)> {
        let mut d = f
            .denominators
            .iter()
            .map(|(d, p)| (format!("{d}"), *p))
            .collect::<Vec<_>>();
        d.sort();
        d
    }

    /// The terms of a sum, converted in the variables found so far, as the
    /// conversion routines do before adding them.
    fn convert_terms<T>(
        expression: &Atom,
        mut convert: impl FnMut(AtomView<'_>, &Arc<Vec<PolyVariable>>) -> T,
        variables: impl Fn(&T) -> Arc<Vec<PolyVariable>>,
    ) -> Vec<T> {
        let AtomView::Add(sum) = expression.as_view() else {
            panic!("not a sum: {expression}");
        };
        let mut vars = Arc::new(vec![]);
        sum.iter()
            .map(|term| {
                let t = convert(term, &vars);
                vars = variables(&t);
                t
            })
            .collect()
    }

    /// Sums with polynomial terms, repeated and distinct denominators, scalar
    /// denominators, cancellations and opaque factors. Each is a sum with many
    /// terms, so that the conversion routines take the general route.
    fn sums() -> Vec<String> {
        let many =
            |n: usize, f: &dyn Fn(usize) -> String| (0..n).map(f).collect::<Vec<_>>().join("+");
        vec![
            many(40, &|k| format!("{}*x^{}*y^{}", k + 1, k % 5, k % 3)) + "+1/(x+1)",
            many(40, &|k| format!("{}*x^{}/(x+1)", k + 1, k % 4)) + "+y",
            many(30, &|k| {
                format!("x^{}/(x+{})^{}", k % 3, k % 4 + 1, k % 2 + 1)
            }),
            many(30, &|k| {
                format!("{}/({}*x+{})", k + 1, k % 3 + 2, 2 * (k % 3 + 2))
            }),
            many(20, &|k| {
                format!("x^{k}/(x^2-1)-x^{k}/((x-1)*(x+1))+y^{}", k % 3)
            }),
            "x/(x+1)+1/(x+1)+x^2/(x-1)-1/(x-1)".to_string(),
            // cancels to zero only after adding the rational functions
            "x/(x+1)+1/(x+1)-1+y/(y+2)+2/(y+2)-1+z/(2*z+6)+3/(2*z+6)-1/2".to_string(),
            many(20, &|k| {
                format!("f({})/(x+y)+x^({}*ep)/(x-y)^2", k % 3, k % 2 + 1)
            }),
            many(20, &|k| {
                format!("{}/(x+1)+{}*z/(y+1)+w^{}", k + 1, k % 3, k)
            }),
        ]
    }

    #[test]
    fn conversions_add_terms_like_a_growing_sum() {
        for source in sums() {
            let expression = parse(&source);
            let empty = Arc::new(Vec::<PolyVariable>::new());

            let terms = convert_terms(
                &expression,
                |t, v| {
                    t.to_rational_polynomial_impl::<_, _, u16>(&Q, &Z, v)
                        .unwrap()
                },
                |t| t.numerator.variables().clone(),
            );
            let mut reference = RationalPolynomial::new(&Z, empty.clone());
            for t in &terms {
                reference = &reference + t;
            }
            let bulk = expression
                .as_view()
                .to_rational_polynomial_impl::<_, _, u16>(&Q, &Z, &empty)
                .unwrap();
            assert_eq!(
                bulk.numerator.variables(),
                reference.numerator.variables(),
                "{source}"
            );
            assert_eq!(bulk, reference, "{source}");
            assert_eq!(
                RationalPolynomial::sum(terms).unwrap(),
                reference,
                "{source}"
            );

            let terms = convert_terms(
                &expression,
                |t, v| {
                    t.to_factorized_rational_polynomial_impl::<_, _, u16>(&Q, &Z, v)
                        .unwrap()
                },
                |t| t.numerator.variables().clone(),
            );
            let mut reference = FactorizedRationalPolynomial::new(&Z, empty.clone());
            for t in &terms {
                reference = &reference + t;
            }
            let bulk = expression
                .as_view()
                .to_factorized_rational_polynomial_impl::<_, _, u16>(&Q, &Z, &empty)
                .unwrap();
            for result in [bulk, FactorizedRationalPolynomial::sum(terms).unwrap()] {
                assert_eq!(
                    result.numerator.variables(),
                    reference.numerator.variables(),
                    "{source}"
                );
                assert_eq!(result.numerator, reference.numerator, "{source}");
                assert_eq!(result.numer_coeff, reference.numer_coeff, "{source}");
                assert_eq!(result.denom_coeff, reference.denom_coeff, "{source}");
                assert_eq!(
                    sorted_denominators(&result),
                    sorted_denominators(&reference),
                    "{source}"
                );
            }

            // over the Gaussian rationals as well
            let field = AlgebraicExtension::complex(Q);
            let gaussian = parse(&format!("𝑖*({source})")).expand();
            let terms = convert_terms(
                &gaussian,
                |t, v| {
                    t.to_factorized_rational_polynomial_impl::<_, _, u16>(&field, &field, v)
                        .unwrap()
                },
                |t| t.numerator.variables().clone(),
            );
            let mut reference = FactorizedRationalPolynomial::new(&field, empty.clone());
            for t in &terms {
                reference = &reference + t;
            }
            let bulk = gaussian
                .as_view()
                .to_factorized_rational_polynomial_impl::<_, _, u16>(&field, &field, &empty)
                .unwrap();
            assert_eq!(bulk.numerator, reference.numerator, "{source}");
            assert_eq!(bulk.numer_coeff, reference.numer_coeff, "{source}");
            assert_eq!(bulk.denom_coeff, reference.denom_coeff, "{source}");
            assert_eq!(
                sorted_denominators(&bulk),
                sorted_denominators(&reference),
                "{source}"
            );
        }
    }

    #[test]
    fn token_conversions_add_terms_like_a_growing_sum() {
        use crate::parser::{Operator, ParseSettings, Token};
        use smartstring::{LazyCompact, SmartString};

        let names = ["x", "y", "z", "w"];
        let var_map = Arc::new(
            names
                .iter()
                .map(|n| PolyVariable::from(parse(n).get_symbol().unwrap()))
                .collect::<Vec<_>>(),
        );
        let names = names
            .iter()
            .map(|n| SmartString::<LazyCompact>::from(*n))
            .collect::<Vec<_>>();

        // the sums without opaque functions, which the token route cannot parse
        for source in sums().into_iter().filter(|s| !s.contains('f')) {
            let token = Token::parse(&source, ParseSettings::polynomial()).unwrap();
            let Token::Op(_, _, Operator::Add, args) = &token else {
                panic!("not a sum: {source}");
            };
            let expression = parse(&source);

            let mut reference = RationalPolynomial::new(&Z, var_map.clone());
            for arg in args {
                let mut t = arg
                    .to_rational_polynomial::<_, _, u16>(&Q, &Z, &var_map, &names)
                    .unwrap();
                reference.unify_variables(&mut t);
                reference = &reference + &t;
            }
            let bulk = token
                .to_rational_polynomial::<_, _, u16>(&Q, &Z, &var_map, &names)
                .unwrap();
            assert_eq!(
                bulk.numerator.variables(),
                reference.numerator.variables(),
                "{source}"
            );
            assert_eq!(bulk, reference, "{source}");
            let from_expression = expression
                .as_view()
                .to_rational_polynomial_impl::<_, _, u16>(&Q, &Z, &var_map)
                .unwrap();
            assert_eq!(bulk, from_expression, "{source}");

            let mut reference = FactorizedRationalPolynomial::new(&Z, var_map.clone());
            for arg in args {
                let mut t = arg
                    .to_factorized_rational_polynomial::<_, _, u16>(&Q, &Z, &var_map, &names)
                    .unwrap();
                reference.unify_variables(&mut t);
                reference = &reference + &t;
            }
            let bulk = token
                .to_factorized_rational_polynomial::<_, _, u16>(&Q, &Z, &var_map, &names)
                .unwrap();
            assert_eq!(
                bulk.numerator.variables(),
                reference.numerator.variables(),
                "{source}"
            );
            assert_eq!(bulk.numerator, reference.numerator, "{source}");
            assert_eq!(bulk.numer_coeff, reference.numer_coeff, "{source}");
            assert_eq!(bulk.denom_coeff, reference.denom_coeff, "{source}");
            assert_eq!(
                sorted_denominators(&bulk),
                sorted_denominators(&reference),
                "{source}"
            );
            let from_expression = expression
                .as_view()
                .to_factorized_rational_polynomial_impl::<_, _, u16>(&Q, &Z, &var_map)
                .unwrap();
            assert_eq!(
                bulk.to_expression(),
                from_expression.to_expression(),
                "{source}"
            );
        }
    }

    #[test]
    fn polynomial_conversion_adds_terms_like_a_growing_sum() {
        // a term with a negative power takes the general route of the sum
        let source = (0..50)
            .map(|k| format!("{}*x^{}*f({})", k + 1, k % 6, k % 4))
            .collect::<Vec<_>>()
            .join("+")
            + "+(x+y)^2+x^(1/2)";
        let expression = parse(&source);
        let empty = Arc::new(Vec::<PolyVariable>::new());
        let terms = convert_terms(
            &expression,
            |t, v| t.to_polynomial_impl::<_, u16>(&Q, v).unwrap(),
            |t| t.variables().clone(),
        );
        let mut reference = MultivariatePolynomial::new(&Q, None, empty.clone());
        for t in &terms {
            reference = &reference + t;
        }
        let bulk = expression
            .as_view()
            .to_polynomial_impl::<_, u16>(&Q, &empty)
            .unwrap();
        assert_eq!(bulk.variables(), reference.variables());
        assert_eq!(bulk, reference);
        assert_eq!(MultivariatePolynomial::sum(terms).unwrap(), reference);
    }

    #[test]
    fn bulk_sums_unify_unrelated_variable_maps() {
        let parts = ["x^2+1", "y-x", "z*x+3", "1/(y+1)", "x/(z+x)", "w"];
        let rationals = parts
            .iter()
            .map(|p| {
                parse(p)
                    .as_view()
                    .to_rational_polynomial_impl::<_, _, u16>(&Q, &Z, &Arc::new(vec![]))
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let mut reference = rationals[0].clone();
        for t in &rationals[1..] {
            reference = &reference + t;
        }
        let bulk = RationalPolynomial::sum(rationals).unwrap();
        assert_eq!(bulk.to_expression(), reference.to_expression());

        let factorized = parts
            .iter()
            .map(|p| {
                parse(p)
                    .as_view()
                    .to_factorized_rational_polynomial_impl::<_, _, u16>(&Q, &Z, &Arc::new(vec![]))
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let mut reference = factorized[0].clone();
        for t in &factorized[1..] {
            reference = &reference + t;
        }
        let bulk = FactorizedRationalPolynomial::sum(factorized).unwrap();
        assert_eq!(bulk.to_expression(), reference.to_expression());

        let polynomials = ["x^2+1", "y-x", "z*x+3", "w"]
            .iter()
            .map(|p| parse(p).to_polynomial::<_, u16>(&Q, None))
            .collect::<Vec<_>>();
        let mut reference = polynomials[0].clone();
        for t in &polynomials[1..] {
            reference = &reference + t;
        }
        let bulk = MultivariatePolynomial::sum(polynomials).unwrap();
        assert_eq!(bulk.to_expression(), reference.to_expression());

        assert!(MultivariatePolynomial::<_, u16>::sum(Vec::<MultivariatePolynomial<Q, u16>>::new()).is_none());
    }

    #[test]
    fn ring_sum_and_iterator_sum_use_bulk_sums() {
        use crate::domains::Ring;
        use crate::domains::atom::AtomField;
        use crate::domains::factorized_rational_polynomial::FactorizedRationalPolynomialField;
        use crate::domains::rational_polynomial::RationalPolynomialField;
        use crate::poly::polynomial::PolynomialRing;

        let parts = ["x^2+1", "y-x", "z*x+3", "1/(y+1)", "x/(z+x)", "w", "-x^2"];
        let atoms = parts.iter().map(|p| parse(p)).collect::<Vec<_>>();
        let expected = Atom::sum(&atoms);

        let field = AtomField::new();
        assert_eq!(field.sum(atoms.clone()), expected);
        assert_eq!(atoms.iter().sum::<Atom>(), expected);
        assert_eq!(field.sum(vec![]), Atom::num(0));

        let empty = Arc::new(vec![]);
        let rationals = atoms
            .iter()
            .map(|a| {
                a.as_view()
                    .to_rational_polynomial_impl::<_, _, u16>(&Q, &Z, &empty)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let field = RationalPolynomialField::<_, u16>::new(Z);
        let expected = rationals[1..]
            .iter()
            .fold(rationals[0].clone(), |a, b| &a + b)
            .to_expression();
        assert_eq!(field.sum(rationals.clone()).to_expression(), expected);
        assert_eq!(
            rationals
                .iter()
                .sum::<RationalPolynomial<_, u16>>()
                .to_expression(),
            expected
        );
        assert_eq!(
            rationals
                .clone()
                .into_iter()
                .sum::<RationalPolynomial<_, u16>>()
                .to_expression(),
            expected
        );
        assert!(field.is_zero(&field.sum(vec![])));

        let factorized = atoms
            .iter()
            .map(|a| {
                a.as_view()
                    .to_factorized_rational_polynomial_impl::<_, _, u16>(&Q, &Z, &empty)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let field = FactorizedRationalPolynomialField::<_, u16>::new(Z, empty.clone());
        let expected = factorized[1..]
            .iter()
            .fold(factorized[0].clone(), |a, b| &a + b)
            .to_expression();
        assert_eq!(field.sum(factorized.clone()).to_expression(), expected);
        assert_eq!(
            factorized
                .iter()
                .sum::<FactorizedRationalPolynomial<_, u16>>()
                .to_expression(),
            expected
        );
        assert_eq!(
            factorized
                .clone()
                .into_iter()
                .sum::<FactorizedRationalPolynomial<_, u16>>()
                .to_expression(),
            expected
        );
        assert!(field.is_zero(&field.sum(vec![])));

        let polynomial_parts = ["x^2+1", "y-x", "z*x+3", "w", "-x^2"];
        let expected = Atom::sum(polynomial_parts.iter().map(|p| parse(p)));
        let polynomials = polynomial_parts
            .iter()
            .map(|p| parse(p).to_polynomial::<_, u16>(&Q, None))
            .collect::<Vec<_>>();
        let ring = PolynomialRing::<_, u16>::new(Q);
        assert_eq!(ring.sum(polynomials.clone()).to_expression(), expected);
        assert_eq!(
            polynomials
                .iter()
                .sum::<MultivariatePolynomial<_, u16>>()
                .to_expression(),
            expected
        );
        assert_eq!(
            polynomials
                .into_iter()
                .sum::<MultivariatePolynomial<_, u16>>()
                .to_expression(),
            expected
        );
        assert!(ring.sum(vec![]).is_zero());
    }

    #[test]
    #[should_panic(expected = "empty iterator")]
    fn iterator_sum_of_no_polynomials_panics() {
        let _ = Vec::<MultivariatePolynomial<_, u16>>::new()
            .into_iter()
            .sum::<MultivariatePolynomial<crate::domains::rational::RationalField, u16>>();
    }

    #[test]
    fn factorized_rational_polynomials_convert_to_expressions() {
        for source in [
            "0",
            "3/4",
            "-2*x^2*y+4*x",
            "(3*x+6)/(2*(x-1)^2*(y+1))",
            "-x/(4*(x^2+1)^3)",
            "f(x)^2/(x+f(x))+x^(1/2)",
        ] {
            let expression = parse(source);
            let converted = expression
                .as_view()
                .to_factorized_rational_polynomial_impl::<_, _, u16>(&Q, &Z, &Arc::new(vec![]))
                .unwrap();
            let roundtrip = converted.to_expression();
            assert_eq!(
                (roundtrip - &expression).expand().as_view().together(),
                Atom::num(0),
                "{source} -> {converted}"
            );
        }
    }
}
