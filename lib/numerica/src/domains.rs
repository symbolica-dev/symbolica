//! Defines core algebraic traits and data structures.
//!
//! The core trait is [Ring], which has two binary operations, addition and multiplication.
//! Each ring has an associated element type, that should not be confused with the ring type itself.
//! For example:
//! - The ring of integers [Z](type@integer::Z) has elements of type [Integer].
//! - The ring of rational numbers [Q](type@rational::Q) has elements of type [Rational](rational::Rational).
//! - The ring of finite fields [FiniteField](finite_field::FiniteField) has elements of type [FiniteField](finite_field::FiniteFieldElement).
//! - The ring of polynomials has elements of type `MultivariatePolynomial`.
//!
//! In general, the ring elements do not implement operations such as addition or multiplication,
//! but rather the ring itself does. Most Symbolica structures are generic over the ring type.
//!
//! An extension of the ring trait is the [`EuclideanDomain`] trait, which adds the ability to compute remainders, quotients, and gcds.
//! Another extension is the [`Field`] trait, which adds the ability to divide and invert elements.
//! Rings with a meaningful random distribution can separately implement [`SampleableRing`].
pub mod arith;
pub mod backend;
pub mod dual;
pub mod finite_field;
pub mod float;
pub mod integer;
mod polynomial_layouts;
pub mod rational;

use std::borrow::{Borrow, Cow};
use std::fmt::{Debug, Display, Error, Formatter};
use std::hash::Hash;
use std::ops::{Add, Deref, Div, Mul, RangeInclusive, Sub};

use rand_core::RngCore;

use integer::{Integer, Z};
use rational::Rational;

use crate::kernels::RingKernels;
use crate::printer::legacy::{PrintOptions, PrintState};

/// The internal ordering trait is used to compare elements of a ring.
/// This ordering is defined even for rings that do not have a total ordering, such
/// as complex numbers.
pub trait InternalOrdering {
    /// Compare two elements using an internal ordering.
    fn internal_cmp(&self, other: &Self) -> std::cmp::Ordering;
}

macro_rules! impl_internal_ordering {
    ($($t:ty),*) => {
        $(
            impl InternalOrdering for $t {
                fn internal_cmp(&self, other: &Self) -> std::cmp::Ordering {
                    self.cmp(other)
                }
            }
        )*
    };
}

impl_internal_ordering!(u8);
impl_internal_ordering!(u32);
impl_internal_ordering!(u64);

macro_rules! impl_internal_ordering_range {
    ($($t:ty),*) => {
        $(
            impl<T: InternalOrdering> InternalOrdering for $t {
                fn internal_cmp(&self, other: &Self) -> std::cmp::Ordering {
                    match self.len().cmp(&other.len()) {
                        std::cmp::Ordering::Equal => (),
                        ord => return ord,
                    }

                    for (i, j) in self.iter().zip(other) {
                        match i.internal_cmp(&j) {
                            std::cmp::Ordering::Equal => {}
                            ord => return ord,
                        }
                    }

                    std::cmp::Ordering::Equal
                }
            }
        )*
    };
}

impl_internal_ordering_range!([T]);
impl_internal_ordering_range!(Vec<T>);

/// Rings whose elements contain all the knowledge of the ring itself,
/// for example integers. A counterexample would be finite field elements,
/// as they do not store the prime.
pub trait SelfRing: Clone + PartialEq + Eq + Hash + InternalOrdering + Debug + Display {
    fn is_zero(&self) -> bool;
    fn is_one(&self) -> bool;
    /// Return the magnitude if the value is known to be negative.
    /// Rings without a distinguished sign may always return `None`.
    fn negative_magnitude(&self) -> Option<Self> {
        None
    }

    #[deprecated(note = "use Printable::print_to or call .render() in Symbolica")]
    fn format<W: std::fmt::Write>(
        &self,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error>;

    #[deprecated(note = "use .render().with(&options).to_string() in Symbolica")]
    fn format_string(&self, opts: &PrintOptions, state: PrintState) -> String {
        opts.format_value(self, state)
    }
}

/// A set is a collection of elements.
pub trait Set: Clone + PartialEq + Eq + Hash + Debug + Display {
    /// The element of a set. For example, the elements of the ring of integers [Z](type@integer::Z), `Z::Element`, are [Integer].
    type Element: Clone + PartialEq + Eq + Hash + InternalOrdering + Debug;

    /// The number of elements in the set. `None` is used for infinite sets.
    fn size(&self) -> Option<Integer>;
}

/// Operations on rings. They should be implemented for `T = <Self as Set>::Element` and `T = &<Self as Set>::Element`.
pub trait RingOps<T>: Set {
    /// Compute `a + b`.
    fn add(&self, a: T, b: T) -> Self::Element;
    /// Compute `a - b`.
    fn sub(&self, a: T, b: T) -> Self::Element;
    /// Compute `a * b`.
    fn mul(&self, a: T, b: T) -> Self::Element;
    /// Compute `-a`.
    fn neg(&self, a: T) -> Self::Element;

    /// In-place addition: `a += b`.
    fn add_assign(&self, a: &mut Self::Element, b: T);
    /// In-place subtraction: `a -= b`.
    fn sub_assign(&self, a: &mut Self::Element, b: T);
    /// In-place multiplication: `a *= b`.
    fn mul_assign(&self, a: &mut Self::Element, b: T);
    /// In-place fused multiply-add: `a += b * c`.
    fn add_mul_assign(&self, a: &mut Self::Element, b: T, c: T);
    /// In-place fused multiply-subtract: `a -= b * c`.
    fn sub_mul_assign(&self, a: &mut Self::Element, b: T, c: T);
}

/// The implementation of [`Ring::add_mul_assign_many`] and
/// [`Ring::sub_mul_assign_many`] (if `negate`) for rings with [`Ring::BATCHED_SUM`].
/// A single product is added with a fused multiply-add instead.
fn add_products_with_sum<'a, R: Ring + ?Sized, I>(
    ring: &R,
    accumulator: &mut R::Element,
    products: I,
    negate: bool,
) where
    R::Element: 'a,
    I: IntoIterator<Item = (&'a R::Element, &'a R::Element)>,
{
    let mut products = products.into_iter();
    let Some((a, b)) = products.next() else {
        return;
    };
    let Some((c, d)) = products.next() else {
        if negate {
            ring.sub_mul_assign(accumulator, a, b);
        } else {
            ring.add_mul_assign(accumulator, a, b);
        }
        return;
    };

    let products = [(a, b), (c, d)].into_iter().chain(products).map(|(a, b)| {
        let p = ring.mul(a, b);
        if negate { ring.neg(p) } else { p }
    });
    // The accumulator is always passed on, even if it is zero, as `sum` may
    // keep information from it, such as the variables of a polynomial.
    let first = std::mem::replace(accumulator, ring.zero());
    *accumulator = ring.sum(std::iter::once(first).chain(products));
}

/// Failure to compute a root or a rational power in the current ring.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PowerError {
    /// No root of this degree exists in the ring.
    NoRoot,
    /// The implementation cannot decide or construct this root.
    Unsupported,
    /// The degree of a root must be positive.
    ZeroDegree,
    /// Negative powers require an invertible element.
    NonInvertible,
    /// The exponent exceeds the supported range.
    ExponentOverflow,
}

impl Display for PowerError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NoRoot => "no such root exists in this ring",
            Self::Unsupported => "this ring does not support the requested root",
            Self::ZeroDegree => "root degree must be positive",
            Self::NonInvertible => "negative powers require an invertible element",
            Self::ExponentOverflow => "exponent exceeds the supported range",
        })
    }
}

impl std::error::Error for PowerError {}

/// A ring is a set with two binary operations, addition and multiplication.
/// Examples of rings include the integers, rational numbers, and polynomials.
///
/// Each ring has an element type, that should not be confused with the ring type itself.
/// For example:
/// - The ring of integers [Z](type@integer::Z) has elements of type [Integer].
/// - The ring of rational numbers [Q](type@rational::Q) has elements of type [Rational](rational::Rational).
/// - The ring of finite fields [FiniteField](finite_field::FiniteField) has elements of type [FiniteField](finite_field::FiniteFieldElement).
/// - The ring of polynomials has elements of type `MultivariatePolynomial`.
///
/// In general, the ring elements do not implement operations such as addition or multiplication,
/// but rather the ring itself does. Most Symbolica structures are generic over the ring type.
///
/// Use [arith!](crate::arith) to perform infix arithmetic on ring elements, for example:
/// ```rust
/// # use numerica::{arith, domains::{Ring, finite_field::{FiniteFieldCore, Zp}}};
/// let z5 = Zp::new(5);
/// let a = z5.to_element(3);
/// let r = arith!(z5, &a ^ 2 + 2 * a - 2);
/// assert_eq!(r, a);
/// ```
///
/// An extension of the ring trait is the [`EuclideanDomain`] trait, which adds the ability to compute remainders, quotients, and gcds.
/// Another extension is the [`Field`] trait, which adds the ability to divide and invert elements.
/// [`RootRing`] provides fallible root extraction and rational powers.
/// Random sampling is provided separately by [`SampleableRing`].
pub trait Ring:
    Set + RingOps<<Self as Set>::Element> + for<'a> RingOps<&'a <Self as Set>::Element>
{
    /// Return the additive identity `0`.
    fn zero(&self) -> Self::Element;
    /// Return the multiplicative identity `1`.
    fn one(&self) -> Self::Element;

    /// Whether [`sum`](Self::sum) adds a batch of elements faster than
    /// repeated [`add_assign`](RingOps::add_assign), for example because it
    /// merges all terms and normalizes the result once. If set, the default
    /// [`add_mul_assign_many`](Self::add_mul_assign_many) and
    /// [`sub_mul_assign_many`](Self::sub_mul_assign_many) batch multiple products.
    const BATCHED_SUM: bool = false;

    /// Add owned elements, returning zero for an empty iterator.
    fn sum<I>(&self, elements: I) -> Self::Element
    where
        I: IntoIterator<Item = Self::Element>,
    {
        let mut elements = elements.into_iter();
        let Some(mut sum) = elements.next() else {
            return self.zero();
        };
        for element in elements {
            self.add_assign(&mut sum, element);
        }
        sum
    }

    /// Multiply owned elements, returning one for an empty iterator.
    fn product<I>(&self, elements: I) -> Self::Element
    where
        I: IntoIterator<Item = Self::Element>,
    {
        let mut elements = elements.into_iter();
        let Some(mut product) = elements.next() else {
            return self.one();
        };
        for element in elements {
            self.mul_assign(&mut product, element);
        }
        product
    }

    /// Embed the integer `n` as `n * 1`.
    ///
    /// In a field extension, the result lies in its prime subfield.
    ///
    /// ```
    /// use numerica::domains::{Ring, integer::Integer, rational::Q};
    /// assert_eq!(Q.nth((-3).into()), Q.nth(Integer::from(-3)));
    /// assert_eq!(Q.nth(4u64.into()), Q.pow(&Q.nth(2.into()), 2));
    /// ```
    fn nth(&self, n: Integer) -> Self::Element;

    /// Uniformly sample a small integer from an inclusive range and embed it in this ring.
    ///
    /// # Panics
    ///
    /// Panics if the range is empty.
    #[inline]
    fn sample_small_integer<R: RngCore + ?Sized>(
        &self,
        rng: &mut R,
        range: RangeInclusive<i64>,
    ) -> Self::Element {
        let (lower, upper) = range.into_inner();
        self.sample_integer(rng, lower.into()..=upper.into())
    }
    /// Uniformly sample an arbitrary-precision integer from an inclusive range
    /// and embed it in this ring.
    ///
    /// # Panics
    ///
    /// Panics if the range is empty.
    fn sample_integer<R: RngCore + ?Sized>(
        &self,
        rng: &mut R,
        range: RangeInclusive<Integer>,
    ) -> Self::Element {
        self.nth(Z.sample(rng, &range))
    }
    /// Return `b` raised to the power of `e`.
    fn pow(&self, b: &Self::Element, e: u64) -> Self::Element;

    /// Return `true` iff `a` is the additive identity `0`.
    fn is_zero(&self, a: &Self::Element) -> bool;
    /// Return `true` iff `a` is the multiplicative identity `1`.
    fn is_one(&self, a: &Self::Element) -> bool;
    /// Return the magnitude if the value is known to be negative.
    /// Rings without a distinguished sign may always return `None`.
    fn negative_magnitude(&self, _value: &Self::Element) -> Option<Self::Element> {
        None
    }

    /// Should return `true` iff `gcd(1,x)` returns `1` for any `x`.
    /// For fraction fields, this is most often `false`, as `gcd(1,1/2)` is commonly
    /// defined to be `1/2`.
    fn one_is_gcd_unit() -> bool;
    /// The characteristic of the ring, i.e., the smallest positive integer `n` such that
    /// `n * 1 = 0`. If no such `n` exists, return `0`.
    fn characteristic(&self) -> Integer;

    /// Invert `a` if `a` is a unit in the ring. If is not, return `None`.
    /// For example, in [Z](type@integer::Z), only `1` and `-1` are invertible.
    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element>;

    /// Return the result of dividing `a` by `b`, if possible and if the result is unique.
    /// For example, in [Z](type@integer::Z), `4/2` is possible but `3/2` is not.
    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element>;

    /// Divide an owned numerator exactly, allowing implementations to reuse its storage.
    #[inline]
    fn try_div_owned(&self, a: Self::Element, b: &Self::Element) -> Option<Self::Element> {
        self.try_div(&a, b)
    }

    /// Divide an owned numerator that is known to be exactly divisible by `b`.
    ///
    /// Specialized domains can use a faster exact-division primitive that omits remainder
    /// construction and validation.
    #[inline]
    fn exact_div_owned(&self, a: Self::Element, b: &Self::Element) -> Self::Element {
        self.try_div_owned(a, b)
            .expect("exact division produced a remainder")
    }

    /// Return coefficient-domain-specific bulk operation kernels.
    ///
    /// Algorithms query the relevant capability once per bulk operation; its implementation
    /// performs the inner coefficient loop.
    #[inline]
    fn kernels(&self) -> RingKernels<'_, Self::Element> {
        RingKernels::empty()
    }

    /// Add several coefficient products to one accumulator.
    ///
    /// Domains can override this to amortize reduction or representation changes
    /// over the complete chain. An empty chain leaves the accumulator unchanged.
    /// If [`BATCHED_SUM`](Self::BATCHED_SUM) is set, two or more products are
    /// added together with the accumulator in one call of [`sum`](Self::sum).
    #[inline]
    fn add_mul_assign_many<'a, I>(&self, accumulator: &mut Self::Element, products: I)
    where
        Self::Element: 'a,
        I: IntoIterator<Item = (&'a Self::Element, &'a Self::Element)>,
    {
        if Self::BATCHED_SUM {
            add_products_with_sum(self, accumulator, products, false);
        } else {
            for (left, right) in products {
                self.add_mul_assign(accumulator, left, right);
            }
        }
    }

    /// Subtract several coefficient products from one accumulator.
    ///
    /// Domains with tagged or multiprecision elements can override this to select the
    /// accumulator representation once for the entire chain.
    /// If [`BATCHED_SUM`](Self::BATCHED_SUM) is set, two or more products are
    /// subtracted from the accumulator in one call of [`sum`](Self::sum).
    #[inline]
    fn sub_mul_assign_many<'a, I>(&self, accumulator: &mut Self::Element, products: I)
    where
        Self::Element: 'a,
        I: IntoIterator<Item = (&'a Self::Element, &'a Self::Element)>,
    {
        if Self::BATCHED_SUM {
            add_products_with_sum(self, accumulator, products, true);
        } else {
            for (left, right) in products {
                self.sub_mul_assign(accumulator, left, right);
            }
        }
    }

    /// Format a ring element with custom [PrintOptions] and [PrintState].
    #[deprecated(
        note = "use PrintableRing::print_element or call .render() on ring.wrap(element) in Symbolica"
    )]
    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error>;

    /// Format a coefficient as a MathML fragment. Structural domains can
    /// override this; the default safely preserves the exact domain notation.
    #[deprecated(note = "use PrintableRing::print_element or Render::mathml in Symbolica")]
    fn format_mathml<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        opts.write_scalar_mathml(self, element, state, f)
    }

    /// Whether the ring does not contain additional information
    /// that cannot be inferred from any element of the ring.
    /// For example, [Z](type@integer::Z) and [Q](type@rational::Q) have independent elements,
    /// while [FiniteField](finite_field::FiniteField) does not, as the prime is part of the ring itself
    /// and not part of the elements.
    ///
    /// Types that return `true` can implement [SelfRing].
    fn has_independent_elements(&self) -> bool {
        false
    }

    /// Format the ring itself.
    fn format_ring<W: std::fmt::Write>(
        &self,
        _opts: &PrintOptions,
        _state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        f.write_fmt(format_args!("{}", self)).map(|_| false)
    }

    /// Create a new printer for the given ring element that
    /// can be used in a [format!] macro.
    fn printer<'a>(&'a self, element: &'a Self::Element) -> RingPrinter<'a, Self> {
        RingPrinter::new(self, element)
    }

    /// Wrap an element of the ring together with the ring itself, so that
    /// operators such as `+` and `*` can be used.
    ///
    /// ```
    /// use numerica::domains::{Ring, finite_field::{FiniteFieldCore, Zp}};
    /// let z = Zp::new(5);
    /// let w = z.wrap(z.to_element(3));
    /// let sub = w - &z.to_element(2);
    /// assert_eq!(*sub, z.one());
    /// ```
    fn wrap(&self, element: Self::Element) -> WrappedRingElement<Self, &Self>
    where
        Self: Sized,
    {
        WrappedRingElement::new(self, element)
    }
}

/// A ring with an algorithm for extracting roots without extending the ring.
/// Implementations may support only certain degrees or elements. They must
/// distinguish a proven absence of roots from an unsupported case.
pub trait RootRing: Ring {
    /// Return one `n`th root of `a` in this ring. Reuse this root if the choice
    /// among multiple roots must be consistent.
    /// [`PowerError::NoRoot`] rules out a root in this ring.
    /// [`PowerError::Unsupported`] makes no claim about existence.
    ///
    /// ```
    /// use numerica::domains::{PowerError, RootRing, integer::Z};
    /// assert_eq!(Z.try_root(&27.into(), 3), Ok(3.into()));
    /// assert_eq!(Z.try_root(&28.into(), 3), Err(PowerError::NoRoot));
    /// ```
    fn try_root(&self, a: &Self::Element, n: u64) -> Result<Self::Element, PowerError>;

    /// Raise `base` to an integer or rational exponent in this ring.
    /// Only fractional exponents `p/q` require a [`q`th root](Self::try_root).
    /// Negative exponents require a unit. The default accepts `|p|` up to `u32::MAX` and
    /// denominators up to `u64::MAX`.
    ///
    /// ```
    /// use numerica::domains::{PowerError, Ring, RootRing, rational::Q};
    /// assert_eq!(Q.try_pow(&Q.nth(2.into()), -3), Ok((1, 8).into()));
    /// assert_eq!(Q.try_pow(&(4, 9).into(), (-3, 2)), Ok((27, 8).into()));
    /// assert_eq!(Q.try_pow(&Q.nth(2.into()), (1, 2)), Err(PowerError::NoRoot));
    /// ```
    fn try_pow(
        &self,
        base: &Self::Element,
        exp: impl Into<Rational>,
    ) -> Result<Self::Element, PowerError> {
        let exp = exp.into();
        let power =
            u32::try_from(exp.numerator_ref().abs()).map_err(|_| PowerError::ExponentOverflow)?;
        if power == 0 {
            return Ok(self.one());
        }
        let mut factor = if exp.is_integer() {
            Cow::Borrowed(base)
        } else {
            let degree =
                u64::try_from(exp.denominator()).map_err(|_| PowerError::ExponentOverflow)?;
            Cow::Owned(self.try_root(base, degree)?)
        };
        if exp.is_negative() {
            factor = Cow::Owned(self.try_inv(&factor).ok_or(PowerError::NonInvertible)?);
        }
        Ok(if power == 1 {
            factor.into_owned()
        } else {
            self.pow(&factor, power.into())
        })
    }
}

/// A ring whose elements can be sampled according to a ring-specific policy.
pub trait SampleableRing: Ring {
    /// Configuration that defines the distribution over ring elements.
    type SamplingPolicy;

    /// Sample an element according to `policy`.
    fn sample<R: RngCore + ?Sized>(
        &self,
        rng: &mut R,
        policy: &Self::SamplingPolicy,
    ) -> Self::Element;

    /// Sample according to `policy`, conditioned on the result being nonzero.
    ///
    /// The policy must give nonzero elements positive probability.
    ///
    /// ```
    /// use numerica::domains::{Ring, SampleableRing, finite_field::Zp};
    /// let field = Zp::new(17);
    /// let value = field.sample_nonzero(&mut rand::rng(), &Default::default());
    /// assert!(!field.is_zero(&value));
    /// ```
    fn sample_nonzero<R: RngCore + ?Sized>(
        &self,
        rng: &mut R,
        policy: &Self::SamplingPolicy,
    ) -> Self::Element {
        loop {
            let sample = self.sample(rng, policy);
            if !self.is_zero(&sample) {
                return sample;
            }
        }
    }
}

/// A finite ring whose elements can be sampled uniformly.
pub trait UniformlySampleableRing: SampleableRing {
    /// Return a policy that gives every ring element equal probability.
    fn uniform_sampling_policy(&self) -> Self::SamplingPolicy;

    /// Uniformly sample any element, including zero.
    fn sample_uniform<R: RngCore + ?Sized>(&self, rng: &mut R) -> Self::Element {
        self.sample(rng, &self.uniform_sampling_policy())
    }

    /// Uniformly sample a nonzero element.
    ///
    /// The ring must contain at least one nonzero element.
    fn sample_uniform_nonzero<R: RngCore + ?Sized>(&self, rng: &mut R) -> Self::Element {
        self.sample_nonzero(rng, &self.uniform_sampling_policy())
    }
}

/// A ring equipped with a total order compatible with its ring operations.
pub trait OrderedRing: Ring {
    /// Compare two elements in the ring's mathematical order.
    fn cmp(&self, a: &Self::Element, b: &Self::Element) -> std::cmp::Ordering;

    /// Compare an element with zero.
    ///
    /// [`std::cmp::Ordering::Less`] denotes a negative element,
    /// [`std::cmp::Ordering::Equal`] zero, and
    /// [`std::cmp::Ordering::Greater`] a positive element.
    fn sign(&self, a: &Self::Element) -> std::cmp::Ordering {
        self.cmp(a, &self.zero())
    }
}

/// A ring with a distinguished embedding for which real comparisons can be
/// attempted.
///
/// Unlike [`OrderedRing`], this trait does not assert that every pair of ring
/// elements is comparable. Comparison may fail, for example when an element
/// has a non-real image or when an implementation cannot certify its sign.
pub trait RealEmbedding: Ring {
    /// The error returned when a real comparison cannot be established.
    type Error;

    /// Try to compare an element's image with zero.
    ///
    /// [`std::cmp::Ordering::Less`] denotes a negative image,
    /// [`std::cmp::Ordering::Equal`] zero, and
    /// [`std::cmp::Ordering::Greater`] a positive image.
    fn try_sign(&self, a: &Self::Element) -> Result<std::cmp::Ordering, Self::Error>;

    /// Try to compare the images of two elements.
    fn try_cmp(
        &self,
        a: &Self::Element,
        b: &Self::Element,
    ) -> Result<std::cmp::Ordering, Self::Error> {
        self.try_sign(&self.sub(a, b))
    }
}

impl<R: OrderedRing> RealEmbedding for R {
    type Error = std::convert::Infallible;

    fn try_sign(&self, a: &Self::Element) -> Result<std::cmp::Ordering, Self::Error> {
        Ok(OrderedRing::sign(self, a))
    }

    fn try_cmp(
        &self,
        a: &Self::Element,
        b: &Self::Element,
    ) -> Result<std::cmp::Ordering, Self::Error> {
        Ok(OrderedRing::cmp(self, a, b))
    }
}

/// A Euclidean domain is a ring that supports division with remainder, quotients, and gcds.
pub trait EuclideanDomain: Ring {
    fn rem(&self, a: &Self::Element, b: &Self::Element) -> Self::Element;
    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element);

    /// Divide an owned numerator, allowing implementations to reuse its storage.
    #[inline]
    fn quot_rem_owned(
        &self,
        a: Self::Element,
        b: &Self::Element,
    ) -> (Self::Element, Self::Element) {
        self.quot_rem(&a, b)
    }

    fn quot(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.quot_rem(a, b).0
    }

    fn gcd(&self, a: &Self::Element, b: &Self::Element) -> Self::Element;
}

/// A field is a ring that supports division and inversion.
pub trait Field: EuclideanDomain {
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element;
    fn div_assign(&self, a: &mut Self::Element, b: &Self::Element);
    fn inv(&self, a: &Self::Element) -> Self::Element;

    /// Find the shortest linear recurrence relation for a given series `s`,
    /// using the Berlekamp-Massey algorithm.
    ///
    /// Yields a vector `c` such that `s[i] = sum(j, 0, m, c[j] * s[i-j-1])` for `i > m` and
    /// the number of stable iterations.
    ///
    /// # Example
    /// ```rust
    /// use numerica::domains::{Field, rational::Q};
    /// let (res, s) = Q.find_linear_recurrence_relation(&[0.into(), 1.into(), 1.into(), 3.into(),
    ///                                               5.into(), 11.into(), 21.into()]);
    /// assert_eq!(s, 3);
    /// assert_eq!(res, [1, 2]); // s[i] = 1 * s[i-1] + 2 * s[i-2]
    /// ```
    fn find_linear_recurrence_relation(
        &self,
        series: &[Self::Element],
    ) -> (Vec<Self::Element>, usize) {
        let mut c = vec![self.one()];
        let mut c_old = vec![self.one()];
        let mut tmp = vec![];
        let mut seq_len = 0;
        let mut m = 1;
        let mut stable_count = 0;
        let mut b_inv = self.one();
        for (n, s) in series.iter().enumerate() {
            let mut error = s.clone();
            for i in 1..=seq_len {
                self.add_mul_assign(&mut error, &c[i], &series[n - i]);
            }

            if self.is_zero(&error) {
                m += 1;
                stable_count += 1;
            } else if 2 * seq_len <= n {
                tmp.clone_from(&c);

                let factor = self.mul(&error, &b_inv);

                if c.len() < m + c_old.len() {
                    c.resize(m + c_old.len(), self.zero());
                }

                for (j, c_j) in c_old.iter().enumerate() {
                    self.sub_mul_assign(&mut c[j + m], c_j, &factor);
                }
                seq_len = n + 1 - seq_len;
                std::mem::swap(&mut c_old, &mut tmp);
                b_inv = self.inv(&error);
                m = 1;
                stable_count = 0;
            } else {
                let factor = self.mul(&error, &b_inv);

                if c.len() < m + c_old.len() {
                    c.resize(m + c_old.len(), self.zero());
                }

                for (j, c_j) in c_old.iter().enumerate() {
                    self.sub_mul_assign(&mut c[j + m], c_j, &factor);
                }
                m += 1;
                stable_count = 0;
            }
        }

        c.drain(0..c.len() - seq_len);
        for x in &mut c {
            *x = self.neg(&*x);
        }
        (c, stable_count)
    }
}

/// Rings that can be upgraded to fields, such as `IntegerRing` and `PolynomialRing`.
/// The most common upgrade is by creating a fraction field, such as `Q[x]`.
pub trait UpgradeToField: Ring {
    type Upgraded: Field;

    /// Upgrade the ring to a field.
    fn upgrade(self) -> Self::Upgraded;

    /// Upgrade an element of the ring to an element of the upgraded field.
    fn upgrade_element(&self, element: <Self as Set>::Element) -> <Self::Upgraded as Set>::Element;
}

impl<T: Field> UpgradeToField for T {
    type Upgraded = Self;

    fn upgrade(self) -> Self::Upgraded {
        self
    }

    fn upgrade_element(&self, element: <Self as Set>::Element) -> <Self::Upgraded as Set>::Element {
        element
    }
}

/// Provides an interface for printing elements of a ring with optional customization,
/// suitable as an argument to [format!]. Internally, it will call [Ring::format].
pub struct RingPrinter<'a, R: Ring> {
    pub ring: &'a R,
    pub element: &'a R::Element,
    pub opts: PrintOptions,
    pub state: PrintState,
}

impl<'a, R: Ring> RingPrinter<'a, R> {
    pub fn new(ring: &'a R, element: &'a R::Element) -> RingPrinter<'a, R> {
        RingPrinter {
            ring,
            element,
            opts: PrintOptions::default(),
            state: PrintState::default(),
        }
    }
}

impl<R: Ring> Display for RingPrinter<'_, R> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        self.opts
            .clone()
            .update_with_fmt(f)
            .write_element(self.ring, self.element, self.state.update_with_fmt(f), f)
            .map(|_| ())
    }
}

/// A ring element wrapped together with its ring.
///
/// ```
/// # use numerica::domains::{Ring, finite_field::{FiniteFieldCore, Zp}};
/// let z = Zp::new(5);
/// let w = z.wrap(z.to_element(3));
/// let sub = w - &z.to_element(2);
/// assert_eq!(*sub, z.one());
/// ```
#[derive(Clone)]
pub struct WrappedRingElement<R: Ring, C: Clone + Borrow<R>> {
    pub ring: C,
    pub element: R::Element,
}

impl<R: Ring, C: Clone + Borrow<R>> AsRef<R::Element> for WrappedRingElement<R, C> {
    fn as_ref(&self) -> &R::Element {
        &self.element
    }
}

impl<R: Ring, C: Clone + Borrow<R>> Deref for WrappedRingElement<R, C> {
    type Target = R::Element;
    fn deref(&self) -> &R::Element {
        &self.element
    }
}

impl<R: Ring, C: Clone + Borrow<R>> WrappedRingElement<R, C> {
    pub fn new(ring: C, element: R::Element) -> Self {
        WrappedRingElement { ring, element }
    }

    pub fn ring(&self) -> &R {
        self.ring.borrow()
    }
}

impl<R: Ring, C: Clone + Borrow<R>> Debug for WrappedRingElement<R, C> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        PrintOptions::default()
            .write_element(self.ring(), &self.element, PrintState::default(), f)
            .map(|_| ())
    }
}

impl<R: Ring, C: Clone + Borrow<R>> Display for WrappedRingElement<R, C> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        PrintOptions::from_fmt(f)
            .write_element(self.ring(), &self.element, PrintState::from_fmt(f), f)
            .map(|_| ())
    }
}

impl<R: Ring, C: Clone + Borrow<R>> PartialEq for WrappedRingElement<R, C> {
    fn eq(&self, other: &Self) -> bool {
        self.element == other.element
    }
}

impl<R: Ring, C: Clone + Borrow<R>> Eq for WrappedRingElement<R, C> {}

impl<R: Ring, C: Clone + Borrow<R>> Hash for WrappedRingElement<R, C> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.element.hash(state)
    }
}

impl<R: Ring, C: Clone + Borrow<R>> InternalOrdering for WrappedRingElement<R, C> {
    fn internal_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.element.internal_cmp(&other.element)
    }
}

impl<R: Ring, C: Clone + Borrow<R>> SelfRing for WrappedRingElement<R, C> {
    fn is_zero(&self) -> bool {
        self.ring().is_zero(&self.element)
    }

    fn is_one(&self) -> bool {
        self.ring().is_one(&self.element)
    }

    fn format<W: std::fmt::Write>(
        &self,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        opts.write_element(self.ring(), &self.element, state, f)
    }
}

impl<R: Ring, C: Clone + Borrow<R>> Add<&R::Element> for WrappedRingElement<R, C> {
    type Output = WrappedRingElement<R, C>;

    fn add(self, rhs: &R::Element) -> Self::Output {
        WrappedRingElement {
            element: self.ring().add(&self.element, rhs),
            ring: self.ring,
        }
    }
}

impl<R: Ring, C: Clone + Borrow<R>> Sub<&R::Element> for WrappedRingElement<R, C> {
    type Output = WrappedRingElement<R, C>;

    fn sub(self, rhs: &R::Element) -> Self::Output {
        WrappedRingElement {
            element: self.ring().sub(&self.element, rhs),
            ring: self.ring,
        }
    }
}

impl<R: Ring, C: Clone + Borrow<R>> Mul<&R::Element> for WrappedRingElement<R, C> {
    type Output = WrappedRingElement<R, C>;

    fn mul(self, rhs: &R::Element) -> Self::Output {
        WrappedRingElement {
            element: self.ring().mul(&self.element, rhs),
            ring: self.ring,
        }
    }
}

impl<R: Field, C: Clone + Borrow<R>> Div<&R::Element> for WrappedRingElement<R, C> {
    type Output = WrappedRingElement<R, C>;

    fn div(self, rhs: &R::Element) -> Self::Output {
        WrappedRingElement {
            element: self.ring().div(&self.element, rhs),
            ring: self.ring,
        }
    }
}

/// A ring that supports a derivative.
pub trait Derivable: Ring {
    type Variable;

    /// Take the derivative of `e` in `x`.
    fn derivative(&self, e: &<Self as Set>::Element, x: &Self::Variable) -> <Self as Set>::Element;
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    use crate::domains::{
        Field, PowerError, Ring, RootRing, SampleableRing,
        integer::{Integer, Z},
        rational::{Q, Rational},
    };

    #[test]
    fn exact_roots_and_rational_powers() {
        assert_eq!(Z.try_root(&0.into(), 0), Err(PowerError::ZeroDegree));
        assert_eq!(Z.try_root(&0.into(), 3), Ok(0.into()));
        assert_eq!(Z.try_root(&(-8).into(), 3), Ok((-2).into()));
        assert_eq!(Z.try_root(&(-4).into(), 2), Err(PowerError::NoRoot));
        assert_eq!(Z.try_root(&15.into(), 2), Err(PowerError::NoRoot));
        assert_eq!(Z.try_root(&2.into(), u64::MAX), Err(PowerError::NoRoot));
        let large = Integer::from(3).pow(100);
        assert_eq!(Z.try_root(&large.pow(3), 3), Ok(large));
        assert_eq!(Z.try_pow(&(-8).into(), (2, 3)), Ok(4.into()));
        assert_eq!(
            Z.try_pow(&4.into(), (-1, 2)),
            Err(PowerError::NonInvertible)
        );
        assert_eq!(Z.try_pow(&(-1).into(), -3), Ok((-1).into()));
        assert_eq!(
            Z.try_pow(&2.into(), 1u64 << 32),
            Err(PowerError::ExponentOverflow)
        );
        assert_eq!(Q.try_pow(&0.into(), 0), Ok(Q.one()));
        assert_eq!(
            Q.try_pow(&0.into(), (-1, 2)),
            Err(PowerError::NonInvertible)
        );
        assert_eq!(Q.try_pow(&(4, 9).into(), (-3, 2)), Ok((27, 8).into()));
        assert_eq!(Q.try_root(&(-8, 27).into(), 3), Ok((-2, 3).into()));
        assert_eq!(Q.try_root(&(4, 3).into(), 2), Err(PowerError::NoRoot));
    }

    #[test]
    fn power_accepts_integer_and_rational_exponents() {
        let base = Rational::from(4);
        let power = Integer::from(3);
        let exp = Rational::from((3, 2));
        assert_eq!(Q.try_pow(&base, 3u64), Ok(Q.pow(&base, 3)));
        assert_eq!(Q.try_pow(&base, &power), Ok(64.into()));
        assert_eq!(Q.try_pow(&base, power), Ok(64.into()));
        assert_eq!(Q.try_pow(&base, (-6, 2)), Ok((1, 64).into()));
        assert_eq!(Q.try_pow(&base, &exp), Ok(8.into()));
        assert_eq!(Q.try_pow(&base, exp), Ok(8.into()));
    }

    #[test]
    fn ring_sum_and_product_use_their_identities_and_owned_elements() {
        assert_eq!(Z.sum([]), Integer::from(0));
        assert_eq!(Z.product([]), Integer::from(1));
        assert_eq!(Z.sum([Integer::from(7)]), Integer::from(7));
        assert_eq!(Z.product([Integer::from(7)]), Integer::from(7));
        let values = [(1, 2), (2, 3), (3, 4)].map(Rational::from);
        assert_eq!(Q.sum(values.clone()), Rational::from((23, 12)));
        assert_eq!(Q.product(values), Rational::from((1, 4)));
        assert_eq!(Z.product([1.into(), 0.into(), 3.into()]), Integer::from(0));
    }

    #[test]
    fn small_integer_sampling_is_available_for_every_ring() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
        for _ in 0..100 {
            let value = Q.sample_small_integer(&mut rng, -4..=7);
            assert_eq!(value.denominator_ref(), &Z.one());
            assert!((-4..=7).contains(&value.numerator_ref().to_i64().unwrap()));
        }
    }

    #[test]
    fn integer_ring_sampling_uses_its_policy() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2);
        let policy = Integer::from(5)..=Integer::from(9);
        for _ in 0..100 {
            assert!((5..=9).contains(&Z.sample(&mut rng, &policy).to_i64().unwrap()));
        }
    }

    #[test]
    fn samples_arbitrary_precision_integer_ranges() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
        let magnitude = Integer::one() << 200u32;
        let lower = -&magnitude + Integer::from(17);
        let upper = &magnitude + Integer::from(23);

        for _ in 0..100 {
            let value = Z.sample_integer(&mut rng, lower.clone()..=upper.clone());
            assert!(
                value >= lower && value <= upper,
                "sample {value} is outside {lower}..={upper}"
            );
        }

        let singleton = Integer::one() << 256u32;
        assert_eq!(
            Z.sample_integer(&mut rng, singleton.clone()..=singleton.clone()),
            singleton
        );
    }

    #[test]
    fn linear_recurrence() {
        let series = [
            2.into(),
            2.into(),
            1.into(),
            2.into(),
            1.into(),
            191.into(),
            393.into(),
            132.into(),
        ];

        let (res, it) = Q.find_linear_recurrence_relation(&series);
        assert_eq!(it, 0);

        for (i, x) in series.iter().enumerate().skip(res.len()) {
            let mut c = Q.zero();
            for j in 0..res.len() {
                c += &res[j] * &series[i - j - 1];
            }

            assert_eq!(&c, x);
        }
    }
}
