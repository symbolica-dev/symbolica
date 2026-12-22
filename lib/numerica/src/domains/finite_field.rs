//! Finite fields and modular rings.

mod geometric_sequence_kernels;
mod lanes;
mod montgomery;
mod polynomial_kernels;
#[cfg(target_arch = "x86_64")]
mod remainder_kernels;

use crate::domains::integer::Complete;
use rand::Rng;
use std::fmt::{Display, Error, Formatter};
use std::hash::Hash;
use std::ops::Deref;

use crate::domains::{RingOps, Set};
use crate::domains::{
    backend::integer::{BackendRandState, probably_prime as backend_probably_prime},
    integer::{DoubleInteger, Integer, MultiPrecisionInteger, extended_gcd_i128},
};
use crate::kernels::RingKernels;
use crate::printer::legacy::{PrintOptions, PrintState};

use super::integer::Z;
use super::{
    EuclideanDomain, Field, InternalOrdering, PowerError, Ring, RootRing, SampleableRing,
    UniformlySampleableRing,
};

pub use lanes::{Zp64LaneElement, Zp64Lanes, Zp64x4, Zp64x8};

const HENSEL_LIFTING_MASK: [u8; 128] = [
    255, 85, 51, 73, 199, 93, 59, 17, 15, 229, 195, 89, 215, 237, 203, 33, 31, 117, 83, 105, 231,
    125, 91, 49, 47, 5, 227, 121, 247, 13, 235, 65, 63, 149, 115, 137, 7, 157, 123, 81, 79, 37, 3,
    153, 23, 45, 11, 97, 95, 181, 147, 169, 39, 189, 155, 113, 111, 69, 35, 185, 55, 77, 43, 129,
    127, 213, 179, 201, 71, 221, 187, 145, 143, 101, 67, 217, 87, 109, 75, 161, 159, 245, 211, 233,
    103, 253, 219, 177, 175, 133, 99, 249, 119, 141, 107, 193, 191, 21, 243, 9, 135, 29, 251, 209,
    207, 165, 131, 25, 151, 173, 139, 225, 223, 53, 19, 41, 167, 61, 27, 241, 239, 197, 163, 57,
    183, 205, 171, 1,
];

/// A 32-bit integer finite field.
pub type Zp = FiniteField<u32>;
/// A 64-bit integer finite field.
pub type Zp64 = FiniteField<u64>;

/// Distribution over canonical representatives of a finite field.
///
/// Convert inclusive ranges (`start..=end`) or half-open ranges (`start..end`)
/// with `.into()`. Half-open ranges exclude `end`.
///
/// ```
/// use numerica::domains::{SampleableRing, finite_field::{FiniteFieldCore, Zp}};
/// let field = Zp::new(17);
/// let value = field.sample(&mut rand::rng(), &(3..7).into());
/// assert!((3..7).contains(&field.from_element(&value)));
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum FiniteFieldSamplingPolicy {
    /// Uniformly sample the entire field, including zero.
    #[default]
    Full,
    /// Uniformly sample the intersection of this range with `[0, p)`.
    ///
    /// Sampling panics if the intersection is empty.
    Range(std::ops::RangeInclusive<Integer>),
}

impl<T: Into<Integer>> From<std::ops::RangeInclusive<T>> for FiniteFieldSamplingPolicy {
    fn from(range: std::ops::RangeInclusive<T>) -> Self {
        let (lower, upper) = range.into_inner();
        Self::Range(lower.into()..=upper.into())
    }
}

impl<T: Into<Integer>> From<std::ops::Range<T>> for FiniteFieldSamplingPolicy {
    fn from(range: std::ops::Range<T>) -> Self {
        Self::Range(range.start.into()..=range.end.into() - Integer::one())
    }
}

pub trait ToFiniteField<UField: FiniteFieldWorkspace>
where
    FiniteField<UField>: FiniteFieldCore<UField>,
{
    fn to_finite_field(&self, field: &FiniteField<UField>)
    -> <FiniteField<UField> as Set>::Element;
}

impl ToFiniteField<u32> for u32 {
    fn to_finite_field(&self, field: &FiniteField<u32>) -> <FiniteField<u32> as Set>::Element {
        field.to_element(*self)
    }
}

impl ToFiniteField<u64> for u64 {
    fn to_finite_field(&self, field: &FiniteField<u64>) -> <FiniteField<u64> as Set>::Element {
        field.to_element(*self)
    }
}

impl ToFiniteField<Two> for u32 {
    fn to_finite_field(&self, field: &FiniteField<Two>) -> <FiniteField<Two> as Set>::Element {
        field.to_element(Two((*self % 2) as u8))
    }
}

impl ToFiniteField<Two> for u64 {
    fn to_finite_field(&self, field: &FiniteField<Two>) -> <FiniteField<Two> as Set>::Element {
        field.to_element(Two((*self % 2) as u8))
    }
}

/// A number in a finite field.
#[derive(Debug, Copy, Clone, Hash, PartialEq, PartialOrd, Eq)]
pub struct FiniteFieldElement<UField>(pub(crate) UField);

impl<UField> FiniteFieldElement<UField> {
    /// Get the underlying value, which may be in a special representation.
    pub fn inner(&self) -> &UField {
        &self.0
    }

    /// Create a new finite field element from the inner value.
    /// The value must be in the correct representation for the field and fully reduced,
    /// e.g. below the prime for `Zp` and `Zp64`.
    pub fn from_inner(value: UField) -> Self {
        FiniteFieldElement(value)
    }
}

impl<UField: PartialOrd> InternalOrdering for FiniteFieldElement<UField> {
    fn internal_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.partial_cmp(other).unwrap_or(std::cmp::Ordering::Equal)
    }
}

impl<UField: Display> Display for FiniteFieldElement<UField> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

pub trait FiniteFieldWorkspace: Clone + Display + Eq + Hash {
    /// Get a large prime with the guarantee that there are still many primes above
    /// this number in `Self`.
    fn get_large_prime() -> Self;

    /// Try to convert an integer to a finite field workspace number type.
    /// Returns `None` if the integer is negative or too large.
    fn try_from_integer(n: Integer) -> Option<Self>;

    fn to_integer(&self) -> Integer;

    /// Convert to u64.
    fn to_u64(&self) -> Option<u64> {
        match self.to_integer() {
            Integer::Single(s) => {
                if s >= 0 {
                    Some(s as u64)
                } else {
                    None
                }
            }
            Integer::Double(s) => {
                let s = s.get();
                if s >= 0 && s <= u64::MAX as i128 {
                    Some(s as u64)
                } else {
                    None
                }
            }
            Integer::Large(_) => None,
        }
    }
}

pub trait FiniteFieldCore<UField: FiniteFieldWorkspace>: Field {
    /// Create a new finite field with modulus prime `p`.
    fn new(p: UField) -> Self;
    fn get_prime(&self) -> UField;
    /// Convert a number to a representative in a prime field.
    fn to_element(&self, a: UField) -> Self::Element;
    /// Convert a number from the finite field to standard form `[0,p)`.
    fn from_element(&self, a: &Self::Element) -> UField;
    // Convert a number from the finite field to standard form `[0,p)`.
    fn to_integer(&self, a: &Self::Element) -> Integer;
    /// Convert a number from the finite field to symmetric form `[-p/2,p/2]`.
    fn to_symmetric_integer(&self, a: &Self::Element) -> Integer {
        let i = self.to_integer(a);
        let p = self.get_prime().to_integer();

        if &i * 2 <= p { i } else { i - p }
    }
}

/// The modular ring `Z / mZ`, where `m` can be any odd positive integer. In most cases,
/// `m` will be a prime, and the domain will be a field.
///
/// [Zp] ([`FiniteField<u32>`]) and [Zp64] ([`FiniteField<u64>`]) use Montgomery modular arithmetic
/// to increase the performance of the multiplication operator. For the prime `2`, use [type@Z2] instead.
///
/// For `m` larger than `2^64`, use [`FiniteField<Integer>`].
///
/// The special field [`FiniteField<Mersenne64>`] can be used to have even faster arithmetic
/// for a field with Mersenne prime `2^61-1`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FiniteField<UField> {
    p: UField,
    m: UField,
    r_mask: UField,
    r2: UField,
    r_bits: u32,
    one: FiniteFieldElement<UField>,
    is_prime: bool,
}

impl<U: FiniteFieldWorkspace> FiniteField<U>
where
    Self: FiniteFieldCore<U>,
{
    // Field sizes and exponents can exceed a machine word.
    fn pow_integer(&self, a: &<Self as Set>::Element, mut e: Integer) -> <Self as Set>::Element {
        if let Some(e) = e.to_u64() {
            return self.pow(a, e);
        }
        let mut base = a.clone();
        let mut result = self.one();
        while !e.is_zero() {
            if &e % 2 == 1 {
                self.mul_assign(&mut result, &base);
            }
            e >>= 1u32;
            base = self.mul(&base, &base);
        }
        result
    }

    // Tonelli-Shanks for a known nonzero quadratic residue, p = 1 mod 4.
    fn sqrt_residue(
        &self,
        a: &<Self as Set>::Element,
        order: Integer,
    ) -> Result<<Self as Set>::Element, PowerError> {
        let mut odd = order.clone();
        let mut s = 0;
        while &odd % 2 == 0 {
            odd >>= 1u32;
            s += 1;
        }
        let half = order >> 1u32;
        let mut z = self.nth(2);
        while self.is_one(&self.pow_integer(&z, half.clone())) {
            self.add_assign(&mut z, &self.one());
        }
        let mut c = self.pow_integer(&z, odd.clone());
        let mut x = self.pow_integer(a, (&odd + 1) >> 1u32);
        let mut t = self.pow_integer(a, odd);
        while !self.is_one(&t) {
            let mut i = 0;
            let mut u = t.clone();
            while !self.is_one(&u) {
                i += 1;
                if i >= s {
                    return Err(PowerError::Unsupported);
                }
                u = self.mul(&u, &u);
            }
            for _ in 0..s - i - 1 {
                c = self.mul(&c, &c);
            }
            self.mul_assign(&mut x, &c);
            c = self.mul(&c, &c);
            self.mul_assign(&mut t, &c);
            s = i;
        }
        Ok(x)
    }

    fn write_representative(
        &self,
        element: &<Self as Set>::Element,
        opts: &PrintOptions,
        state: PrintState,
        out: &mut impl std::fmt::Write,
    ) -> Result<bool, Error> {
        self.representative(element, opts.symmetric_representation_for_finite_field)
            .write_with_options(opts, state, out)
    }

    pub(crate) fn representative(
        &self,
        element: &<Self as Set>::Element,
        symmetric: bool,
    ) -> Integer {
        if symmetric {
            self.to_symmetric_integer(element)
        } else {
            self.to_integer(element)
        }
    }
}

/// Prime fields support unique roots, square roots and powers invertible
/// on their image. Non-prime moduli only support the trivial cases.
impl<U: FiniteFieldWorkspace> RootRing for FiniteField<U>
where
    Self: FiniteFieldCore<U>,
{
    fn try_root(&self, a: &Self::Element, n: u64) -> Result<Self::Element, PowerError> {
        if n == 0 {
            return Err(PowerError::ZeroDegree);
        }
        if n == 1 || self.is_zero(a) || self.is_one(a) {
            return Ok(a.clone());
        }
        if !self.is_prime {
            return Err(PowerError::Unsupported);
        }
        let order = self.characteristic() - 1;
        let degree = Integer::from(n);
        // The n-th powers form a subgroup of this order. Membership decides
        // existence even when we do not know how to construct the root.
        let gcd = degree.gcd(&order);
        let image_order = &order / &gcd;
        if !gcd.is_one() && !self.is_one(&self.pow_integer(a, image_order.clone())) {
            return Err(PowerError::NoRoot);
        }
        // Invert the power map on its image whenever possible. This includes
        // every unique root, and e.g. square roots for p = 3 mod 4.
        if degree.gcd(&image_order).is_one() {
            return Ok(self.pow_integer(a, degree.mod_inverse(&image_order)));
        }
        // If the image has even order, both signs of a square root are
        // (n/2)-th powers. Either sign therefore works for the next step.
        if n.is_multiple_of(2) && &image_order % 2 == 0 {
            let root = self.sqrt_residue(a, order)?;
            return self.try_root(&root, n / 2);
        }
        Err(PowerError::Unsupported)
    }
}

impl<UField: FiniteFieldWorkspace> UniformlySampleableRing for FiniteField<UField>
where
    Self: Ring,
{
    fn uniform_sampling_policy(&self) -> Self::SamplingPolicy {
        FiniteFieldSamplingPolicy::Full
    }
}

impl<UField: FiniteFieldWorkspace> SampleableRing for FiniteField<UField>
where
    Self: Ring,
{
    type SamplingPolicy = FiniteFieldSamplingPolicy;

    #[inline]
    fn sample<R: rand::RngCore + ?Sized>(
        &self,
        rng: &mut R,
        policy: &Self::SamplingPolicy,
    ) -> Self::Element {
        let max = self.characteristic() - Integer::one();
        let (lower, upper) = match policy {
            FiniteFieldSamplingPolicy::Full => (Integer::zero(), max),
            FiniteFieldSamplingPolicy::Range(range) => (
                range.start().clone().max(Integer::zero()),
                range.end().clone().min(max),
            ),
        };
        assert!(
            lower <= upper,
            "sampling policy has no field representatives"
        );
        if let (Some(lower), Some(upper)) = (lower.to_u64(), upper.to_u64()) {
            self.nth(rng.random_range(lower..=upper))
        } else {
            self.nth(Z.sample(rng, &(lower..=upper)))
        }
    }
}

impl Zp {
    /// Create a new modular ring. `p` must be odd.
    pub fn new_non_prime(p: u32) -> Zp {
        if p.is_multiple_of(2) {
            panic!("Prime 2 is not supported: use Z2 instead.");
        }

        FiniteField {
            p,
            m: Self::inv_2_32(p),
            r_mask: 0,
            r2: 0,
            r_bits: 32,
            one: FiniteFieldElement(Self::get_one(p)),
            is_prime: false,
        }
    }

    /// Create a new modular field from an odd prime `p`.
    pub fn new(p: u32) -> Zp {
        if p.is_multiple_of(2) {
            panic!("Prime 2 is not supported: use Z2 instead.");
        }

        FiniteField {
            p,
            m: Self::inv_2_32(p),
            r_mask: 0,
            r2: 0,
            r_bits: 32,
            one: FiniteFieldElement(Self::get_one(p)),
            is_prime: true,
        }
    }

    /// Reduce an exact sum of products of raw Montgomery representatives.
    ///
    /// Dense multiplication kernels use this after proving that `accumulator` is smaller than
    /// `p * 2^32`. The result is the corresponding field coefficient in Montgomery
    /// representation.
    #[doc(hidden)]
    #[inline(always)]
    pub fn reduce_montgomery_product_sum(&self, accumulator: u64) -> FiniteFieldElement<u32> {
        debug_assert!(
            u128::from(accumulator) < (u128::from(self.p) << u32::BITS),
            "a Montgomery product sum must be smaller than p * 2^32"
        );
        FiniteFieldElement(montgomery::montgomery_reduce_u32(self, accumulator))
    }

    /// Returns the unit element in Montgomory form, ie.e 1 + 2^32 mod a.
    fn get_one(a: u32) -> u32 {
        if a as u64 <= 1u64 << 31 {
            let res = (((1u64 << 31) % a as u64) << 1) as u32;

            if res < a { res } else { res - a }
        } else {
            a.wrapping_neg()
        }
    }

    /// Returns -a^-1 mod 2^32.
    fn inv_2_32(a: u32) -> u32 {
        let mut ret: u32 = HENSEL_LIFTING_MASK[((a >> 1) & 127) as usize] as u32;
        ret = ret.wrapping_mul(a.wrapping_mul(ret).wrapping_add(2));
        ret = ret.wrapping_mul(a.wrapping_mul(ret).wrapping_add(2));
        ret
    }

    /// `x mod p` for a 64-bit two's complement `x` in `[-p, p)`.
    ///
    /// The high half of `x` is all ones iff `x < 0`, which masks the correction by `p`,
    /// as in `Zp64::reduce_signed`.
    #[inline(always)]
    fn reduce_signed(&self, x: u64) -> u32 {
        (x as u32).wrapping_add(self.p & (x >> 32) as u32)
    }

    /// The Montgomery reduction `t 2^-32 mod p` for `t < p 2^32`.
    ///
    /// With `m = lo(t) p^-1 mod 2^32`, `m p` and `t` have the same low half, so
    /// `(t - m p) / 2^32 = hi(t) - hi(m p)` exactly. Both terms are below `p`.
    #[inline(always)]
    fn montgomery_reduce(&self, t: u64) -> u32 {
        debug_assert!(t >> 32 < self.p as u64);
        let m = (t as u32).wrapping_mul(self.m.wrapping_neg());
        let mp_hi = ((m as u64 * self.p as u64) >> 32) as u32;
        self.reduce_signed((t >> 32).wrapping_sub(mp_hi as u64))
    }
}

impl FiniteFieldWorkspace for u32 {
    fn get_large_prime() -> u32 {
        2147483659
    }

    fn try_from_integer(n: Integer) -> Option<Self> {
        match n {
            Integer::Single(s) => {
                if s >= 0 && s <= u32::MAX as i64 {
                    Some(s as u32)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn to_integer(&self) -> Integer {
        Integer::Single(*self as i64)
    }
}

impl FiniteFieldCore<u32> for Zp {
    /// Create a new finite field. `n` must be a prime larger than 2.
    fn new(p: u32) -> Zp {
        Self::new(p)
    }

    #[inline]
    fn get_prime(&self) -> u32 {
        self.p
    }

    /// Convert a number in a prime field a % n to Montgomory form.
    #[inline(always)]
    fn to_element(&self, a: u32) -> FiniteFieldElement<u32> {
        // TODO: slow, faster alternatives may need assembly
        FiniteFieldElement((((a as u64) << 32) % self.p as u64) as u32)
    }

    /// Convert a number from Montgomory form to standard form.
    #[inline(always)]
    fn from_element(&self, a: &FiniteFieldElement<u32>) -> u32 {
        self.mul(a, &FiniteFieldElement(1)).0
    }

    fn to_integer(&self, a: &Self::Element) -> Integer {
        self.from_element(a).into()
    }
}

impl Set for Zp {
    type Element = FiniteFieldElement<u32>;

    fn size(&self) -> Option<Integer> {
        Some(self.get_prime().into())
    }
}

impl RingOps<FiniteFieldElement<u32>> for Zp {
    /// Add two numbers in Montgomory form.
    #[inline(always)]
    fn add(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        let mut t = a.0 as u64 + b.0 as u64;

        if t >= self.p as u64 {
            t -= self.p as u64;
        }

        FiniteFieldElement(t as u32)
    }

    /// Subtract `b` from `a`, where `a` and `b` are in Montgomory form.
    #[inline(always)]
    fn sub(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        if a.0 >= b.0 {
            FiniteFieldElement(a.0 - b.0)
        } else {
            FiniteFieldElement(a.0 + (self.p - b.0))
        }
    }

    /// Multiply two numbers in Montgomory form.
    #[inline(always)]
    fn mul(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        FiniteFieldElement(self.montgomery_reduce(a.0 as u64 * b.0 as u64))
    }

    #[inline(always)]
    fn add_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.add(*a, b);
    }

    #[inline(always)]
    fn sub_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.sub(*a, b);
    }

    #[inline(always)]
    fn mul_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.mul(*a, b);
    }

    #[inline(always)]
    fn add_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.add_assign(a, self.mul(b, c));
    }

    #[inline(always)]
    fn sub_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.sub_assign(a, self.mul(b, c));
    }

    /// Computes -x mod n.
    #[inline]
    fn neg(&self, a: Self::Element) -> Self::Element {
        if a.0 == 0 {
            a
        } else {
            FiniteFieldElement(self.p - a.0)
        }
    }
}

impl RingOps<&FiniteFieldElement<u32>> for Zp {
    /// Add two numbers in Montgomory form.
    #[inline(always)]
    fn add(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        let mut t = a.0 as u64 + b.0 as u64;

        if t >= self.p as u64 {
            t -= self.p as u64;
        }

        FiniteFieldElement(t as u32)
    }

    /// Subtract `b` from `a`, where `a` and `b` are in Montgomory form.
    #[inline(always)]
    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        if a.0 >= b.0 {
            FiniteFieldElement(a.0 - b.0)
        } else {
            FiniteFieldElement(a.0 + (self.p - b.0))
        }
    }

    /// Multiply two numbers in Montgomory form.
    #[inline(always)]
    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        FiniteFieldElement(self.montgomery_reduce(a.0 as u64 * b.0 as u64))
    }

    #[inline(always)]
    fn add_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.add(&*a, b);
    }

    #[inline(always)]
    fn sub_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.sub(&*a, b);
    }

    #[inline(always)]
    fn mul_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(&*a, b);
    }

    #[inline(always)]
    fn add_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.add_assign(a, &self.mul(b, c));
    }

    #[inline(always)]
    fn sub_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.sub_assign(a, &self.mul(b, c));
    }

    /// Computes -x mod n.
    #[inline]
    fn neg(&self, a: &Self::Element) -> Self::Element {
        if a.0 == 0 {
            *a
        } else {
            FiniteFieldElement(self.p - a.0)
        }
    }
}

impl Ring for Zp {
    #[inline]
    fn add_mul_assign_many<'a, I>(&self, accumulator: &mut Self::Element, products: I)
    where
        Self::Element: 'a,
        I: IntoIterator<Item = (&'a Self::Element, &'a Self::Element)>,
    {
        let products = products.into_iter();
        // Each raw product is below 2^64. With at most 2^30 products, the
        // corrected sum fits u128 and its quotient by 2^32 fits u64. Short or
        // unbounded chains retain the scalar implementation.
        if !products
            .size_hint()
            .1
            .is_some_and(|count| (4..=(1usize << 30)).contains(&count))
        {
            for (left, right) in products {
                self.add_mul_assign(accumulator, left, right);
            }
            return;
        }

        // Products have scale R^2, whereas the initial accumulator has scale R.
        let mut sum = u128::from(accumulator.0) << u32::BITS;
        for (left, right) in products {
            sum += u128::from(u64::from(left.0) * u64::from(right.0));
        }
        if sum < (u128::from(self.p) << u32::BITS) {
            *accumulator = self.reduce_montgomery_product_sum(sum as u64);
        } else {
            // Cancel the low word, then reduce the remaining wide Montgomery
            // quotient once. The bound above includes this correction term.
            let correction = (sum as u32).wrapping_mul(self.m);
            let reduced = (sum + u128::from(correction) * u128::from(self.p)) >> u32::BITS;
            *accumulator = FiniteFieldElement((reduced as u64 % u64::from(self.p)) as u32);
        }
    }

    #[inline]
    fn zero(&self) -> Self::Element {
        FiniteFieldElement(0)
    }

    /// Return the unit element in Montgomory form.
    #[inline]
    fn one(&self) -> Self::Element {
        self.one
    }

    #[inline]
    fn nth(&self, n: impl Into<Integer>) -> Self::Element {
        let n = n.into();
        // A small integer such as a literal. `to_element` reduces any `u32`, so
        // that the bound is a constant.
        if let Integer::Single(s) = n
            && (0..=i64::from(u32::MAX)).contains(&s)
        {
            return self.to_element(s as u32);
        }
        n.to_finite_field(self)
    }

    /// Compute b^e % n.
    #[inline]
    fn pow(&self, b: &Self::Element, mut e: u64) -> Self::Element {
        // Fermat reduction only applies to nonzero bases. Keep 0^0 = 1.
        if self.is_zero(b) {
            return if e == 0 { self.one() } else { self.zero() };
        }

        if self.is_prime && e >= self.get_prime() as u64 - 1 {
            e %= self.get_prime() as u64 - 1;
        }

        if e == 0 {
            return self.one();
        }

        let mut x = *b;
        let mut y = self.one();
        while e != 1 {
            if e % 2 == 1 {
                y = self.mul(&y, &x);
            }

            x = self.mul(&x, &x);
            e /= 2;
        }

        self.mul(&x, &y)
    }

    #[inline]
    fn is_zero(&self, a: &Self::Element) -> bool {
        a.0 == 0
    }

    #[inline]
    fn is_one(&self, a: &Self::Element) -> bool {
        a == &self.one
    }

    fn one_is_gcd_unit() -> bool {
        true
    }

    fn characteristic(&self) -> Integer {
        self.get_prime().into()
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        if self.is_zero(a) {
            return None;
        }

        // apply multiplication with 1 twice to get the correct scaling of R=2^32
        // see the paper [Montgomery Arithmetic from a Software Perspective](https://eprint.iacr.org/2017/1057.pdf).
        let x_mont = self
            .mul(&self.mul(a, &FiniteFieldElement(1)), &FiniteFieldElement(1))
            .0;

        // extended Euclidean algorithm: a x + b p = gcd(x, p) = 1 or a x = 1 (mod p)
        let mut u1: u32 = 1;
        let mut u3 = x_mont;
        let mut v1: u32 = 0;
        let mut v3 = self.p;
        let mut even_iter: bool = true;

        while v3 != 0 {
            let q = u3 / v3;
            let t3 = u3 % v3;
            let t1 = u1 + q * v1;
            u1 = v1;
            v1 = t1;
            u3 = v3;
            v3 = t3;
            even_iter = !even_iter;
        }

        if u3 != 1 {
            return None;
        }

        if even_iter {
            Some(FiniteFieldElement(u1))
        } else {
            Some(FiniteFieldElement(self.p - u1))
        }
    }

    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        if self.is_zero(b) {
            None
        } else {
            Some(self.div(a, b))
        }
    }

    #[inline]
    fn kernels(&self) -> RingKernels<'_, Self::Element> {
        RingKernels::empty()
            .with_polynomial(self)
            .with_geometric_sequences(self)
    }

    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        self.write_representative(element, opts, state, f)
    }
}

impl EuclideanDomain for Zp {
    #[inline]
    fn rem(&self, _: &Self::Element, _: &Self::Element) -> Self::Element {
        FiniteFieldElement(0)
    }

    #[inline]
    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        (self.mul(a, &self.inv(b)), FiniteFieldElement(0))
    }

    #[inline]
    fn gcd(&self, _: &Self::Element, _: &Self::Element) -> Self::Element {
        self.one()
    }
}

impl Field for Zp {
    #[inline]
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.mul(a, &self.inv(b))
    }

    #[inline]
    fn div_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(&*a, &self.inv(b));
    }

    /// Computes x^-1 mod n.
    fn inv(&self, a: &Self::Element) -> Self::Element {
        self.try_inv(a)
            .unwrap_or_else(|| panic!("{} is not invertible mod {}", self.printer(a), self.p))
    }
}

impl FiniteFieldWorkspace for u64 {
    fn get_large_prime() -> u64 {
        18346744073709552000
    }

    fn try_from_integer(n: Integer) -> Option<Self> {
        match n {
            Integer::Single(s) => {
                if s >= 0 {
                    Some(s as u64)
                } else {
                    None
                }
            }
            Integer::Double(d) => {
                let d = d.get();
                if d >= 0 && d <= u64::MAX as i128 {
                    Some(d as u64)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    #[inline]
    fn to_integer(&self) -> Integer {
        (*self).into()
    }
}

struct DiscreteLogPrimePower<UField> {
    prime: u64,
    exponent: u32,
    cofactor: u64,
    starting_exponent: u64,
    beta_powers: Vec<FiniteFieldElement<UField>>,
    gamma_powers: Vec<FiniteFieldElement<UField>>,
    crt_idempotent: u64,
}

/// Precomputed Pohlig–Hellman data for repeated discrete logarithms with one
/// base in a fixed-width prime field.
struct FiniteFieldDiscreteLogContext<'a, UField>
where
    UField: FiniteFieldWorkspace,
    FiniteField<UField>: FiniteFieldCore<UField> + Set<Element = FiniteFieldElement<UField>>,
    FiniteFieldElement<UField>: Copy,
{
    field: &'a FiniteField<UField>,
    base: FiniteFieldElement<UField>,
    totient: u64,
    factors: Vec<DiscreteLogPrimePower<UField>>,
}

impl<'a, UField> FiniteFieldDiscreteLogContext<'a, UField>
where
    UField: FiniteFieldWorkspace,
    FiniteField<UField>: FiniteFieldCore<UField> + Set<Element = FiniteFieldElement<UField>>,
    FiniteFieldElement<UField>: Copy,
{
    /// Precomputes the prime-power generators, digit tables, and CRT
    /// idempotents for `base`.
    ///
    /// `totient_primes` must be the complete prime factorization of `totient`,
    /// and `base` must have order `totient`.
    pub fn new(
        field: &'a FiniteField<UField>,
        base: &FiniteFieldElement<UField>,
        totient: u64,
        totient_primes: &[(u64, u32)],
    ) -> Self {
        assert!(totient > 1, "the discrete-log order must exceed one");
        assert!(
            !totient_primes.is_empty(),
            "the discrete-log order factorization must not be empty"
        );
        let base_inverse = field.inv(base);
        let mut factor_product = 1u64;
        let mut factors = Vec::with_capacity(totient_primes.len());
        for &(prime, exponent) in totient_primes {
            assert!(prime > 1, "discrete-log factors must be prime");
            assert!(
                exponent > 0,
                "discrete-log factor exponents must be positive"
            );

            let prime_power = prime
                .checked_pow(exponent)
                .expect("discrete-log prime power overflowed u64");
            factor_product = factor_product
                .checked_mul(prime_power)
                .expect("discrete-log factorization overflowed u64");
            assert!(
                totient.is_multiple_of(prime_power),
                "discrete-log prime power does not divide the order"
            );

            let cofactor = totient / prime_power;
            let starting_exponent = prime_power / prime;
            let gamma = field.pow(base, totient / prime);
            assert!(
                !field.is_one(&gamma),
                "the discrete-log base does not have the requested order"
            );

            let table_len =
                usize::try_from(prime).expect("discrete-log prime factor does not fit in usize");
            let mut gamma_powers = Vec::with_capacity(table_len);
            let mut gamma_power = field.one();
            for _ in 0..prime {
                gamma_powers.push(gamma_power);
                field.mul_assign(&mut gamma_power, &gamma);
            }

            let (gcd, inverse, _) = extended_gcd_i128(cofactor as i128, prime_power as i128);
            assert_eq!(gcd, 1, "discrete-log prime powers must be coprime");
            let inverse = inverse.rem_euclid(prime_power as i128) as u64;
            let crt_idempotent = ((cofactor as u128 * inverse as u128) % totient as u128) as u64;

            let mut beta = field.pow(&base_inverse, cofactor);
            let mut beta_powers = Vec::with_capacity(exponent as usize);
            for _ in 0..exponent {
                beta_powers.push(beta);
                beta = field.pow(&beta, prime);
            }

            factors.push(DiscreteLogPrimePower {
                prime,
                exponent,
                cofactor,
                starting_exponent,
                beta_powers,
                gamma_powers,
                crt_idempotent,
            });
        }

        assert_eq!(
            factor_product, totient,
            "incomplete discrete-log order factorization"
        );

        Self {
            field,
            base: *base,
            totient,
            factors,
        }
    }

    /// Computes `log_base(value)` using the data precomputed by [`Self::new`].
    pub fn discrete_log(&self, value: &FiniteFieldElement<UField>) -> u64 {
        assert!(
            !self.field.is_zero(value),
            "zero has no multiplicative discrete logarithm"
        );

        let mut result = 0u128;
        for factor in &self.factors {
            let mut z = self.field.pow(value, factor.cofactor);
            let mut digit_exponent = factor.starting_exponent;
            let mut prime_power = 1u64;
            let mut residue = 0u64;

            for beta in &factor.beta_powers {
                let w = self.field.pow(&z, digit_exponent);
                let digit = factor
                    .gamma_powers
                    .iter()
                    .position(|power| *power == w)
                    .unwrap_or_else(|| {
                        panic!(
                            "No discrete logarithm found for base {} and res {} in field with prime {}^{}",
                            self.base.0, value.0, factor.prime, factor.exponent
                        )
                    }) as u64;

                if digit != 0 {
                    self.field.mul_assign(&mut z, &self.field.pow(beta, digit));
                }
                residue += digit * prime_power;
                prime_power *= factor.prime;
                digit_exponent /= factor.prime;
            }

            result += (residue as u128 * factor.crt_idempotent as u128) % self.totient as u128;
        }

        let result = (result % self.totient as u128) as u64;
        debug_assert!(value == &self.field.pow(&self.base, result));
        result
    }
}

/// Precomputed Pohlig–Hellman data for repeated discrete logarithms with one
/// base in a 32-bit prime field.
pub struct ZpDiscreteLogContext<'a> {
    context: FiniteFieldDiscreteLogContext<'a, u32>,
}

impl<'a> ZpDiscreteLogContext<'a> {
    /// Precomputes the prime-power generators, digit tables, and CRT
    /// idempotents for `base`.
    ///
    /// `totient_primes` must be the complete prime factorization of `totient`,
    /// and `base` must have order `totient`.
    pub fn new(
        field: &'a Zp,
        base: &FiniteFieldElement<u32>,
        totient: u64,
        totient_primes: &[(u64, u32)],
    ) -> Self {
        Self {
            context: FiniteFieldDiscreteLogContext::new(field, base, totient, totient_primes),
        }
    }

    /// Computes `log_base(value)` using the precomputed Pohlig–Hellman data.
    ///
    /// `value` must be nonzero and belong to the subgroup generated by `base`; otherwise this
    /// method panics.
    pub fn discrete_log(&self, value: &FiniteFieldElement<u32>) -> u64 {
        self.context.discrete_log(value)
    }
}

/// Precomputed Pohlig–Hellman data for repeated discrete logarithms with one
/// base in a 64-bit prime field.
pub struct Zp64DiscreteLogContext<'a> {
    context: FiniteFieldDiscreteLogContext<'a, u64>,
}

impl<'a> Zp64DiscreteLogContext<'a> {
    /// Precomputes the prime-power generators, digit tables, and CRT
    /// idempotents for `base`.
    ///
    /// `totient_primes` must be the complete prime factorization of `totient`,
    /// and `base` must have order `totient`.
    pub fn new(
        field: &'a Zp64,
        base: &FiniteFieldElement<u64>,
        totient: u64,
        totient_primes: &[(u64, u32)],
    ) -> Self {
        Self {
            context: FiniteFieldDiscreteLogContext::new(field, base, totient, totient_primes),
        }
    }

    /// Computes `log_base(value)` using the precomputed Pohlig–Hellman data.
    ///
    /// `value` must be nonzero and belong to the subgroup generated by `base`; otherwise this
    /// method panics.
    pub fn discrete_log(&self, value: &FiniteFieldElement<u64>) -> u64 {
        self.context.discrete_log(value)
    }
}

impl Zp64 {
    /// Create a new modular ring. `n` must be odd.
    pub fn new_non_prime(p: u64) -> Zp64 {
        if p.is_multiple_of(2) {
            panic!("Prime 2 is not supported: use Z2 instead.");
        }

        let one = Self::get_one(p);
        let r2 = (one as u128 * one as u128 % p as u128) as u64;
        FiniteField {
            p,
            m: Self::inv_2_64(p),
            r_mask: 0,
            r2,
            r_bits: 64,
            one: FiniteFieldElement(one),
            is_prime: false,
        }
    }

    // Create a new modular field with odd prime `p`.
    pub fn new(p: u64) -> Zp64 {
        if p.is_multiple_of(2) {
            panic!("Prime 2 is not supported: use Z2 instead.");
        }

        let one = Self::get_one(p);
        let r2 = (one as u128 * one as u128 % p as u128) as u64;
        FiniteField {
            p,
            m: Self::inv_2_64(p),
            r_mask: 0,
            r2,
            r_bits: 64,
            one: FiniteFieldElement(one),
            is_prime: true,
        }
    }

    /// Compute the discrete logarithm
    /// `x = log_base(res) mod p`, where `phi(p) = q_1^e_1 * ... * q_n^e_n`
    /// and `base` is a primitive root of `p`, using the Pohlig–Hellman algorithm.
    pub fn discrete_log(
        &self,
        base: &FiniteFieldElement<u64>,
        res: &FiniteFieldElement<u64>,
        totient: u64,
        totient_primes: &[(u64, u32)],
    ) -> FiniteFieldElement<u64> {
        self.to_element(
            Zp64DiscreteLogContext::new(self, base, totient, totient_primes).discrete_log(res),
        )
    }

    /// Returns the unit element in Montgomory form, ie.e 1 + 2^64 mod a.
    fn get_one(a: u64) -> u64 {
        if a as u128 <= 1u128 << 63 {
            let res = (((1u128 << 63) % a as u128) << 1) as u64;

            if res < a { res } else { res - a }
        } else {
            a.wrapping_neg()
        }
    }

    /// Returns -a^-1 mod 2^64.
    fn inv_2_64(a: u64) -> u64 {
        let mut ret: u64 = HENSEL_LIFTING_MASK[((a >> 1) & 127) as usize] as u64;
        ret = ret.wrapping_mul(a.wrapping_mul(ret).wrapping_add(2));
        ret = ret.wrapping_mul(a.wrapping_mul(ret).wrapping_add(2));
        ret = ret.wrapping_mul(a.wrapping_mul(ret).wrapping_add(2));
        ret
    }

    /// `x mod p` for a 128-bit two's complement `x` in `[-p, p)`.
    ///
    /// The high half of `x` is all ones iff `x < 0`, which masks the correction by `p`.
    /// This avoids a data-dependent branch, which is mispredicted about half of the time on
    /// random residues. The final add stays in 128 bits so that it is not split into vector lanes.
    #[inline(always)]
    fn reduce_signed(&self, x: u128) -> u64 {
        x.wrapping_add(self.p as u128 & (x >> 64)) as u64
    }

    /// `a + b mod p` for `a, b < p`.
    #[inline(always)]
    fn add_raw(&self, a: u64, b: u64) -> u64 {
        // `b - p` does not depend on `a`, which shortens accumulation chains
        self.reduce_signed((a as u128).wrapping_add((b as u128).wrapping_sub(self.p as u128)))
    }

    /// The Montgomery reduction `t 2^-64 mod p` for `t < p 2^64`.
    ///
    /// With `m = lo(t) p^-1 mod 2^64`, `m p` and `t` have the same low half, so
    /// `(t - m p) / 2^64 = hi(t) - hi(m p)` exactly. Both terms are below `p`.
    #[inline(always)]
    fn montgomery_reduce(&self, t: u128) -> u64 {
        debug_assert!(t >> 64 < self.p as u128);
        let m = (t as u64).wrapping_mul(self.m.wrapping_neg());
        let mp_hi = ((m as u128 * self.p as u128) >> 64) as u64;
        self.reduce_signed((t >> 64).wrapping_sub(mp_hi as u128))
    }
}

impl FiniteFieldCore<u64> for Zp64 {
    /// Create a new finite field. `n` must be a prime larger than 2.
    fn new(p: u64) -> Zp64 {
        Self::new(p)
    }

    #[inline]
    fn get_prime(&self) -> u64 {
        self.p
    }

    /// Convert a number in a prime field a % n to Montgomory form.
    #[inline(always)]
    fn to_element(&self, a: u64) -> FiniteFieldElement<u64> {
        // Montgomery multiplication removes one factor of R, so REDC(a R^2) stores a R mod p.
        self.mul(FiniteFieldElement(a), FiniteFieldElement(self.r2))
    }

    /// Convert a number from Montgomory form to standard form.
    #[inline(always)]
    fn from_element(&self, a: &FiniteFieldElement<u64>) -> u64 {
        self.mul(a, &FiniteFieldElement(1)).0
    }

    fn to_integer(&self, a: &Self::Element) -> Integer {
        self.from_element(a).into()
    }
}

impl<UField: Display> Display for FiniteField<UField> {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result<(), Error> {
        write!(f, " % {}", self.p)
    }
}

impl Set for Zp64 {
    type Element = FiniteFieldElement<u64>;

    fn size(&self) -> Option<Integer> {
        Some(self.get_prime().into())
    }
}

impl RingOps<FiniteFieldElement<u64>> for Zp64 {
    /// Add two numbers in Montgomory form.
    #[inline(always)]
    fn add(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        FiniteFieldElement(self.add_raw(a.0, b.0))
    }
    /// Subtract `b` from `a`, where `a` and `b` are in Montgomory form.
    #[inline(always)]
    fn sub(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        if a.0 >= b.0 {
            FiniteFieldElement(a.0 - b.0)
        } else {
            FiniteFieldElement(a.0 + (self.p - b.0))
        }
    }

    /// Multiply two numbers in Montgomory form.
    #[inline(always)]
    fn mul(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        FiniteFieldElement(self.montgomery_reduce(a.0 as u128 * b.0 as u128))
    }

    #[inline]
    fn add_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.add(*a, b);
    }

    #[inline]
    fn sub_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.sub(*a, b);
    }

    #[inline]
    fn mul_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.mul(*a, b);
    }

    #[inline(always)]
    fn add_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.add_assign(a, &self.mul(b, c));
    }

    #[inline(always)]
    fn sub_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.sub_assign(a, &self.mul(b, c));
    }

    /// Computes -x mod n.
    #[inline]
    fn neg(&self, a: Self::Element) -> Self::Element {
        if a.0 == 0 {
            a
        } else {
            FiniteFieldElement(self.p - a.0)
        }
    }
}

impl RingOps<&FiniteFieldElement<u64>> for Zp64 {
    /// Add two numbers in Montgomory form.
    #[inline(always)]
    fn add(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        FiniteFieldElement(self.add_raw(a.0, b.0))
    }
    /// Subtract `b` from `a`, where `a` and `b` are in Montgomory form.
    #[inline(always)]
    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        if a.0 >= b.0 {
            FiniteFieldElement(a.0 - b.0)
        } else {
            FiniteFieldElement(a.0 + (self.p - b.0))
        }
    }

    /// Multiply two numbers in Montgomory form.
    #[inline(always)]
    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        FiniteFieldElement(self.montgomery_reduce(a.0 as u128 * b.0 as u128))
    }

    #[inline]
    fn add_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.add(&*a, b);
    }

    #[inline]
    fn sub_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.sub(&*a, b);
    }

    #[inline]
    fn mul_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(&*a, b);
    }

    #[inline(always)]
    fn add_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.add_assign(a, &self.mul(b, c));
    }

    #[inline(always)]
    fn sub_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.sub_assign(a, &self.mul(b, c));
    }

    /// Computes -x mod n.
    #[inline]
    fn neg(&self, a: &Self::Element) -> Self::Element {
        if a.0 == 0 {
            *a
        } else {
            FiniteFieldElement(self.p - a.0)
        }
    }
}

impl Ring for Zp64 {
    #[inline]
    fn zero(&self) -> Self::Element {
        FiniteFieldElement(0)
    }

    /// Return the unit element in Montgomory form.
    #[inline]
    fn one(&self) -> Self::Element {
        self.one
    }

    #[inline]
    fn nth(&self, n: impl Into<Integer>) -> Self::Element {
        let n = n.into();
        // A small integer such as a literal. `to_element` reduces any `u64`, as the
        // Montgomery reduction of `s * R^2` only needs `s < 2^64`, so that the
        // bound is a constant.
        if let Integer::Single(s) = n
            && s >= 0
        {
            return self.to_element(s as u64);
        }
        n.to_finite_field(self)
    }

    /// Compute b^e % n.
    #[inline]
    fn pow(&self, b: &Self::Element, mut e: u64) -> Self::Element {
        // Fermat reduction only applies to nonzero bases. Keep 0^0 = 1.
        if self.is_zero(b) {
            return if e == 0 { self.one() } else { self.zero() };
        }

        if self.is_prime && e >= self.get_prime() - 1 {
            e %= self.get_prime() - 1;
        }

        if e == 0 {
            return self.one();
        }

        let mut x = *b;
        let mut y = self.one();
        while e != 1 {
            if e % 2 == 1 {
                y = self.mul(&y, &x);
            }

            x = self.mul(&x, &x);
            e /= 2;
        }

        self.mul(&x, &y)
    }

    #[inline]
    fn is_zero(&self, a: &Self::Element) -> bool {
        a.0 == 0
    }

    #[inline]
    fn is_one(&self, a: &Self::Element) -> bool {
        a == &self.one
    }

    fn one_is_gcd_unit() -> bool {
        true
    }

    fn characteristic(&self) -> Integer {
        self.get_prime().into()
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        if self.is_zero(a) {
            return None;
        }

        // apply multiplication with 1 twice to get the correct scaling of R=2^64
        // see the paper [Montgomery Arithmetic from a Software Perspective](https://eprint.iacr.org/2017/1057.pdf).
        let x_mont = self
            .mul(&self.mul(a, &FiniteFieldElement(1)), &FiniteFieldElement(1))
            .0;

        // extended Euclidean algorithm: a x + b p = gcd(x, p) = 1 or a x = 1 (mod p)
        let mut u1: u64 = 1;
        let mut u3 = x_mont;
        let mut v1: u64 = 0;
        let mut v3 = self.p;
        let mut even_iter: bool = true;

        while v3 != 0 {
            let q = u3 / v3;
            let t3 = u3 % v3;
            let t1 = u1 + q * v1;
            u1 = v1;
            v1 = t1;
            u3 = v3;
            v3 = t3;
            even_iter = !even_iter;
        }

        if u3 != 1 {
            return None;
        }

        if even_iter {
            Some(FiniteFieldElement(u1))
        } else {
            Some(FiniteFieldElement(self.p - u1))
        }
    }

    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        if self.is_zero(b) {
            None
        } else {
            Some(self.div(a, b))
        }
    }

    #[inline]
    fn kernels(&self) -> RingKernels<'_, Self::Element> {
        RingKernels::empty()
            .with_polynomial(self)
            .with_geometric_sequences(self)
    }

    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        self.write_representative(element, opts, state, f)
    }
}

impl EuclideanDomain for Zp64 {
    #[inline]
    fn rem(&self, _: &Self::Element, _: &Self::Element) -> Self::Element {
        FiniteFieldElement(0)
    }

    #[inline]
    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        (self.mul(*a, self.inv(b)), FiniteFieldElement(0))
    }

    #[inline]
    fn gcd(&self, _: &Self::Element, _: &Self::Element) -> Self::Element {
        self.one()
    }
}

impl Field for Zp64 {
    #[inline]
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.mul(*a, self.inv(b))
    }

    #[inline]
    fn div_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(*a, self.inv(b));
    }

    /// Computes x^-1 mod n.
    fn inv(&self, a: &Self::Element) -> Self::Element {
        self.try_inv(a)
            .unwrap_or_else(|| panic!("{} is not invertible mod {}", self.printer(a), self.p))
    }
}

/// The finite field with 0 and 1 as elements.
pub type Z2 = FiniteField<Two>;
/// The finite field with 0 and 1 as elements.
pub const Z2: FiniteField<Two> = Z2::new();

/// A finite field element of the prime 2.
#[derive(Copy, Clone, Hash, Eq, PartialEq)]
pub struct Two(pub(crate) u8);

impl Default for Z2 {
    fn default() -> Self {
        Self::new()
    }
}

impl Z2 {
    /// Create a new finite field with prime 2.
    pub const fn new() -> Z2 {
        FiniteField {
            p: Two(2),
            m: Two(2),
            r_mask: Two(0),
            r2: Two(1),
            r_bits: 1,
            one: FiniteFieldElement(Two(1)),
            is_prime: true,
        }
    }

    // Get the prime 2.
    pub fn get_prime() -> Two {
        Two(2)
    }
}

impl Two {
    pub const fn new() -> Two {
        Two(2)
    }
}

impl Default for Two {
    fn default() -> Self {
        Two(2)
    }
}

impl Deref for Two {
    type Target = u8;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::fmt::Debug for Two {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.0, f)
    }
}

impl Display for Two {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl FiniteFieldWorkspace for Two {
    fn get_large_prime() -> Two {
        Two(2)
    }

    fn try_from_integer(n: Integer) -> Option<Self> {
        if n == 0 {
            Some(Two(0))
        } else if n == 1 {
            Some(Two(1))
        } else if n == 2 {
            Some(Two(2))
        } else {
            None
        }
    }

    fn to_integer(&self) -> Integer {
        self.0.into()
    }
}

impl FiniteFieldCore<Two> for FiniteField<Two> {
    fn new(p: Two) -> Self {
        FiniteField {
            p,
            m: p,
            r_mask: Two(0),
            r2: Two(1),
            r_bits: 1,
            one: FiniteFieldElement(Two(1)),
            is_prime: true,
        }
    }

    fn get_prime(&self) -> Two {
        Two(2)
    }

    fn to_element(&self, a: Two) -> Self::Element {
        a.0 % 2
    }

    fn from_element(&self, a: &Self::Element) -> Two {
        Two(*a)
    }

    fn to_integer(&self, a: &Self::Element) -> Integer {
        self.from_element(a).0.into()
    }
}

impl Set for FiniteField<Two> {
    type Element = u8;

    fn size(&self) -> Option<Integer> {
        Some(2.into())
    }
}

impl RingOps<u8> for FiniteField<Two> {
    #[inline(always)]
    fn add(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        a ^ b
    }

    #[inline(always)]
    fn sub(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        a ^ b
    }

    #[inline(always)]
    fn mul(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        a * b
    }

    #[inline]
    fn add_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.add(*a, b);
    }

    #[inline]
    fn sub_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.sub(*a, b);
    }

    #[inline]
    fn mul_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.mul(*a, b);
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.add_assign(a, &self.mul(b, c));
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.sub_assign(a, &self.mul(b, c));
    }

    /// Computes -x mod n.
    #[inline]
    fn neg(&self, a: Self::Element) -> Self::Element {
        a
    }
}

impl RingOps<&u8> for FiniteField<Two> {
    #[inline(always)]
    fn add(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a ^ b
    }

    #[inline(always)]
    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a ^ b
    }

    #[inline(always)]
    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        *a * *b
    }

    #[inline]
    fn add_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.add(&*a, b);
    }

    #[inline]
    fn sub_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.sub(&*a, b);
    }

    #[inline]
    fn mul_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(&*a, b);
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.add_assign(a, &self.mul(b, c));
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.sub_assign(a, &self.mul(b, c));
    }

    /// Computes -x mod n.
    #[inline]
    fn neg(&self, a: &Self::Element) -> Self::Element {
        *a
    }
}

impl Ring for FiniteField<Two> {
    #[inline]
    fn zero(&self) -> Self::Element {
        0
    }

    /// Return the unit element in Montgomory form.
    #[inline]
    fn one(&self) -> Self::Element {
        1
    }

    #[inline]
    fn nth(&self, n: impl Into<Integer>) -> Self::Element {
        (n.into() % 2i32).to_i64().unwrap() as u8
    }

    /// Compute b^e % n.
    #[inline]
    fn pow(&self, b: &Self::Element, e: u64) -> Self::Element {
        if e == 0 { 1 } else { *b }
    }

    #[inline]
    fn is_zero(&self, a: &Self::Element) -> bool {
        *a == 0
    }

    #[inline]
    fn is_one(&self, a: &Self::Element) -> bool {
        *a == 1
    }

    fn one_is_gcd_unit() -> bool {
        true
    }

    fn characteristic(&self) -> Integer {
        2.into()
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        if *a == 0 { None } else { Some(self.inv(a)) }
    }

    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        if *b == 0 { None } else { Some(*a) }
    }

    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        self.write_representative(element, opts, state, f)
    }
}

impl EuclideanDomain for FiniteField<Two> {
    #[inline]
    fn rem(&self, _: &Self::Element, _: &Self::Element) -> Self::Element {
        0
    }

    #[inline]
    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        (self.mul(*a, self.inv(b)), 0)
    }

    #[inline]
    fn gcd(&self, _: &Self::Element, _: &Self::Element) -> Self::Element {
        1
    }
}

impl Field for FiniteField<Two> {
    #[inline]
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.mul(a, &self.inv(b))
    }

    #[inline]
    fn div_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(*a, self.inv(b));
    }

    /// Computes x^-1 mod n.
    fn inv(&self, a: &Self::Element) -> Self::Element {
        assert!(*a != 0, "0 is not invertible");
        1
    }
}

/// The 32-bit Mersenne prime 2^31 -1.
///
/// Can be used for faster finite field arithmetic
/// w.r.t using Montgomery numbers.
#[derive(Copy, Clone, Hash, Eq, PartialEq)]
pub struct Mersenne32(u32);

impl Default for Mersenne32 {
    fn default() -> Self {
        Self::new()
    }
}

impl From<u32> for Mersenne32 {
    fn from(n: u32) -> Self {
        Mersenne32(n)
    }
}

impl Mersenne32 {
    pub fn new() -> Self {
        Mersenne32(Self::PRIME)
    }

    const SHIFT: u8 = 31;
    pub const PRIME: u32 = (1 << Mersenne32::SHIFT) - 1;
}

impl std::fmt::Debug for Mersenne32 {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.0, f)
    }
}

impl Display for Mersenne32 {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl FiniteFieldWorkspace for Mersenne32 {
    fn get_large_prime() -> Mersenne32 {
        Mersenne32(Self::PRIME)
    }

    fn try_from_integer(n: Integer) -> Option<Self> {
        match n {
            Integer::Single(s) => {
                if s >= 0 && s <= Self::PRIME as i64 {
                    Some(Mersenne32(s as u32))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn to_integer(&self) -> Integer {
        self.0.into()
    }
}

impl FiniteFieldCore<Mersenne32> for FiniteField<Mersenne32> {
    fn new(p: Mersenne32) -> Self {
        FiniteField {
            p,
            m: p,
            r_mask: Mersenne32(0),
            r2: Mersenne32(1),
            r_bits: 31,
            one: FiniteFieldElement(Mersenne32(1)),
            is_prime: true,
        }
    }

    fn get_prime(&self) -> Mersenne32 {
        Mersenne32(Mersenne32::PRIME)
    }

    fn to_element(&self, a: Mersenne32) -> Self::Element {
        a.0 % Mersenne32::PRIME
    }

    fn from_element(&self, a: &Self::Element) -> Mersenne32 {
        Mersenne32(*a)
    }

    fn to_integer(&self, a: &Self::Element) -> Integer {
        self.from_element(a).0.into()
    }
}

impl Set for FiniteField<Mersenne32> {
    type Element = u32;

    fn size(&self) -> Option<Integer> {
        Some(Mersenne32::PRIME.into())
    }
}

impl RingOps<u32> for FiniteField<Mersenne32> {
    #[inline(always)]
    fn add(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        let mut sum = a + b; // cannot overflow
        if sum >= Mersenne32::PRIME {
            sum -= Mersenne32::PRIME;
        }
        sum
    }

    #[inline(always)]
    fn sub(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        if a >= b {
            a - b
        } else {
            a + (Mersenne32::PRIME - b)
        }
    }

    #[inline(always)]
    fn mul(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        let v = a as u64 * b as u64;
        let q = (v >> Mersenne32::SHIFT) as u32;
        let r = (v as u32 & Mersenne32::PRIME) + (q & Mersenne32::PRIME);

        if r >= Mersenne32::PRIME {
            r - Mersenne32::PRIME
        } else {
            r
        }
    }

    #[inline]
    fn add_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.add(*a, b);
    }

    #[inline]
    fn sub_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.sub(*a, b);
    }

    #[inline]
    fn mul_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.mul(*a, b);
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.add_assign(a, &self.mul(b, c));
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.sub_assign(a, &self.mul(b, c));
    }

    /// Computes -x mod n.
    #[inline]
    fn neg(&self, a: Self::Element) -> Self::Element {
        if a == 0 { a } else { Mersenne32::PRIME - a }
    }
}

impl RingOps<&u32> for FiniteField<Mersenne32> {
    #[inline(always)]
    fn add(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        let mut sum = a + b; // cannot overflow
        if sum >= Mersenne32::PRIME {
            sum -= Mersenne32::PRIME;
        }
        sum
    }

    #[inline(always)]
    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        if *a >= *b {
            *a - *b
        } else {
            *a + (Mersenne32::PRIME - *b)
        }
    }

    #[inline(always)]
    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        let v = *a as u64 * *b as u64;
        let q = (v >> Mersenne32::SHIFT) as u32;
        let r = (v as u32 & Mersenne32::PRIME) + (q & Mersenne32::PRIME);

        if r >= Mersenne32::PRIME {
            r - Mersenne32::PRIME
        } else {
            r
        }
    }

    #[inline]
    fn add_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.add(*a, *b);
    }

    #[inline]
    fn sub_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.sub(*a, *b);
    }

    #[inline]
    fn mul_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(*a, *b);
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.add_assign(a, self.mul(b, c));
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.sub_assign(a, self.mul(b, c));
    }

    /// Computes -x mod n.
    #[inline]
    fn neg(&self, a: &Self::Element) -> Self::Element {
        if *a == 0 { *a } else { Mersenne32::PRIME - a }
    }
}

impl Ring for FiniteField<Mersenne32> {
    #[inline]
    fn zero(&self) -> Self::Element {
        0
    }

    /// Return the unit element in Montgomory form.
    #[inline]
    fn one(&self) -> Self::Element {
        1
    }

    #[inline]
    fn nth(&self, n: impl Into<Integer>) -> Self::Element {
        self.to_element(Mersenne32(n.into().to_finite_field(self)))
    }

    /// Compute b^e % n.
    #[inline]
    fn pow(&self, b: &Self::Element, mut e: u64) -> Self::Element {
        // Fermat reduction only applies to nonzero bases. Keep 0^0 = 1.
        if self.is_zero(b) {
            return if e == 0 { self.one() } else { self.zero() };
        }

        let p_minus_1 = self.get_prime().0 as u64 - 1;
        if e >= p_minus_1 {
            e %= p_minus_1;
        }

        if e == 0 {
            return self.one();
        }

        let mut x = *b;
        let mut y = self.one();
        while e != 1 {
            if e % 2 == 1 {
                y = self.mul(&y, &x);
            }

            x = self.mul(&x, &x);
            e /= 2;
        }

        self.mul(&x, &y)
    }

    #[inline]
    fn is_zero(&self, a: &Self::Element) -> bool {
        *a == 0
    }

    #[inline]
    fn is_one(&self, a: &Self::Element) -> bool {
        *a == 1
    }

    fn one_is_gcd_unit() -> bool {
        true
    }

    fn characteristic(&self) -> Integer {
        Mersenne32::PRIME.into()
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        if *a == 0 { None } else { Some(self.inv(a)) }
    }

    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        if self.is_zero(b) {
            None
        } else {
            Some(self.div(a, b))
        }
    }

    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        self.write_representative(element, opts, state, f)
    }
}

impl EuclideanDomain for FiniteField<Mersenne32> {
    #[inline]
    fn rem(&self, _: &Self::Element, _: &Self::Element) -> Self::Element {
        0
    }

    #[inline]
    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        (self.mul(a, &self.inv(b)), 0)
    }

    #[inline]
    fn gcd(&self, _: &Self::Element, _: &Self::Element) -> Self::Element {
        1
    }
}

impl Field for FiniteField<Mersenne32> {
    #[inline]
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.mul(a, &self.inv(b))
    }

    #[inline]
    fn div_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(*a, self.inv(b));
    }

    /// Computes x^-1 mod n.
    fn inv(&self, a: &Self::Element) -> Self::Element {
        assert!(*a != 0, "0 is not invertible");

        // extended Euclidean algorithm: a x + b p = gcd(x, p) = 1 or a x = 1 (mod p)
        let mut u1 = 1;
        let mut u3 = *a;
        let mut v1 = 0;
        let mut v3 = Mersenne32::PRIME;
        let mut even_iter: bool = true;

        while v3 != 0 {
            let q = u3 / v3;
            let t3 = u3 - q * v3;
            let t1 = u1 + q * v1;
            u1 = v1;
            v1 = t1;
            u3 = v3;
            v3 = t3;
            even_iter = !even_iter;
        }

        debug_assert!(u3 == 1);
        if even_iter {
            u1 as u32
        } else {
            Mersenne32::PRIME - u1 as u32
        }
    }
}

/// The 64-bit Mersenne prime 2^61 -1.
///
/// Can be used for faster finite field arithmetic
/// w.r.t using Montgomery numbers.
#[derive(Copy, Clone, Hash, Eq, PartialEq)]
pub struct Mersenne64(u64);

impl Default for Mersenne64 {
    fn default() -> Self {
        Self::new()
    }
}

impl From<u64> for Mersenne64 {
    fn from(n: u64) -> Self {
        Mersenne64(n)
    }
}

impl Mersenne64 {
    pub fn new() -> Self {
        Mersenne64(Self::PRIME)
    }

    const SHIFT: u8 = 61;
    pub const PRIME: u64 = (1 << Mersenne64::SHIFT) - 1;
}

impl std::fmt::Debug for Mersenne64 {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.0, f)
    }
}

impl Display for Mersenne64 {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl FiniteFieldWorkspace for Mersenne64 {
    fn get_large_prime() -> Mersenne64 {
        Mersenne64(Self::PRIME)
    }

    fn try_from_integer(n: Integer) -> Option<Self> {
        match n {
            Integer::Single(s) => {
                if s >= 0 && s <= Self::PRIME as i64 {
                    Some(Mersenne64(s as u64))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn to_integer(&self) -> Integer {
        self.0.into()
    }
}

impl FiniteFieldCore<Mersenne64> for FiniteField<Mersenne64> {
    fn new(p: Mersenne64) -> Self {
        FiniteField {
            p,
            m: p,
            r_mask: Mersenne64(0),
            r2: Mersenne64(1),
            r_bits: 61,
            one: FiniteFieldElement(Mersenne64(1)),
            is_prime: true,
        }
    }

    fn get_prime(&self) -> Mersenne64 {
        Mersenne64(Mersenne64::PRIME)
    }

    fn to_element(&self, a: Mersenne64) -> Self::Element {
        a.0 % Mersenne64::PRIME
    }

    fn from_element(&self, a: &Self::Element) -> Mersenne64 {
        Mersenne64(*a)
    }

    fn to_integer(&self, a: &Self::Element) -> Integer {
        self.from_element(a).0.into()
    }
}

impl Set for FiniteField<Mersenne64> {
    type Element = u64;

    fn size(&self) -> Option<Integer> {
        Some(Mersenne64::PRIME.into())
    }
}

impl RingOps<u64> for FiniteField<Mersenne64> {
    #[inline(always)]
    fn add(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        let mut sum = a + b; // cannot overflow
        if sum >= Mersenne64::PRIME {
            sum -= Mersenne64::PRIME;
        }
        sum
    }

    #[inline(always)]
    fn sub(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        if a >= b {
            a - b
        } else {
            a + (Mersenne64::PRIME - b)
        }
    }

    #[inline(always)]
    fn mul(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        let v = a as u128 * b as u128;
        let q = (v >> Mersenne64::SHIFT) as u64;
        let r = (v as u64 & Mersenne64::PRIME) + (q & Mersenne64::PRIME);

        if r >= Mersenne64::PRIME {
            r - Mersenne64::PRIME
        } else {
            r
        }
    }

    #[inline]
    fn add_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.add(*a, b);
    }

    #[inline]
    fn sub_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.sub(*a, b);
    }

    #[inline]
    fn mul_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.mul(*a, b);
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.add_assign(a, &self.mul(b, c));
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.sub_assign(a, &self.mul(b, c));
    }

    /// Computes -x mod n.
    #[inline]
    fn neg(&self, a: Self::Element) -> Self::Element {
        if a == 0 { a } else { Mersenne64::PRIME - a }
    }
}

impl RingOps<&u64> for FiniteField<Mersenne64> {
    #[inline(always)]
    fn add(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        let mut sum = a + b; // cannot overflow
        if sum >= Mersenne64::PRIME {
            sum -= Mersenne64::PRIME;
        }
        sum
    }

    #[inline(always)]
    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        if *a >= *b {
            *a - *b
        } else {
            *a + (Mersenne64::PRIME - *b)
        }
    }

    #[inline(always)]
    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        let v = *a as u128 * *b as u128;
        let q = (v >> Mersenne64::SHIFT) as u64;
        let r = (v as u64 & Mersenne64::PRIME) + (q & Mersenne64::PRIME);

        if r >= Mersenne64::PRIME {
            r - Mersenne64::PRIME
        } else {
            r
        }
    }

    #[inline]
    fn add_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.add(*a, *b);
    }

    #[inline]
    fn sub_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.sub(*a, *b);
    }

    #[inline]
    fn mul_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(*a, *b);
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.add_assign(a, self.mul(b, c));
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.sub_assign(a, self.mul(b, c));
    }

    /// Computes -x mod n.
    #[inline]
    fn neg(&self, a: &Self::Element) -> Self::Element {
        if *a == 0 { *a } else { Mersenne64::PRIME - a }
    }
}

impl Ring for FiniteField<Mersenne64> {
    #[inline]
    fn zero(&self) -> Self::Element {
        0
    }

    /// Return the unit element in Montgomory form.
    #[inline]
    fn one(&self) -> Self::Element {
        1
    }

    #[inline]
    fn nth(&self, n: impl Into<Integer>) -> Self::Element {
        self.to_element(Mersenne64(n.into().to_finite_field(self)))
    }

    /// Compute b^e % n.
    #[inline]
    fn pow(&self, b: &Self::Element, mut e: u64) -> Self::Element {
        // Fermat reduction only applies to nonzero bases. Keep 0^0 = 1.
        if self.is_zero(b) {
            return if e == 0 { self.one() } else { self.zero() };
        }

        if e >= self.get_prime().0 - 1 {
            e %= self.get_prime().0 - 1;
        }

        if e == 0 {
            return self.one();
        }

        let mut x = *b;
        let mut y = self.one();
        while e != 1 {
            if e % 2 == 1 {
                y = self.mul(&y, &x);
            }

            x = self.mul(&x, &x);
            e /= 2;
        }

        self.mul(&x, &y)
    }

    #[inline]
    fn is_zero(&self, a: &Self::Element) -> bool {
        *a == 0
    }

    #[inline]
    fn is_one(&self, a: &Self::Element) -> bool {
        *a == 1
    }

    fn one_is_gcd_unit() -> bool {
        true
    }

    fn characteristic(&self) -> Integer {
        Mersenne64::PRIME.into()
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        if *a == 0 { None } else { Some(self.inv(a)) }
    }

    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        if self.is_zero(b) {
            None
        } else {
            Some(self.div(a, b))
        }
    }

    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        self.write_representative(element, opts, state, f)
    }
}

impl EuclideanDomain for FiniteField<Mersenne64> {
    #[inline]
    fn rem(&self, _: &Self::Element, _: &Self::Element) -> Self::Element {
        0
    }

    #[inline]
    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        (self.mul(a, &self.inv(b)), 0)
    }

    #[inline]
    fn gcd(&self, _: &Self::Element, _: &Self::Element) -> Self::Element {
        1
    }
}

impl Field for FiniteField<Mersenne64> {
    #[inline]
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.mul(a, &self.inv(b))
    }

    #[inline]
    fn div_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(*a, self.inv(b));
    }

    /// Computes x^-1 mod n.
    fn inv(&self, a: &Self::Element) -> Self::Element {
        assert!(*a != 0, "0 is not invertible");

        // extended Euclidean algorithm: a x + b p = gcd(x, p) = 1 or a x = 1 (mod p)
        let mut u1: u64 = 1;
        let mut u3 = *a;
        let mut v1: u64 = 0;
        let mut v3 = Mersenne64::PRIME;
        let mut even_iter: bool = true;

        while v3 != 0 {
            let q = u3 / v3;
            let t3 = u3 - q * v3;
            let t1 = u1 + q * v1;
            u1 = v1;
            v1 = t1;
            u3 = v3;
            v3 = t3;
            even_iter = !even_iter;
        }

        debug_assert!(u3 == 1);
        if even_iter {
            u1
        } else {
            Mersenne64::PRIME - u1
        }
    }
}

impl FiniteFieldWorkspace for Integer {
    fn get_large_prime() -> Integer {
        Integer::from(85070591730234615865843651857942052871i128)
    }

    fn try_from_integer(n: Integer) -> Option<Self> {
        Some(n)
    }

    fn to_integer(&self) -> Integer {
        self.clone()
    }
}

impl FiniteField<Integer> {
    /// Create a new modular ring. `n` must be odd.
    pub fn new_non_prime(p: Integer) -> FiniteField<Integer> {
        let mut f = Self::new(p);
        f.is_prime = false;
        f
    }

    #[inline(always)]
    fn montgomery_reduce_integer(&self, mut t: Integer) -> Integer {
        let mut m = &t & &self.r_mask;
        m *= &self.m;
        m &= &self.r_mask;
        // Reuse the product's allocation and avoid materializing m * p.
        Z.add_mul_assign(&mut t, &m, &self.p);
        let mut u = match t {
            // Integer's borrowed shift allocates; the owned backend shift reuses t.
            Integer::Large(t) => Integer::from(t >> self.r_bits),
            t => t >> self.r_bits,
        };
        if u >= self.p {
            u -= &self.p;
        }
        u
    }
}

/// A finite field with a large odd modulus.
/// Elements are stored in Montgomery form with non-symmetric representatives.
impl FiniteFieldCore<Integer> for FiniteField<Integer> {
    /// Create a new modular ring. `n` must be odd and prime.
    fn new(m: Integer) -> FiniteField<Integer> {
        let n = m.clone().to_multi_prec();
        let r_bits = (n.significant_bits().div_ceil(64) * 64) as u32;
        let r = MultiPrecisionInteger::from(1) << r_bits;
        let r_mask = (&r - &MultiPrecisionInteger::from(1)).complete();
        let n_inv = {
            let inv = n
                .clone()
                .invert(&r)
                .unwrap_or_else(|_| panic!("Could not invert {m} modulo 2^{r_bits}"));
            if inv == 0 { inv } else { &r - inv }
        };
        let r_mod_n = r % &n;
        let r2_mod_n = (&r_mod_n * &r_mod_n).complete() % &n;

        FiniteField {
            p: m.clone(),
            m: n_inv.into(),
            r_mask: r_mask.into(),
            r2: r2_mod_n.into(),
            r_bits,
            one: FiniteFieldElement(r_mod_n.into()),
            is_prime: true,
        }
    }

    #[inline]
    fn get_prime(&self) -> Integer {
        self.p.clone()
    }

    fn to_element(&self, a: Integer) -> FiniteFieldElement<Integer> {
        let mut a = a % &self.p;
        if a.is_negative() {
            a += &self.p;
        }
        FiniteFieldElement(self.montgomery_reduce_integer(a * &self.r2))
    }

    fn from_element(&self, a: &FiniteFieldElement<Integer>) -> Integer {
        self.montgomery_reduce_integer(a.0.clone())
    }

    fn to_integer(&self, a: &Self::Element) -> Integer {
        self.from_element(a).into()
    }
}

impl Set for FiniteField<Integer> {
    type Element = FiniteFieldElement<Integer>;

    fn size(&self) -> Option<Integer> {
        Some(self.get_prime())
    }
}

impl RingOps<FiniteFieldElement<Integer>> for FiniteField<Integer> {
    fn add(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        let mut c = a.0 + b.0;
        if c >= self.p {
            c -= &self.p;
        }
        FiniteFieldElement(c)
    }

    fn sub(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        if a.0 >= b.0 {
            FiniteFieldElement(a.0 - b.0)
        } else {
            FiniteFieldElement(a.0 + &self.p - b.0)
        }
    }

    fn mul(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        FiniteFieldElement(self.montgomery_reduce_integer(a.0 * b.0))
    }

    fn add_assign(&self, a: &mut Self::Element, b: Self::Element) {
        a.0 += b.0;
        if a.0 >= self.p {
            a.0 -= &self.p;
        }
    }

    fn sub_assign(&self, a: &mut Self::Element, b: Self::Element) {
        a.0 -= b.0;
        if a.0.is_negative() {
            a.0 += &self.p;
        }
    }

    fn mul_assign(&self, a: &mut Self::Element, b: Self::Element) {
        a.0 *= b.0;
        a.0 = self.montgomery_reduce_integer(std::mem::replace(&mut a.0, Integer::zero()));
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.add_assign(a, self.mul(b, c));
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.sub_assign(a, self.mul(b, c));
    }

    fn neg(&self, a: Self::Element) -> Self::Element {
        if a.0.is_zero() {
            a
        } else {
            FiniteFieldElement(&self.p - a.0)
        }
    }
}

impl RingOps<&FiniteFieldElement<Integer>> for FiniteField<Integer> {
    fn add(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        let mut c = &a.0 + &b.0;
        if c >= self.p {
            c -= &self.p;
        }
        FiniteFieldElement(c)
    }

    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        if a.0 >= b.0 {
            FiniteFieldElement(&a.0 - &b.0)
        } else {
            FiniteFieldElement(&a.0 + &self.p - &b.0)
        }
    }

    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        FiniteFieldElement(self.montgomery_reduce_integer(&a.0 * &b.0))
    }

    fn add_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        a.0 += &b.0;
        if a.0 >= self.p {
            a.0 -= &self.p;
        }
    }

    fn sub_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        a.0 -= &b.0;
        if a.0.is_negative() {
            a.0 += &self.p;
        }
    }

    fn mul_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        a.0 *= &b.0;
        a.0 = self.montgomery_reduce_integer(std::mem::replace(&mut a.0, Integer::zero()));
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.add_assign(a, &self.mul(b, c));
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.sub_assign(a, &self.mul(b, c));
    }

    fn neg(&self, a: &Self::Element) -> Self::Element {
        if a.0.is_zero() {
            a.clone()
        } else {
            FiniteFieldElement(&self.p - &a.0)
        }
    }
}

impl Ring for FiniteField<Integer> {
    fn zero(&self) -> Self::Element {
        FiniteFieldElement(Integer::zero())
    }

    fn one(&self) -> Self::Element {
        self.one.clone()
    }

    #[inline]
    fn nth(&self, n: impl Into<Integer>) -> Self::Element {
        self.to_element(n.into())
    }

    fn pow(&self, b: &Self::Element, mut e: u64) -> Self::Element {
        // Fermat reduction only applies to nonzero bases. Keep 0^0 = 1.
        if self.is_zero(b) {
            return if e == 0 { self.one() } else { self.zero() };
        }

        if e == 0 {
            return self.one();
        }

        let mut x = b.clone();
        let mut y = self.one();
        while e != 1 {
            if e % 2 == 1 {
                y = self.mul(&y, &x);
            }

            x = self.mul(&x, &x);
            e /= 2;
        }

        self.mul(&x, &y)
    }

    fn is_zero(&self, a: &Self::Element) -> bool {
        a.0.is_zero()
    }

    fn is_one(&self, a: &Self::Element) -> bool {
        a == &self.one
    }

    fn one_is_gcd_unit() -> bool {
        true
    }

    fn characteristic(&self) -> Integer {
        self.get_prime()
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        if a.0.is_zero() {
            return None;
        }

        let a = self.from_element(a);
        let mut u1 = Integer::one();
        let mut u3 = a;
        let mut v1 = Integer::zero();
        let mut v3 = self.get_prime();
        let mut even_iter: bool = true;

        while !v3.is_zero() {
            let (q, t3) = Z.quot_rem(&u3, &v3);
            let t1 = &u1 + &(&q * &v1);
            u1 = v1;
            v1 = t1;
            u3 = v3;
            v3 = t3;
            even_iter = !even_iter;
        }

        if !u3.is_one() {
            return None;
        }

        if even_iter {
            Some(self.to_element(u1))
        } else {
            Some(self.to_element(&self.p - &u1))
        }
    }

    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        self.try_inv(b).map(|r| self.mul(a, &r))
    }

    #[inline]
    fn kernels(&self) -> RingKernels<'_, Self::Element> {
        RingKernels::empty().with_polynomial(self)
    }

    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        self.write_representative(element, opts, state, f)
    }
}

impl EuclideanDomain for FiniteField<Integer> {
    fn rem(&self, _: &Self::Element, _: &Self::Element) -> Self::Element {
        self.zero()
    }

    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        (self.mul(a, &self.inv(b)), self.zero())
    }

    fn gcd(&self, _: &Self::Element, _: &Self::Element) -> Self::Element {
        self.one()
    }
}

impl Field for FiniteField<Integer> {
    #[inline]
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.mul(a, &self.inv(b))
    }

    #[inline]
    fn div_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(&*a, &self.inv(b));
    }

    /// Compute the inverse when `a` and the modulus are coprime,
    /// otherwise panic.
    fn inv(&self, a: &Self::Element) -> Self::Element {
        if let Some(r) = self.try_inv(a) {
            r
        } else {
            panic!("{} is not invertible mod {}", a, self.p);
        }
    }
}

impl ToFiniteField<MultiPrecisionInteger> for Integer {
    fn to_finite_field(
        &self,
        field: &FiniteField<MultiPrecisionInteger>,
    ) -> <FiniteField<MultiPrecisionInteger> as Set>::Element {
        field.to_element(self.clone().to_multi_prec())
    }
}

impl FiniteFieldWorkspace for MultiPrecisionInteger {
    fn get_large_prime() -> MultiPrecisionInteger {
        MultiPrecisionInteger::from(Integer::get_large_prime().to_multi_prec())
    }

    fn try_from_integer(n: Integer) -> Option<Self> {
        Some(n.to_multi_prec())
    }

    fn to_integer(&self) -> Integer {
        Integer::from(self.clone())
    }
}

impl FiniteField<MultiPrecisionInteger> {
    /// Create a new modular ring. `n` must be odd.
    pub fn new_non_prime(p: MultiPrecisionInteger) -> FiniteField<MultiPrecisionInteger> {
        let mut f = Self::new(p);
        f.is_prime = false;
        f
    }

    #[inline(always)]
    fn montgomery_reduce(&self, t: MultiPrecisionInteger) -> MultiPrecisionInteger {
        let m = ((&t & &self.r_mask).complete() * &self.m) & &self.r_mask;
        let mut u = (t + m * &self.p) >> self.r_bits;
        if u >= self.p {
            u -= &self.p;
        }
        u
    }
}

impl FiniteFieldCore<MultiPrecisionInteger> for FiniteField<MultiPrecisionInteger> {
    /// Create a new modular ring. `n` must be odd and prime.
    fn new(p: MultiPrecisionInteger) -> FiniteField<MultiPrecisionInteger> {
        let r_bits = (p.significant_bits().div_ceil(64) * 64) as u32;
        let r = MultiPrecisionInteger::from(1) << r_bits;
        let r_mask = (&r - &MultiPrecisionInteger::from(1)).complete();
        let m = {
            let inv = p
                .clone()
                .invert(&r)
                .unwrap_or_else(|_| panic!("Could not invert {p} modulo 2^{r_bits}"));
            if inv == 0 { inv } else { &r - inv }
        };
        let r_mod_n = r % &p;
        let r2 = (&r_mod_n * &r_mod_n).complete() % &p;

        FiniteField {
            p,
            m,
            r_mask,
            r2,
            r_bits,
            one: FiniteFieldElement(r_mod_n),
            is_prime: true,
        }
    }

    fn get_prime(&self) -> MultiPrecisionInteger {
        self.p.clone()
    }

    fn to_element(
        &self,
        mut a: MultiPrecisionInteger,
    ) -> FiniteFieldElement<MultiPrecisionInteger> {
        a %= &self.p;
        if a < 0 {
            a += &self.p;
        }
        FiniteFieldElement(self.montgomery_reduce(a * &self.r2))
    }

    fn from_element(&self, a: &FiniteFieldElement<MultiPrecisionInteger>) -> MultiPrecisionInteger {
        self.montgomery_reduce(a.0.clone())
    }

    fn to_integer(&self, a: &Self::Element) -> Integer {
        Integer::from(self.from_element(a))
    }
}

impl Set for FiniteField<MultiPrecisionInteger> {
    type Element = FiniteFieldElement<MultiPrecisionInteger>;

    fn size(&self) -> Option<Integer> {
        Some(Integer::from(self.p.clone()))
    }
}

impl RingOps<FiniteFieldElement<MultiPrecisionInteger>> for FiniteField<MultiPrecisionInteger> {
    fn add(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        let mut c = a.0 + b.0;
        if c >= self.p {
            c -= &self.p;
        }
        FiniteFieldElement(c)
    }

    fn sub(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        if a.0 >= b.0 {
            FiniteFieldElement(a.0 - b.0)
        } else {
            let mut c = a.0 + &self.p;
            c -= b.0;
            FiniteFieldElement(c)
        }
    }

    fn mul(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        FiniteFieldElement(self.montgomery_reduce(a.0 * b.0))
    }

    fn add_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.add(a.clone(), b);
    }

    fn sub_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.sub(a.clone(), b);
    }

    fn mul_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.mul(a.clone(), b);
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.add_assign(a, self.mul(b, c));
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.sub_assign(a, self.mul(b, c));
    }

    fn neg(&self, a: Self::Element) -> Self::Element {
        if a.0 == 0 {
            a
        } else {
            FiniteFieldElement((&self.p - &a.0).complete())
        }
    }
}

impl RingOps<&FiniteFieldElement<MultiPrecisionInteger>> for FiniteField<MultiPrecisionInteger> {
    fn add(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        let mut c = (&a.0 + &b.0).complete();
        if c >= self.p {
            c -= &self.p;
        }
        FiniteFieldElement(c)
    }

    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        if a.0 >= b.0 {
            FiniteFieldElement((&a.0 - &b.0).complete())
        } else {
            let mut c = (&a.0 + &self.p).complete();
            c -= &b.0;
            FiniteFieldElement(c)
        }
    }

    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        FiniteFieldElement(self.montgomery_reduce((&a.0 * &b.0).complete()))
    }

    fn add_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.add(&*a, b);
    }

    fn sub_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.sub(&*a, b);
    }

    fn mul_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(&*a, b);
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.add_assign(a, &self.mul(b, c));
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.sub_assign(a, &self.mul(b, c));
    }

    fn neg(&self, a: &Self::Element) -> Self::Element {
        if a.0 == 0 {
            a.clone()
        } else {
            FiniteFieldElement((&self.p - &a.0).complete())
        }
    }
}

impl Ring for FiniteField<MultiPrecisionInteger> {
    fn zero(&self) -> Self::Element {
        FiniteFieldElement(MultiPrecisionInteger::default())
    }

    fn one(&self) -> Self::Element {
        self.one.clone()
    }

    fn nth(&self, n: impl Into<Integer>) -> Self::Element {
        self.to_element(n.into().to_multi_prec())
    }

    fn pow(&self, b: &Self::Element, mut e: u64) -> Self::Element {
        // Fermat reduction only applies to nonzero bases. Keep 0^0 = 1.
        if self.is_zero(b) {
            return if e == 0 { self.one() } else { self.zero() };
        }

        if e == 0 {
            return self.one();
        }

        let mut x = b.clone();
        let mut y = self.one();
        while e != 1 {
            if e % 2 == 1 {
                y = self.mul(&y, &x);
            }

            x = self.mul(&x, &x);
            e /= 2;
        }

        self.mul(&x, &y)
    }

    fn is_zero(&self, a: &Self::Element) -> bool {
        a.0 == 0
    }

    fn is_one(&self, a: &Self::Element) -> bool {
        a == &self.one
    }

    fn one_is_gcd_unit() -> bool {
        true
    }

    fn characteristic(&self) -> Integer {
        Integer::from(self.p.clone())
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        if self.is_zero(a) {
            return None;
        }

        self.from_element(a)
            .invert(&self.p)
            .ok()
            .map(|inv| self.to_element(inv))
    }

    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        self.try_inv(b).map(|r| self.mul(a, &r))
    }

    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        self.write_representative(element, opts, state, f)
    }
}

impl EuclideanDomain for FiniteField<MultiPrecisionInteger> {
    fn rem(&self, _: &Self::Element, _: &Self::Element) -> Self::Element {
        self.zero()
    }

    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        (self.mul(a, &self.inv(b)), self.zero())
    }

    fn gcd(&self, _: &Self::Element, _: &Self::Element) -> Self::Element {
        self.one()
    }
}

impl Field for FiniteField<MultiPrecisionInteger> {
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.mul(a, &self.inv(b))
    }

    fn div_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(&*a, &self.inv(b));
    }

    fn inv(&self, a: &Self::Element) -> Self::Element {
        self.try_inv(a)
            .unwrap_or_else(|| panic!("{} is not invertible mod {}", a, self.p))
    }
}

impl<U: FiniteFieldWorkspace> FiniteField<U>
where
    FiniteField<U>: FiniteFieldCore<U>,
    Integer: ToFiniteField<U>,
{
    /// Test whether the field is a prime field using the Miller-Rabin primality test using `k` random witnesses.
    /// For 64-bit numbers the test is deterministic and uses at most 7 fixed witnesses.
    ///
    /// Based on [Wojciech Izykowski's implementation](https://github.com/wizykowski/miller-rabin).
    pub fn is_prime_field(&self, k: usize) -> bool {
        let n = self.get_prime().to_integer();
        if n < 2 {
            return false;
        }

        if &n % 2 == 0 {
            return n == 2;
        }

        if n > u64::MAX {
            let n_mp = match &n {
                Integer::Double(n) => MultiPrecisionInteger::from(n.get()),
                Integer::Large(n) => n.clone(),
                Integer::Single(_) => unreachable!(),
            };

            if let Some(is_prime) = backend_probably_prime(&n_mp, (k + 24) as u32) {
                return is_prime;
            }

            return Self::is_prime_field_large_integer(&n, k);
        }

        let mut s = 0;
        let mut d: Integer = &n - 1;
        while &d % 2 == 0 {
            d /= 2;
            s += 1;
        }

        let witnesses_1;
        let witnesses_2;
        let witnesses_3;
        let witnesses_4;
        let w = if n < 341531 {
            witnesses_1 = [Integer::Double(DoubleInteger::new(9345883071009581737))];
            witnesses_1.as_slice()
        } else if n < 1050535501 {
            witnesses_2 = [
                Integer::Single(336781006125),
                Integer::Single(9639812373923155),
            ];
            witnesses_2.as_slice()
        } else if n < 350269456337i64 {
            witnesses_3 = [
                Integer::Single(4230279247111683200),
                Integer::Double(DoubleInteger::new(14694767155120705706)),
                Integer::Double(DoubleInteger::new(16641139526367750375)),
            ];
            witnesses_3.as_slice()
        } else {
            // shortest SPRP basis from Jim Sinclair for testing primality of u64
            witnesses_4 = [
                Integer::Single(2),
                Integer::Single(325),
                Integer::Single(9375),
                Integer::Single(28178),
                Integer::Single(450775),
                Integer::Single(9780504),
                Integer::Single(1795265022),
            ];
            witnesses_4.as_slice()
        };

        self.is_prime_field_with_witnesses(&n, d, s, w)
    }

    fn is_prime_field_large_integer(n: &Integer, k: usize) -> bool {
        let mut s = 0;
        let mut d: Integer = n - 1;
        while &d % 2 == 0 {
            d /= 2;
            s += 1;
        }

        let witnesses: Vec<Integer> = super::integer::SMALL_PRIMES
            .iter()
            .take(k.max(24))
            .map(|p| Integer::from(*p))
            .collect();
        let field = FiniteField::<Integer>::new(n.clone());
        field.is_prime_field_with_witnesses(n, d, s, &witnesses)
    }

    fn is_prime_field_with_witnesses(
        &self,
        _n: &Integer,
        d: Integer,
        s: usize,
        w: &[Integer],
    ) -> bool {
        let neg_one = self.neg(&self.one());

        'test: for a in w {
            let mut x = a.to_finite_field(self);

            if self.is_zero(&x) {
                continue;
            }

            // compute x^d using exponentiation by squaring
            let mut y = self.one();
            let mut exponent = d.clone();
            while exponent != 1 {
                if &exponent % 2 == 1 {
                    y = self.mul(&y, &x);
                }

                x = self.mul(&x, &x);
                exponent /= 2;
            }

            self.mul_assign(&mut x, &y);

            if x == self.one() || x == neg_one {
                continue;
            }

            for _ in 0..s {
                x = self.mul(&x, &x);

                if self.is_one(&x) {
                    return false;
                }
                if x == neg_one {
                    continue 'test;
                }
            }

            return false;
        }

        true
    }
    /// Perform Pollard's rho algorithm with Brent's cycle detection that finds
    /// a factor of the modulus `p`, where `p` must be non-prime.
    /// Calling this method on a prime field will result in an infinite loop.
    pub fn pollard_brent_rho(&self) -> Integer {
        self.pollard_brent_rho_impl(None).unwrap()
    }

    /// Try Pollard's rho algorithm with Brent's cycle detection for at most
    /// `max_iterations` polynomial evaluations.
    ///
    /// Returns `None` if no factor is found within the work limit. In
    /// particular, a prime modulus exhausts the limit and returns `None`.
    pub fn try_pollard_brent_rho(&self, max_iterations: u64) -> Option<Integer> {
        self.pollard_brent_rho_impl(Some(max_iterations))
    }

    fn pollard_brent_rho_impl(&self, max_iterations: Option<u64>) -> Option<Integer> {
        const M: u64 = 1000;

        let mut rng = rand::rng();
        let mut backend_rng = BackendRandState::new(rng.random::<u128>());
        let mut iterations = 0;

        let mut c = Integer::new(3);
        let n = self.get_prime().to_integer();
        let n_mp = match &n {
            Integer::Single(_) => None,
            Integer::Double(n) => Some(MultiPrecisionInteger::from(n.get())),
            Integer::Large(n) => Some(n.clone()),
        };

        'restart: loop {
            let cf = c.to_finite_field(&self);
            let mut y = if let Some(n_mp) = &n_mp {
                Integer::from(backend_rng.below(n_mp)).to_finite_field(self)
            } else {
                Integer::from(rng.random_range(0..n.to_u64().unwrap())).to_finite_field(self)
            };

            let mut x = y.clone();
            let mut ys = y.clone();
            let mut r = 1;
            let mut g = Integer::one();

            macro_rules! iterate {
                ($value:expr) => {{
                    if max_iterations.is_some_and(|limit| iterations >= limit) {
                        return None;
                    }
                    iterations += 1;
                    self.add(&self.mul(&$value, &$value), &cf)
                }};
            }

            while g == 1 {
                x = y.clone();

                for _ in 0..r {
                    y = iterate!(y);
                }

                let mut k = 0;
                while k < r && g == 1 {
                    ys = y.clone();
                    let mut q = self.one();
                    for _ in 0..M.min(r - k) {
                        y = iterate!(y);
                        self.mul_assign(&mut q, &self.sub(&x, &y));
                    }

                    g = self.to_integer(&q).gcd(&n);
                    k += M;
                }

                r *= 2;
            }

            if g == n {
                loop {
                    ys = iterate!(ys);
                    g = self.to_integer(&self.sub(&x, &ys)).gcd(&n);
                    if g > 1 {
                        if g == n {
                            // two sequences are repeating at the same time, increase constant
                            c += 1;
                            continue 'restart;
                        }
                        return Some(g);
                    }
                }
            }

            if g != n {
                return Some(g);
            }
        }
    }
}

/// An iterator over consecutive 64-bit primes.
#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq)]
pub struct PrimeIteratorU64 {
    current_number: u64,
}

impl PrimeIteratorU64 {
    /// Create a new prime iterator that is larger than `start`.
    pub fn new(start: u64) -> PrimeIteratorU64 {
        PrimeIteratorU64 {
            current_number: start.max(1),
        }
    }
}

impl Iterator for PrimeIteratorU64 {
    type Item = u64;

    /// Yield the next prime or `None` if `u64::MAX` has been reached.
    fn next(&mut self) -> Option<u64> {
        while self.current_number < u64::MAX {
            self.current_number += 1;

            if Integer::from(self.current_number).is_prime(0) {
                return Some(self.current_number);
            }
        }

        None
    }
}

/// An iterator over primes.
#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub struct PrimeIterator {
    current_number: Integer,
}

impl PrimeIterator {
    /// Create a new prime iterator that is larger than `start`.
    pub fn new(start: Integer) -> PrimeIterator {
        PrimeIterator {
            current_number: start.max(Integer::one()),
        }
    }
}

impl Iterator for PrimeIterator {
    type Item = Integer;

    /// Yield the next prime or `None` if `u64::MAX` has been reached.
    fn next(&mut self) -> Option<Integer> {
        loop {
            self.current_number += 1;

            if self.current_number.is_prime(24) {
                return Some(self.current_number.clone());
            }
        }
    }
}

/// An iterator that generates smooth primes based on a list of small primes `primes`.
/// A prime `p` is smooth if `p-1`'s prime factors are all in `primes`.
///
/// The output of the iterator is not sequential.
///
/// # Example
/// ```rust
/// # use numerica::domains::finite_field::{SmoothPrimeIterator};
/// let mut iter = SmoothPrimeIterator::new(vec![2, 3]);
///
/// while let Some((p, pows)) = iter.next() {
///     if p > 2 << 60 {
///         assert_eq!(p, 16210220612075905069);
///         assert_eq!(pows, [2, 39]);
///         break;
///     }
/// }
/// ```
pub struct SmoothPrimeIterator {
    primes: Vec<u64>,
    pows: Vec<u64>,
    accum: Vec<u64>,
    first: bool,
    done: bool,
}

impl SmoothPrimeIterator {
    /// Create a new smooth prime iterator with the given small primes.
    pub fn new(primes: Vec<u64>) -> Self {
        let len = primes.len();
        Self {
            primes,
            pows: vec![0; len],
            accum: vec![0; len],
            first: true,
            done: false,
        }
    }

    pub fn get_prime_list(&self) -> &[u64] {
        &self.primes
    }

    /// Returns the next (non-sequential) smooth prime and the powers of the small primes used to generate it.
    pub fn next(&mut self) -> Option<(u64, &[u64])> {
        if self.done {
            return None;
        }

        let mut skip_first = !self.first;
        self.next_impl(0, &mut skip_first, 0)
            .map(|p| (p, self.pows.as_slice()))
    }

    /// Returns the next (non-sequential) smooth prime and the powers of the small primes used to generate it.
    pub fn next_above(&mut self, lower_bound: u64) -> Option<(u64, &[u64])> {
        if self.done {
            return None;
        }

        let mut skip_first = !self.first;
        self.next_impl(0, &mut skip_first, lower_bound)
            .map(|p| (p, self.pows.as_slice()))
    }

    fn next_impl(&mut self, pos: usize, skip_first: &mut bool, lower_bound: u64) -> Option<u64> {
        if pos == self.primes.len() {
            let n = *self.accum.last().unwrap();
            if n >= lower_bound && n < u64::MAX - 1 && Integer::from(n + 1).is_prime(0) {
                if !*skip_first {
                    self.first = false;
                    return Some(n + 1);
                } else {
                    *skip_first = false;
                    return None;
                }
            }

            return None;
        }

        if self.pows[pos] == 0 {
            if pos > 0 {
                self.accum[pos] = self.accum[pos - 1];
            } else {
                self.accum[0] = 1;
            }
        }

        if let Some(p) = self.next_impl(pos + 1, skip_first, lower_bound) {
            return Some(p);
        }

        for _ in self.pows[pos]..64 {
            let (r, overflow) = self.accum[pos].overflowing_mul(self.primes[pos]);
            if overflow {
                break;
            }

            self.pows[pos] += 1;
            self.accum[pos] = r;
            if let Some(p) = self.next_impl(pos + 1, skip_first, lower_bound) {
                return Some(p);
            }
        }

        if pos > 0 {
            self.pows[pos] = 0; // reset
        } else {
            self.done = true;
        }

        None
    }
}

/// An iterator over the primitive roots of a finite field with odd (potentially composite) modulus `n`.
pub struct PrimitiveRootIterator {
    f: Zp64,
    totient: u64,
    totient_factors: Vec<u64>,
    current: u64,
}

impl PrimitiveRootIterator {
    pub fn new(n: u64) -> Self {
        let totient = Integer::from(n).totient();

        let factors = totient
            .factor()
            .into_iter()
            .map(|(f, _)| f.to_u64().unwrap())
            .collect();

        Self::new_with_totient_factors(n, totient.to_u64().unwrap(), factors)
    }

    pub fn new_with_totient_factors(n: u64, totient: u64, totient_factors: Vec<u64>) -> Self {
        let field = Zp64::new(n);
        PrimitiveRootIterator {
            totient,
            totient_factors,
            f: field,
            current: 2,
        }
    }
}

impl Iterator for PrimitiveRootIterator {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        'next: for c in self.current..self.f.get_prime() {
            for &f in &self.totient_factors {
                let r = self.f.pow(&self.f.to_element(c), self.totient / f);
                if self.f.is_one(&r) || self.f.is_zero(&r) {
                    self.current = c + 1;
                    continue 'next;
                }
            }

            self.current = c + 1;
            return Some(c);
        }

        None
    }
}

/// Small primes used for the smooth prime iterator.
pub const SMOOTH_PRIME_BASE: [u64; 4] = [2, 3, 5, 7];
/// A list of smooth primes with their primitive roots and powers of the [SMOOTH_PRIME_BASE].
pub const SMOOTH_PRIMES: [(u64, u8, [u8; 4]); 323] = [
    (577, 5, [6, 2, 0, 0]),
    (641, 3, [7, 0, 1, 0]),
    (769, 11, [8, 1, 0, 0]),
    (1153, 5, [7, 2, 0, 0]),
    (1297, 10, [4, 4, 0, 0]),
    (1373, 2, [2, 0, 0, 3]),
    (1459, 3, [1, 6, 0, 0]),
    (1601, 3, [6, 0, 2, 0]),
    (2593, 7, [5, 4, 0, 0]),
    (2917, 5, [2, 6, 0, 0]),
    (3137, 3, [6, 0, 0, 2]),
    (3457, 7, [7, 3, 0, 0]),
    (3889, 11, [4, 5, 0, 0]),
    (4001, 3, [5, 0, 3, 0]),
    (10369, 13, [7, 4, 0, 0]),
    (12289, 11, [12, 1, 0, 0]),
    (16001, 3, [7, 0, 3, 0]),
    (17497, 5, [3, 7, 0, 0]),
    (18433, 5, [11, 2, 0, 0]),
    (25601, 3, [10, 0, 2, 0]),
    (39367, 3, [1, 9, 0, 0]),
    (40961, 3, [13, 0, 1, 0]),
    (50177, 3, [10, 0, 0, 2]),
    (52489, 7, [3, 8, 0, 0]),
    (62501, 2, [2, 0, 6, 0]),
    (65537, 3, [16, 0, 0, 0]),
    (114689, 3, [14, 0, 0, 1]),
    (139969, 13, [6, 7, 0, 0]),
    (147457, 10, [14, 2, 0, 0]),
    (160001, 3, [8, 0, 4, 0]),
    (163841, 3, [15, 0, 1, 0]),
    (209953, 10, [5, 8, 0, 0]),
    (268913, 3, [4, 0, 0, 5]),
    (331777, 5, [12, 4, 0, 0]),
    (470597, 2, [2, 0, 0, 6]),
    (472393, 5, [3, 10, 0, 0]),
    (614657, 3, [8, 0, 0, 4]),
    (629857, 5, [5, 9, 0, 0]),
    (746497, 5, [10, 6, 0, 0]),
    (786433, 10, [18, 1, 0, 0]),
    (839809, 7, [7, 8, 0, 0]),
    (995329, 7, [12, 5, 0, 0]),
    (1075649, 6, [6, 0, 0, 5]),
    (1179649, 19, [17, 2, 0, 0]),
    (1492993, 7, [11, 6, 0, 0]),
    (1769473, 5, [16, 3, 0, 0]),
    (1990657, 5, [13, 5, 0, 0]),
    (2654209, 11, [15, 4, 0, 0]),
    (3294173, 3, [2, 0, 0, 7]),
    (5038849, 29, [8, 9, 0, 0]),
    (5308417, 5, [16, 4, 0, 0]),
    (7340033, 3, [20, 0, 0, 1]),
    (8503057, 5, [4, 12, 0, 0]),
    (9834497, 3, [12, 0, 0, 4]),
    (11337409, 7, [6, 11, 0, 0]),
    (14155777, 7, [19, 3, 0, 0]),
    (16384001, 3, [17, 0, 3, 0]),
    (19131877, 5, [2, 14, 0, 0]),
    (26214401, 3, [20, 0, 2, 0]),
    (28311553, 5, [20, 3, 0, 0]),
    (40960001, 3, [16, 0, 4, 0]),
    (57395629, 10, [2, 15, 0, 0]),
    (62500001, 6, [5, 0, 9, 0]),
    (63700993, 5, [18, 5, 0, 0]),
    (71663617, 5, [15, 7, 0, 0]),
    (86093443, 2, [1, 16, 0, 0]),
    (102036673, 5, [6, 13, 0, 0]),
    (104857601, 3, [22, 0, 2, 0]),
    (113246209, 7, [22, 3, 0, 0]),
    (120932353, 5, [11, 10, 0, 0]),
    (167772161, 3, [25, 0, 1, 0]),
    (169869313, 5, [21, 4, 0, 0]),
    (210827009, 3, [8, 0, 0, 7]),
    (256000001, 3, [14, 0, 6, 0]),
    (258280327, 5, [1, 17, 0, 0]),
    (275365889, 3, [14, 0, 0, 5]),
    (359661569, 3, [20, 0, 0, 3]),
    (409600001, 7, [17, 0, 5, 0]),
    (469762049, 3, [26, 0, 0, 1]),
    (483729409, 23, [13, 10, 0, 0]),
    (655360001, 3, [20, 0, 4, 0]),
    (725594113, 5, [12, 11, 0, 0]),
    (1088391169, 11, [11, 12, 0, 0]),
    (1129900997, 2, [2, 0, 0, 10]),
    (1438646273, 3, [22, 0, 0, 3]),
    (1811939329, 13, [26, 3, 0, 0]),
    (1927561217, 3, [14, 0, 0, 6]),
    (2441406251, 2, [1, 0, 13, 0]),
    (2500000001, 3, [8, 0, 10, 0]),
    (2717908993, 5, [25, 4, 0, 0]),
    (3221225473, 5, [30, 1, 0, 0]),
    (3439853569, 7, [19, 8, 0, 0]),
    (4076863489, 7, [24, 5, 0, 0]),
    (4194304001, 3, [25, 0, 3, 0]),
    (6879707137, 5, [20, 8, 0, 0]),
    (7909306973, 2, [2, 0, 0, 11]),
    (10485760001, 3, [24, 0, 4, 0]),
    (10871635969, 7, [27, 4, 0, 0]),
    (11609505793, 5, [16, 11, 0, 0]),
    (16384000001, 3, [20, 0, 6, 0]),
    (18345885697, 10, [23, 7, 0, 0]),
    (29386561537, 5, [11, 15, 0, 0]),
    (52613349377, 3, [30, 0, 0, 2]),
    (69657034753, 5, [17, 12, 0, 0]),
    (77309411329, 7, [33, 2, 0, 0]),
    (97656250001, 3, [4, 0, 14, 0]),
    (123834728449, 7, [21, 10, 0, 0]),
    (126548911553, 5, [6, 0, 0, 11]),
    (206158430209, 22, [36, 1, 0, 0]),
    (215886856193, 3, [18, 0, 0, 7]),
    (251048476873, 7, [3, 22, 0, 0]),
    (347892350977, 10, [32, 4, 0, 0]),
    (390625000001, 3, [6, 0, 14, 0]),
    (409600000001, 7, [20, 0, 8, 0]),
    (863547424769, 3, [20, 0, 0, 7]),
    (880602513409, 7, [27, 8, 0, 0]),
    (1253826625537, 5, [18, 14, 0, 0]),
    (1410554953729, 14, [15, 16, 0, 0]),
    (1677721600001, 3, [29, 0, 5, 0]),
    (1761205026817, 5, [28, 8, 0, 0]),
    (2024782584833, 3, [10, 0, 0, 11]),
    (2348273369089, 11, [30, 7, 0, 0]),
    (2380311484417, 5, [11, 19, 0, 0]),
    (2684354560001, 3, [32, 0, 4, 0]),
    (2748779069441, 3, [39, 0, 1, 0]),
    (2783138807809, 11, [35, 4, 0, 0]),
    (4294967296001, 3, [35, 0, 3, 0]),
    (4511594708993, 5, [28, 0, 0, 5]),
    (4518872583697, 5, [4, 24, 0, 0]),
    (4628074479617, 3, [14, 0, 0, 10]),
    (5566277615617, 5, [36, 4, 0, 0]),
    (6044831973377, 3, [20, 0, 0, 8]),
    (6347497291777, 5, [14, 18, 0, 0]),
    (6597069766657, 5, [41, 1, 0, 0]),
    (13816758796289, 3, [24, 0, 0, 7]),
    (14281868906497, 5, [12, 20, 0, 0]),
    (15258789062501, 2, [2, 0, 18, 0]),
    (17832200896513, 19, [25, 12, 0, 0]),
    (22568879259649, 11, [19, 16, 0, 0]),
    (25048249270273, 5, [35, 6, 0, 0]),
    (29686813949953, 5, [40, 3, 0, 0]),
    (33853318889473, 5, [18, 17, 0, 0]),
    (39582418599937, 5, [42, 2, 0, 0]),
    (40000000000001, 3, [15, 0, 13, 0]),
    (42949672960001, 6, [36, 0, 4, 0]),
    (44530220924929, 7, [39, 4, 0, 0]),
    (56358560858113, 7, [33, 8, 0, 0]),
    (62500000000001, 13, [11, 0, 15, 0]),
    (72185515343873, 3, [32, 0, 0, 5]),
    (79164837199873, 5, [43, 2, 0, 0]),
    (84537841287169, 11, [32, 9, 0, 0]),
    (85691213438977, 53, [13, 21, 0, 0]),
    (90275517038593, 10, [21, 16, 0, 0]),
    (99214346656769, 3, [10, 0, 0, 13]),
    (104857600000001, 3, [28, 0, 8, 0]),
    (126806761930753, 10, [31, 10, 0, 0]),
    (142657607172097, 5, [28, 12, 0, 0]),
    (150289495621633, 5, [36, 7, 0, 0]),
    (167772160000001, 3, [31, 0, 7, 0]),
    (215504279044097, 3, [42, 0, 0, 2]),
    (256000000000001, 7, [20, 0, 12, 0]),
    (270826551115777, 5, [21, 17, 0, 0]),
    (288742061375489, 6, [34, 0, 0, 5]),
    (409600000000001, 3, [23, 0, 11, 0]),
    (411782264189299, 3, [1, 30, 0, 0]),
    (457019805007873, 10, [17, 20, 0, 0]),
    (474989023199233, 5, [44, 3, 0, 0]),
    (578415690713089, 7, [11, 24, 0, 0]),
    (655360000000001, 3, [26, 0, 10, 0]),
    (930522055948829, 2, [2, 0, 0, 17]),
    (1141260857376769, 41, [31, 12, 0, 0]),
    (1711891286065153, 5, [30, 13, 0, 0]),
    (1717986918400001, 3, [39, 0, 5, 0]),
    (1899956092796929, 7, [46, 3, 0, 0]),
    (1952152956156673, 5, [8, 27, 0, 0]),
    (2621440000000001, 3, [28, 0, 10, 0]),
    (3084883683803137, 7, [15, 23, 0, 0]),
    (3249918613389313, 5, [23, 18, 0, 0]),
    (3799912185593857, 5, [47, 3, 0, 0]),
    (3851755393646593, 5, [28, 15, 0, 0]),
    (4113178245070849, 13, [17, 22, 0, 0]),
    (4194304000000001, 3, [31, 0, 9, 0]),
    (4294967296000001, 3, [38, 0, 6, 0]),
    (6349718186033153, 3, [16, 0, 0, 13]),
    (7312316880125953, 5, [21, 20, 0, 0]),
    (7808611824626689, 7, [10, 27, 0, 0]),
    (7881299347898369, 6, [50, 0, 0, 1]),
    (12173449145352193, 5, [36, 11, 0, 0]),
    (15258789062500001, 3, [5, 0, 21, 0]),
    (19499511680335873, 5, [24, 19, 0, 0]),
    (22799473113563137, 5, [48, 4, 0, 0]),
    (24136479252938753, 3, [46, 0, 0, 3]),
    (25398872744132609, 3, [18, 0, 0, 13]),
    (30399297484750849, 11, [50, 3, 0, 0]),
    (31525197391593473, 3, [52, 0, 0, 1]),
    (34665798542819329, 11, [28, 17, 0, 0]),
    (38146972656250001, 3, [4, 0, 22, 0]),
    (39531097362172609, 11, [6, 31, 0, 0]),
    (40960000000000001, 3, [25, 0, 13, 0]),
    (51298814505517057, 7, [46, 6, 0, 0]),
    (57711166318706689, 7, [43, 8, 0, 0]),
    (58498535041007617, 7, [24, 20, 0, 0]),
    (59296646043258913, 5, [5, 32, 0, 0]),
    (59553411580724993, 3, [8, 0, 0, 17]),
    (61628086298345473, 5, [32, 15, 0, 0]),
    (73040694872113153, 5, [37, 12, 0, 0]),
    (92442129447518209, 11, [31, 16, 0, 0]),
    (97387593162817537, 5, [39, 11, 0, 0]),
    (112589990684262401, 3, [52, 0, 2, 0]),
    (115422332637413377, 10, [44, 8, 0, 0]),
    (136796838681378817, 5, [49, 5, 0, 0]),
    (167772160000000001, 3, [34, 0, 10, 0]),
    (180143985094819841, 6, [55, 0, 1, 0]),
    (182382322965970289, 3, [4, 0, 0, 19]),
    (281110025686560769, 7, [12, 29, 0, 0]),
    (390625000000000001, 3, [12, 0, 20, 0]),
    (409600000000000001, 3, [26, 0, 14, 0]),
    (666334875701477377, 7, [18, 26, 0, 0]),
    (687194767360000001, 3, [43, 0, 7, 0]),
    (882705526964617217, 5, [54, 0, 0, 2]),
    (1048576000000000001, 3, [32, 0, 12, 0]),
    (1276676260761792017, 3, [4, 0, 0, 20]),
    (1314732507698036737, 11, [38, 14, 0, 0]),
    (1332669751402954753, 7, [19, 26, 0, 0]),
    (1667495524260299777, 5, [10, 0, 0, 18]),
    (1945555039024054273, 5, [56, 3, 0, 0]),
    (2401514164751985937, 5, [4, 36, 0, 0]),
    (2844673747342852097, 3, [22, 0, 0, 14]),
    (3906250000000000001, 3, [13, 0, 21, 0]),
    (4803028329503971873, 5, [5, 36, 0, 0]),
    (6566248256706183169, 7, [53, 6, 0, 0]),
    (9404839736113102849, 11, [23, 4, 0, 12]),
    (9428312208179200001, 12, [43, 0, 5, 3]),
    (9437184000000000001, 22, [32, 2, 12, 0]),
    (9440732714731831297, 5, [24, 14, 0, 6]),
    (9655952453613281251, 2, [1, 4, 24, 0]),
    (9674195232406634497, 5, [21, 23, 0, 2]),
    (9720000000000000001, 19, [18, 5, 16, 0]),
    (9806581127812500001, 7, [5, 22, 10, 0]),
    (9897465023658196993, 5, [42, 8, 0, 3]),
    (10030613004288000001, 7, [27, 14, 6, 0]),
    (10155995666841600001, 11, [23, 18, 5, 0]),
    (10644187350545989633, 5, [46, 2, 0, 5]),
    (10672683797745543169, 13, [11, 17, 0, 9]),
    (10673396287786604161, 7, [7, 34, 1, 0]),
    (10696160921593577473, 10, [36, 3, 0, 8]),
    (10728836059570312501, 2, [2, 2, 25, 0]),
    (10765727022134826757, 14, [2, 28, 0, 6]),
    (10808639105689190401, 7, [57, 1, 2, 0]),
    (10851569165584000001, 3, [10, 0, 6, 14]),
    (10883911680000000001, 7, [21, 12, 10, 0]),
    (10937500000000000001, 3, [14, 0, 20, 1]),
    (10972313025465286657, 5, [22, 3, 0, 13]),
    (11007531417600000001, 14, [32, 8, 8, 0]),
    (11255594788757023489, 13, [8, 3, 0, 18]),
    (11298551057489880577, 5, [9, 13, 0, 12]),
    (11438396227480500001, 19, [5, 28, 6, 0]),
    (11465712868037492737, 10, [26, 20, 0, 2]),
    (11542233263741337601, 14, [46, 8, 2, 0]),
    (11568313814261760001, 7, [16, 24, 4, 0]),
    (11570186199040000001, 3, [19, 0, 7, 10]),
    (11664000000000000001, 7, [19, 6, 15, 0]),
    (11682510375976562501, 2, [2, 0, 24, 2]),
    (11704581886121607169, 17, [22, 19, 0, 4]),
    (11864270595822053977, 5, [3, 31, 0, 4]),
    (11914996070292187501, 7, [2, 27, 8, 0]),
    (11961120409626632833, 5, [7, 9, 0, 15]),
    (12050326889856000001, 31, [13, 23, 6, 0]),
    (12093235200000000001, 13, [22, 10, 11, 0]),
    (12150979463747690497, 11, [13, 7, 0, 14]),
    (12224183910392659969, 34, [39, 3, 0, 7]),
    (12610078956637388801, 3, [56, 0, 2, 1]),
    (12649106723253977089, 19, [16, 14, 0, 9]),
    (12666373951979520001, 14, [51, 2, 4, 0]),
    (12839184645488640001, 11, [32, 14, 4, 0]),
    (12914016300000000001, 7, [11, 17, 11, 0]),
    (12926347140213144163, 11, [1, 4, 0, 20]),
    (12961910018419826689, 17, [13, 23, 0, 5]),
    (13060694016000000001, 17, [22, 13, 9, 0]),
    (13084411621093750001, 3, [4, 0, 22, 3]),
    (13136816711425781251, 2, [1, 16, 16, 0]),
    (13238884522546875001, 14, [3, 25, 9, 0]),
    (13293172227840400001, 3, [7, 0, 5, 16]),
    (13326697514029547521, 17, [20, 26, 1, 0]),
    (13374150672384000001, 11, [29, 13, 6, 0]),
    (13612208361308569601, 6, [14, 0, 2, 16]),
    (14007897484541025409, 17, [7, 18, 0, 10]),
    (14187762048339843751, 7, [1, 19, 14, 0]),
    (14238281250000000001, 11, [10, 6, 19, 0]),
    (14245362154520607853, 11, [2, 7, 0, 18]),
    (14305114746093750001, 7, [4, 1, 25, 0]),
    (14331184359791394817, 10, [28, 3, 0, 11]),
    (14401160845923188737, 5, [18, 4, 0, 14]),
    (14456121969433116673, 10, [19, 14, 0, 8]),
    (14487921671576485889, 3, [44, 0, 0, 7]),
    (14676708556800000001, 13, [34, 7, 8, 0]),
    (14831542968750000001, 7, [7, 5, 21, 0]),
    (15000000000000000001, 17, [18, 1, 19, 0]),
    (15045919506432000001, 23, [26, 15, 6, 0]),
    (15064734743319840769, 13, [11, 12, 0, 12]),
    (15564440312192434177, 5, [59, 3, 0, 0]),
    (15690529804500000001, 7, [8, 22, 9, 0]),
    (15742161438447403009, 11, [15, 29, 0, 1]),
    (15853825200249372673, 5, [30, 16, 0, 3]),
    (15925248000000000001, 11, [28, 5, 12, 0]),
    (15966281025818984449, 23, [45, 3, 0, 5]),
    (16000000000000000001, 3, [22, 0, 18, 0]),
    (16210220612075905069, 10, [2, 39, 0, 0]),
    (16342547065297862977, 5, [6, 17, 0, 11]),
    (16529940864000000001, 23, [16, 17, 9, 0]),
    (16584334684125659137, 5, [23, 24, 0, 1]),
    (16601952574270844929, 13, [12, 15, 0, 10]),
    (16815125390625000001, 11, [6, 16, 14, 0]),
    (16945772188860000001, 7, [8, 25, 7, 0]),
    (17006112000000000001, 7, [17, 12, 12, 0]),
    (17085937500000000001, 7, [11, 7, 18, 0]),
    (17133181593402212353, 10, [24, 11, 0, 8]),
    (17556872829182410753, 5, [21, 20, 0, 4]),
    (17623416832000000001, 11, [29, 0, 9, 5]),
    (17631936921600000001, 11, [20, 16, 8, 0]),
    (17642599747293652993, 5, [11, 21, 0, 7]),
    (18078415936000000001, 3, [15, 0, 9, 10]),
    (18336275865588989953, 5, [38, 4, 0, 7]),
];

#[cfg(test)]
mod test {
    use std::str::FromStr;

    use rand::{SeedableRng, rngs::StdRng};

    use super::{FiniteFieldCore, FiniteFieldElement, Zp};
    use crate::domains::{
        Field, Ring, RingOps, SampleableRing, UniformlySampleableRing,
        finite_field::{
            FiniteField, PrimitiveRootIterator, Z2, Zp64, Zp64DiscreteLogContext,
            ZpDiscreteLogContext,
        },
        integer::{Integer, MultiPrecisionInteger},
    };
    use crate::kernels::{
        DensePolynomialMulRequest, GeometricSequenceStepRequest, PolynomialKernels,
    };

    #[test]
    fn word_sized_integers_convert_without_a_prior_reduction() {
        // `nth` and `to_finite_field` pass any nonnegative word to `to_element`.
        use super::ToFiniteField;
        let mut values: Vec<u64> = vec![0, 1, 2, 3, 4, 5, 6, 16, 17, 18, 1 << 31, (1 << 32) - 1];
        values.extend([1 << 32, (1 << 63) - 1, 1 << 63, u64::MAX - 1, u64::MAX]);
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..200 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            values.push(x);
        }
        for p in [3u64, 5, 17, 1_000_000_007, 4294967311, 9223372036854775783, 18446744073709551557]
        {
            let field = Zp64::new(p);
            for &v in &values {
                let expected = Integer::from(v % p);
                assert_eq!(field.to_integer(&field.to_element(v)), expected, "p={p} v={v}");
                if let Ok(s) = i64::try_from(v) {
                    assert_eq!(field.to_integer(&field.nth(s)), expected);
                    let r = Integer::from(-s).to_finite_field(&field);
                    assert_eq!(field.to_integer(&r), Integer::from((p - v % p) % p));
                }
            }
        }
        for p in [3u32, 5, 17, 65521, 2147483647, 4294967291] {
            let field = Zp::new(p);
            for &v in &values {
                let v = v as u32;
                let expected = Integer::from(v % p);
                assert_eq!(field.to_integer(&field.to_element(v)), expected, "p={p} v={v}");
                assert_eq!(field.to_integer(&field.nth(v)), expected);
                let r = Integer::from(-i64::from(v)).to_finite_field(&field);
                assert_eq!(field.to_integer(&r), Integer::from((p - v % p) % p));
            }
        }
    }

    #[test]
    fn sampling_policy_uses_canonical_field_representatives() {
        let field = Zp::new(3);
        let mut rng = StdRng::seed_from_u64(1);
        let mut seen = [false; 3];

        for _ in 0..1000 {
            let sample = field.sample(&mut rng, &(1..=49_999).into());
            let value = field.to_integer(&sample).to_i64().unwrap() as usize;
            assert_ne!(value, 0);
            seen[value] = true;
        }

        assert_eq!(seen, [false, true, true]);
    }

    #[test]
    fn sampling_policy_default_covers_the_whole_field() {
        let field = Zp::new(3);
        let mut rng = StdRng::seed_from_u64(2);
        let mut seen = [false; 3];
        for _ in 0..100 {
            let value = field.from_element(&field.sample(&mut rng, &Default::default()));
            seen[value as usize] = true;
        }
        assert_eq!(seen, [true; 3]);
    }

    #[test]
    fn sampling_nonzero_covers_all_nonzero_representatives() {
        let field = Zp::new(3);
        let mut rng = StdRng::seed_from_u64(3);
        let mut seen = [false; 3];
        for _ in 0..100 {
            let value = field.from_element(&field.sample_uniform_nonzero(&mut rng));
            assert_ne!(value, 0);
            seen[value as usize] = true;
            assert!(Z2.is_one(&Z2.sample_uniform_nonzero(&mut rng)));
        }
        assert_eq!(seen, [false, true, true]);
    }

    #[test]
    fn sampling_policy_half_open_ranges_exclude_the_upper_bound() {
        let field = Zp::new(17);
        let mut rng = StdRng::seed_from_u64(8);
        let policy = (3..7).into();
        let mut seen = [false; 4];
        for _ in 0..100 {
            let value = field.from_element(&field.sample(&mut rng, &policy));
            assert!((3..7).contains(&value));
            seen[(value - 3) as usize] = true;
        }
        assert_eq!(seen, [true; 4]);
        assert!(field.is_zero(&field.sample(&mut rng, &(i64::MIN..1).into())));
        assert_eq!(
            field.from_element(&field.sample(&mut rng, &(16..u64::MAX).into())),
            16
        );
    }

    #[test]
    #[should_panic(expected = "sampling policy has no field representatives")]
    fn sampling_policy_rejects_empty_half_open_ranges() {
        Zp::new(3).sample(&mut StdRng::seed_from_u64(9), &(0u64..0).into());
    }

    #[test]
    #[should_panic(expected = "sampling policy has no field representatives")]
    fn sampling_policy_half_open_minimum_bound_does_not_overflow() {
        Zp::new(3).sample(&mut StdRng::seed_from_u64(10), &(i64::MIN..i64::MIN).into());
    }

    #[test]
    fn sampling_policy_supports_full_u64_representatives() {
        let prime = 18_446_744_073_709_551_557;
        let field = Zp64::new(prime);
        let mut rng = StdRng::seed_from_u64(4);
        for nonzero in [false, true] {
            let mut seen_above_i64 = false;
            for _ in 0..100 {
                let sample = if nonzero {
                    field.sample_uniform_nonzero(&mut rng)
                } else {
                    field.sample_uniform(&mut rng)
                };
                let value = field.from_element(&sample);
                assert!(value < prime);
                if nonzero {
                    assert_ne!(value, 0);
                }
                seen_above_i64 |= value > i64::MAX as u64;
            }
            assert!(seen_above_i64);
        }
        for policy in [(prime - 1..=u64::MAX).into(), (prime - 1..prime).into()] {
            assert_eq!(
                field.from_element(&field.sample(&mut rng, &policy)),
                prime - 1
            );
        }
    }

    #[test]
    fn sampling_policy_supports_arbitrary_precision_representatives() {
        let prime = Integer::from(MultiPrecisionInteger::from(1) << 521u32) - Integer::one();
        let field = FiniteField::<Integer>::new(prime.clone());
        let mut rng = StdRng::seed_from_u64(5);
        for nonzero in [false, true] {
            let mut seen_above_u64 = false;
            for _ in 0..100 {
                let sample = if nonzero {
                    field.sample_uniform_nonzero(&mut rng)
                } else {
                    field.sample_uniform(&mut rng)
                };
                let value = field.from_element(&sample);
                assert!(value >= Integer::zero() && value < prime);
                if nonzero {
                    assert!(!value.is_zero());
                }
                seen_above_u64 |= value > Integer::from(u64::MAX);
            }
            assert!(seen_above_u64);
        }
        let last = &prime - Integer::one();
        for policy in [
            (last.clone()..=prime.clone()).into(),
            (last.clone()..prime).into(),
        ] {
            assert_eq!(field.from_element(&field.sample(&mut rng, &policy)), last);
        }
    }

    #[test]
    fn sampling_policy_clips_negative_bounds() {
        let field = Zp::new(3);
        let mut rng = StdRng::seed_from_u64(6);
        assert!(field.is_zero(&field.sample(&mut rng, &(-10..=0).into())));
    }

    #[test]
    #[should_panic(expected = "sampling policy has no field representatives")]
    fn sampling_policy_rejects_empty_intersections() {
        Zp::new(3).sample(&mut StdRng::seed_from_u64(7), &(3..=10).into());
    }

    #[test]
    fn zp_batched_add_products_matches_scalar_at_bounds() {
        for prime in [3, 17, 65_000_011, 2_147_483_659, 4_294_967_291] {
            let field = Zp::new(prime);
            for length in [0, 1, 2, 3, 4, 5, 31, 257] {
                for pattern in 0..3 {
                    let products: Vec<_> = (0..length)
                        .map(|i| {
                            let (left, right) = match pattern {
                                0 => (prime - 1, prime - 1),
                                1 => (i as u32 % prime, (prime - 1) - i as u32 % prime),
                                _ => (0, prime - 1),
                            };
                            (FiniteFieldElement(left), FiniteFieldElement(right))
                        })
                        .collect();
                    for initial in [0, 1, prime - 1] {
                        let initial = FiniteFieldElement(initial);
                        let mut expected = initial;
                        for (left, right) in &products {
                            field.add_mul_assign(&mut expected, left, right);
                        }
                        let mut actual = initial;
                        field.add_mul_assign_many(
                            &mut actual,
                            products.iter().map(|(left, right)| (left, right)),
                        );
                        assert_eq!(actual, expected, "prime {prime}, length {length}");

                        let mut actual = initial;
                        let mut iterator = products.iter().map(|(left, right)| (left, right));
                        field.add_mul_assign_many(
                            &mut actual,
                            std::iter::from_fn(|| iterator.next()),
                        );
                        assert_eq!(actual, expected);

                        let mut actual = initial;
                        field.add_mul_assign_many(
                            &mut actual,
                            products.iter().filter(|_| false).map(|(a, b)| (a, b)),
                        );
                        assert_eq!(actual, initial);
                    }
                }
            }
        }
    }

    #[test]
    fn zp_montgomery_product_sum_matches_reduced_reference_at_bounds() {
        for prime in [3, 17, 65_000_011, 4_294_967_291] {
            let field = Zp::new(prime);
            let limit = u64::from(prime) << u32::BITS;
            let accumulators = [
                0,
                1,
                u64::from(prime - 1),
                u64::from(u32::MAX),
                1u64 << u32::BITS,
                limit / 2,
                limit - 1,
            ];

            for accumulator in accumulators {
                let residue = (accumulator % u64::from(prime)) as u32;
                let expected = field.mul(
                    FiniteFieldElement::from_inner(residue),
                    FiniteFieldElement::from_inner(1),
                );
                assert_eq!(
                    field.reduce_montgomery_product_sum(accumulator),
                    expected,
                    "prime {prime}, accumulator {accumulator}"
                );
            }
        }
    }

    #[test]
    fn zp64_montgomery_conversion_matches_direct_radix_remainder() {
        let fields = [
            Zp64::new(3),
            Zp64::new(17),
            Zp64::new(10_030_613_004_288_000_001),
            Zp64::new(18_446_744_073_709_551_557),
            Zp64::new_non_prime(9),
            Zp64::new_non_prime((1u64 << 63) - 1),
            Zp64::new_non_prime((1u64 << 63) + 1),
            Zp64::new_non_prime(u64::MAX),
        ];

        for field in fields {
            let modulus = field.get_prime();
            let radix = ((1u128 << 64) % modulus as u128) as u64;
            let expected_r2 = (radix as u128 * radix as u128 % modulus as u128) as u64;
            assert_eq!(field.r2, expected_r2, "modulus {modulus}");

            for value in [
                0,
                1,
                2,
                modulus / 2,
                modulus - 1,
                modulus,
                modulus.saturating_add(1),
                u64::MAX - 1,
                u64::MAX,
            ] {
                let element = field.to_element(value);
                let expected = (((value as u128) << 64) % modulus as u128) as u64;
                assert_eq!(*element.inner(), expected, "value {value} mod {modulus}");
                assert_eq!(field.from_element(&element), value % modulus);
            }
        }
    }

    fn assert_dense_polynomial_mul<R: Ring>(
        field: &R,
        left: &[R::Element],
        left_indices: &[u32],
        right: &[R::Element],
        right_indices: &[u32],
        output_len: usize,
    ) {
        let mut expected = vec![field.zero(); output_len];
        for (left, &left_index) in left.iter().zip(left_indices) {
            for (right, &right_index) in right.iter().zip(right_indices) {
                field.add_mul_assign(
                    &mut expected[left_index as usize + right_index as usize],
                    left,
                    right,
                );
            }
        }

        let terms = field
            .kernels()
            .polynomial()
            .expect("finite field should provide polynomial kernels")
            .try_dense_mul(DensePolynomialMulRequest {
                output_len,
                left_coefficients: left,
                left_indices,
                right_coefficients: right,
                right_indices,
            })
            .unwrap();
        let mut actual = vec![field.zero(); output_len];
        for (position, coefficient) in terms {
            actual[position as usize] = coefficient;
        }
        assert_eq!(actual, expected);
    }

    #[cfg(feature = "integer-gmp")]
    fn assert_ks2_zp_polynomial_mul(
        field: &Zp,
        left: &[super::FiniteFieldElement<u32>],
        left_indices: &[u32],
        right: &[super::FiniteFieldElement<u32>],
        right_indices: &[u32],
    ) {
        let output_len =
            left_indices.iter().max().unwrap() + right_indices.iter().max().unwrap() + 1;
        let mut expected = vec![field.zero(); output_len as usize];
        for (left, &left_index) in left.iter().zip(left_indices) {
            for (right, &right_index) in right.iter().zip(right_indices) {
                field.add_mul_assign(
                    &mut expected[left_index as usize + right_index as usize],
                    left,
                    right,
                );
            }
        }

        let operation = super::polynomial_kernels::DenseZpMul::new(
            field,
            DensePolynomialMulRequest {
                output_len: output_len as usize,
                left_coefficients: left,
                left_indices,
                right_coefficients: right,
                right_indices,
            },
        )
        .unwrap();
        let terms = operation.try_ks2().unwrap();
        let mut actual = vec![field.zero(); output_len as usize];
        for (position, coefficient) in terms {
            actual[position as usize] = coefficient;
        }
        assert_eq!(actual, expected);
    }

    #[cfg(feature = "integer-gmp")]
    fn assert_ks4_polynomial_mul(
        field: &Zp64,
        left: &[super::FiniteFieldElement<u64>],
        left_indices: &[u32],
        right: &[super::FiniteFieldElement<u64>],
        right_indices: &[u32],
    ) {
        let output_len =
            left_indices.iter().max().unwrap() + right_indices.iter().max().unwrap() + 1;
        let mut expected = vec![field.zero(); output_len as usize];
        for (left, &left_index) in left.iter().zip(left_indices) {
            for (right, &right_index) in right.iter().zip(right_indices) {
                field.add_mul_assign(
                    &mut expected[left_index as usize + right_index as usize],
                    left,
                    right,
                );
            }
        }

        let operation = super::polynomial_kernels::DenseZp64Mul::new(
            field,
            DensePolynomialMulRequest {
                output_len: output_len as usize,
                left_coefficients: left,
                left_indices,
                right_coefficients: right,
                right_indices,
            },
        )
        .unwrap();
        let terms = operation.try_ks4().unwrap();
        let mut actual = vec![field.zero(); output_len as usize];
        for (position, coefficient) in terms {
            actual[position as usize] = coefficient;
        }
        assert_eq!(actual, expected);
    }

    #[cfg(feature = "integer-gmp")]
    fn assert_ks2_zp64_polynomial_mul(
        field: &Zp64,
        left: &[super::FiniteFieldElement<u64>],
        left_indices: &[u32],
        right: &[super::FiniteFieldElement<u64>],
        right_indices: &[u32],
    ) {
        let output_len =
            left_indices.iter().max().unwrap() + right_indices.iter().max().unwrap() + 1;
        let mut expected = vec![field.zero(); output_len as usize];
        for (left, &left_index) in left.iter().zip(left_indices) {
            for (right, &right_index) in right.iter().zip(right_indices) {
                field.add_mul_assign(
                    &mut expected[left_index as usize + right_index as usize],
                    left,
                    right,
                );
            }
        }

        let operation = super::polynomial_kernels::DenseZp64Mul::new(
            field,
            DensePolynomialMulRequest {
                output_len: output_len as usize,
                left_coefficients: left,
                left_indices,
                right_coefficients: right,
                right_indices,
            },
        )
        .unwrap();
        let terms = operation.try_ks2().unwrap();
        let mut actual = vec![field.zero(); output_len as usize];
        for (position, coefficient) in terms {
            actual[position as usize] = coefficient;
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn geometric_sequences_sum_and_advance() {
        let field = Zp::new(17);
        let mut current = [field.to_element(3), field.to_element(5)];
        let ratios = [field.to_element(2), field.to_element(7)];
        let sum = field
            .kernels()
            .geometric_sequences()
            .unwrap()
            .try_sum_and_advance_geometric_sequences(GeometricSequenceStepRequest {
                current: &mut current,
                ratios: &ratios,
            })
            .unwrap();
        assert_eq!(field.from_element(&sum), 8);
        assert_eq!(current.map(|value| field.from_element(&value)), [6, 1]);

        let sum = field
            .kernels()
            .geometric_sequences()
            .unwrap()
            .try_sum_and_advance_geometric_sequences(GeometricSequenceStepRequest {
                current: &mut current,
                ratios: &ratios,
            })
            .unwrap();
        assert_eq!(field.from_element(&sum), 7);
        assert_eq!(current.map(|value| field.from_element(&value)), [12, 7]);

        let before = current;
        assert!(
            field
                .kernels()
                .geometric_sequences()
                .unwrap()
                .try_sum_and_advance_geometric_sequences(GeometricSequenceStepRequest {
                    current: &mut current,
                    ratios: &ratios[..1],
                })
                .is_none()
        );
        assert_eq!(current, before);

        let field = Zp64::new(17);
        let mut current = [field.to_element(3), field.to_element(5)];
        let ratios = [field.to_element(2), field.to_element(7)];
        let sum = field
            .kernels()
            .geometric_sequences()
            .unwrap()
            .try_sum_and_advance_geometric_sequences(GeometricSequenceStepRequest {
                current: &mut current,
                ratios: &ratios,
            })
            .unwrap();
        assert_eq!(field.from_element(&sum), 8);
        assert_eq!(current.map(|value| field.from_element(&value)), [6, 1]);
    }

    #[test]
    fn dense_univariate_remainder_matches_known_quotient() {
        let mut state = 0x9234_5678_9abc_def0u64;
        for prime in [3, 17, 65_537, 2_147_483_659, 4_294_967_291] {
            let field = Zp::new(prime);
            let kernels = field.kernels();
            let kernel = kernels.polynomial().unwrap();
            for divisor_len in [1, 16, 32, 33, 34, 35, 36, 37, 64, 65, 130] {
                for (quotient_len, monic) in [1, 2, 3, 8, 34]
                    .into_iter()
                    .flat_map(|len| [false, true].map(move |monic| (len, monic)))
                {
                    let mut next = || {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1);
                        FiniteFieldElement::from_inner((state >> 32) as u32 % prime)
                    };
                    let mut divisor = (0..divisor_len).map(|_| next()).collect::<Vec<_>>();
                    // Exercise monic divisors and residues near the word boundary.
                    divisor[divisor_len - 1] = if monic {
                        field.one()
                    } else {
                        FiniteFieldElement::from_inner(prime - 1)
                    };
                    let mut quotient = (0..quotient_len).map(|_| next()).collect::<Vec<_>>();
                    quotient[quotient_len - 1] = field.one();
                    let mut remainder = (0..divisor_len - 1).map(|_| next()).collect::<Vec<_>>();
                    if quotient_len == 1 {
                        remainder.fill(field.zero());
                    }
                    while remainder.last().is_some_and(|value| field.is_zero(value)) {
                        remainder.pop();
                    }
                    let mut dividend = vec![field.zero(); divisor_len + quotient_len - 1];
                    for (i, left) in divisor.iter().enumerate() {
                        for (j, right) in quotient.iter().enumerate() {
                            field.add_mul_assign(&mut dividend[i + j], left, right);
                        }
                    }
                    for (output, value) in dividend.iter_mut().zip(&remainder) {
                        field.add_assign(output, value);
                    }
                    let before = dividend.clone();
                    let handled = kernel.try_dense_univariate_remainder(&mut dividend, &divisor);
                    #[cfg(target_arch = "x86_64")]
                    if divisor_len >= 33 && std::is_x86_feature_detected!("avx2") {
                        assert!(handled);
                    }
                    if handled {
                        assert_eq!(
                            dividend, remainder,
                            "prime={prime}, divisor={divisor_len}, quotient={quotient_len}, monic={monic}"
                        );
                    } else {
                        assert_eq!(dividend, before);
                    }
                }
            }

            let mut dividend = vec![field.one(); 66];
            let before = dividend.clone();
            assert!(!kernel.try_dense_univariate_remainder(&mut dividend, &[]));
            assert!(!kernel.try_dense_univariate_remainder(&mut dividend, &vec![field.zero(); 33]));
            assert!(!kernel.try_dense_univariate_remainder(&mut dividend, &vec![field.one(); 67]));
            assert_eq!(dividend, before);
        }
    }

    #[test]
    fn geometric_sequences_match_scalar_across_vector_boundaries() {
        let mut state = 0x1234_5678_9abc_def0u64;
        for prime in [3, 17, 65_537, 2_147_483_659, 4_294_967_291] {
            let field = Zp::new(prime);
            for len in [
                0, 1, 3, 4, 7, 15, 16, 17, 19, 31, 32, 33, 63, 64, 65, 127, 257,
            ] {
                let mut next = || {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    FiniteFieldElement::from_inner((state >> 32) as u32 % prime)
                };
                let mut current = (0..len)
                    .map(|index| match index % 7 {
                        0 => field.zero(),
                        1 => FiniteFieldElement::from_inner(prime - 1),
                        _ => next(),
                    })
                    .collect::<Vec<_>>();
                let ratios = (0..len)
                    .map(|index| match index % 5 {
                        0 => FiniteFieldElement::from_inner(prime - 1),
                        1 => field.zero(),
                        _ => next(),
                    })
                    .collect::<Vec<_>>();
                let mut expected = current.clone();
                for _ in 0..8 {
                    let sum = expected.iter().fold(field.zero(), |sum, coefficient| {
                        field.add(&sum, coefficient)
                    });
                    for (coefficient, ratio) in expected.iter_mut().zip(&ratios) {
                        field.mul_assign(coefficient, ratio);
                    }
                    let actual = field
                        .kernels()
                        .geometric_sequences()
                        .unwrap()
                        .try_sum_and_advance_geometric_sequences(GeometricSequenceStepRequest {
                            current: &mut current,
                            ratios: &ratios,
                        })
                        .unwrap();
                    assert_eq!(actual, sum, "prime={prime}, len={len}");
                    assert_eq!(current, expected, "prime={prime}, len={len}");
                }
                if len >= 16 {
                    let before = current.clone();
                    assert!(
                        field
                            .kernels()
                            .geometric_sequences()
                            .unwrap()
                            .try_sum_and_advance_geometric_sequences(GeometricSequenceStepRequest {
                                current: &mut current,
                                ratios: &ratios[..len - 1]
                            })
                            .is_none()
                    );
                    assert_eq!(current, before);
                }
            }
        }
    }

    #[test]
    fn four_way_zp64_product_row_handles_remainder() {
        let left = u64::MAX - 2;
        let right_terms = [
            (u64::MAX - 4, 0),
            (17, 3),
            (u64::MAX / 3, 6),
            (1, 9),
            (u64::MAX - 10, 12),
            (29, 15),
            (u64::MAX / 7, 18),
        ];
        let mut actual = vec![0u64; right_terms.len() * 3];
        unsafe {
            super::polynomial_kernels::add_u64_product_row_unrolled4(
                actual.as_mut_ptr(),
                left,
                &right_terms,
            )
        };

        for (position, &(right, offset)) in right_terms.iter().enumerate() {
            assert_eq!(offset, position * 3);
            let product = left as u128 * right as u128;
            assert_eq!(actual[offset], product as u64);
            assert_eq!(actual[offset + 1], (product >> 64) as u64);
            assert_eq!(actual[offset + 2], 0);
        }
    }

    #[test]
    fn dense_polynomial_multiplication() {
        let field = Zp::new(17);
        let left = [1, 16, 7, 13].map(|value| field.to_element(value));
        let right = [15, 3, 16, 8].map(|value| field.to_element(value));
        let operation = super::polynomial_kernels::DenseZpMul::new(
            &field,
            DensePolynomialMulRequest {
                output_len: 15,
                left_coefficients: &left,
                left_indices: &[0, 2, 5, 7],
                right_coefficients: &right,
                right_indices: &[0, 1, 4, 7],
            },
        )
        .unwrap();
        assert_eq!(
            operation.u64_accumulation_mode(),
            Some(super::polynomial_kernels::U64AccumulationMode::DirectMontgomeryReduction)
        );
        assert_dense_polynomial_mul(&field, &left, &[0, 2, 5, 7], &right, &[0, 1, 4, 7], 15);
        assert_dense_polynomial_mul(&field, &left, &[0, 2, 5, 7], &right, &[0, 1, 4, 7], 100);
        #[cfg(feature = "integer-gmp")]
        {
            assert_ks2_zp_polynomial_mul(&field, &left, &[0, 2, 5, 7], &right, &[0, 1, 4, 7]);
            assert_ks2_zp_polynomial_mul(&field, &left, &[0, 7, 2, 5], &right, &[7, 1, 4, 0]);
        }

        let total_degree = 79usize;
        let radix = total_degree + 1;
        let simplex = |degree: usize, offset: usize| {
            let mut coefficients = Vec::new();
            let mut indices = Vec::new();
            for high in 0..=degree {
                for middle in 0..=degree - high {
                    for low in 0..=degree - high - middle {
                        coefficients.push(field.to_element(
                            ((high * 11 + middle * 7 + low * 3 + offset) % 16 + 1) as u32,
                        ));
                        indices.push(((high * radix + middle) * radix + low) as u32);
                    }
                }
            }
            (coefficients, indices)
        };
        let (left, left_indices) = simplex(40, 1);
        let (right, right_indices) = simplex(39, 3);
        assert_dense_polynomial_mul(
            &field,
            &left,
            &left_indices,
            &right,
            &right_indices,
            radix.pow(3),
        );

        let field = Zp::new(4_294_967_291);
        let left = [4_294_967_290, 4_294_967_200, 2_345_678_901, 123_456_789]
            .map(|value| field.to_element(value));
        let right = [4_294_967_289, 4_294_967_100, 3_456_789_012, 987_654_321]
            .map(|value| field.to_element(value));
        let operation = super::polynomial_kernels::DenseZpMul::new(
            &field,
            DensePolynomialMulRequest {
                output_len: 15,
                left_coefficients: &left,
                left_indices: &[0, 2, 5, 7],
                right_coefficients: &right,
                right_indices: &[0, 1, 4, 7],
            },
        )
        .unwrap();
        assert_eq!(operation.u64_accumulation_mode(), None);
        assert_dense_polynomial_mul(&field, &left, &[0, 2, 5, 7], &right, &[0, 1, 4, 7], 15);
        #[cfg(feature = "integer-gmp")]
        assert_ks2_zp_polynomial_mul(&field, &left, &[0, 2, 5, 7], &right, &[0, 1, 4, 7]);

        for (prime, expected_mode) in [
            (
                65_000_011,
                super::polynomial_kernels::U64AccumulationMode::DirectMontgomeryReduction,
            ),
            (
                500_000_003,
                super::polynomial_kernels::U64AccumulationMode::NativeRemainder,
            ),
        ] {
            let field = Zp::new(prime);
            let maximum_raw = super::FiniteFieldElement::from_inner(prime - 1);
            let left = vec![maximum_raw; 129];
            let right = vec![maximum_raw; 65];
            let maximum_product = u128::from(prime - 1) * u128::from(prime - 1);
            assert!(maximum_product * left.len() as u128 * right.len() as u128 > u64::MAX as u128);
            assert!(maximum_product * right.len() as u128 <= u64::MAX as u128);
            for stride in [1, 128] {
                let left_indices = (0..left.len() as u32)
                    .map(|index| 17 + stride * index)
                    .collect::<Vec<_>>();
                let right_indices = (0..right.len() as u32)
                    .map(|index| 29 + stride * index)
                    .collect::<Vec<_>>();
                let output_len = *left_indices.last().unwrap() as usize
                    + *right_indices.last().unwrap() as usize
                    + 1;
                let operation = super::polynomial_kernels::DenseZpMul::new(
                    &field,
                    DensePolynomialMulRequest {
                        output_len,
                        left_coefficients: &left,
                        left_indices: &left_indices,
                        right_coefficients: &right,
                        right_indices: &right_indices,
                    },
                )
                .unwrap();
                assert_eq!(operation.u64_accumulation_mode(), Some(expected_mode));
                assert_dense_polynomial_mul(
                    &field,
                    &left,
                    &left_indices,
                    &right,
                    &right_indices,
                    output_len,
                );
            }
        }

        let field = Zp64::new(18_446_744_073_709_551_557);
        let left = [
            18_446_744_073_709_551_556,
            18_446_744_073_709_551_500,
            9_223_372_036_854_775_807,
            12_345_678_901_234_567_890,
        ]
        .map(|value| field.to_element(value));
        let right = [
            18_446_744_073_709_551_555,
            18_446_744_073_709_551_499,
            9_223_372_036_854_775_809,
            17_654_321_098_765_432_109,
        ]
        .map(|value| field.to_element(value));
        assert_dense_polynomial_mul(&field, &left, &[0, 2, 5, 7], &right, &[0, 1, 4, 7], 15);

        #[cfg(feature = "integer-gmp")]
        {
            assert_ks4_polynomial_mul(&field, &left, &[0, 2, 5, 7], &right, &[0, 1, 4, 7]);
            assert_ks4_polynomial_mul(&field, &left, &[0, 2, 5, 7], &right[..3], &[0, 1, 4]);
            assert_ks4_polynomial_mul(&field, &left, &[0, 7, 2, 5], &right, &[7, 1, 4, 0]);
            assert_ks2_zp64_polynomial_mul(&field, &left, &[0, 7, 2, 5], &right, &[7, 1, 4, 0]);
        }

        let raw = vec![super::FiniteFieldElement::from_inner(18_446_744_073_709_551_556); 64];
        let indices = (0..64).collect::<Vec<_>>();
        assert_dense_polynomial_mul(&field, &raw, &indices, &raw, &indices, 127);

        #[cfg(feature = "integer-gmp")]
        {
            assert_ks4_polynomial_mul(&field, &raw, &indices, &raw, &indices);
            assert_ks4_polynomial_mul(&field, &raw, &indices, &raw[..63], &indices[..63]);
            assert_ks2_zp64_polynomial_mul(&field, &raw, &indices, &raw, &indices);

            let small = (0..64)
                .map(|index| field.to_element(index % 16 + 1))
                .collect::<Vec<_>>();
            assert_ks2_zp64_polynomial_mul(&field, &small, &indices, &small, &indices);
            assert_ks2_zp64_polynomial_mul(&field, &small, &indices, &raw, &indices);
            assert_ks2_zp64_polynomial_mul(&field, &raw, &indices, &small, &indices);
        }

        let modulus = Integer::from((1u128 << 64) + 13);
        let integer_field = FiniteField::<Integer>::new_non_prime(modulus);
        let left = [1u64, 17, 123_456_789, 9_876_543_210]
            .map(|value| integer_field.to_element(Integer::from(value)));
        let right = [11u64, 23, 987_654_321, 8_765_432_109]
            .map(|value| integer_field.to_element(Integer::from(value)));
        let operation = super::polynomial_kernels::DenseIntegerMontgomeryMul::new(
            &integer_field,
            DensePolynomialMulRequest {
                output_len: 15,
                left_coefficients: &left,
                left_indices: &[0, 2, 5, 7],
                right_coefficients: &right,
                right_indices: &[0, 1, 4, 7],
            },
        )
        .unwrap();
        assert!(operation.direct_montgomery_reduction);
        assert_dense_polynomial_mul(
            &integer_field,
            &left,
            &[0, 2, 5, 7],
            &right,
            &[0, 1, 4, 7],
            15,
        );

        let cancellation_left =
            [1u64, 1].map(|value| integer_field.to_element(Integer::from(value)));
        let cancellation_right = [Integer::one(), &integer_field.p - &Integer::one()]
            .map(|value| integer_field.to_element(value));
        let cancellation = super::polynomial_kernels::DenseIntegerMontgomeryMul::new(
            &integer_field,
            DensePolynomialMulRequest {
                output_len: 3,
                left_coefficients: &cancellation_left,
                left_indices: &[0, 1],
                right_coefficients: &cancellation_right,
                right_indices: &[0, 1],
            },
        )
        .unwrap();
        assert!(cancellation.direct_montgomery_reduction);
        assert_eq!(
            integer_field
                .try_dense_mul(DensePolynomialMulRequest {
                    output_len: 3,
                    left_coefficients: &cancellation_left,
                    left_indices: &[0, 1],
                    right_coefficients: &cancellation_right,
                    right_indices: &[0, 1],
                })
                .unwrap()
                .iter()
                .map(|(index, _)| *index)
                .collect::<Vec<_>>(),
            [0, 2]
        );

        // A modulus immediately below its binary Montgomery radix forces the exact convolution
        // through the one-remainder-per-output path.
        let modulus = Integer::from(2u64).pow(127) - &Integer::one();
        let integer_field = FiniteField::<Integer>::new_non_prime(modulus.clone());
        let maximum = &modulus - &Integer::one();
        let left = (0..4)
            .map(|offset| integer_field.to_element(&maximum - &Integer::from(offset as u64)))
            .collect::<Vec<_>>();
        let right = (4..8)
            .map(|offset| integer_field.to_element(&maximum - &Integer::from(offset as u64)))
            .collect::<Vec<_>>();
        let operation = super::polynomial_kernels::DenseIntegerMontgomeryMul::new(
            &integer_field,
            DensePolynomialMulRequest {
                output_len: 7,
                left_coefficients: &left,
                left_indices: &[0, 1, 2, 3],
                right_coefficients: &right,
                right_indices: &[0, 1, 2, 3],
            },
        )
        .unwrap();
        assert!(!operation.direct_montgomery_reduction);
        assert_dense_polynomial_mul(
            &integer_field,
            &left,
            &[0, 1, 2, 3],
            &right,
            &[0, 1, 2, 3],
            7,
        );

        let cancellation_left = (0..4)
            .map(|_| integer_field.to_element(Integer::one()))
            .collect::<Vec<_>>();
        let cancellation_right = [
            Integer::one(),
            &modulus - &Integer::one(),
            Integer::one(),
            &modulus - &Integer::one(),
        ]
        .map(|value| integer_field.to_element(value));
        let cancellation = super::polynomial_kernels::DenseIntegerMontgomeryMul::new(
            &integer_field,
            DensePolynomialMulRequest {
                output_len: 7,
                left_coefficients: &cancellation_left,
                left_indices: &[0, 1, 2, 3],
                right_coefficients: &cancellation_right,
                right_indices: &[0, 1, 2, 3],
            },
        )
        .unwrap();
        assert!(!cancellation.direct_montgomery_reduction);
        assert_eq!(
            integer_field
                .try_dense_mul(DensePolynomialMulRequest {
                    output_len: 7,
                    left_coefficients: &cancellation_left,
                    left_indices: &[0, 1, 2, 3],
                    right_coefficients: &cancellation_right,
                    right_indices: &[0, 1, 2, 3],
                })
                .unwrap()
                .iter()
                .map(|(index, _)| *index)
                .collect::<Vec<_>>(),
            [0, 2, 4, 6]
        );

        let sparse_indices = [0, 5000];
        assert!(
            super::polynomial_kernels::DenseIntegerMontgomeryMul::new(
                &integer_field,
                DensePolynomialMulRequest {
                    output_len: 10_001,
                    left_coefficients: &left[..2],
                    left_indices: &sparse_indices,
                    right_coefficients: &right[..2],
                    right_indices: &sparse_indices,
                },
            )
            .is_none()
        );

        let total_degree = 47usize;
        let radix = total_degree + 1;
        let simplex = |degree: usize, offset: u64| {
            let mut coefficients = Vec::new();
            let mut indices = Vec::new();
            for high in 0..=degree {
                for middle in 0..=degree - high {
                    for low in 0..=degree - high - middle {
                        coefficients.push(field.to_element(
                            (high as u64 * 31 + middle as u64 * 17 + low as u64 * 7 + offset)
                                % 10_000
                                + 1,
                        ));
                        indices.push(((high * radix + middle) * radix + low) as u32);
                    }
                }
            }
            (coefficients, indices)
        };
        let (left, left_indices) = simplex(24, 1);
        let (right, right_indices) = simplex(23, 3);
        assert_dense_polynomial_mul(
            &field,
            &left,
            &left_indices,
            &right,
            &right_indices,
            radix.pow(3),
        );
    }

    #[test]
    fn finite_field_roots() {
        use super::{Mersenne32, Mersenne64, PowerError, RootRing, Zp64x4};
        for p in [3, 5, 7, 11, 13, 17, 19, 29, 41, 97] {
            let f = Zp::new(p);
            for n in 1u64..=12 {
                let powers: Vec<_> = (0..p).map(|i| f.pow(&f.nth(i), n)).collect();
                for i in 0..p {
                    let a = f.nth(i);
                    match f.try_root(&a, n) {
                        Ok(r) => assert_eq!(f.pow(&r, n), a),
                        Err(PowerError::NoRoot) => assert!(!powers.contains(&a)),
                        Err(PowerError::Unsupported) => {
                            assert!(powers.contains(&a));
                            assert!(!n.is_power_of_two());
                            assert!(powers.iter().filter(|x| **x == a).count() > 1);
                        }
                        Err(e) => panic!("unexpected root error {e}"),
                    }
                }
            }
        }
        fn check<F: RootRing>(f: F) {
            let a = f.nth(7);
            let square = f.pow(&a, 2);
            assert_eq!(f.pow(&f.try_root(&square, 2).unwrap(), 2), square);
            assert_eq!(f.try_root(&a, 0), Err(PowerError::ZeroDegree));
        }
        check(Z2);
        check(Zp64::new(18446744073709551557));
        check(FiniteField::<Mersenne32>::new(Mersenne32::new()));
        check(FiniteField::<Mersenne64>::new(Mersenne64::new()));
        let p: Integer = (Integer::one() << 127u32) - 1;
        check(FiniteField::<Integer>::new(p.clone()));
        check(FiniteField::<MultiPrecisionInteger>::new(p.to_multi_prec()));
        let ring = Zp::new_non_prime(15);
        assert_eq!(ring.try_root(&ring.nth(4), 2), Err(PowerError::Unsupported));
        let lanes = Zp64x4::new(17);
        let squares = lanes.to_element([0, 1, 4, 9]);
        assert_eq!(lanes.pow(&lanes.try_root(&squares, 2).unwrap(), 2), squares);
        assert_eq!(
            lanes.try_root(&lanes.to_element([0, 1, 3, 9]), 2),
            Err(PowerError::NoRoot)
        );
    }

    #[test]
    fn primitive_root() {
        let roots: Vec<_> = PrimitiveRootIterator::new(23).collect();
        assert_eq!(roots, [5, 7, 10, 11, 14, 15, 17, 19, 20, 21]);
    }

    #[test]
    fn pow() {
        let field = Zp::new(31);

        let mut q = field.one();
        let x = field.to_element(3);
        for i in 0..100 {
            let r = field.pow(&x, i);
            assert_eq!(r, q);
            q = field.mul(q, x);
        }
    }

    #[test]
    fn non_prime() {
        let field = Zp::new_non_prime(27);
        let x = field.to_element(13);
        let y = field.to_element(5);
        let r = field.mul(&x, &y);
        assert_eq!(field.from_element(&r), 11);
    }

    #[test]
    fn bounded_pollard_brent_rho() {
        let n = 166_659_413_u64;
        let field = Zp64::new_non_prime(n);
        assert_eq!(field.try_pollard_brent_rho(0), None);

        let factor = field.try_pollard_brent_rho(50_000).unwrap();
        assert!(factor > 1 && factor < n);
        assert_eq!(Integer::from(n) % &factor, Integer::zero());
    }

    #[test]
    fn is_prime_field_rejects_large_composites() {
        let r = FiniteField::<Integer>::new(Integer::from_str("179769313486231590772930519078902473361797697894230657273430081157732675805500963132708477322407536021120113879871393357658789768814416622492847430639474124377767893424865485276302219601246094119453082952085005768838150682342462881473913110540827237163350510684586298239947245938479716304835356329624224137219").unwrap());
        assert!(!r.is_prime_field(40));
    }

    #[test]
    fn integer_field_assignment_matches_modular_arithmetic() {
        for bits in [5u32, 32, 63, 64, 65, 96, 127, 128, 129, 256, 512] {
            let modulus = Integer::from((MultiPrecisionInteger::from(1) << bits) - 17i64);
            let field = FiniteField::<Integer>::new_non_prime(modulus.clone());
            let values = [Integer::zero(), Integer::one(), &modulus / 2, &modulus - 1];
            for left in &values {
                for right in &values {
                    let a = field.to_element(left.clone());
                    let b = field.to_element(right.clone());
                    for owned in [false, true] {
                        let mut sum = a.clone();
                        let mut difference = a.clone();
                        let mut product = a.clone();
                        if owned {
                            field.add_assign(&mut sum, b.clone());
                            field.sub_assign(&mut difference, b.clone());
                            field.mul_assign(&mut product, b.clone());
                        } else {
                            field.add_assign(&mut sum, &b);
                            field.sub_assign(&mut difference, &b);
                            field.mul_assign(&mut product, &b);
                        }
                        assert_eq!(field.from_element(&sum), (left + right) % &modulus);
                        assert_eq!(field.from_element(&difference), (left - right) % &modulus);
                        assert_eq!(field.from_element(&product), (left * right) % &modulus);
                        for initial in &values {
                            let mut sum = field.to_element(initial.clone());
                            let mut difference = sum.clone();
                            if owned {
                                field.add_mul_assign(&mut sum, a.clone(), b.clone());
                                field.sub_mul_assign(&mut difference, a.clone(), b.clone());
                            } else {
                                field.add_mul_assign(&mut sum, &a, &b);
                                field.sub_mul_assign(&mut difference, &a, &b);
                            }
                            assert_eq!(
                                field.from_element(&sum),
                                (initial + left * right) % &modulus,
                            );
                            assert_eq!(
                                field.from_element(&difference),
                                (initial - left * right) % &modulus,
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn integer_montgomery_reduction_matches_modular_reference_at_bounds() {
        for bits in [5u32, 32, 63, 64, 65, 96, 127, 128, 129, 192, 256, 512, 4096] {
            let modulus = Integer::from((MultiPrecisionInteger::from(1) << bits) - 17i64);
            let field = FiniteField::<Integer>::new_non_prime(modulus.clone());
            let radix = Integer::from(MultiPrecisionInteger::from(1) << field.r_bits);
            let inverse = radix.mod_inverse(&modulus);
            // The bulk convolution kernel also supplies sums larger than p^2,
            // up to the Montgomery reduction bound p * R.
            for value in [
                Integer::zero(),
                Integer::one(),
                &modulus - 1,
                modulus.clone(),
                &modulus * &modulus - 1,
                &modulus * &radix - 1,
            ] {
                let expected = (&value * &inverse) % &modulus;
                let reduced = field.montgomery_reduce_integer(value);
                assert_eq!(reduced, expected, "bits={bits}");
                assert!(!reduced.is_negative() && reduced < modulus);
            }
            for value in [Integer::from(-1), Integer::zero(), &modulus - 1] {
                let element = field.to_element(value.clone());
                assert_eq!(field.from_element(&element), &value % &modulus);
                assert_eq!(
                    field.from_element(&field.mul(&element, &element)),
                    (&value * &value) % &modulus,
                );
            }
        }
    }

    #[test]
    fn large_montgomery_fields() {
        let p = Integer::from_str("18446744073709551557").unwrap();
        let a = Integer::from_str("18446744073709551500").unwrap();
        let b = Integer::from(123456789u64);

        let field = FiniteField::<Integer>::new(p.clone());
        let af = field.to_element(a.clone());
        let bf = field.to_element(b.clone());
        assert_eq!(
            field.from_element(&field.add(&af, &bf)),
            (a.clone() + &b) % &p
        );
        assert_eq!(
            field.from_element(&field.mul(&af, &bf)),
            (a.clone() * &b) % &p
        );
        assert_eq!(
            field.from_element(&field.div(&af, &bf)),
            (a * b.mod_inverse(&p)) % &p
        );

        let p_rug = p.to_multi_prec();
        let field = FiniteField::<MultiPrecisionInteger>::new(p_rug.clone());
        let af = field.to_element(MultiPrecisionInteger::from(18446744073709551500u128));
        let bf = field.to_element(MultiPrecisionInteger::from(123456789u64));
        assert_eq!(
            field.from_element(&field.mul(&af, &bf)),
            (MultiPrecisionInteger::from(18446744073709551500u128)
                * MultiPrecisionInteger::from(123456789u64))
                % p_rug
        );
    }

    #[test]
    fn discrete_log() {
        let field = Zp64::new(73);
        let base = field.to_element(5);
        let y = field.to_element(11);
        let log = field.discrete_log(&base, &y, 72, &[(2, 3), (3, 2)]);
        assert_eq!(field.from_element(&log), 55);
    }

    #[test]
    fn reusable_discrete_log_context() {
        let field = Zp::new(73);
        let base = field.to_element(5);
        let context = ZpDiscreteLogContext::new(&field, &base, 72, &[(2, 3), (3, 2)]);
        for exponent in 0..72 {
            assert_eq!(context.discrete_log(&field.pow(&base, exponent)), exponent);
        }

        let field = Zp64::new(73);
        let base = field.to_element(5);
        let context = Zp64DiscreteLogContext::new(&field, &base, 72, &[(2, 3), (3, 2)]);
        for exponent in 0..72 {
            assert_eq!(context.discrete_log(&field.pow(&base, exponent)), exponent);
        }

        let prime = 10_030_613_004_288_000_001;
        let field = Zp64::new(prime);
        let base = field.to_element(7);
        let context =
            Zp64DiscreteLogContext::new(&field, &base, prime - 1, &[(2, 27), (3, 14), (5, 6)]);
        for exponent in [0, 1, 2, 55, 1_234_567_890, prime - 2] {
            assert_eq!(context.discrete_log(&field.pow(&base, exponent)), exponent);
        }
    }
}

#[cfg(test)]
mod scalar_reduction_test {
    use std::fmt::Debug;

    use rand::{Rng, SeedableRng, rngs::StdRng};

    use super::{
        FiniteField, FiniteFieldCore, FiniteFieldElement, FiniteFieldWorkspace, Mersenne32,
        Mersenne64, Zp, Zp64,
    };
    use crate::domains::{Ring, Set};

    const ZP64_PRIMES: [u64; 11] = [
        3,
        5,
        7,
        251,
        65_521,
        4_294_967_291,
        (1 << 61) - 1,
        (1 << 63) - 25,
        9_223_372_036_854_775_837,
        18_336_275_865_588_989_953,
        18_446_744_073_709_551_557,
    ];
    const ZP_PRIMES: [u32; 6] = [3, 5, 251, 65_521, 2_147_483_647, 4_294_967_291];

    /// `[a + b, a - b, -a, a b, c + a b, c - a b]`, after checking that the owned, by-reference
    /// and assigning forms agree.
    fn scalar_ops<F: Ring>(
        field: &F,
        a: F::Element,
        b: F::Element,
        c: F::Element,
    ) -> [F::Element; 6]
    where
        F::Element: Copy + PartialEq + Debug,
    {
        let fused = |owned: bool, add: bool| {
            let mut r = c;
            match (owned, add) {
                (true, true) => field.add_mul_assign(&mut r, a, b),
                (true, false) => field.sub_mul_assign(&mut r, a, b),
                (false, true) => field.add_mul_assign(&mut r, &a, &b),
                (false, false) => field.sub_mul_assign(&mut r, &a, &b),
            }
            r
        };
        let owned = [
            field.add(a, b),
            field.sub(a, b),
            field.neg(a),
            field.mul(a, b),
            fused(true, true),
            fused(true, false),
        ];
        let by_ref = [
            field.add(&a, &b),
            field.sub(&a, &b),
            field.neg(&a),
            field.mul(&a, &b),
            fused(false, true),
            fused(false, false),
        ];
        assert_eq!(owned, by_ref);

        let (mut sum, mut difference, mut product) = (a, a, a);
        field.add_assign(&mut sum, b);
        field.sub_assign(&mut difference, b);
        field.mul_assign(&mut product, b);
        assert_eq!([sum, difference, product], [owned[0], owned[1], owned[3]]);
        let (mut sum, mut difference, mut product) = (a, a, a);
        field.add_assign(&mut sum, &b);
        field.sub_assign(&mut difference, &b);
        field.mul_assign(&mut product, &b);
        assert_eq!([sum, difference, product], [owned[0], owned[1], owned[3]]);

        owned
    }

    /// The reference results of [scalar_ops] on the standard residues `x`, `y`, `z`.
    fn reference(p: u128, x: u128, y: u128, z: u128) -> [u128; 6] {
        let xy = x * y % p;
        [
            (x + y) % p,
            (x + p - y) % p,
            (p - x) % p,
            xy,
            (z + xy) % p,
            (z + p - xy) % p,
        ]
    }

    /// Check a Montgomery field on the standard residues `x, y, z < p`.
    fn check_standard<U>(field: &FiniteField<U>, x: U, y: U, z: U)
    where
        U: FiniteFieldWorkspace + Copy + Debug + Into<u128>,
        FiniteField<U>: FiniteFieldCore<U> + Set<Element = FiniteFieldElement<U>>,
    {
        let p = field.get_prime().into();
        let elements = [x, y, z].map(|v| field.to_element(v));
        let results = scalar_ops(field, elements[0], elements[1], elements[2]);
        let expected = reference(p, x.into(), y.into(), z.into());
        for e in elements.iter().chain(&results) {
            assert!(e.0.into() < p, "non-canonical {e:?} mod {p}");
        }
        for (r, e) in results.iter().zip(expected) {
            assert_eq!(
                field.from_element(r).into(),
                e,
                "p={p} x={x:?} y={y:?} z={z:?}"
            );
        }
    }

    /// Check a Montgomery field on the raw representatives `a, b < p`.
    fn check_raw<U>(field: &FiniteField<U>, a: U, b: U)
    where
        U: FiniteFieldWorkspace + Copy + Debug + Into<u128>,
        FiniteField<U>: FiniteFieldCore<U> + Set<Element = FiniteFieldElement<U>>,
    {
        let p = field.get_prime().into();
        let radix = (1u128 << (8 * size_of::<U>())) % p;
        let [sum, difference, negation, product, ..] = scalar_ops(
            field,
            FiniteFieldElement(a),
            FiniteFieldElement(b),
            FiniteFieldElement(a),
        )
        .map(|r| r.0.into());
        let (a, b) = (a.into(), b.into());
        assert_eq!(sum, (a + b) % p, "p={p} a={a} b={b}");
        assert_eq!(difference, (a + p - b) % p, "p={p} a={a} b={b}");
        assert_eq!(negation, (p - a) % p, "p={p} a={a}");
        assert!(product < p, "p={p} a={a} b={b}");
        assert_eq!(product * radix % p, a * b % p, "p={p} a={a} b={b}");
    }

    /// `0, 1, 2, (p - 1) / 2, (p + 1) / 2, p - 2, p - 1` for an odd `p`.
    fn edge_values(p: u128) -> Vec<u128> {
        let mut values = vec![0, 1, 2, p / 2, p.div_ceil(2), p - 2, p - 1];
        values.retain(|v| *v < p);
        values
    }

    /// Check `field` exhaustively for small primes and on edge values and random values otherwise.
    fn check_montgomery_field<U>(field: &FiniteField<U>, rng: &mut StdRng)
    where
        U: FiniteFieldWorkspace + Copy + Debug + Into<u128> + TryFrom<u128, Error: Debug>,
        FiniteField<U>: FiniteFieldCore<U> + Set<Element = FiniteFieldElement<U>>,
    {
        let p: u128 = field.get_prime().into();
        let u = |v: u128| U::try_from(v).unwrap();
        if p <= 251 {
            for x in 0..p {
                for y in 0..p {
                    check_standard(field, u(x), u(y), u((x + 2 * y + 1) % p));
                    check_raw(field, u(x), u(y));
                }
            }
            return;
        }

        let edges = edge_values(p);
        for &x in &edges {
            for &y in &edges {
                for &z in &edges {
                    check_standard(field, u(x), u(y), u(z));
                }
                check_raw(field, u(x), u(y));
            }
        }
        for _ in 0..2000 {
            let [x, y, z] = [(); 3].map(|_| rng.random_range(0..p));
            check_standard(field, u(x), u(y), u(z));
            check_raw(field, u(x), u(y));
        }
    }

    #[test]
    fn zp64_scalar_ops_match_u128_reference() {
        let mut rng = StdRng::seed_from_u64(11);
        for p in ZP64_PRIMES {
            check_montgomery_field(&Zp64::new(p), &mut rng);
        }
    }

    #[test]
    fn zp_scalar_ops_match_u128_reference() {
        let mut rng = StdRng::seed_from_u64(12);
        for p in ZP_PRIMES {
            check_montgomery_field(&Zp::new(p), &mut rng);
        }
    }

    /// The inverse of an odd `b` modulo 2^64.
    fn inverse_mod_2_64(b: u64) -> u64 {
        let mut inverse = b;
        for _ in 0..6 {
            inverse = inverse.wrapping_mul(2u64.wrapping_sub(b.wrapping_mul(inverse)));
        }
        inverse
    }

    #[test]
    fn montgomery_reduction_handles_extreme_quotients() {
        // The quotient `lo(a b) p^-1` is 0 iff `lo(a b) = 0` and all ones iff `lo(a b) = -p`.
        for p in ZP64_PRIMES {
            let field = Zp64::new(p);
            let inverse = field.m.wrapping_neg();
            assert_eq!(p.wrapping_mul(inverse), 1);
            let mut pairs = vec![(0, p - 1), (p - 1, 0)];
            if p > 1 << 32 {
                pairs.push((1 << 32, 1 << 32));
            }
            if p > 1 << 63 {
                pairs.push((1 << 63, 2));
            }
            let mut found_all_ones = false;
            for b in (1..20_000u64).step_by(2).filter(|b| *b < p) {
                let a = p.wrapping_neg().wrapping_mul(inverse_mod_2_64(b));
                if a < p {
                    pairs.push((a, b));
                    found_all_ones = true;
                    break;
                }
            }
            assert!(found_all_ones || p < 1 << 48, "p={p}");
            for (a, b) in pairs {
                let quotient = a.wrapping_mul(b).wrapping_mul(inverse);
                assert!(quotient == 0 || quotient == u64::MAX, "p={p} a={a} b={b}");
                check_raw(&field, a, b);
                check_raw(&field, b, a);
            }
        }

        for p in ZP_PRIMES {
            let field = Zp::new(p);
            let inverse = field.m.wrapping_neg();
            assert_eq!(p.wrapping_mul(inverse), 1);
            let mut pairs = vec![(0, p - 1), (p - 1, 0)];
            if p > 1 << 16 {
                pairs.push((1 << 16, 1 << 16));
            }
            let mut found_all_ones = false;
            for b in (1..20_000u32).step_by(2).filter(|b| *b < p) {
                let a = p
                    .wrapping_neg()
                    .wrapping_mul(inverse_mod_2_64(b as u64) as u32);
                if a < p {
                    pairs.push((a, b));
                    found_all_ones = true;
                    break;
                }
            }
            assert!(found_all_ones || p < 1 << 24, "p={p}");
            for (a, b) in pairs {
                let quotient = a.wrapping_mul(b).wrapping_mul(inverse);
                assert!(quotient == 0 || quotient == u32::MAX, "p={p} a={a} b={b}");
                check_raw(&field, a, b);
                check_raw(&field, b, a);
            }
        }
    }

    #[test]
    fn montgomery_reduction_handles_the_largest_high_half() {
        // `mul` keeps `hi(t)` below `p - 1`, but the bulk kernels reduce any `t < p R`.
        for p in ZP64_PRIMES {
            let field = Zp64::new(p);
            let radix = (1u128 << 64) % p as u128;
            for high in [0, 1, p / 2, p - 2, p - 1] {
                for low in [0, 1, p - 1, p, p.wrapping_neg(), 1 << 63, u64::MAX] {
                    let t = (high as u128) << 64 | low as u128;
                    let r = field.montgomery_reduce(t);
                    assert!(r < p, "p={p} t={t}");
                    assert_eq!(r as u128 * radix % p as u128, t % p as u128, "p={p} t={t}");
                }
            }
        }

        for p in ZP_PRIMES {
            let field = Zp::new(p);
            let radix = (1u64 << 32) % p as u64;
            for high in [0, 1, p / 2, p - 2, p - 1] {
                for low in [0, 1, p - 1, p, p.wrapping_neg(), 1 << 31, u32::MAX] {
                    let t = (high as u64) << 32 | low as u64;
                    let r = field.montgomery_reduce(t);
                    assert!(r < p, "p={p} t={t}");
                    assert_eq!(
                        r as u128 * radix as u128 % p as u128,
                        t as u128 % p as u128,
                        "p={p} t={t}"
                    );
                }
            }
        }
    }

    #[test]
    fn mersenne_to_element_reduces_fully() {
        let field = FiniteField::<Mersenne32>::new(Mersenne32::new());
        let p = Mersenne32::PRIME;
        for a in [0, 1, p - 1, p, p + 1, 2 * p, 2 * p + 1, u32::MAX] {
            assert_eq!(field.to_element(Mersenne32::from(a)), a % p, "a={a}");
        }
        assert_eq!(field.to_element(Mersenne32::from(u32::MAX)), 1);

        let field = FiniteField::<Mersenne64>::new(Mersenne64::new());
        let p = Mersenne64::PRIME;
        for a in [0, 1, p - 1, p, p + 1, 2 * p, 2 * p + 1, 7 * p, u64::MAX] {
            assert_eq!(field.to_element(Mersenne64::from(a)), a % p, "a={a}");
        }
        assert_eq!(field.to_element(Mersenne64::from(u64::MAX)), 7);
    }

    /// Check a Mersenne field on edge values and random values.
    fn check_mersenne_field<F>(field: &F, p: u128, rng: &mut StdRng)
    where
        F: Ring,
        F::Element: Copy + PartialEq + Debug + Into<u128> + TryFrom<u128, Error: Debug>,
    {
        let check = |x: u128, y: u128, z: u128| {
            let [a, b, c] = [x, y, z].map(|v| F::Element::try_from(v).unwrap());
            let results = scalar_ops(field, a, b, c).map(Into::into);
            assert_eq!(results, reference(p, x, y, z), "x={x} y={y} z={z}");
        };
        let edges = edge_values(p);
        for &x in &edges {
            for &y in &edges {
                for &z in &edges {
                    check(x, y, z);
                }
            }
        }
        for _ in 0..5000 {
            let [x, y, z] = [(); 3].map(|_| rng.random_range(0..p));
            check(x, y, z);
        }
    }

    #[test]
    fn mersenne_scalar_ops_match_u128_reference() {
        let mut rng = StdRng::seed_from_u64(13);
        check_mersenne_field(
            &FiniteField::<Mersenne32>::new(Mersenne32::new()),
            Mersenne32::PRIME as u128,
            &mut rng,
        );
        check_mersenne_field(
            &FiniteField::<Mersenne64>::new(Mersenne64::new()),
            Mersenne64::PRIME as u128,
            &mut rng,
        );
    }
}
