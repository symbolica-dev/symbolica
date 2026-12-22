//! Several independent [Zp64] values per ring element, for evaluating the same
//! computation at several sample points at once. See [Zp64Lanes].

use std::fmt::{Display, Error, Formatter};

use rand::RngCore;

use super::{FiniteFieldCore, FiniteFieldElement, FiniteFieldSamplingPolicy, Zp64};
use crate::domains::integer::Integer;
use crate::domains::{
    InternalOrdering, PowerError, Ring, RingOps, RootRing, SampleableRing, Set,
    UniformlySampleableRing,
};
use crate::printer::{
    NumberOptions, NumberState, Printed,
    legacy::{PrintOptions, PrintState},
};

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use avx2 as backend;
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
use portable as backend;

/// `N` independent lanes of [Zp64] arithmetic in one ring element, i.e. the product
/// ring `(Z/pZ)^N` with lane-wise operations.
///
/// The main use is to evaluate the same expression at `N` sample points at once, for
/// example with Symbolica's `RingEvaluator::evaluate`: put sample point `i` in
/// lane `i` of every parameter, evaluate once, and read the result for point `i` from lane `i`.
/// Every lane uses the same Montgomery representation as [Zp64] (`R = 2^64`), so lane `i` of
/// each result is bit-identical to the [Zp64] result for point `i`.
///
/// [Zp64x4] and [Zp64x8] are the usual instances. `N` must be a positive multiple of 4; any
/// other `N` fails the build when the code is compiled (`cargo check` does not report it).
/// Eight lanes are usually faster per sample point than four, in particular with AVX2, where
/// the two independent 4-lane halves hide the latency of the vector multiplications.
///
/// # SIMD backend
///
/// The backend is selected at **compile time**:
/// - With AVX2 enabled for `x86_64`, for example with `RUSTFLAGS="-C target-cpu=native"` on a
///   CPU with AVX2 or with `RUSTFLAGS="-C target-feature=+avx2"`, the lanes are processed
///   four at a time in 256-bit vectors. The Montgomery multiplication is built from
///   32-bit `vpmuludq` partial products and supports every odd prime below `2^64`.
/// - Otherwise, including on ARM64, every lane is computed with scalar 64-bit Montgomery
///   arithmetic (`mul`/`umulh` on ARM64), using branch-free additions, subtractions and
///   reductions. There is no runtime CPU detection: a default `x86_64` build always uses this
///   backend, even on CPUs with AVX2.
///
/// [Zp64Lanes::BACKEND] reports which backend was compiled in.
///
/// # Inversion
///
/// An element is a unit iff every lane is a unit, i.e. iff every lane is nonzero when `p` is
/// prime. [Ring::try_inv] inverts all lanes together with Montgomery's batch inversion trick
/// (a single scalar inversion plus a few multiplications), and returns `None` for the whole
/// element if **any** lane is not invertible. An evaluation that divides by zero in a single
/// lane therefore fails for all lanes; evaluate those sample points again one by one with
/// [Zp64] to find the failing point and to keep the results of the others.
///
/// # Conditionals
///
/// [Ring::is_zero] and [Ring::is_one] are true only if they hold in **every** lane. Code that
/// branches on them makes one decision for all lanes, which is silently wrong for the lanes
/// that disagree. In particular, every evaluation of `if(cond, a, b)` in this ring branches
/// on `is_zero` of the condition: the `IfElse` and `Join` instructions of Symbolica's
/// `RingEvaluator::evaluate` as well as Symbolica's `AtomCore::evaluate_in_ring`.
/// The result is only correct if the condition is zero in all lanes or nonzero in all lanes.
/// Evaluate expressions with conditionals point by point with [Zp64] instead, unless the
/// condition is known to agree across all sample points.
///
/// The ring is not a [Field](crate::domains::Field) or a
/// [EuclideanDomain](crate::domains::EuclideanDomain), as it has zero divisors.
///
/// # Examples
///
/// Evaluate `x^2 + 1/x` at four points at once:
/// ```
/// use numerica::arith;
/// use numerica::domains::{
///     Ring,
///     finite_field::{FiniteFieldCore, Zp64, Zp64x4},
/// };
///
/// let field = Zp64::new(18446744073709551557);
/// let lanes = Zp64x4::from_field(field.clone());
///
/// let x = lanes.to_element([1, 2, 3, 4]);
/// // the lane ring is not a Field, so invert explicitly
/// let r = arith!(lanes, &x ^ 2 + lanes.try_inv(&x).unwrap());
///
/// for (i, xi) in [1, 2, 3, 4].into_iter().enumerate() {
///     let xi = field.to_element(xi);
///     assert_eq!(r.lane(i), arith!(field, &xi ^ 2 + &1 / &xi));
/// }
///
/// // a zero in any lane makes the inversion of the whole element fail
/// assert!(lanes.try_inv(&lanes.to_element([1, 0, 3, 4])).is_none());
/// ```
///
/// With Symbolica's expression evaluator, map the evaluator to the lane ring with
/// `into_ring_evaluator` and pass one lane element per parameter to `evaluate`. The
/// documentation of Symbolica's `RingEvaluator::evaluate` has an example.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Zp64Lanes<const N: usize> {
    field: Zp64,
    /// `p^-1 mod 2^64`, the negation of `field.m`. Used by the subtractive Montgomery reduction.
    inv_p: u64,
}

/// Four lanes of [Zp64]. See [Zp64Lanes].
pub type Zp64x4 = Zp64Lanes<4>;
/// Eight lanes of [Zp64]. See [Zp64Lanes].
pub type Zp64x8 = Zp64Lanes<8>;

/// An element of [Zp64Lanes]: `N` values in Montgomery form, with the same
/// representation as [`FiniteFieldElement<u64>`] in every lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C, align(32))]
pub struct Zp64LaneElement<const N: usize>(pub(crate) [u64; N]);

impl<const N: usize> Zp64LaneElement<N> {
    /// Create an element with `x` in every lane.
    #[inline]
    pub fn splat(x: &FiniteFieldElement<u64>) -> Self {
        Self([x.0; N])
    }

    /// Create an element from one [Zp64] element per lane.
    #[inline]
    pub fn from_lanes(lanes: [FiniteFieldElement<u64>; N]) -> Self {
        Self(lanes.map(|x| x.0))
    }

    /// Split the element into one [Zp64] element per lane.
    #[inline]
    pub fn to_lanes(&self) -> [FiniteFieldElement<u64>; N] {
        self.0.map(FiniteFieldElement)
    }

    /// Get lane `i` as a [Zp64] element.
    #[inline]
    pub fn lane(&self, i: usize) -> FiniteFieldElement<u64> {
        FiniteFieldElement(self.0[i])
    }

    /// Set lane `i` to the [Zp64] element `x`.
    #[inline]
    pub fn set_lane(&mut self, i: usize, x: FiniteFieldElement<u64>) {
        self.0[i] = x.0;
    }

    /// Get the underlying Montgomery representatives.
    #[inline]
    pub fn inner(&self) -> &[u64; N] {
        &self.0
    }

    /// Create an element from Montgomery representatives.
    /// Every value must be in the correct representation for the field, as for
    /// [FiniteFieldElement::from_inner].
    #[inline]
    pub fn from_inner(value: [u64; N]) -> Self {
        Self(value)
    }
}

/// Lexicographic order of the lanes, using the internal order of [`FiniteFieldElement<u64>`].
impl<const N: usize> InternalOrdering for Zp64LaneElement<N> {
    fn internal_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.cmp(&other.0)
    }
}

impl<const N: usize> Zp64Lanes<N> {
    const VALID_LANE_COUNT: () = assert!(
        N > 0 && N.is_multiple_of(4),
        "the number of lanes must be a positive multiple of 4"
    );

    /// The arithmetic backend compiled into this build: `"avx2"` or `"portable"`.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    pub const BACKEND: &'static str = "avx2";
    /// The arithmetic backend compiled into this build: `"avx2"` or `"portable"`.
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    pub const BACKEND: &'static str = "portable";

    /// Create `N` lanes of `Z/pZ` for an odd prime `p`, see [Zp64::new].
    pub fn new(p: u64) -> Self {
        Self::from_field(Zp64::new(p))
    }

    /// Create `N` lanes of the field `field`, sharing its Montgomery parameters.
    pub fn from_field(field: Zp64) -> Self {
        let () = Self::VALID_LANE_COUNT;
        let inv_p = field.m.wrapping_neg();
        debug_assert_eq!(field.p.wrapping_mul(inv_p), 1);
        Zp64Lanes { field, inv_p }
    }

    /// The field of a single lane.
    #[inline]
    pub fn field(&self) -> &Zp64 {
        &self.field
    }

    /// The prime `p`.
    #[inline]
    pub fn get_prime(&self) -> u64 {
        self.field.p
    }

    /// Convert one number in `[0, 2^64)` per lane to an element. See [FiniteFieldCore::to_element].
    #[inline]
    pub fn to_element(&self, a: [u64; N]) -> Zp64LaneElement<N> {
        Zp64LaneElement(a.map(|x| self.field.to_element(x).0))
    }

    /// Convert every lane of `a` to standard form `[0, p)`. See [FiniteFieldCore::from_element].
    #[inline]
    pub fn from_element(&self, a: &Zp64LaneElement<N>) -> [u64; N] {
        a.0.map(|x| self.field.from_element(&FiniteFieldElement(x)))
    }

    /// Lane-wise `x^k(p-1)` for `k > 0`: one in nonzero lanes and zero in zero lanes.
    fn fermat_power(&self, b: &Zp64LaneElement<N>) -> Zp64LaneElement<N> {
        let one = self.field.one.0;
        Zp64LaneElement(b.0.map(|x| if x == 0 { 0 } else { one }))
    }
}

impl<const N: usize> Display for Zp64Lanes<N> {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result<(), Error> {
        write!(f, " % {} ({} lanes)", self.field.p, N)
    }
}

impl<const N: usize> Set for Zp64Lanes<N> {
    type Element = Zp64LaneElement<N>;

    /// The product ring `(Z/pZ)^N` has `p^N` elements.
    fn size(&self) -> Option<Integer> {
        Some(Integer::from(self.field.p).pow(N as u64))
    }
}

impl<const N: usize> RingOps<Zp64LaneElement<N>> for Zp64Lanes<N> {
    #[inline(always)]
    fn add(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        Zp64LaneElement(backend::add(self.field.p, &a.0, &b.0))
    }

    #[inline(always)]
    fn sub(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        Zp64LaneElement(backend::sub(self.field.p, &a.0, &b.0))
    }

    #[inline(always)]
    fn mul(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        Zp64LaneElement(backend::mul(self.field.p, self.inv_p, &a.0, &b.0))
    }

    #[inline(always)]
    fn neg(&self, a: Self::Element) -> Self::Element {
        Zp64LaneElement(backend::neg(self.field.p, &a.0))
    }

    #[inline(always)]
    fn add_assign(&self, a: &mut Self::Element, b: Self::Element) {
        a.0 = backend::add(self.field.p, &a.0, &b.0);
    }

    #[inline(always)]
    fn sub_assign(&self, a: &mut Self::Element, b: Self::Element) {
        a.0 = backend::sub(self.field.p, &a.0, &b.0);
    }

    #[inline(always)]
    fn mul_assign(&self, a: &mut Self::Element, b: Self::Element) {
        a.0 = backend::mul(self.field.p, self.inv_p, &a.0, &b.0);
    }

    #[inline(always)]
    fn add_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        let bc = backend::mul(self.field.p, self.inv_p, &b.0, &c.0);
        a.0 = backend::add(self.field.p, &a.0, &bc);
    }

    #[inline(always)]
    fn sub_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        let bc = backend::mul(self.field.p, self.inv_p, &b.0, &c.0);
        a.0 = backend::sub(self.field.p, &a.0, &bc);
    }
}

impl<const N: usize> RingOps<&Zp64LaneElement<N>> for Zp64Lanes<N> {
    #[inline(always)]
    fn add(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        Zp64LaneElement(backend::add(self.field.p, &a.0, &b.0))
    }

    #[inline(always)]
    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        Zp64LaneElement(backend::sub(self.field.p, &a.0, &b.0))
    }

    #[inline(always)]
    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        Zp64LaneElement(backend::mul(self.field.p, self.inv_p, &a.0, &b.0))
    }

    #[inline(always)]
    fn neg(&self, a: &Self::Element) -> Self::Element {
        Zp64LaneElement(backend::neg(self.field.p, &a.0))
    }

    #[inline(always)]
    fn add_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        a.0 = backend::add(self.field.p, &a.0, &b.0);
    }

    #[inline(always)]
    fn sub_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        a.0 = backend::sub(self.field.p, &a.0, &b.0);
    }

    #[inline(always)]
    fn mul_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        a.0 = backend::mul(self.field.p, self.inv_p, &a.0, &b.0);
    }

    #[inline(always)]
    fn add_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        let bc = backend::mul(self.field.p, self.inv_p, &b.0, &c.0);
        a.0 = backend::add(self.field.p, &a.0, &bc);
    }

    #[inline(always)]
    fn sub_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        let bc = backend::mul(self.field.p, self.inv_p, &b.0, &c.0);
        a.0 = backend::sub(self.field.p, &a.0, &bc);
    }
}

impl<const N: usize> RootRing for Zp64Lanes<N> {
    fn try_root(&self, a: &Self::Element, n: u64) -> Result<Self::Element, PowerError> {
        let mut result = self.zero();
        for i in 0..N {
            result.set_lane(i, self.field.try_root(&a.lane(i), n)?);
        }
        Ok(result)
    }
}

impl<const N: usize> Ring for Zp64Lanes<N> {
    #[inline]
    fn zero(&self) -> Self::Element {
        Zp64LaneElement([0; N])
    }

    #[inline]
    fn one(&self) -> Self::Element {
        Zp64LaneElement([self.field.one.0; N])
    }

    /// Embed `n` in every lane.
    #[inline]
    fn nth(&self, n: impl Into<Integer>) -> Self::Element {
        Zp64LaneElement::splat(&self.field.nth(n))
    }

    /// Sample every lane independently.
    fn sample_integer<R: RngCore + ?Sized>(
        &self,
        rng: &mut R,
        range: std::ops::RangeInclusive<Integer>,
    ) -> Self::Element {
        Zp64LaneElement(std::array::from_fn(|_| {
            self.field.sample_integer(rng, range.clone()).0
        }))
    }

    /// Lane-wise power with a shared exponent. Every lane equals [Zp64::pow] of that lane,
    /// including `0^0 = 1`.
    #[inline]
    fn pow(&self, b: &Self::Element, mut e: u64) -> Self::Element {
        if e == 0 {
            return self.one();
        }

        // Zp64::pow reduces the exponent mod p - 1 for nonzero bases only. The reduction does
        // not change the result of nonzero lanes, and zero lanes stay zero as long as the
        // reduced exponent is positive.
        if self.field.is_prime && e >= self.field.p - 1 {
            e %= self.field.p - 1;
            if e == 0 {
                return self.fermat_power(b);
            }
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

    /// Return `true` iff every lane is zero.
    #[inline(always)]
    fn is_zero(&self, a: &Self::Element) -> bool {
        a.0.iter().fold(0, |acc, x| acc | x) == 0
    }

    /// Return `true` iff every lane is one.
    #[inline(always)]
    fn is_one(&self, a: &Self::Element) -> bool {
        let one = self.field.one.0;
        a.0.iter().fold(0, |acc, x| acc | (x ^ one)) == 0
    }

    fn one_is_gcd_unit() -> bool {
        true
    }

    fn characteristic(&self) -> Integer {
        self.field.p.into()
    }

    /// Invert every lane, or return `None` if any lane is not invertible.
    ///
    /// Uses Montgomery's batch inversion: lanes `j`, `j + 4`, `j + 8`, ... are multiplied
    /// together lane-wise, the four resulting products are combined into one, and a single
    /// scalar [Zp64] inversion of that product yields all inverses after a few more
    /// multiplications.
    #[inline]
    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        let (p, inv_p) = (self.field.p, self.inv_p);
        let (chunks, _) = a.0.as_chunks::<4>();

        // prefix[j] = chunks[0] * ... * chunks[j], lane-wise
        let mut prefix = [0; N];
        let (prefix, _) = prefix.as_chunks_mut::<4>();
        prefix[0] = chunks[0];
        for j in 1..chunks.len() {
            prefix[j] = backend::mul(p, inv_p, &prefix[j - 1], &chunks[j]);
        }

        // invert the four lanes of t = prefix[last] with one scalar inversion
        let t = prefix[chunks.len() - 1];
        let t01 = portable::mul_lane(p, inv_p, t[0], t[1]);
        let t012 = portable::mul_lane(p, inv_p, t01, t[2]);
        let t0123 = portable::mul_lane(p, inv_p, t012, t[3]);
        // the product of all lanes is a unit iff every lane is
        let mut inv = self.field.try_inv(&FiniteFieldElement(t0123))?.0;
        let t3_inv = portable::mul_lane(p, inv_p, inv, t012);
        inv = portable::mul_lane(p, inv_p, inv, t[3]);
        let t2_inv = portable::mul_lane(p, inv_p, inv, t01);
        inv = portable::mul_lane(p, inv_p, inv, t[2]);
        let t1_inv = portable::mul_lane(p, inv_p, inv, t[0]);
        let t0_inv = portable::mul_lane(p, inv_p, inv, t[1]);
        let mut prefix_inv = [t0_inv, t1_inv, t2_inv, t3_inv];

        let mut out = [0; N];
        let (out_chunks, _) = out.as_chunks_mut::<4>();
        for j in (1..chunks.len()).rev() {
            out_chunks[j] = backend::mul(p, inv_p, &prefix_inv, &prefix[j - 1]);
            prefix_inv = backend::mul(p, inv_p, &prefix_inv, &chunks[j]);
        }
        out_chunks[0] = prefix_inv;

        Some(Zp64LaneElement(out))
    }

    /// Compute `a * b^-1`, or return `None` if any lane of `b` is not invertible (zero, for a
    /// prime `p`).
    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        self.try_inv(b).map(|b_inv| self.mul(a, &b_inv))
    }

    /// Format the element as `[a, b, ...]`, with every lane formatted as by [Zp64].
    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        self.write_element(element, &NumberOptions::from(opts), state.into(), f)
            .map(|v| v.suppressed_unit)
    }
}

impl<const N: usize> Zp64Lanes<N> {
    pub(crate) fn write_element(
        &self,
        value: &Zp64LaneElement<N>,
        opts: &NumberOptions,
        state: NumberState,
        out: &mut dyn std::fmt::Write,
    ) -> Result<Printed<()>, std::fmt::Error> {
        if state.suppress_one && self.is_one(value) {
            return state.write_unit(false, out);
        }
        if state.signed {
            out.write_char('+')?;
        }
        out.write_char('[')?;
        for i in 0..N {
            if i != 0 {
                out.write_str(", ")?;
            }
            self.field()
                .representative(&value.lane(i), opts.symmetric_finite_field)
                .write_integer(opts, NumberState::default(), out)?;
        }
        out.write_char(']')?;
        Ok(Printed::shown(()))
    }
}

impl<const N: usize> SampleableRing for Zp64Lanes<N> {
    type SamplingPolicy = FiniteFieldSamplingPolicy;

    /// Sample every lane independently according to `policy`.
    ///
    /// Note that [SampleableRing::sample_nonzero] only excludes the zero element, i.e. the
    /// result may still contain zero lanes.
    fn sample<R: RngCore + ?Sized>(
        &self,
        rng: &mut R,
        policy: &Self::SamplingPolicy,
    ) -> Self::Element {
        Zp64LaneElement(std::array::from_fn(|_| self.field.sample(rng, policy).0))
    }
}

impl<const N: usize> UniformlySampleableRing for Zp64Lanes<N> {
    fn uniform_sampling_policy(&self) -> Self::SamplingPolicy {
        FiniteFieldSamplingPolicy::Full
    }
}

/// Scalar Montgomery arithmetic per lane, for all odd `p < 2^64`.
///
/// It produces the same canonical representatives in `[0, p)` as `Zp64`, but every reduction
/// is branch-free: a branch on `a + b >= p` is mispredicted about half of the time on random
/// data.
mod portable {
    /// `x mod p` for a 128-bit two's complement value `x` in `[-p, p)`.
    ///
    /// The high half of `x` is all ones iff `x < 0`, which gives the mask for the correction
    /// by `p` without a comparison. LLVM turns a select on a borrow (`a.overflowing_sub(b)`)
    /// into a conditional branch in loops such as the expression evaluator's on `x86_64`,
    /// whereas this form compiles to `sub`, `sbb`, `and`, `add` (`subs`, `ngc`, `and`, `add`
    /// on ARM64).
    #[inline(always)]
    fn reduce_signed(p: u64, x: u128) -> u64 {
        (x as u64).wrapping_add(p & (x >> 64) as u64)
    }

    /// `a + b mod p` for `a, b < p`.
    #[inline(always)]
    pub(super) fn add_lane(p: u64, a: u64, b: u64) -> u64 {
        // Computing a + b - p as one 128-bit expression also keeps the SLP vectorizer from
        // splitting it into 64-bit vector and scalar parts on x86_64 without AVX2, which is
        // slower than scalar code.
        reduce_signed(p, (a as u128 + b as u128).wrapping_sub(p as u128))
    }

    /// `a - b mod p` for `a, b < p`.
    #[inline(always)]
    pub(super) fn sub_lane(p: u64, a: u64, b: u64) -> u64 {
        reduce_signed(p, (a as u128).wrapping_sub(b as u128))
    }

    /// `-a mod p` for `a < p`.
    #[inline(always)]
    pub(super) fn neg_lane(p: u64, a: u64) -> u64 {
        reduce_signed(p, 0u128.wrapping_sub(a as u128))
    }

    /// The Montgomery product `a b 2^-64 mod p` for `a, b < p`, with `inv_p = p^-1 mod 2^64`.
    ///
    /// This is the subtractive form of the reduction in `Zp64`: with
    /// `m = lo(a b) p^-1 mod 2^64`, `m p` and `a b` have the same low 64 bits, so
    /// `(a b - m p) / 2^64 = hi(a b) - hi(m p)` exactly. Both terms are below `p`.
    #[inline(always)]
    pub(super) fn mul_lane(p: u64, inv_p: u64, a: u64, b: u64) -> u64 {
        let t = a as u128 * b as u128;
        let m = (t as u64).wrapping_mul(inv_p);
        let mp_hi = ((m as u128 * p as u128) >> 64) as u64;
        reduce_signed(p, (t >> 64).wrapping_sub(mp_hi as u128))
    }

    // The lane loops below are plain loops rather than `std::array::from_fn`, which is not
    // always inlined completely.

    #[inline(always)]
    #[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
    pub(super) fn add<const N: usize>(p: u64, a: &[u64; N], b: &[u64; N]) -> [u64; N] {
        let mut r = *a;
        for (r, b) in r.iter_mut().zip(b) {
            *r = add_lane(p, *r, *b);
        }
        r
    }

    #[inline(always)]
    #[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
    pub(super) fn sub<const N: usize>(p: u64, a: &[u64; N], b: &[u64; N]) -> [u64; N] {
        let mut r = *a;
        for (r, b) in r.iter_mut().zip(b) {
            *r = sub_lane(p, *r, *b);
        }
        r
    }

    #[inline(always)]
    #[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
    pub(super) fn neg<const N: usize>(p: u64, a: &[u64; N]) -> [u64; N] {
        let mut r = *a;
        for r in &mut r {
            *r = neg_lane(p, *r);
        }
        r
    }

    #[inline(always)]
    #[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
    pub(super) fn mul<const N: usize>(p: u64, inv_p: u64, a: &[u64; N], b: &[u64; N]) -> [u64; N] {
        let mut r = *a;
        for (r, b) in r.iter_mut().zip(b) {
            *r = mul_lane(p, inv_p, *r, *b);
        }
        r
    }
}

/// AVX2 arithmetic on four lanes per 256-bit vector, for all odd `p < 2^64`.
///
/// Compiled only when AVX2 is enabled at compile time, so that the kernels inline into
/// generic code such as the expression evaluator's loop. The results are bit-identical
/// to the `portable` kernels.
///
/// The intrinsics are called in `unsafe` blocks because they are `#[target_feature]`
/// functions, which are unsafe to call from functions without that attribute even if the
/// feature is enabled for the whole build. Since this module is only compiled with AVX2
/// enabled, every call is sound.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2 {
    use std::arch::x86_64::*;

    #[inline(always)]
    fn splat(x: u64) -> __m256i {
        unsafe { _mm256_set1_epi64x(x as i64) }
    }

    #[inline(always)]
    fn load(x: &[u64; 4]) -> __m256i {
        // SAFETY: `x` is valid for reading 32 bytes, and the load has no alignment requirement.
        unsafe { _mm256_loadu_si256(x.as_ptr().cast()) }
    }

    #[inline(always)]
    fn store(x: &mut [u64; 4], v: __m256i) {
        // SAFETY: `x` is valid for writing 32 bytes, and the store has no alignment requirement.
        unsafe { _mm256_storeu_si256(x.as_mut_ptr().cast(), v) }
    }

    /// Lane-wise unsigned `a > b`, as all ones or all zeros. AVX2 only compares signed
    /// integers, and flipping the sign bits maps the unsigned order to the signed one.
    #[inline(always)]
    fn gt_unsigned(a: __m256i, b: __m256i) -> __m256i {
        let sign = splat(1 << 63);
        unsafe { _mm256_cmpgt_epi64(_mm256_xor_si256(a, sign), _mm256_xor_si256(b, sign)) }
    }

    /// The high 64 bits of `a k`, with `k_hi = k >> 32` in every lane.
    #[inline(always)]
    fn mul_hi(a: __m256i, k: __m256i, k_hi: __m256i) -> __m256i {
        unsafe {
            let a_hi = _mm256_srli_epi64::<32>(a);
            let ll = _mm256_mul_epu32(a, k);
            let lh = _mm256_mul_epu32(a, k_hi);
            let hl = _mm256_mul_epu32(a_hi, k);
            let hh = _mm256_mul_epu32(a_hi, k_hi);
            let mid = _mm256_add_epi64(lh, _mm256_srli_epi64::<32>(ll));
            let mid2 = _mm256_add_epi64(hl, _mm256_and_si256(mid, splat(u32::MAX as u64)));
            _mm256_add_epi64(
                hh,
                _mm256_add_epi64(_mm256_srli_epi64::<32>(mid), _mm256_srli_epi64::<32>(mid2)),
            )
        }
    }

    #[inline(always)]
    fn add4(p: __m256i, a: __m256i, b: __m256i) -> __m256i {
        unsafe {
            // a + b - p = a - (p - b) with p - b in (0, p], which borrows iff a + b < p.
            let p_minus_b = _mm256_sub_epi64(p, b);
            let d = _mm256_sub_epi64(a, p_minus_b);
            _mm256_add_epi64(d, _mm256_and_si256(gt_unsigned(p_minus_b, a), p))
        }
    }

    #[inline(always)]
    fn sub4(p: __m256i, a: __m256i, b: __m256i) -> __m256i {
        unsafe {
            let d = _mm256_sub_epi64(a, b);
            _mm256_add_epi64(d, _mm256_and_si256(gt_unsigned(b, a), p))
        }
    }

    #[inline(always)]
    fn neg4(p: __m256i, a: __m256i) -> __m256i {
        unsafe {
            let d = _mm256_sub_epi64(p, a);
            _mm256_andnot_si256(_mm256_cmpeq_epi64(a, _mm256_setzero_si256()), d)
        }
    }

    /// The Montgomery product `a b 2^-64 mod p`, with the subtractive reduction of
    /// `portable::mul_lane`.
    #[inline(always)]
    fn mul4(p: u64, inv_p: u64, a: __m256i, b: __m256i) -> __m256i {
        unsafe {
            // a b from four 32 x 32 -> 64-bit products (`vpmuludq` reads the low 32 bits of a lane)
            let a_hi = _mm256_srli_epi64::<32>(a);
            let b_hi = _mm256_srli_epi64::<32>(b);
            let ll = _mm256_mul_epu32(a, b);
            let lh = _mm256_mul_epu32(a, b_hi);
            let hl = _mm256_mul_epu32(a_hi, b);
            let hh = _mm256_mul_epu32(a_hi, b_hi);
            let mid = _mm256_add_epi64(lh, _mm256_srli_epi64::<32>(ll));
            let mid2 = _mm256_add_epi64(hl, _mm256_and_si256(mid, splat(u32::MAX as u64)));
            let t_hi = _mm256_add_epi64(
                hh,
                _mm256_add_epi64(_mm256_srli_epi64::<32>(mid), _mm256_srli_epi64::<32>(mid2)),
            );

            // lo(a b) = lo32(ll) + lo32(mid2) 2^32, so m = lo(a b) p^-1 mod 2^64 follows from
            // three more 32-bit products without assembling lo(a b)
            let (q, q_hi) = (splat(inv_p), splat(inv_p >> 32));
            let m = _mm256_add_epi64(
                _mm256_mul_epu32(ll, q),
                _mm256_slli_epi64::<32>(_mm256_add_epi64(
                    _mm256_mul_epu32(ll, q_hi),
                    _mm256_mul_epu32(mid2, q),
                )),
            );

            let vp = splat(p);
            let mp_hi = mul_hi(m, vp, splat(p >> 32));
            let d = _mm256_sub_epi64(t_hi, mp_hi);
            _mm256_add_epi64(d, _mm256_and_si256(gt_unsigned(mp_hi, t_hi), vp))
        }
    }

    #[inline(always)]
    pub(super) fn add<const N: usize>(p: u64, a: &[u64; N], b: &[u64; N]) -> [u64; N] {
        let vp = splat(p);
        let mut r = [0; N];
        let (r_chunks, _) = r.as_chunks_mut::<4>();
        let ((a, _), (b, _)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
        for i in 0..N / 4 {
            store(&mut r_chunks[i], add4(vp, load(&a[i]), load(&b[i])));
        }
        r
    }

    #[inline(always)]
    pub(super) fn sub<const N: usize>(p: u64, a: &[u64; N], b: &[u64; N]) -> [u64; N] {
        let vp = splat(p);
        let mut r = [0; N];
        let (r_chunks, _) = r.as_chunks_mut::<4>();
        let ((a, _), (b, _)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
        for i in 0..N / 4 {
            store(&mut r_chunks[i], sub4(vp, load(&a[i]), load(&b[i])));
        }
        r
    }

    #[inline(always)]
    pub(super) fn neg<const N: usize>(p: u64, a: &[u64; N]) -> [u64; N] {
        let vp = splat(p);
        let mut r = [0; N];
        let (r_chunks, _) = r.as_chunks_mut::<4>();
        let (a, _) = a.as_chunks::<4>();
        for i in 0..N / 4 {
            store(&mut r_chunks[i], neg4(vp, load(&a[i])));
        }
        r
    }

    #[inline(always)]
    pub(super) fn mul<const N: usize>(p: u64, inv_p: u64, a: &[u64; N], b: &[u64; N]) -> [u64; N] {
        let mut r = [0; N];
        let (r_chunks, _) = r.as_chunks_mut::<4>();
        let ((a, _), (b, _)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
        for i in 0..N / 4 {
            store(&mut r_chunks[i], mul4(p, inv_p, load(&a[i]), load(&b[i])));
        }
        r
    }
}

#[cfg(test)]
mod test {
    use rand::{Rng, SeedableRng, rngs::StdRng};

    use super::{Zp64LaneElement, Zp64Lanes, Zp64x4, Zp64x8, backend, portable};
    use crate::domains::finite_field::{
        FiniteFieldCore, FiniteFieldElement, FiniteFieldSamplingPolicy, Zp64,
    };
    use crate::domains::integer::Integer;
    use crate::domains::{
        Field, InternalOrdering, Ring, RingOps, SampleableRing, Set, UniformlySampleableRing,
    };
    use crate::printer::legacy::{PrintOptions, PrintState};

    /// Small primes, and large primes below and above `2^62`, `2^63` and close to `2^64`.
    const PRIMES: [u64; 7] = [
        3,
        5,
        65537,
        4611686018427388039,
        9223372036854775783,
        18336275865588989953,
        18446744073709551557,
    ];

    type Fe = FiniteFieldElement<u64>;

    /// Montgomery representatives of edge values: the standard-form values 0, 1, 2, p - 1,
    /// p - 2 and (p -+ 1) / 2 (`p / 2` and `p / 2 + 1` for odd p), and raw representatives
    /// that stress the reduction, such as 2^32 (whose square has a zero low half) and values
    /// around 2^63.
    fn edge_values(field: &Zp64) -> Vec<u64> {
        let p = field.get_prime();
        let mut v = vec![];
        for x in [0, 1, 2, p - 1, p - 2, p / 2, p / 2 + 1] {
            v.push(field.to_element(x).0);
        }
        for x in [
            0,
            1,
            2,
            p - 1,
            p - 2,
            p / 2,
            p / 2 + 1,
            (1 << 32) - 1,
            1 << 32,
            (1 << 32) + 1,
            (1 << 63) - 1,
            1 << 63,
            (1 << 63) + 1,
        ] {
            if x < p {
                v.push(x);
            }
        }
        v.sort_unstable();
        v.dedup();
        v
    }

    /// A random lane vector, mixing edge values and uniform values.
    fn random_lanes<const N: usize>(rng: &mut StdRng, p: u64, edges: &[u64]) -> [u64; N] {
        std::array::from_fn(|_| {
            if rng.random_bool(0.25) {
                edges[rng.random_range(0..edges.len())]
            } else {
                rng.random_range(0..p)
            }
        })
    }

    /// All ordered pairs of edge values, packed into lane vectors, together with all lane
    /// rotations so that every pair appears in every lane.
    fn edge_pairs<const N: usize>(edges: &[u64]) -> Vec<([u64; N], [u64; N])> {
        let pairs: Vec<(u64, u64)> = edges
            .iter()
            .flat_map(|&x| edges.iter().map(move |&y| (x, y)))
            .collect();
        let mut out = vec![];
        for chunk in pairs.chunks(N) {
            let a: [u64; N] = std::array::from_fn(|i| chunk[i % chunk.len()].0);
            let b: [u64; N] = std::array::from_fn(|i| chunk[i % chunk.len()].1);
            for r in 0..N {
                let (mut a, mut b) = (a, b);
                a.rotate_left(r);
                b.rotate_left(r);
                out.push((a, b));
            }
        }
        out
    }

    fn assert_lanes<const N: usize>(
        name: &str,
        ring: &Zp64Lanes<N>,
        result: Zp64LaneElement<N>,
        a: &[u64; N],
        b: &[u64; N],
        expected: impl Fn(Fe, Fe) -> Fe,
    ) {
        for i in 0..N {
            assert_eq!(
                result.0[i],
                expected(Fe::from_inner(a[i]), Fe::from_inner(b[i])).0,
                "{name} differs from Zp64 in lane {i}: p = {}, a = {a:?}, b = {b:?}, result = {result:?}",
                ring.get_prime(),
            );
        }
    }

    /// Check every operation lane by lane against Zp64.
    fn check_ops<const N: usize>(ring: &Zp64Lanes<N>, a: [u64; N], b: [u64; N]) {
        let field = ring.field();
        let (x, y) = (Zp64LaneElement(a), Zp64LaneElement(b));

        assert_lanes("add", ring, ring.add(&x, &y), &a, &b, |u, v| {
            field.add(u, v)
        });
        assert_lanes("add", ring, ring.add(x, y), &a, &b, |u, v| field.add(u, v));
        assert_lanes("sub", ring, ring.sub(&x, &y), &a, &b, |u, v| {
            field.sub(u, v)
        });
        assert_lanes("sub", ring, ring.sub(x, y), &a, &b, |u, v| field.sub(u, v));
        assert_lanes("mul", ring, ring.mul(&x, &y), &a, &b, |u, v| {
            field.mul(u, v)
        });
        assert_lanes("mul", ring, ring.mul(x, y), &a, &b, |u, v| field.mul(u, v));
        assert_lanes("neg", ring, ring.neg(&x), &a, &b, |u, _| field.neg(u));
        assert_lanes("neg", ring, ring.neg(y), &b, &a, |u, _| field.neg(u));

        let mut r = x;
        ring.add_assign(&mut r, &y);
        assert_lanes("add_assign", ring, r, &a, &b, |u, v| field.add(u, v));
        let mut r = x;
        ring.add_assign(&mut r, y);
        assert_lanes("add_assign", ring, r, &a, &b, |u, v| field.add(u, v));
        let mut r = x;
        ring.sub_assign(&mut r, &y);
        assert_lanes("sub_assign", ring, r, &a, &b, |u, v| field.sub(u, v));
        let mut r = x;
        ring.sub_assign(&mut r, y);
        assert_lanes("sub_assign", ring, r, &a, &b, |u, v| field.sub(u, v));
        let mut r = x;
        ring.mul_assign(&mut r, &y);
        assert_lanes("mul_assign", ring, r, &a, &b, |u, v| field.mul(u, v));
        let mut r = x;
        ring.mul_assign(&mut r, y);
        assert_lanes("mul_assign", ring, r, &a, &b, |u, v| field.mul(u, v));

        let mut r = x;
        ring.add_mul_assign(&mut r, &x, &y);
        assert_lanes("add_mul_assign", ring, r, &a, &b, |u, v| {
            field.add(u, field.mul(u, v))
        });
        let mut r = y;
        ring.add_mul_assign(&mut r, y, x);
        assert_lanes("add_mul_assign", ring, r, &a, &b, |u, v| {
            field.add(v, field.mul(v, u))
        });
        let mut r = x;
        ring.sub_mul_assign(&mut r, &y, &y);
        assert_lanes("sub_mul_assign", ring, r, &a, &b, |u, v| {
            field.sub(u, field.mul(v, v))
        });
        let mut r = y;
        ring.sub_mul_assign(&mut r, x, y);
        assert_lanes("sub_mul_assign", ring, r, &a, &b, |u, v| {
            field.sub(v, field.mul(u, v))
        });

        let expected_inv: Option<Vec<Fe>> = b
            .iter()
            .map(|v| field.try_inv(&Fe::from_inner(*v)))
            .collect();
        match (ring.try_inv(&y), &expected_inv) {
            (Some(r), Some(_)) => {
                assert_lanes("try_inv", ring, r, &a, &b, |_, v| field.inv(&v));
                let q = ring.try_div(&x, &y).unwrap();
                assert_lanes("try_div", ring, q, &a, &b, |u, v| field.div(&u, &v));
            }
            (None, None) => assert!(ring.try_div(&x, &y).is_none()),
            (r, e) => panic!(
                "try_inv mismatch: p = {}, b = {b:?}: {r:?} vs {e:?}",
                field.get_prime()
            ),
        }

        assert_eq!(ring.is_zero(&x), a.iter().all(|v| *v == 0));
        assert_eq!(ring.is_one(&x), a.iter().all(|v| *v == field.one().0));
    }

    fn check_pow<const N: usize>(ring: &Zp64Lanes<N>, a: [u64; N], rng: &mut StdRng) {
        let field = ring.field();
        let p = field.get_prime();
        let x = Zp64LaneElement(a);
        let random = rng.random::<u64>() >> rng.random_range(0..64);
        for e in [
            0,
            1,
            2,
            3,
            p - 2,
            p - 1,
            p,
            (p - 1).saturating_mul(2),
            (p - 1).saturating_mul(2).saturating_add(1),
            u64::MAX - 1,
            u64::MAX,
            random,
        ] {
            assert_lanes(
                &format!("pow e = {e}"),
                ring,
                ring.pow(&x, e),
                &a,
                &a,
                |u, _| field.pow(&u, e),
            );
        }
    }

    fn check_field<const N: usize>(field: Zp64, random_cases: usize) {
        let ring = Zp64Lanes::<N>::from_field(field.clone());
        let p = field.get_prime();
        let edges = edge_values(&field);
        let mut rng = StdRng::seed_from_u64(p ^ ((N as u64) << 56));

        for (a, b) in edge_pairs::<N>(&edges) {
            check_ops(&ring, a, b);
            check_pow(&ring, a, &mut rng);
        }

        for _ in 0..random_cases {
            let a = random_lanes::<N>(&mut rng, p, &edges);
            let b = random_lanes::<N>(&mut rng, p, &edges);
            check_ops(&ring, a, b);
            check_pow(&ring, a, &mut rng);
        }
    }

    #[test]
    fn lane_ops_match_zp64() {
        for p in PRIMES {
            check_field::<4>(Zp64::new(p), 2000);
            check_field::<8>(Zp64::new(p), 2000);
        }
    }

    #[test]
    fn lane_ops_match_zp64_non_prime_modulus() {
        for n in [15, 3 * 65537, (1 << 63) + 1, u64::MAX] {
            check_field::<4>(Zp64::new_non_prime(n), 500);
            check_field::<8>(Zp64::new_non_prime(n), 500);
        }
    }

    #[test]
    fn twelve_lanes() {
        check_field::<12>(Zp64::new(PRIMES[5]), 500);
    }

    /// The compiled backend and the portable kernels agree on all lane positions. In an AVX2
    /// build, this compares the AVX2 kernels with the portable ones.
    #[test]
    fn backends_agree() {
        for p in PRIMES {
            let field = Zp64::new(p);
            let inv_p = field.m.wrapping_neg();
            let edges = edge_values(&field);
            let mut rng = StdRng::seed_from_u64(p);
            let mut cases = edge_pairs::<8>(&edges);
            for _ in 0..5000 {
                cases.push((
                    random_lanes(&mut rng, p, &edges),
                    random_lanes(&mut rng, p, &edges),
                ));
            }
            for (a, b) in cases {
                assert_eq!(backend::add(p, &a, &b), portable::add(p, &a, &b));
                assert_eq!(backend::sub(p, &a, &b), portable::sub(p, &a, &b));
                assert_eq!(backend::neg(p, &a), portable::neg(p, &a));
                assert_eq!(
                    backend::mul(p, inv_p, &a, &b),
                    portable::mul(p, inv_p, &a, &b)
                );
                for i in 0..8 {
                    let (u, v) = (Fe::from_inner(a[i]), Fe::from_inner(b[i]));
                    assert_eq!(portable::add_lane(p, a[i], b[i]), field.add(u, v).0);
                    assert_eq!(portable::sub_lane(p, a[i], b[i]), field.sub(u, v).0);
                    assert_eq!(portable::neg_lane(p, a[i]), field.neg(u).0);
                    assert_eq!(portable::mul_lane(p, inv_p, a[i], b[i]), field.mul(u, v).0);
                }
            }
        }
    }

    #[test]
    fn batch_inversion() {
        for p in PRIMES {
            let field = Zp64::new(p);
            let ring = Zp64x8::from_field(field.clone());
            let mut rng = StdRng::seed_from_u64(p);
            let nonzero = |rng: &mut StdRng| field.to_element(rng.random_range(1..p));

            for _ in 0..200 {
                // repeated lanes
                let x = nonzero(&mut rng);
                let inv = ring.try_inv(&Zp64LaneElement::splat(&x)).unwrap();
                assert_eq!(inv, Zp64LaneElement::splat(&field.inv(&x)));

                // lanes equal to one, mixed with others
                let mut lanes: [Fe; 8] = std::array::from_fn(|_| nonzero(&mut rng));
                for i in (0..8).step_by(2) {
                    lanes[i] = field.one();
                }
                let inv = ring.try_inv(&Zp64LaneElement::from_lanes(lanes)).unwrap();
                assert_eq!(inv.to_lanes(), lanes.map(|x| field.inv(&x)));

                // a single zero lane in any position makes the whole inversion fail
                let lanes: [Fe; 8] = std::array::from_fn(|_| nonzero(&mut rng));
                for i in 0..8 {
                    let mut x = Zp64LaneElement::from_lanes(lanes);
                    x.set_lane(i, field.zero());
                    assert!(ring.try_inv(&x).is_none());
                    assert!(ring.try_div(&ring.one(), &x).is_none());
                }
            }

            assert_eq!(ring.try_inv(&ring.one()), Some(ring.one()));
            assert!(ring.try_inv(&ring.zero()).is_none());
        }
    }

    #[test]
    fn conversions() {
        let field = Zp64::new(PRIMES[6]);
        let p = field.get_prime();
        let ring = Zp64x4::from_field(field.clone());
        assert_eq!(ring, Zp64x4::new(p));
        assert_eq!(ring.field(), &field);
        assert_eq!(ring.get_prime(), p);

        let values = [0, 1, p - 1, u64::MAX];
        let x = ring.to_element(values);
        assert_eq!(x.to_lanes(), values.map(|v| field.to_element(v)));
        assert_eq!(ring.from_element(&x), [0, 1, p - 1, u64::MAX % p]);
        assert_eq!(Zp64LaneElement::from_lanes(x.to_lanes()), x);
        assert_eq!(Zp64LaneElement::from_inner(*x.inner()), x);
        for (i, v) in values.into_iter().enumerate() {
            assert_eq!(x.lane(i), field.to_element(v));
        }

        let mut y = Zp64LaneElement::splat(&field.to_element(7));
        assert_eq!(ring.from_element(&y), [7; 4]);
        y.set_lane(2, field.to_element(9));
        assert_eq!(ring.from_element(&y), [7, 7, 9, 7]);

        assert_eq!(ring.zero(), ring.to_element([0; 4]));
        assert_eq!(ring.one(), ring.to_element([1; 4]));
        assert_eq!(ring.nth(-3), ring.to_element([p - 3; 4]));
        let large = Integer::from(u64::MAX) * Integer::from(u64::MAX);
        assert_eq!(
            ring.nth(large.clone()),
            Zp64LaneElement::splat(&field.nth(large))
        );
    }

    #[test]
    fn ring_properties() {
        let ring = Zp64x4::new(65537);
        assert_eq!(ring.characteristic(), Integer::from(65537));
        assert_eq!(ring.size(), Some(Integer::from(65537).pow(4)));
        assert_eq!(Zp64x8::new(5).size(), Some(Integer::from(390625)));
        assert!(Zp64x4::one_is_gcd_unit());

        assert!(ring.is_zero(&ring.zero()));
        assert!(ring.is_one(&ring.one()));
        assert!(!ring.is_zero(&ring.to_element([0, 0, 1, 0])));
        assert!(!ring.is_one(&ring.to_element([1, 1, 1, 0])));

        let a = ring.to_element([1, 2, 3, 4]);
        let b = ring.to_element([1, 2, 4, 3]);
        assert_eq!(a.internal_cmp(&b), a.inner().cmp(b.inner()));
        assert_eq!(a.internal_cmp(&a), std::cmp::Ordering::Equal);

        assert_eq!(ring.to_string(), " % 65537 (4 lanes)");
    }

    #[test]
    fn sampling_is_independent_per_lane() {
        let ring = Zp64x8::new(PRIMES[6]);
        let field = ring.field();
        let mut rng = StdRng::seed_from_u64(3);
        let not_splat = |x: &Zp64LaneElement<8>| x.0.iter().any(|v| *v != x.0[0]);

        // whether each sampling method ever gave different lanes: sample_integer,
        // sample_small_integer, sample(Full), sample(Range), sample_uniform
        let mut distinct = [false; 5];
        for _ in 0..10 {
            let x = ring.sample_integer(&mut rng, Integer::from(10)..=Integer::from(1000000));
            assert!(
                ring.from_element(&x)
                    .iter()
                    .all(|v| (10..=1000000).contains(v))
            );
            distinct[0] |= not_splat(&x);

            let x = ring.sample_small_integer(&mut rng, -5..=5);
            for v in x.to_lanes() {
                let v = field.to_symmetric_integer(&v).to_i64();
                assert!(v.is_some_and(|v| (-5..=5).contains(&v)), "{v:?}");
            }
            distinct[1] |= not_splat(&x);

            let x = ring.sample(&mut rng, &FiniteFieldSamplingPolicy::Full);
            distinct[2] |= not_splat(&x);

            let x = ring.sample(&mut rng, &(3..7).into());
            assert!(ring.from_element(&x).iter().all(|v| (3..7).contains(v)));
            distinct[3] |= not_splat(&x);

            let x = ring.sample_uniform(&mut rng);
            distinct[4] |= not_splat(&x);
        }
        assert_eq!(distinct, [true; 5]);
    }

    #[test]
    fn format() {
        let ring = Zp64x4::new(65537);
        let x = ring.to_element([0, 1, 2, 65536]);
        assert_eq!(format!("{}", ring.printer(&x)), "[0, 1, 2, 65536]");
        assert_eq!(format!("{:+}", ring.printer(&x)), "+[0, 1, 2, 65536]");

        let opts = PrintOptions {
            symmetric_representation_for_finite_field: true,
            ..PrintOptions::default()
        };
        let mut s = String::new();
        opts.write_element(&ring, &x, PrintState::new(), &mut s)
            .unwrap();
        assert_eq!(s, "[0, 1, 2, -1]");
    }
}
