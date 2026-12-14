use std::{
    cmp::Ordering,
    fmt::{self, Debug, Display, Formatter, LowerExp},
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign},
};

use rand::Rng;

use super::{
    Constructible, ElementaryFunctions, FixedPrecision, Float, Magnitude, Numeric, RealScalar,
    RoundingDirection, Scalar,
};
use crate::domains::{InternalOrdering, integer::Integer, rational::Rational};

const TOP: u64 = 1 << 63;
const MIN_EXPONENT: i32 = 1 - (1 << 30);
const MAX_EXPONENT: i32 = (1 << 30) - 1;

// Only borrow native GMP storage when its layout matches [u64; N].
// Bound the native kernels to small operands with stack-sized scratch.
#[cfg(any(feature = "integer-gmp", feature = "float-mpfr"))]
const HAVE_GMP_LIMBS: bool =
    gmp_mpfr_sys::gmp::limb_t::BITS == 64 && gmp_mpfr_sys::gmp::NAIL_BITS == 0;

/// Error returned by checked [`FixedFloat`] arithmetic and conversions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixedFloatError {
    /// The rounded binary exponent exceeded [`FixedFloat::EXP_MAX`].
    Overflow(i64),
    /// The rounded binary exponent fell below [`FixedFloat::EXP_MIN`].
    Underflow(i64),
    /// Division by zero was attempted.
    DivisionByZero,
    /// A non-finite floating-point value (NaN or infinity) cannot be represented.
    NonFinite,
    /// The input lies outside the real domain of the operation (e.g., `sqrt` of a negative value).
    InvalidDomain,
}

impl Display for FixedFloatError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overflow(exp) => write!(
                f,
                "FixedFloat exponent {exp} exceeds EXP_MAX ({})",
                MAX_EXPONENT
            ),
            Self::Underflow(exp) => write!(
                f,
                "FixedFloat exponent {exp} is below EXP_MIN ({})",
                MIN_EXPONENT
            ),
            Self::DivisionByZero => f.write_str("FixedFloat division by zero"),
            Self::NonFinite => {
                f.write_str("cannot represent non-finite floating-point value in FixedFloat")
            }
            Self::InvalidDomain => {
                f.write_str("input outside the real domain of FixedFloat operation")
            }
        }
    }
}

impl std::error::Error for FixedFloatError {}

// Only consult this flag on the cold error path. Ordinary Rust operators
// retain their panic messages outside an explicitly guarded evaluation.
thread_local! {
    static CATCH_ARITHMETIC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

// Distinguish operator failures from an unrelated panic_any(FixedFloatError).
struct ArithmeticFailure(FixedFloatError);

#[cold]
#[inline(never)]
fn unwrap_or_panic(err: FixedFloatError) -> ! {
    if CATCH_ARITHMETIC.get() {
        // Unwind directly to the guard without invoking the global panic hook.
        std::panic::resume_unwind(Box::new(ArithmeticFailure(err)));
    }
    panic!("{err}")
}

/// A stack-allocated binary floating-point number with `N` 64-bit significand limbs.
///
/// Use [`Float128`], [`Float192`], or [`Float256`] for common widths. Other
/// positive limb counts use the same arithmetic. Storage and temporary
/// buffers grow with `N`. Use [`Float`] for very large or runtime precisions.
///
/// ```
/// use numerica::domains::float::{FixedFloat, Float192};
///
/// let x: FixedFloat<3> = Float192::from_u64(2);
/// let root = x.try_sqrt().unwrap();
/// assert_eq!(root.to_float().prec(), 192);
/// assert_eq!(root.to_f64(), 2.0_f64.sqrt());
/// ```
///
/// Nonzero values represent `(-1)^neg * m * 2^(exp - 64*N)`, where `m` is a
/// normalized little-endian unsigned significand (`m[N-1] >> 63 == 1`),
/// placing the magnitude in `[2^(exp - 1), 2^exp)`. Zero has the unique
/// canonical representation `m == [0; N]`, `exp == 0`, `neg == false`.
///
/// The exponent is guarded to the MPFR default range
/// `[EXP_MIN, EXP_MAX] = [1 - 2^30, 2^30 - 1]`. Every arithmetic operation
/// (`add`, `sub`, `mul`, `div`, `sqrt`) and conversion rounds to nearest with
/// ties broken to even. The five basic operations run without allocation.
/// General real powers and transcendental functions use the selected
/// multi-precision backend. [`Numeric::pow`] uses repeated squaring, which
/// rounds each multiplication. Use [`FixedFloat::try_powf`] for a single rounding.
///
/// Checked methods (`try_add`, `try_sub`, `try_mul`, `try_div`, `try_inv`,
/// `try_sqrt`, `try_powf`, `try_from_f64`, `try_from_integer_scaled`, `try_from_rational`,
/// `try_from_float`) return [`FixedFloatError`] on overflow, underflow,
/// division by zero, or non-finite inputs. Operators panic on these errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FixedFloat<const N: usize> {
    m: [u64; N],
    exp: i32,
    neg: bool,
}

#[cfg(feature = "serde")]
impl<const N: usize> serde::Serialize for FixedFloat<N>
where
    [u64; N]: serde::Serialize,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        (self.m, self.exp, self.neg).serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, const N: usize> serde::Deserialize<'de> for FixedFloat<N>
where
    [u64; N]: serde::Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let (m, exp, neg) = <([u64; N], i32, bool)>::deserialize(deserializer)?;
        let value = Self { m, exp, neg };
        if value.is_valid() {
            Ok(value)
        } else {
            Err(serde::de::Error::custom(
                "invalid FixedFloat representation",
            ))
        }
    }
}

#[cfg(feature = "bincode")]
impl<const N: usize> bincode::Encode for FixedFloat<N> {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> Result<(), bincode::error::EncodeError> {
        (self.m, self.exp, self.neg).encode(encoder)
    }
}

#[cfg(feature = "bincode")]
impl<'de, Context, const N: usize> bincode::BorrowDecode<'de, Context> for FixedFloat<N> {
    fn borrow_decode<D: bincode::de::BorrowDecoder<'de, Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        bincode::Decode::decode(decoder)
    }
}

#[cfg(feature = "bincode")]
impl<Context, const N: usize> bincode::Decode<Context> for FixedFloat<N> {
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let (m, exp, neg) = <([u64; N], i32, bool)>::decode(decoder)?;
        let value = Self { m, exp, neg };
        if value.is_valid() {
            Ok(value)
        } else {
            Err(bincode::error::DecodeError::Other(
                "invalid FixedFloat representation",
            ))
        }
    }
}

/// 128-bit significand (about 38 decimal digits).
pub type Float128 = FixedFloat<2>;
/// 192-bit significand (about 57 decimal digits).
pub type Float192 = FixedFloat<3>;
/// 256-bit significand (about 77 decimal digits).
pub type Float256 = FixedFloat<4>;
/// Backwards-compatible name for fixed-precision arithmetic errors.
pub use FixedFloatError as Float256Error;

impl<const N: usize> Default for FixedFloat<N> {
    fn default() -> Self {
        Self::ZERO
    }
}

impl<const N: usize> FixedFloat<N> {
    /// Significand precision in bits. A nonzero width is required, and
    /// precision-dependent exponent thresholds must fit into an i32.
    pub const BITS: u32 = {
        assert!(N > 0 && N <= (i32::MAX as usize - 32) / 64);
        (64 * N) as u32
    };

    const fn top_limb(top: u64) -> [u64; N] {
        let mut m = [0; N];
        m[N - 1] = top;
        m
    }

    // For these four constants none of the discarded prefixes is exactly
    // halfway. The leading bit of the first discarded limb decides rounding.
    const fn constant_prefix(value: Float256) -> Self {
        let mut m = [0; N];
        let mut i = 0;
        while i < N {
            m[i] = value.m[4 - N + i];
            i += 1;
        }
        if N < 4 {
            let guard = value.m[3 - N];
            assert!(guard != TOP);
            if guard > TOP {
                m[0] += 1;
            }
        }
        Self {
            m,
            exp: value.exp,
            neg: false,
        }
    }
}

macro_rules! short_constants {
    ($n:literal) => {
        impl FixedFloat<$n> {
            /// Circle constant.
            pub const PI: Self = Self::constant_prefix(Float256::PI);
            /// Euler's number.
            pub const E: Self = Self::constant_prefix(Float256::E);
            /// Euler–Mascheroni constant.
            pub const EULER: Self = Self::constant_prefix(Float256::EULER);
            /// Golden ratio.
            pub const PHI: Self = Self::constant_prefix(Float256::PHI);
        }
    };
}
short_constants!(1);
short_constants!(2);
short_constants!(3);

impl FixedFloat<4> {
    /// Correctly rounded 256-bit representation of $\pi$.
    pub const PI: Self = Self {
        m: [
            0x020b_bea6_3b13_9b22,
            0x2902_4e08_8a67_cc74,
            0xc4c6_628b_80dc_1cd1,
            0xc90f_daa2_2168_c234,
        ],
        exp: 2,
        neg: false,
    };

    /// Correctly rounded 256-bit representation of Euler's number $e$.
    pub const E: Self = Self {
        m: [
            0xa9e1_3641_1464_33fc,
            0xd8b9_c583_ce2d_3695,
            0xafdc_5620_273d_3cf1,
            0xadf8_5458_a2bb_4a9a,
        ],
        exp: 2,
        neg: false,
    };

    /// Correctly rounded 256-bit representation of the Euler-Mascheroni constant $\gamma$.
    pub const EULER: Self = Self {
        m: [
            0x0c03_df34_709a_ffbe,
            0xa1ce_cc3a_f65c_c019,
            0xd1be_3f81_0152_cb56,
            0x93c4_67e3_7db0_c7a4,
        ],
        exp: 0,
        neg: false,
    };

    /// Correctly rounded 256-bit representation of the golden ratio $\varphi = (1 + \sqrt{5}) / 2$.
    pub const PHI: Self = Self {
        m: [
            0xfc36_3508_e860_c74b,
            0x0841_13b5_f9d1_3928,
            0xf9ce_6030_2e76_e41a,
            0xcf1b_bcdc_bfa5_3e0a,
        ],
        exp: 1,
        neg: false,
    };
}

impl<const N: usize> FixedFloat<N> {
    /// Run a generic calculation that uses infallible FixedFloat operators,
    /// returning their arithmetic errors so the caller can retry in another
    /// domain. Other panics propagate. Requires unwinding panic support.
    pub fn catch_arithmetic<T>(
        f: impl FnOnce() -> T + std::panic::UnwindSafe,
    ) -> Result<T, FixedFloatError> {
        let previous = CATCH_ARITHMETIC.replace(true);
        let result = std::panic::catch_unwind(f);
        CATCH_ARITHMETIC.set(previous);
        match result {
            Ok(value) => Ok(value),
            Err(payload) => match payload.downcast::<ArithmeticFailure>() {
                Ok(error) => Err(error.0),
                Err(payload) => std::panic::resume_unwind(payload),
            },
        }
    }

    /// Exact zero.
    pub const ZERO: Self = Self {
        m: Self::top_limb(0),
        exp: 0,
        neg: false,
    };

    /// Exact one.
    pub const ONE: Self = Self {
        m: Self::top_limb(TOP),
        exp: 1,
        neg: false,
    };

    /// Smallest admissible binary exponent (matches MPFR's default `emin`):
    /// magnitudes are `>= 2^(EXP_MIN - 1)`.
    pub const EXP_MIN: i32 = MIN_EXPONENT;

    /// Largest admissible binary exponent (matches MPFR's default `emax`):
    /// magnitudes are `< 2^EXP_MAX`.
    pub const EXP_MAX: i32 = MAX_EXPONENT;

    /// Smallest positive representable value (`2^(EXP_MIN - 1)`).
    pub const MIN_POSITIVE: Self = Self {
        m: Self::top_limb(TOP),
        exp: Self::EXP_MIN,
        neg: false,
    };

    /// Largest finite representable value (`(1 - 2^-BITS) * 2^EXP_MAX`).
    pub const MAX: Self = Self {
        m: {
            assert!(N > 0);
            [u64::MAX; N]
        },
        exp: Self::EXP_MAX,
        neg: false,
    };

    /// Construct a [`FixedFloat`] from raw parts after validating all representation invariants.
    pub const fn try_from_parts(m: [u64; N], exp: i32, neg: bool) -> Option<Self> {
        let candidate = Self { m, exp, neg };
        if candidate.is_valid() {
            Some(candidate)
        } else {
            None
        }
    }

    /// Return the normalized little-endian significand limbs (`[0; N]` for zero).
    #[inline(always)]
    pub const fn significand(&self) -> [u64; N] {
        self.m
    }

    /// Return the binary exponent `exp` such that `|self| in [2^(exp - 1), 2^exp)` (`0` for zero).
    #[inline(always)]
    pub const fn exponent(&self) -> i32 {
        self.exp
    }

    /// Return whether this value is strictly negative.
    #[inline(always)]
    pub const fn is_negative(&self) -> bool {
        self.neg
    }

    /// Return whether this value is exact zero.
    #[inline(always)]
    pub const fn is_zero(&self) -> bool {
        // Canonical invariant: nonzero values have the top bit of m[N-1] set; zero has m == [0; N].
        self.m[N - 1] == 0
    }

    /// Return whether all internal invariants hold (normalized significand, guarded exponent,
    /// canonical zero).
    #[inline]
    pub const fn is_valid(&self) -> bool {
        if N == 0 {
            return false;
        }
        if self.m[N - 1] == 0 {
            let mut i = 0;
            while i < N - 1 {
                if self.m[i] != 0 {
                    return false;
                }
                i += 1;
            }
            return self.exp == 0 && !self.neg;
        }
        (self.m[N - 1] & TOP) != 0 && self.exp >= Self::EXP_MIN && self.exp <= Self::EXP_MAX
    }

    /// Return `-self`.
    #[inline(always)]
    pub const fn neg(self) -> Self {
        if self.is_zero() {
            return self;
        }
        Self {
            m: self.m,
            exp: self.exp,
            neg: !self.neg,
        }
    }

    /// Return `|self|`.
    #[inline(always)]
    pub const fn abs(self) -> Self {
        Self {
            m: self.m,
            exp: self.exp,
            neg: false,
        }
    }

    /// Compare `|self|` with `|other|`.
    #[inline]
    pub fn cmp_abs(&self, other: &Self) -> Ordering {
        match (self.is_zero(), other.is_zero()) {
            (true, true) => return Ordering::Equal,
            (true, false) => return Ordering::Less,
            (false, true) => return Ordering::Greater,
            (false, false) => {}
        }
        match self.exp.cmp(&other.exp) {
            Ordering::Equal => {}
            ord => return ord,
        }
        cmp_limbs(&self.m, &other.m)
    }

    /// Round a normalized significand with one extra limb below it.
    #[inline(always)]
    fn rounded(
        mut m: [u64; N],
        guard: u64,
        sticky: bool,
        mut exp: i64,
        neg: bool,
    ) -> Result<Self, FixedFloatError> {
        debug_assert!(m[N - 1] & TOP != 0);
        if (guard > TOP || (guard == TOP && (sticky || m[0] & 1 != 0))) && increment(&mut m) {
            m[N - 1] = TOP;
            exp += 1;
        }
        if exp > i64::from(Self::EXP_MAX) {
            return Err(FixedFloatError::Overflow(exp));
        }
        if exp < i64::from(Self::EXP_MIN) {
            return Err(FixedFloatError::Underflow(exp));
        }
        Ok(Self {
            m,
            exp: exp as i32,
            neg,
        })
    }

    /// Align the smaller operand. Return the shifted significand, the next
    /// limb and whether any bits below that limb were discarded.
    #[inline(always)]
    fn align(mut m: [u64; N], d: usize) -> ([u64; N], u64, bool) {
        if N == 4 {
            let ([guard, x0, x1, x2, x3], sticky) = shr5_from4([m[0], m[1], m[2], m[3]], d as u32);
            m[0] = x0;
            m[1] = x1;
            m[2] = x2;
            m[3] = x3;
            return (m, guard, sticky);
        }
        let words = d / 64;
        let bits = d % 64;
        // A sub-limb shift is common during polynomial evaluation.
        if words == 0 {
            if bits == 0 {
                return (m, 0, false);
            }
            let guard = m[0] << (64 - bits);
            shift_right(&mut m, bits, 0);
            return (m, guard, false);
        }
        if N < 5 {
            Self::align_words(m, words, bits)
        } else {
            Self::align_wide(m, words, bits)
        }
    }

    // Keep the variable-length copy off the common sub-limb shift path
    // for wide operands. LLVM can inline and fold it for small widths.
    #[inline(never)]
    fn align_wide(m: [u64; N], words: usize, bits: usize) -> ([u64; N], u64, bool) {
        Self::align_words(m, words, bits)
    }

    #[inline(always)]
    fn align_words(mut m: [u64; N], words: usize, bits: usize) -> ([u64; N], u64, bool) {
        let mut guard = m[words - 1];
        let mut sticky = m[..words - 1].iter().any(|&v| v != 0);
        m.copy_within(words.., 0);
        m[N - words..].fill(0);
        if bits != 0 {
            sticky |= guard << (64 - bits) != 0;
            guard = (guard >> bits) | (m[0] << (64 - bits));
            shift_right(&mut m, bits, 0);
        }
        (m, guard, sticky)
    }

    // Keep the wide shifts out of the common path.
    #[inline(never)]
    fn normalize_wide_sum(m: &mut [u64; N], guard: u64, sub: bool) -> (u64, i64) {
        Self::normalize_sum(m, guard, sub)
    }

    #[inline(always)]
    fn normalize_sum(m: &mut [u64; N], mut guard: u64, sub: bool) -> (u64, i64) {
        let mut exp = 0;
        if sub {
            // Whole-limb cancellation requires d <= 1, so there is no
            // unknown tail. The operands were unequal, hence some bit remains.
            if m[N - 1] == 0 {
                let leading = m.iter().rev().take_while(|&&x| x == 0).count();
                m.copy_within(..N - leading, leading);
                m[..leading - 1].fill(0);
                m[leading - 1] = guard;
                guard = 0;
                exp -= 64 * leading as i64;
            }
            let shift = m[N - 1].leading_zeros();
            if shift != 0 {
                shift_left(m, shift, guard);
                guard <<= shift;
                exp -= i64::from(shift);
            }
        } else {
            guard = (guard >> 1) | (m[0] << 63);
            shift_right(m, 1, TOP);
            exp += 1;
        }

        (guard, exp)
    }

    // Called only for native, nail-free 64-bit GMP limbs. m starts at
    // zero, including the high words left vacant by a whole-limb shift.
    #[cfg(any(feature = "integer-gmp", feature = "float-mpfr"))]
    #[inline(always)]
    fn align_and_add_gmp(
        m: &mut [u64; N],
        a: &[u64; N],
        b: &[u64; N],
        d: usize,
        sub: bool,
    ) -> (u64, bool, bool) {
        use gmp_mpfr_sys::gmp;

        assert!(HAVE_GMP_LIMBS && N > 0);
        let mut guard = 0;
        let mut sticky = false;
        let mut ptr = m.as_mut_ptr().cast();
        let words = d / 64;
        let bits = d % 64;
        let n = N - words;
        let mut y = b.as_ptr().cast();
        if d != 0 {
            if words > 0 {
                guard = b[words - 1];
                sticky = b[..words - 1].iter().any(|&x| x != 0);
            }
            if bits != 0 {
                sticky |= guard << (64 - bits) != 0;
                guard >>= bits;
                if n > 0 {
                    // SAFETY: The disjoint slices have n > 0 limbs available,
                    // and the shift count is in 1..64.
                    guard |= unsafe {
                        gmp::mpn_rshift(ptr, b[words..].as_ptr().cast(), n as _, bits as _) as u64
                    };
                }
            } else {
                m[..n].copy_from_slice(&b[words..]);
                // Reborrow after the slice copy.
                ptr = m.as_mut_ptr().cast();
            }
            y = ptr;
        }
        // SAFETY: N > 0 and all three arrays have N limbs. GMP
        // permits y to equal the output exactly. a is disjoint.
        let carry = if sub {
            unsafe {
                gmp::mpn_sub_n(ptr, a.as_ptr().cast(), y, N as _);
            }
            // Borrow from the integer part for a nonzero discarded tail.
            if guard != 0 || sticky {
                decrement(m);
            }
            false
        } else {
            // SAFETY: Same buffers and overlap rules as mpn_sub_n.
            unsafe { gmp::mpn_add_n(ptr, a.as_ptr().cast(), y, N as _) != 0 }
        };
        (guard, sticky, carry)
    }

    #[inline(always)]
    fn add_limbs(m: &mut [u64; N], a: &[u64; N], b: &[u64; N]) -> bool {
        let mut carry = 0;
        for (i, limb) in m.iter_mut().enumerate() {
            let sum = u128::from(a[i]) + u128::from(b[i]) + carry;
            *limb = sum as u64;
            carry = sum >> 64;
        }
        carry != 0
    }

    // Write a +/- (b >> d) into the zeroed output. The guard and sticky
    // bits describe the discarded part of b before applying the sign.
    #[inline(always)]
    fn align_and_add(
        m: &mut [u64; N],
        a: &[u64; N],
        b: &[u64; N],
        d: usize,
        sub: bool,
    ) -> (u64, bool, bool) {
        // GMP pays off sooner for whole-limb shifts. For nearby exponents
        // the fused loop below wins through about eleven limbs.
        #[cfg(any(feature = "integer-gmp", feature = "float-mpfr"))]
        if HAVE_GMP_LIMBS && (N >= 12 || (N >= 7 && (d == 0 || d >= 64))) {
            return Self::align_and_add_gmp(m, a, b, d, sub);
        }
        if N < 7 || d >= 64 {
            let (aligned, guard, sticky) = Self::align(*b, d);
            if sub {
                let mut borrow = guard != 0 || sticky;
                for i in 0..N {
                    (m[i], borrow) = sub_borrow(a[i], aligned[i], borrow);
                }
                return (guard, sticky, false);
            }
            return (guard, sticky, Self::add_limbs(m, a, &aligned));
        }
        // Fuse the shift into the carry chain. For subtraction add the
        // ones' complement and one, unless the low tail borrows that one.
        let guard = if d == 0 { 0 } else { b[0] << (64 - d) };
        let mask = 0u64.wrapping_sub(u64::from(sub));
        let mut carry = u128::from(sub && guard == 0);
        for i in 0..N {
            let x = if d == 0 {
                b[i]
            } else if i == N - 1 {
                b[i] >> d
            } else {
                (b[i] >> d) | (b[i + 1] << (64 - d))
            };
            let t = u128::from(a[i]) + u128::from(x ^ mask) + carry;
            m[i] = t as u64;
            carry = t >> 64;
        }
        (guard, false, carry != 0)
    }

    // Nonzero operands with |a| >= |b| (strict for subtraction).
    #[inline(always)]
    fn sum_mag(a: &Self, b: &Self, neg: bool, sub: bool) -> Result<Self, FixedFloatError> {
        let d = (a.exp - b.exp) as usize;
        // Immediately below a power of two the spacing is half as large.
        if d > Self::BITS as usize + usize::from(sub) {
            return Ok(Self { neg, ..*a });
        }
        let mut m = [0; N];
        let (mut guard, mut sticky, carry) = Self::align_and_add(&mut m, &a.m, &b.m, d, sub);
        let mut exp = i64::from(a.exp);
        if sub {
            guard = guard.wrapping_neg().wrapping_sub(u64::from(sticky));
        }
        let normalize = if sub { m[N - 1] < TOP } else { carry };
        if normalize {
            sticky |= !sub && guard & 1 != 0;
            let (g, delta) = if N < 7 {
                Self::normalize_sum(&mut m, guard, sub)
            } else {
                Self::normalize_wide_sum(&mut m, guard, sub)
            };
            exp += delta;
            guard = g;
        }
        Self::rounded(m, guard, sticky, exp, neg)
    }

    #[inline(always)]
    fn add_signed(&self, rhs: &Self, subtract: bool) -> Result<Self, FixedFloatError> {
        let neg = rhs.neg ^ subtract;
        if rhs.is_zero() {
            return Ok(*self);
        }
        if self.is_zero() {
            return Ok(Self { neg, ..*rhs });
        }
        // Small widths benefit from specializing the sign at each call.
        // For wider values order the references once to avoid duplicating
        // the carry chains and spilling the significands to the stack.
        if N < 7 {
            if self.neg == neg {
                return if self.exp >= rhs.exp {
                    Self::sum_mag(self, rhs, neg, false)
                } else {
                    Self::sum_mag(rhs, self, neg, false)
                };
            }
            return match self.cmp_abs(rhs) {
                Ordering::Equal => Ok(Self::ZERO),
                Ordering::Greater => Self::sum_mag(self, rhs, self.neg, true),
                Ordering::Less => Self::sum_mag(rhs, self, neg, true),
            };
        }
        // Equal exponents and signs guarantee a carry, with only one
        // discarded bit. Avoid both alignment and a separate normalization call.
        if N < 12 && self.exp == rhs.exp && self.neg == neg {
            let mut m = [0; N];
            let carry = Self::add_limbs(&mut m, &self.m, &rhs.m);
            debug_assert!(carry);
            let guard = m[0] << 63;
            shift_right(&mut m, 1, TOP);
            return Self::rounded(m, guard, false, i64::from(self.exp) + 1, neg);
        }
        let different = self.neg != neg;
        let swap = if different && self.exp == rhs.exp {
            match cmp_limbs(&self.m, &rhs.m) {
                Ordering::Equal => return Ok(Self::ZERO),
                Ordering::Greater => false,
                Ordering::Less => true,
            }
        } else {
            self.exp < rhs.exp
        };
        let (a, b, neg) = if swap {
            (rhs, self, neg)
        } else {
            (self, rhs, self.neg)
        };
        Self::sum_mag(a, b, neg, different)
    }

    /// Correctly rounded checked addition (`self + rhs`).
    #[inline(always)]
    pub fn try_add(self, rhs: Self) -> Result<Self, FixedFloatError> {
        self.add_signed(&rhs, false)
    }

    /// Correctly rounded checked subtraction (`self - rhs`).
    #[inline(always)]
    pub fn try_sub(self, rhs: Self) -> Result<Self, FixedFloatError> {
        self.add_signed(&rhs, true)
    }

    /// Correctly rounded checked multiplication (`self * rhs`).
    #[inline(always)]
    pub fn try_mul(self, rhs: Self) -> Result<Self, FixedFloatError> {
        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::ZERO);
        }
        let [lo, mut hi] = if N >= 6 {
            high_product(&self.m, &rhs.m)
        } else {
            full_product(self.m, rhs.m)
        };
        let mut exp = i64::from(self.exp) + i64::from(rhs.exp);
        let mut guard = lo[N - 1];
        let sticky = lo[..N - 1].iter().any(|&x| x != 0);
        if hi[N - 1] & TOP == 0 {
            shift_left(&mut hi, 1, guard);
            guard <<= 1;
            exp -= 1;
        }
        Self::rounded(hi, guard, sticky, exp, self.neg != rhs.neg)
    }

    /// Correctly rounded checked division (`self / rhs`).
    pub fn try_div(self, rhs: Self) -> Result<Self, FixedFloatError> {
        if rhs.is_zero() {
            return Err(FixedFloatError::DivisionByZero);
        }
        if self.is_zero() {
            return Ok(Self::ZERO);
        }
        // Normalize A/B into [1, 2) and remove the leading one. When
        // doubling A, its high carry cancels the borrow from subtracting B.
        let integer = cmp_limbs(&self.m, &rhs.m) != Ordering::Less;
        let mut rem = self.m;
        if !integer {
            shift_left(&mut rem, 1, 0);
        }
        sub_assign_limbs(&mut rem, &rhs.m, false);
        // The N fractional limbs include a guard bit. Restore the leading
        // one and use the exact remainder to distinguish halfway cases.
        let (mut m, rem) = divide_fraction(rem, &rhs.m);
        let guard = m[0] << 63;
        shift_right(&mut m, 1, TOP);
        let sticky = rem.iter().any(|&x| x != 0);
        let exp = i64::from(self.exp) - i64::from(rhs.exp) + i64::from(integer);
        Self::rounded(m, guard, sticky, exp, self.neg != rhs.neg)
    }

    /// Correctly rounded checked multiplicative inverse (`1 / self`).
    #[inline]
    pub fn try_inv(self) -> Result<Self, FixedFloatError> {
        Self::ONE.try_div(self)
    }

    /// Correctly rounded checked square root (`sqrt(self)`).
    pub fn try_sqrt(self) -> Result<Self, FixedFloatError> {
        if self.is_zero() {
            return Ok(Self::ZERO);
        }
        if self.neg {
            return Err(FixedFloatError::InvalidDomain);
        }
        let exp = i64::from(self.exp);
        let out_exp = (exp + 1).div_euclid(2);
        let even = (exp & 1) == 0;

        // Scale the radicand to a 2N-limb integer whose square root has
        // exactly N limbs. Keep the halves separate on stable Rust.
        let mut high = self.m;
        let mut low = [0; N];
        if !even {
            low[N - 1] = high[0] << 63;
            shift_right(&mut high, 1, 0);
        }
        #[cfg(any(feature = "integer-gmp", feature = "float-mpfr"))]
        if N <= 32 && HAVE_GMP_LIMBS {
            use gmp_mpfr_sys::gmp;

            let mut radicand = [low, high];
            let mut root = [0u64; N];
            let ptr = radicand.as_mut_ptr().cast();
            // SAFETY: HAVE_GMP_LIMBS ensures identical limb layouts. GMP
            // permits the 2N-limb radicand (nonzero high limb) to receive
            // the remainder in place. The disjoint root has N limbs.
            let len = unsafe { gmp::mpn_sqrtrem(root.as_mut_ptr().cast(), ptr, ptr, (2 * N) as _) }
                as usize;
            // (q + 1/2)^2 = q^2 + q + 1/4. Round up iff remainder > q.
            let up = len > N || (len == N && cmp_limbs(&radicand[0], &root) == Ordering::Greater);
            return Self::rounded(root, if up { u64::MAX } else { 0 }, false, out_exp, false);
        }
        let scaled = Self {
            m: self.m,
            exp: if even { 2 } else { 1 },
            neg: false,
        };
        let r = scaled.reciprocal_sqrt_approx()?;
        let y = scaled.try_mul(r)?;
        let mut q = match y.exp {
            1 => y.m,
            2.. => [u64::MAX; N],
            _ => Self::ONE.m,
        };
        loop {
            let [square_lo, square_hi] = full_product(q, q);
            let mut rem_lo = low;
            let mut rem_hi = high;
            let borrow = sub_assign_limbs(&mut rem_lo, &square_lo, false);
            if sub_assign_limbs(&mut rem_hi, &square_hi, borrow) {
                decrement(&mut q);
                continue;
            }
            // q is normalized, so 2q+1 occupies N+1 limbs. If the
            // remainder reaches it, (q+1)^2 still fits.
            if rem_hi.iter().any(|&x| x != 0) {
                let mut next = q;
                shift_left(&mut next, 1, TOP);
                if rem_hi[1..].iter().any(|&x| x != 0)
                    || rem_hi[0] > 1
                    || cmp_limbs(&rem_lo, &next) != Ordering::Less
                {
                    increment(&mut q);
                    continue;
                }
            } else if cmp_limbs(&rem_lo, &q) != Ordering::Greater {
                return Ok(Self {
                    m: q,
                    exp: out_exp as i32,
                    neg: false,
                });
            }
            // (q + 1/2)^2 = q^2 + q + 1/4. An integer radicand
            // cannot tie, and the remainder is strictly larger than q.
            return Self::rounded(q, TOP, true, out_exp, false);
        }
    }

    // Approximate 1/sqrt(self) on [1,4). Increase the working precision
    // along with the accuracy of the Newton iterate. Only the final
    // integer residual, computed in try_sqrt, decides rounding.
    fn reciprocal_sqrt_approx(self) -> Result<Self, FixedFloatError> {
        let (mut r, mut bits) = match N {
            1..=4 => (Self::from_f64(1.0 / self.to_f64().sqrt()), 50),
            // Keep more than half the target bits at each transition.
            // This leaves room for truncation and rounding of the seed.
            5 => self.sqrt_seed::<3>()?,
            6..=9 => self.sqrt_seed::<5>()?,
            10..=17 => self.sqrt_seed::<9>()?,
            18..=33 => self.sqrt_seed::<17>()?,
            _ => self.sqrt_seed::<33>()?,
        };
        let three = Self::from_u64(3);
        while bits < Self::BITS {
            let square = self.try_mul(r.try_mul(r)?)?;
            let mut factor = Self::sum_mag(&three, &square, false, true)?;
            factor.exp -= 1;
            r = r.try_mul(factor)?;
            bits *= 2;
        }
        Ok(r)
    }

    fn sqrt_seed<const M: usize>(self) -> Result<(Self, u32), FixedFloatError> {
        let short = FixedFloat::<M> {
            m: self.m[N - M..].try_into().unwrap(),
            exp: self.exp,
            neg: false,
        };
        let seed = short.reciprocal_sqrt_approx()?;
        let mut m = [0; N];
        m[N - M..].copy_from_slice(&seed.m);
        Ok((
            Self {
                m,
                exp: seed.exp,
                neg: false,
            },
            FixedFloat::<M>::BITS - 4,
        ))
    }

    /// Correctly rounded `(-1)^neg * mag * 2^-shift` from little-endian 64-bit magnitude limbs.
    pub fn try_from_limbs_scaled(
        mag: &[u64],
        neg: bool,
        shift: i64,
    ) -> Result<Self, FixedFloatError> {
        let mut n = mag.len();
        while n > 0 && mag[n - 1] == 0 {
            n -= 1;
        }
        if n == 0 {
            return Ok(Self::ZERO);
        }
        let bits = i64::try_from(n)
            .ok()
            .and_then(|n| n.checked_mul(64))
            .map(|b| b - i64::from(mag[n - 1].leading_zeros()))
            .ok_or(FixedFloatError::Overflow(i64::MAX))?;
        let exp = bits.saturating_sub(shift);
        if exp > i64::from(Self::EXP_MAX) {
            return Err(FixedFloatError::Overflow(exp));
        }
        if exp < i64::from(Self::EXP_MIN) - 1 {
            return Err(FixedFloatError::Underflow(exp));
        }

        let mut src = mag[..n].iter().rev().copied();
        let mut m = [0; N];
        for dst in m.iter_mut().rev() {
            *dst = src.next().unwrap_or(0);
        }
        let mut guard = src.next().unwrap_or(0);
        let shift = m[N - 1].leading_zeros();
        if shift != 0 {
            shift_left(&mut m, shift, guard);
            guard <<= shift;
        }
        let sticky = guard == TOP && src.any(|x| x != 0);
        Self::rounded(m, guard, sticky, exp, neg)
    }

    /// Correctly rounded checked conversion of `value * 2^-shift`.
    pub fn try_from_integer_scaled(value: &Integer, shift: i64) -> Result<Self, FixedFloatError> {
        match value {
            Integer::Single(v) => {
                let mag = [v.unsigned_abs()];
                Self::try_from_limbs_scaled(&mag, *v < 0, shift)
            }
            Integer::Double(d) => {
                let v = d.get();
                let a = v.unsigned_abs();
                let mag = [a as u64, (a >> 64) as u64];
                Self::try_from_limbs_scaled(&mag, v < 0, shift)
            }
            Integer::Large(l) => {
                #[cfg(all(feature = "integer-gmp", target_pointer_width = "64", not(windows)))]
                {
                    let raw = l.as_raw();
                    Self::try_from_limbs_scaled(raw.as_limbs(), raw.is_negative(), shift)
                }
                #[cfg(all(
                    feature = "integer-gmp",
                    not(all(target_pointer_width = "64", not(windows)))
                ))]
                {
                    let raw = l.as_raw();
                    let limbs: Vec<u64> = raw.to_digits(rug::integer::Order::Lsf);
                    Self::try_from_limbs_scaled(&limbs, raw.is_negative(), shift)
                }
                #[cfg(feature = "integer-malachite")]
                {
                    use malachite_base::num::conversion::traits::PowerOf2Digits;
                    let raw = l.as_raw();
                    let limbs: Vec<u64> = raw.unsigned_abs_ref().to_power_of_2_digits_asc(64);
                    Self::try_from_limbs_scaled(&limbs, l.is_negative(), shift)
                }
            }
        }
    }

    /// Correctly rounded conversion of `value * 2^-shift`.
    ///
    /// Panics if the rounded exponent falls outside `[EXP_MIN, EXP_MAX]`.
    #[inline]
    pub fn from_integer_scaled(value: &Integer, shift: i64) -> Self {
        Self::try_from_integer_scaled(value, shift).unwrap_or_else(|e| unwrap_or_panic(e))
    }

    /// Exact conversion from an `i64`.
    #[inline]
    pub const fn from_i64(value: i64) -> Self {
        if value == 0 {
            return Self::ZERO;
        }
        let mag = value.unsigned_abs();
        let lz = mag.leading_zeros();
        Self {
            m: Self::top_limb(mag << lz),
            exp: 64 - lz as i32,
            neg: value < 0,
        }
    }

    /// Exact conversion from a `u64`.
    #[inline]
    pub const fn from_u64(value: u64) -> Self {
        if value == 0 {
            return Self::ZERO;
        }
        let lz = value.leading_zeros();
        Self {
            m: Self::top_limb(value << lz),
            exp: 64 - lz as i32,
            neg: false,
        }
    }

    /// Exact conversion from a finite `f64`. Returns [`Err(FixedFloatError::NonFinite)`] for NaN or
    /// infinity. Both `+0.0` and `-0.0` map to canonical [`FixedFloat::ZERO`].
    #[inline]
    pub fn try_from_f64(value: f64) -> Result<Self, FixedFloatError> {
        if !value.is_finite() {
            return Err(FixedFloatError::NonFinite);
        }
        if value == 0.0 {
            return Ok(Self::ZERO);
        }
        let bits = value.to_bits();
        let neg = (bits >> 63) != 0;
        let biased_exp = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        if biased_exp == 0 {
            // Subnormal: value = frac * 2^-1074.
            let lz = frac.leading_zeros();
            Ok(Self {
                m: Self::top_limb(frac << lz),
                exp: -1010 - lz as i32,
                neg,
            })
        } else {
            Ok(Self {
                m: Self::top_limb(TOP | (frac << 11)),
                exp: biased_exp - 1022,
                neg,
            })
        }
    }

    /// Exact conversion from a finite `f64`.
    ///
    /// Panics if `value` is NaN or infinite.
    #[inline]
    pub fn from_f64(value: f64) -> Self {
        Self::try_from_f64(value).unwrap_or_else(|e| unwrap_or_panic(e))
    }

    /// Correctly rounded conversion to IEEE-754 `f64` (round to nearest, ties to even).
    ///
    /// Saturates to `±infinity` or `±0.0` outside the binary64 exponent range.
    #[inline]
    pub fn to_f64(self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let sign_bit = u64::from(self.neg) << 63;
        let mut e = i64::from(self.exp) - 1;
        if e > 1023 {
            return f64::from_bits(sign_bit | (0x7ffu64 << 52));
        }
        if e < -1075 {
            return f64::from_bits(sign_bit);
        }
        let low_nonzero = self.m[..N - 1].iter().any(|&x| x != 0);
        if e >= -1022 {
            let mut sig = self.m[N - 1] >> 11;
            let guard = ((self.m[N - 1] >> 10) & 1) != 0;
            let sticky = low_nonzero || (self.m[N - 1] & ((1u64 << 10) - 1)) != 0;
            if guard && (sticky || (sig & 1) != 0) {
                sig += 1;
                if sig == (1u64 << 53) {
                    sig >>= 1;
                    e += 1;
                    if e > 1023 {
                        return f64::from_bits(sign_bit | (0x7ffu64 << 52));
                    }
                }
            }
            let biased = ((e + 1023) as u64) << 52;
            f64::from_bits(sign_bit | biased | (sig & ((1u64 << 52) - 1)))
        } else {
            // Subnormal range: e in [-1075, -1023], shift in [12, 64].
            let shift = (-1022 - e + 11) as u32;
            let sig = if shift == 64 {
                let sticky = low_nonzero || (self.m[N - 1] & !TOP) != 0;
                u64::from(sticky)
            } else {
                let mut s = self.m[N - 1] >> shift;
                let guard = ((self.m[N - 1] >> (shift - 1)) & 1) != 0;
                let sticky = low_nonzero || (self.m[N - 1] & ((1u64 << (shift - 1)) - 1)) != 0;
                if guard && (sticky || (s & 1) != 0) {
                    s += 1;
                }
                s
            };
            // If rounding carried to 2^52, bit 52 becomes biased exponent 1 (f64::MIN_POSITIVE).
            f64::from_bits(sign_bit | sig)
        }
    }

    /// Correctly rounded checked conversion from a [`Rational`].
    pub fn try_from_rational(value: &Rational) -> Result<Self, FixedFloatError> {
        if value.is_zero() {
            return Ok(Self::ZERO);
        }
        if value.denominator_ref().is_one() {
            return Self::try_from_integer_scaled(value.numerator_ref(), 0);
        }
        let num_bits = value.numerator_ref().significant_bits() as i64;
        let den_bits = value.denominator_ref().significant_bits() as i64;
        let approx_exp = num_bits - den_bits;
        if approx_exp > i64::from(Self::EXP_MAX) + 1 {
            return Err(FixedFloatError::Overflow(approx_exp));
        }
        if approx_exp < i64::from(Self::EXP_MIN) - 1 {
            return Err(FixedFloatError::Underflow(approx_exp));
        }
        Self::checked_nonzero(|| {
            Float::from_rational_round(value, Self::BITS, RoundingDirection::Nearest)
        })
    }

    /// Correctly rounded conversion from a [`Rational`].
    ///
    /// Panics if the rounded exponent falls outside `[EXP_MIN, EXP_MAX]`.
    #[inline]
    pub fn from_rational(value: &Rational) -> Self {
        Self::try_from_rational(value).unwrap_or_else(|e| unwrap_or_panic(e))
    }

    /// Correctly rounded checked conversion from a multi-precision [`Float`] of any precision.
    pub fn try_from_float(value: &Float) -> Result<Self, FixedFloatError> {
        if value.as_raw().is_zero() {
            return Ok(Self::ZERO);
        }
        if !value.is_finite() {
            return Err(FixedFloatError::NonFinite);
        }
        let (m, guard, sticky, exp) = value.normalized_limbs();
        Self::rounded(m, guard, sticky, exp, value.is_sign_negative())
    }

    /// Correctly rounded conversion from a multi-precision [`Float`].
    ///
    /// Panics if `value` is non-finite or its rounded exponent falls outside `[EXP_MIN, EXP_MAX]`.
    #[inline]
    pub fn from_float(value: &Float) -> Self {
        Self::try_from_float(value).unwrap_or_else(|e| unwrap_or_panic(e))
    }

    /// Exact conversion to a multi-precision [`Float`].
    #[inline]
    pub fn to_float(self) -> Float {
        self.to_float_with_prec(Self::BITS)
    }

    /// Convert to a multi-precision [`Float`] with precision `prec` bits (exact for `prec >= Self::BITS`,
    /// rounded to nearest-even for `prec < Self::BITS`).
    pub fn to_float_with_prec(self, prec: u32) -> Float {
        if self.is_zero() {
            return Float::new(prec);
        }
        Float::from_normalized_limbs(self.m, self.exp, self.neg, prec)
    }

    /// Return the exact signed integer significand and binary exponent `(v, e)` such that
    /// `self == v * 2^e` (`(0, 0)` for zero).
    pub fn to_integer_exp(self) -> (Integer, i64) {
        if self.is_zero() {
            return (Integer::zero(), 0);
        }
        (
            integer_from_limbs(self.m, self.neg),
            i64::from(self.exp) - i64::from(Self::BITS),
        )
    }

    /// Return the exact [`Rational`] value of `self`.
    ///
    /// Note: values with very large `|exponent|` will allocate proportionally large integer
    /// numerators or denominators.
    pub fn to_rational(self) -> Rational {
        if self.is_zero() {
            return Rational::zero();
        }
        let (v, e) = self.to_integer_exp();
        if e >= 0 {
            Rational::from(v << (e as usize))
        } else {
            Rational::new(v, Integer::one() << ((-e) as usize))
        }
    }

    #[inline]
    fn binary_exp(mut base: Self, mut exp: u64) -> Self {
        let mut result = Self::ONE;
        while exp != 0 {
            if exp & 1 == 1 {
                result *= base;
            }
            exp >>= 1;
            if exp != 0 {
                base *= base;
            }
        }
        result
    }

    /// The sign of a real power of a negative base. Test integrality and
    /// parity without converting potentially enormous exponents to integers.
    fn odd_integer(self) -> Result<bool, FixedFloatError> {
        if self.exp <= 0 {
            return Err(FixedFloatError::InvalidDomain);
        }
        if self.exp > Self::BITS as i32 {
            return Ok(false);
        }
        let (integer, guard, sticky) = Self::align(self.m, Self::BITS as usize - self.exp as usize);
        if guard != 0 || sticky {
            return Err(FixedFloatError::InvalidDomain);
        }
        Ok(integer[0] & 1 != 0)
    }

    // Called only when the exact result must be finite and nonzero.
    // MPFR can round an underflow to MIN_POSITIVE as well as to zero,
    // so inspecting the returned value alone is insufficient.
    fn checked_nonzero(op: impl FnOnce() -> Float) -> Result<Self, FixedFloatError> {
        #[cfg(feature = "float-mpfr")]
        let value = {
            use gmp_mpfr_sys::mpfr;
            struct RestoreUnderflow;
            impl Drop for RestoreUnderflow {
                fn drop(&mut self) {
                    // SAFETY: restore the calling thread's sticky flag, even on unwind.
                    unsafe { mpfr::set_underflow() };
                }
            }
            // SAFETY: these functions only access MPFR's thread-local status flags.
            let _restore = unsafe {
                (mpfr::underflow_p() != 0).then(|| {
                    mpfr::clear_underflow();
                    RestoreUnderflow
                })
            };
            let value = op();
            // SAFETY: read the calling thread's underflow flag.
            if unsafe { mpfr::underflow_p() } != 0 {
                return Err(FixedFloatError::Underflow(i64::from(Self::EXP_MIN) - 1));
            }
            value
        };
        #[cfg(feature = "float-astro")]
        let value = op();

        if value.is_zero() {
            Err(FixedFloatError::Underflow(i64::from(Self::EXP_MIN) - 1))
        } else if !value.is_finite() && !value.as_raw().is_nan() {
            Err(FixedFloatError::Overflow(i64::from(Self::EXP_MAX) + 1))
        } else {
            Self::try_from_float(&value)
        }
    }

    /// Raise a real base to a real exponent, rounding once at the fixed precision.
    /// Unlike integer exponentiation by squaring, the general case uses
    /// the multi-precision backend. Zero to the zeroth power is one.
    pub fn try_powf(self, e: Self) -> Result<Self, FixedFloatError> {
        if e.is_zero() || self == Self::ONE {
            return Ok(Self::ONE);
        }
        if self.is_zero() {
            return if e.neg {
                Err(FixedFloatError::DivisionByZero)
            } else {
                Ok(Self::ZERO)
            };
        }
        if e == Self::ONE {
            return Ok(self);
        }
        if e == -Self::ONE {
            return self.try_inv();
        }
        if e == Self::from_u64(2) {
            return self.try_mul(self);
        }
        if e == Self::from_f64(0.5) {
            return self.try_sqrt();
        }

        let negative = self.neg && e.odd_integer()?;
        let base = self.abs();
        // |ln(base)| < 2^30, so for |e| < 2^(-BITS-32) even the closer
        // midpoint below one is farther away than the change in the result.
        let magnitude = if base == Self::ONE || e.exp <= -(Self::BITS as i32 + 32) {
            Self::ONE
        } else {
            // The nearest distinct neighbors of 1 satisfy |ln(base)| >=
            // 2^-BITS. At |e| >= 2^(BITS+30) the result must leave the window.
            if e.exp > Self::BITS as i32 + 30 {
                return Err(if (base > Self::ONE) != e.neg {
                    FixedFloatError::Overflow(i64::from(Self::EXP_MAX) + 1)
                } else {
                    FixedFloatError::Underflow(i64::from(Self::EXP_MIN) - 1)
                });
            }
            Self::checked_nonzero(|| {
                base.to_float()
                    .powf_round(&e.to_float(), Self::BITS, RoundingDirection::Nearest)
            })?
        };
        Ok(if negative { -magnitude } else { magnitude })
    }
}

impl<const N: usize> Ord for FixedFloat<N> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.is_zero(), other.is_zero()) {
            (true, true) => Ordering::Equal,
            (true, false) => {
                if other.neg {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            }
            (false, true) => {
                if self.neg {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            }
            (false, false) => match (self.neg, other.neg) {
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                (false, false) => self.cmp_abs(other),
                (true, true) => other.cmp_abs(self),
            },
        }
    }
}

impl<const N: usize> PartialOrd for FixedFloat<N> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<const N: usize> InternalOrdering for FixedFloat<N> {
    #[inline]
    fn internal_cmp(&self, other: &Self) -> Ordering {
        self.cmp(other)
    }
}

impl<const N: usize> Display for FixedFloat<N> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.to_float(), f)
    }
}

impl<const N: usize> LowerExp for FixedFloat<N> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        LowerExp::fmt(&self.to_float(), f)
    }
}

impl<const N: usize> Neg for FixedFloat<N> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self::Output {
        FixedFloat::neg(self)
    }
}

impl<const N: usize> Neg for &FixedFloat<N> {
    type Output = FixedFloat<N>;

    #[inline(always)]
    fn neg(self) -> Self::Output {
        FixedFloat::neg(*self)
    }
}

impl<const N: usize> Add for FixedFloat<N> {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        self.add_signed(&rhs, false)
            .unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> Add<&FixedFloat<N>> for FixedFloat<N> {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: &FixedFloat<N>) -> Self::Output {
        self.add_signed(rhs, false)
            .unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> Add<FixedFloat<N>> for &FixedFloat<N> {
    type Output = FixedFloat<N>;

    #[inline(always)]
    fn add(self, rhs: FixedFloat<N>) -> Self::Output {
        self.add_signed(&rhs, false)
            .unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> Add<&FixedFloat<N>> for &FixedFloat<N> {
    type Output = FixedFloat<N>;

    #[inline(always)]
    fn add(self, rhs: &FixedFloat<N>) -> Self::Output {
        self.add_signed(rhs, false)
            .unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> Sub for FixedFloat<N> {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self::Output {
        self.add_signed(&rhs, true)
            .unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> Sub<&FixedFloat<N>> for FixedFloat<N> {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: &FixedFloat<N>) -> Self::Output {
        self.add_signed(rhs, true)
            .unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> Sub<FixedFloat<N>> for &FixedFloat<N> {
    type Output = FixedFloat<N>;

    #[inline(always)]
    fn sub(self, rhs: FixedFloat<N>) -> Self::Output {
        self.add_signed(&rhs, true)
            .unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> Sub<&FixedFloat<N>> for &FixedFloat<N> {
    type Output = FixedFloat<N>;

    #[inline(always)]
    fn sub(self, rhs: &FixedFloat<N>) -> Self::Output {
        self.add_signed(rhs, true)
            .unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> Mul for FixedFloat<N> {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        self.try_mul(rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> Mul<&FixedFloat<N>> for FixedFloat<N> {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: &FixedFloat<N>) -> Self::Output {
        self.try_mul(*rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> Mul<FixedFloat<N>> for &FixedFloat<N> {
    type Output = FixedFloat<N>;

    #[inline(always)]
    fn mul(self, rhs: FixedFloat<N>) -> Self::Output {
        (*self).try_mul(rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> Mul<&FixedFloat<N>> for &FixedFloat<N> {
    type Output = FixedFloat<N>;

    #[inline(always)]
    fn mul(self, rhs: &FixedFloat<N>) -> Self::Output {
        (*self).try_mul(*rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> Div for FixedFloat<N> {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: Self) -> Self::Output {
        self.try_div(rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> Div<&FixedFloat<N>> for FixedFloat<N> {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: &FixedFloat<N>) -> Self::Output {
        self.try_div(*rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> Div<FixedFloat<N>> for &FixedFloat<N> {
    type Output = FixedFloat<N>;

    #[inline(always)]
    fn div(self, rhs: FixedFloat<N>) -> Self::Output {
        (*self).try_div(rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> Div<&FixedFloat<N>> for &FixedFloat<N> {
    type Output = FixedFloat<N>;

    #[inline(always)]
    fn div(self, rhs: &FixedFloat<N>) -> Self::Output {
        (*self).try_div(*rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl<const N: usize> AddAssign for FixedFloat<N> {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<const N: usize> AddAssign<&FixedFloat<N>> for FixedFloat<N> {
    #[inline(always)]
    fn add_assign(&mut self, rhs: &FixedFloat<N>) {
        *self = *self + rhs;
    }
}

impl<const N: usize> SubAssign for FixedFloat<N> {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<const N: usize> SubAssign<&FixedFloat<N>> for FixedFloat<N> {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: &FixedFloat<N>) {
        *self = *self - rhs;
    }
}

impl<const N: usize> MulAssign for FixedFloat<N> {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<const N: usize> MulAssign<&FixedFloat<N>> for FixedFloat<N> {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: &FixedFloat<N>) {
        *self = *self * *rhs;
    }
}

impl<const N: usize> DivAssign for FixedFloat<N> {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<const N: usize> DivAssign<&FixedFloat<N>> for FixedFloat<N> {
    #[inline(always)]
    fn div_assign(&mut self, rhs: &FixedFloat<N>) {
        *self = *self / *rhs;
    }
}

impl<const N: usize> From<i32> for FixedFloat<N> {
    #[inline(always)]
    fn from(value: i32) -> Self {
        Self::from_i64(i64::from(value))
    }
}

impl<const N: usize> From<u32> for FixedFloat<N> {
    #[inline(always)]
    fn from(value: u32) -> Self {
        Self::from_u64(u64::from(value))
    }
}

impl<const N: usize> From<i64> for FixedFloat<N> {
    #[inline(always)]
    fn from(value: i64) -> Self {
        Self::from_i64(value)
    }
}

impl<const N: usize> From<u64> for FixedFloat<N> {
    #[inline(always)]
    fn from(value: u64) -> Self {
        Self::from_u64(value)
    }
}

impl<const N: usize> From<usize> for FixedFloat<N> {
    #[inline(always)]
    fn from(value: usize) -> Self {
        Self::from_u64(value as u64)
    }
}

impl<const N: usize> From<i128> for FixedFloat<N> {
    #[inline]
    fn from(value: i128) -> Self {
        let a = value.unsigned_abs();
        Self::try_from_limbs_scaled(&[a as u64, (a >> 64) as u64], value < 0, 0).unwrap()
    }
}

impl<const N: usize> From<u128> for FixedFloat<N> {
    #[inline]
    fn from(value: u128) -> Self {
        Self::try_from_limbs_scaled(&[value as u64, (value >> 64) as u64], false, 0).unwrap()
    }
}

impl<const N: usize> TryFrom<f64> for FixedFloat<N> {
    type Error = FixedFloatError;

    #[inline(always)]
    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::try_from_f64(value)
    }
}

impl<const N: usize> TryFrom<&Float> for FixedFloat<N> {
    type Error = FixedFloatError;

    #[inline(always)]
    fn try_from(value: &Float) -> Result<Self, Self::Error> {
        Self::try_from_float(value)
    }
}

impl<const N: usize> TryFrom<Float> for FixedFloat<N> {
    type Error = FixedFloatError;

    #[inline(always)]
    fn try_from(value: Float) -> Result<Self, Self::Error> {
        Self::try_from_float(&value)
    }
}

impl<const N: usize> From<FixedFloat<N>> for Float {
    #[inline(always)]
    fn from(value: FixedFloat<N>) -> Self {
        value.to_float()
    }
}

impl<const N: usize> From<&FixedFloat<N>> for Float {
    #[inline(always)]
    fn from(value: &FixedFloat<N>) -> Self {
        value.to_float()
    }
}

impl<const N: usize> From<&Integer> for FixedFloat<N> {
    #[inline]
    fn from(value: &Integer) -> Self {
        Self::from_integer_scaled(value, 0)
    }
}

impl<const N: usize> From<Integer> for FixedFloat<N> {
    #[inline]
    fn from(value: Integer) -> Self {
        Self::from_integer_scaled(&value, 0)
    }
}

impl<const N: usize> From<&Rational> for FixedFloat<N> {
    #[inline]
    fn from(value: &Rational) -> Self {
        Self::from_rational(value)
    }
}

impl<const N: usize> From<Rational> for FixedFloat<N> {
    #[inline]
    fn from(value: Rational) -> Self {
        Self::from_rational(&value)
    }
}

impl<const N: usize> Numeric for FixedFloat<N> {
    #[inline(always)]
    fn is_self_conjugate(&self) -> bool {
        true
    }

    #[inline(always)]
    fn real_sign(&self) -> Option<Ordering> {
        Some(self.cmp(&Self::ZERO))
    }

    #[inline(always)]
    fn real_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }

    #[inline(always)]
    fn real_classify(&self) -> Option<std::num::FpCategory> {
        Some(if self.is_zero() {
            std::num::FpCategory::Zero
        } else {
            std::num::FpCategory::Normal
        })
    }

    #[inline(always)]
    fn needs_rescaling(&self) -> bool {
        self.is_zero()
    }

    #[inline(always)]
    fn conj(&self) -> Self {
        *self
    }

    #[inline(always)]
    fn set_from(&mut self, other: &Self) {
        *self = *other;
    }

    #[inline(always)]
    fn mul_add(&self, a: &Self, b: &Self) -> Self {
        (*self * *a) + *b
    }

    #[inline(always)]
    fn neg(&self) -> Self {
        FixedFloat::neg(*self)
    }

    #[inline(always)]
    fn zero(&self) -> Self {
        Self::ZERO
    }

    #[inline(always)]
    fn new_zero() -> Self {
        Self::ZERO
    }

    #[inline(always)]
    fn one(&self) -> Self {
        Self::ONE
    }

    #[inline]
    fn pow(&self, e: u64) -> Self {
        if e == 0 {
            return Self::ONE;
        }
        if self.is_zero() {
            return Self::ZERO;
        }
        if self.m == Self::top_limb(TOP) && self.exp == 1 {
            return if self.neg && (e & 1) == 1 {
                -Self::ONE
            } else {
                Self::ONE
            };
        }
        Self::binary_exp(*self, e)
    }

    #[inline(always)]
    fn inv(&self) -> Self {
        self.try_inv().unwrap_or_else(|e| unwrap_or_panic(e))
    }

    #[inline(always)]
    fn from_usize(&self, a: usize) -> Self {
        Self::from_u64(a as u64)
    }

    #[inline(always)]
    fn from_i64(&self, a: i64) -> Self {
        Self::from_i64(a)
    }

    #[inline(always)]
    fn get_precision(&self) -> u32 {
        Self::BITS
    }

    #[inline(always)]
    fn set_precision(&mut self, _precision: u32) {}

    #[inline(always)]
    fn get_epsilon(&self) -> f64 {
        (-(Self::BITS as f64)).exp2()
    }

    #[inline(always)]
    fn fixed_precision(&self) -> bool {
        true
    }

    #[inline]
    fn sample_unit<R: Rng + ?Sized>(&self, rng: &mut R) -> Self {
        Self::new_sample_unit(rng)
    }

    #[inline(always)]
    fn is_fully_zero(&self) -> bool {
        self.is_zero()
    }
}

impl<const N: usize> Scalar for FixedFloat<N> {
    #[inline(always)]
    fn is_zero(&self) -> bool {
        FixedFloat::is_zero(self)
    }

    #[inline(always)]
    fn is_one(&self) -> bool {
        *self == Self::ONE
    }

    #[inline(always)]
    fn is_finite(&self) -> bool {
        true
    }

    #[inline(always)]
    fn from_rational(&self, rat: &Rational) -> Self {
        FixedFloat::from_rational(rat)
    }
}

impl<const N: usize> RealScalar for FixedFloat<N> {
    #[inline]
    fn minimum_roundoff(&self) -> Magnitude {
        Magnitude::ONE.scale_pow2(i64::from(Self::EXP_MIN) - 2)
    }

    #[inline]
    fn absolute_magnitude(&self) -> Magnitude {
        if self.is_zero() {
            return Magnitude::ZERO;
        }
        let hi32 = (self.m[N - 1] >> 32) as u32;
        let discarded = (self.m[N - 1] as u32) != 0 || self.m[..N - 1].iter().any(|&x| x != 0);
        if !discarded {
            Magnitude::from_parts(hi32, self.exp - 1)
        } else if hi32 == u32::MAX {
            Magnitude::from_parts(1 << 31, self.exp)
        } else {
            Magnitude::from_parts(hi32 + 1, self.exp - 1)
        }
    }

    #[inline]
    fn to_usize_clamped(&self) -> usize {
        if self.is_zero() || self.neg || self.exp <= 0 {
            return 0;
        }
        if self.exp > usize::BITS as i32 {
            return usize::MAX;
        }
        (self.m[N - 1] >> (64 - self.exp as u32)) as usize
    }

    #[inline]
    fn to_f64(&self) -> f64 {
        FixedFloat::to_f64(*self)
    }

    fn round_to_nearest_integer(&self) -> Integer {
        if self.is_zero() || self.exp < 0 {
            return Integer::zero();
        }
        if self.exp == 0 {
            // Magnitude in [1/2, 1): exact ±1/2 ties to even 0.
            if self.m == Self::top_limb(TOP) {
                return Integer::zero();
            }
            return if self.neg {
                Integer::from(-1)
            } else {
                Integer::from(1)
            };
        }
        if self.exp >= Self::BITS as i32 {
            let v = integer_from_limbs(self.m, self.neg);
            let shift = (self.exp - Self::BITS as i32) as usize;
            return if shift == 0 { v } else { v << shift };
        }

        let (mut int_m, guard, sticky) =
            Self::align(self.m, Self::BITS as usize - self.exp as usize);
        if guard > TOP || (guard == TOP && (sticky || int_m[0] & 1 != 0)) {
            increment(&mut int_m);
        }
        integer_from_limbs(int_m, self.neg)
    }
}

impl<const N: usize> Constructible for FixedFloat<N> {
    #[inline(always)]
    fn new_one() -> Self {
        Self::ONE
    }

    #[inline(always)]
    fn new_from_usize(a: usize) -> Self {
        Self::from_u64(a as u64)
    }

    #[inline(always)]
    fn new_from_i64(a: i64) -> Self {
        Self::from_i64(a)
    }

    #[inline]
    fn new_sample_unit<R: Rng + ?Sized>(rng: &mut R) -> Self {
        let limbs: [u64; N] = std::array::from_fn(|_| rng.random());
        Self::try_from_limbs_scaled(&limbs, false, i64::from(Self::BITS)).unwrap()
    }
}

impl<const N: usize> FixedPrecision for FixedFloat<N> {
    const BINARY_PRECISION: usize = Self::BITS as usize;
}

impl<const N: usize> ElementaryFunctions for FixedFloat<N> {
    #[inline(always)]
    fn pi(&self) -> Self {
        if N <= 4 {
            Self::constant_prefix(Float256::PI)
        } else {
            Self::from_float(&Float::new(Self::BITS + 64).pi())
        }
    }

    #[inline(always)]
    fn e(&self) -> Self {
        if N <= 4 {
            Self::constant_prefix(Float256::E)
        } else {
            Self::from_float(&Float::new(Self::BITS + 64).e())
        }
    }

    #[inline(always)]
    fn euler(&self) -> Self {
        if N <= 4 {
            Self::constant_prefix(Float256::EULER)
        } else {
            Self::from_float(&Float::new(Self::BITS + 64).euler())
        }
    }

    #[inline(always)]
    fn phi(&self) -> Self {
        if N <= 4 {
            Self::constant_prefix(Float256::PHI)
        } else {
            Self::from_float(&Float::new(Self::BITS + 64).phi())
        }
    }

    #[inline(always)]
    fn i(&self) -> Option<Self> {
        None
    }

    #[inline(always)]
    fn norm(&self) -> Self {
        self.abs()
    }

    #[inline]
    fn sqrt(&self) -> Self {
        self.try_sqrt().unwrap_or_else(|e| unwrap_or_panic(e))
    }

    #[inline]
    fn log(&self) -> Self {
        // Float::log adjusts the output precision, which can double-round.
        Self::from_float(&Float::from_raw(self.to_float().into_raw().ln()))
    }

    #[inline]
    fn log1p(&self) -> Self {
        Self::from_float(&self.to_float().log1p())
    }

    #[inline]
    fn exp(&self) -> Self {
        // Float::exp tracks input accuracy and may request over a billion
        // bits for a tiny input. Evaluate directly at the fixed precision.
        if self.exp <= -(Self::BITS as i32 + 2) {
            return Self::ONE;
        }
        Self::checked_nonzero(|| Float::from_raw(self.to_float().into_raw().exp()))
            .unwrap_or_else(|err| unwrap_or_panic(err))
    }

    #[inline]
    fn expm1(&self) -> Self {
        Self::from_float(&self.to_float().expm1())
    }

    #[inline]
    fn sin(&self) -> Self {
        Self::from_float(&self.to_float().sin())
    }

    #[inline]
    fn cos(&self) -> Self {
        Self::from_float(&self.to_float().cos())
    }

    #[inline]
    fn sin_cos(&self) -> (Self, Self) {
        let (s, c) = self.to_float().sin_cos();
        (Self::from_float(&s), Self::from_float(&c))
    }

    #[inline]
    fn tan(&self) -> Self {
        Self::from_float(&self.to_float().tan())
    }

    #[inline]
    fn asin(&self) -> Self {
        Self::from_float(&self.to_float().asin())
    }

    #[inline]
    fn acos(&self) -> Self {
        Self::from_float(&self.to_float().acos())
    }

    #[inline]
    fn atan2(&self, x: &Self) -> Self {
        Self::from_float(&self.to_float().atan2(&x.to_float()))
    }

    #[inline]
    fn sinh(&self) -> Self {
        Self::from_float(&self.to_float().sinh())
    }

    #[inline]
    fn cosh(&self) -> Self {
        Self::from_float(&self.to_float().cosh())
    }

    #[inline]
    fn tanh(&self) -> Self {
        // For |x| >= BITS/2, 1 - tanh(|x|) < 2 exp(-BITS) < 2^(-BITS-1).
        if self.abs() >= Self::from_u64(u64::from(Self::BITS / 2)) {
            return if self.neg { -Self::ONE } else { Self::ONE };
        }
        Self::from_float(&Float::from_raw(self.to_float().into_raw().tanh()))
    }

    #[inline]
    fn asinh(&self) -> Self {
        Self::from_float(&self.to_float().asinh())
    }

    #[inline]
    fn acosh(&self) -> Self {
        Self::from_float(&self.to_float().acosh())
    }

    #[inline]
    fn atanh(&self) -> Self {
        Self::from_float(&self.to_float().atanh())
    }

    #[inline]
    fn powf(&self, e: &Self) -> Self {
        self.try_powf(*e).unwrap_or_else(|err| unwrap_or_panic(err))
    }
}

// ---------------------------------------------------------------------------
// Low-level limb arithmetic helpers (pure stack, zero allocations).
// ---------------------------------------------------------------------------

/// Schoolbook 4x4 -> 8 limb unsigned multiplication.
#[inline(always)]
fn mul_4x4(a: [u64; 4], b: [u64; 4]) -> [u64; 8] {
    let a0 = u128::from(a[0]);
    let a1 = u128::from(a[1]);
    let a2 = u128::from(a[2]);
    let a3 = u128::from(a[3]);
    let b0 = u128::from(b[0]);
    let b1 = u128::from(b[1]);
    let b2 = u128::from(b[2]);
    let b3 = u128::from(b[3]);

    // Row 0
    let t = a0 * b0;
    let p0 = t as u64;
    let t = a0 * b1 + (t >> 64);
    let p1 = t as u64;
    let t = a0 * b2 + (t >> 64);
    let p2 = t as u64;
    let t = a0 * b3 + (t >> 64);
    let p3 = t as u64;
    let p4 = (t >> 64) as u64;

    // Row 1
    let t = a1 * b0 + u128::from(p1);
    let p1 = t as u64;
    let t = a1 * b1 + u128::from(p2) + (t >> 64);
    let p2 = t as u64;
    let t = a1 * b2 + u128::from(p3) + (t >> 64);
    let p3 = t as u64;
    let t = a1 * b3 + u128::from(p4) + (t >> 64);
    let p4 = t as u64;
    let p5 = (t >> 64) as u64;

    // Row 2
    let t = a2 * b0 + u128::from(p2);
    let p2 = t as u64;
    let t = a2 * b1 + u128::from(p3) + (t >> 64);
    let p3 = t as u64;
    let t = a2 * b2 + u128::from(p4) + (t >> 64);
    let p4 = t as u64;
    let t = a2 * b3 + u128::from(p5) + (t >> 64);
    let p5 = t as u64;
    let p6 = (t >> 64) as u64;

    // Row 3
    let t = a3 * b0 + u128::from(p3);
    let p3 = t as u64;
    let t = a3 * b1 + u128::from(p4) + (t >> 64);
    let p4 = t as u64;
    let t = a3 * b2 + u128::from(p5) + (t >> 64);
    let p5 = t as u64;
    let t = a3 * b3 + u128::from(p6) + (t >> 64);
    let p6 = t as u64;
    let p7 = (t >> 64) as u64;

    [p0, p1, p2, p3, p4, p5, p6, p7]
}

/// Unrolled `([0, b0, b1, b2, b3] >> d, sticky)` for `d < 258`.
#[inline(always)]
fn shr5_from4(b: [u64; 4], d: u32) -> ([u64; 5], bool) {
    if d == 0 {
        return ([0, b[0], b[1], b[2], b[3]], false);
    }
    let q = d >> 6;
    let r = d & 63;
    if r == 0 {
        match q {
            1 => ([b[0], b[1], b[2], b[3], 0], false),
            2 => ([b[1], b[2], b[3], 0, 0], b[0] != 0),
            3 => ([b[2], b[3], 0, 0, 0], (b[0] | b[1]) != 0),
            _ => ([b[3], 0, 0, 0, 0], (b[0] | b[1] | b[2]) != 0),
        }
    } else {
        let ir = 64 - r;
        let mask = (1u64 << r) - 1;
        match q {
            0 => (
                [
                    b[0] << ir,
                    (b[0] >> r) | (b[1] << ir),
                    (b[1] >> r) | (b[2] << ir),
                    (b[2] >> r) | (b[3] << ir),
                    b[3] >> r,
                ],
                false,
            ),
            1 => (
                [
                    (b[0] >> r) | (b[1] << ir),
                    (b[1] >> r) | (b[2] << ir),
                    (b[2] >> r) | (b[3] << ir),
                    b[3] >> r,
                    0,
                ],
                (b[0] & mask) != 0,
            ),
            2 => (
                [
                    (b[1] >> r) | (b[2] << ir),
                    (b[2] >> r) | (b[3] << ir),
                    b[3] >> r,
                    0,
                    0,
                ],
                b[0] != 0 || (b[1] & mask) != 0,
            ),
            3 => (
                [(b[2] >> r) | (b[3] << ir), b[3] >> r, 0, 0, 0],
                (b[0] | b[1]) != 0 || (b[2] & mask) != 0,
            ),
            _ => (
                [b[3] >> r, 0, 0, 0, 0],
                (b[0] | b[1] | b[2]) != 0 || (b[3] & mask) != 0,
            ),
        }
    }
}

#[inline(always)]
fn sub_borrow(a: u64, b: u64, borrow: bool) -> (u64, bool) {
    let (x, b1) = a.overflowing_sub(b);
    let (x, b2) = x.overflowing_sub(u64::from(borrow));
    (x, b1 || b2)
}

#[inline(always)]
fn sub_assign_limbs<const N: usize>(a: &mut [u64; N], b: &[u64; N], mut borrow: bool) -> bool {
    for i in 0..N {
        (a[i], borrow) = sub_borrow(a[i], b[i], borrow);
    }
    borrow
}

#[inline(always)]
fn cmp_limbs<const N: usize>(a: &[u64; N], b: &[u64; N]) -> Ordering {
    for i in (0..N).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    Ordering::Equal
}

/// Shift left by 1..63 bits, importing high bits from the limb below.
#[inline(always)]
fn shift_left<const N: usize>(m: &mut [u64; N], bits: u32, mut prev: u64) {
    for x in m {
        let old = *x;
        *x = (*x << bits) | (prev >> (64 - bits));
        prev = old;
    }
}

/// Shift right by 1..63 bits, inserting already aligned high bits.
#[inline(always)]
fn shift_right<const N: usize>(m: &mut [u64; N], bits: usize, mut high: u64) {
    for x in m.iter_mut().rev() {
        let old = *x;
        *x = (*x >> bits) | high;
        high = old << (64 - bits);
    }
}

#[inline(never)]
fn exact_fallback<const N: usize>(a: &[u64; N], b: &[u64; N]) -> [[u64; N]; 2] {
    full_product(*a, *b)
}

/// Return a product that rounds identically to the full product. The
/// low half can contain zeros in place of irrelevant partial products.
#[inline(always)]
fn high_product<const N: usize>(a: &[u64; N], b: &[u64; N]) -> [[u64; N]; 2] {
    // Row i first contributes a carry from column N-2. Compute column
    // N-1 (the guard) and the i products above it in full.
    let mut hi = [0u64; N];
    let mut guard = 0u64;
    let mut row = |i: usize| {
        let start = N - 1 - i;
        let x = u128::from(a[i]);
        let mut carry = if start > 0 {
            (x * u128::from(b[start - 1])) >> 64
        } else {
            0
        };
        let t = x * u128::from(b[start]) + u128::from(guard) + carry;
        guard = t as u64;
        carry = t >> 64;
        for j in 0..i {
            let t = x * u128::from(b[start + 1 + j]) + u128::from(hi[j]) + carry;
            hi[j] = t as u64;
            carry = t >> 64;
        }
        hi[i] = carry as u64;
    };
    if N <= 16 {
        // Constant row indices let LLVM unroll the triangular inner loops.
        macro_rules! rows {
            ($($i:literal),*) => {
                $(if N > $i { row($i); })*
            };
        }
        rows!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    } else {
        for i in 0..N {
            row(i);
        }
    }
    // In guard-limb units each row omits less than one unit from
    // truncating the first product and less than one from the remaining
    // low limbs combined. This is a lower bound, less than 2N units
    // below the exact product. Normalization can shift left by one,
    // so every possible rounding boundary is a multiple of 2^62.
    // Recompute exactly if the interval could touch a midpoint. A
    // guard of zero is safely below the first midpoint.
    let mask = (1u64 << 62) - 1;
    if guard != 0 && (guard & mask == 0 || guard & mask >= mask - 2 * N as u64) {
        return exact_fallback(a, b);
    }
    let mut lo = [0; N];
    lo[N - 1] = guard;
    [lo, hi]
}

/// Exact schoolbook product in low and high halves. LLVM does not reliably
/// unroll the three- and four-limb loops inside larger operations like sqrt.
#[inline(always)]
fn full_product<const N: usize>(a: [u64; N], b: [u64; N]) -> [[u64; N]; 2] {
    if N == 4 {
        let p = mul_4x4([a[0], a[1], a[2], a[3]], [b[0], b[1], b[2], b[3]]);
        return [p[..4].try_into().unwrap(), p[4..].try_into().unwrap()];
    }
    if N == 3 {
        let [a0, a1, a2] = [u128::from(a[0]), u128::from(a[1]), u128::from(a[2])];
        let [b0, b1, b2] = [u128::from(b[0]), u128::from(b[1]), u128::from(b[2])];
        let p0 = a0 * b0;
        let p1 = a0 * b1 + (p0 >> 64);
        let p2 = a0 * b2 + (p1 >> 64);
        let p3 = p2 >> 64;
        let p1 = a1 * b0 + u128::from(p1 as u64);
        let p2 = a1 * b1 + u128::from(p2 as u64) + (p1 >> 64);
        let p3 = a1 * b2 + p3 + (p2 >> 64);
        let p4 = p3 >> 64;
        let p2 = a2 * b0 + u128::from(p2 as u64);
        let p3 = a2 * b1 + u128::from(p3 as u64) + (p2 >> 64);
        let p4 = a2 * b2 + p4 + (p3 >> 64);
        let mut lo = [0; N];
        let mut hi = [0; N];
        lo[0] = p0 as u64;
        lo[1] = p1 as u64;
        lo[2] = p2 as u64;
        hi[0] = p3 as u64;
        hi[1] = p4 as u64;
        hi[2] = (p4 >> 64) as u64;
        return [lo, hi];
    }
    let mut product = [[0; N]; 2];
    let words = product.as_flattened_mut();
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0;
        for (j, &y) in b.iter().enumerate() {
            let t = u128::from(x) * u128::from(y) + u128::from(words[i + j]) + carry;
            words[i + j] = t as u64;
            carry = t >> 64;
        }
        words[i + N] = carry as u64;
    }
    product
}

/// Divide (a * 2^(64N)) by v, with a < v and v normalized.
#[inline]
fn divide_fraction<const N: usize>(a: [u64; N], v: &[u64; N]) -> ([u64; N], [u64; N]) {
    let mut buf = [[0; N], a];
    #[cfg(any(feature = "integer-gmp", feature = "float-mpfr"))]
    if (6..=32).contains(&N) && HAVE_GMP_LIMBS {
        use gmp_mpfr_sys::gmp;
        let mut q = [[0u64; N]; 2];
        let ptr = buf.as_mut_ptr().cast();
        // SAFETY: HAVE_GMP_LIMBS ensures identical limb layouts. buf
        // contains 2N limbs and may also receive the remainder in place.
        // The disjoint quotient has room for N+1 limbs, v is normalized.
        unsafe {
            gmp::mpn_tdiv_qr(
                q.as_mut_ptr().cast(),
                ptr,
                0,
                ptr,
                (2 * N) as _,
                v.as_ptr().cast(),
                N as _,
            );
        }
        return (q[0], buf[0]);
    }
    // Knuth's Algorithm D for small widths and the portable backend.
    let u = buf.as_flattened_mut();
    let mut q = [0; N];
    let base = 1u128 << 64;
    let top = u128::from(v[N - 1]);
    for j in (0..N).rev() {
        let num = (u128::from(u[j + N]) << 64) | u128::from(u[j + N - 1]);
        let mut digit = num / top;
        if N > 1 {
            let mut remainder = num % top;
            while digit >= base
                || digit * u128::from(v[N - 2]) > ((remainder << 64) | u128::from(u[j + N - 2]))
            {
                digit -= 1;
                remainder += top;
                if remainder >= base {
                    break;
                }
            }
        }
        let mut borrow = 0;
        let mut digit = digit as u64;
        for i in 0..N {
            let product = u128::from(digit) * u128::from(v[i]) + borrow;
            let (diff, underflow) = u[i + j].overflowing_sub(product as u64);
            u[i + j] = diff;
            borrow = (product >> 64) + u128::from(underflow);
        }
        // An overestimate by one needs a single add-back. The top
        // limb is discarded after this iteration.
        if u128::from(u[j + N]) < borrow {
            digit -= 1;
            let mut carry = 0;
            for i in 0..N {
                let sum = u128::from(u[i + j]) + u128::from(v[i]) + carry;
                u[i + j] = sum as u64;
                carry = sum >> 64;
            }
        }
        q[j] = digit;
    }
    (q, buf[0])
}

#[inline]
fn increment<const N: usize>(a: &mut [u64; N]) -> bool {
    let mut carry = true;
    for limb in a.iter_mut() {
        let (s, c) = limb.overflowing_add(u64::from(carry));
        *limb = s;
        carry = c;
        if !carry {
            break;
        }
    }
    carry
}

#[inline]
fn decrement<const N: usize>(a: &mut [u64; N]) {
    let mut borrow = true;
    for limb in a.iter_mut() {
        let (d, b) = limb.overflowing_sub(u64::from(borrow));
        *limb = d;
        borrow = b;
        if !borrow {
            break;
        }
    }
}

fn integer_from_limbs<const N: usize>(m: [u64; N], neg: bool) -> Integer {
    let mut v = Integer::zero();
    for chunk in m.chunks(2).rev() {
        let hi = u128::from(chunk.get(1).copied().unwrap_or(0));
        let word = Integer::from((hi << 64) | u128::from(chunk[0]));
        v = if v.is_zero() {
            word
        } else {
            &(v << 128usize) + &word
        };
    }
    if neg { -v } else { v }
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    use super::*;
    use crate::{
        domains::float::{Complex, FloatField},
        tensors::matrix::Matrix,
    };

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn random_float256(&mut self, exp_range: i32) -> Float256 {
            let kind = self.next() % 16;
            let mut m = [self.next(), self.next(), self.next(), self.next() | TOP];
            match kind {
                0 => m = [0, 0, 0, TOP],
                1 => m = [u64::MAX; 4],
                2 => m = [0, 0, 0, TOP | (self.next() >> 1)],
                3 => m[0] = 0,
                4 => m[0] = u64::MAX,
                5 => m = [1, 0, 0, TOP],
                _ => {}
            }
            let span = (2 * i64::from(exp_range) + 1) as u64;
            let exp = (self.next() % span) as i32 - exp_range;
            Float256 {
                m,
                exp,
                neg: (self.next() & 1) == 1,
            }
        }
    }

    fn hash_of<T: Hash>(value: &T) -> u64 {
        let mut h = DefaultHasher::new();
        value.hash(&mut h);
        h.finish()
    }

    #[test]
    fn wide_sums_match_multiprecision() {
        fn check<const N: usize>() {
            let mut rng = SplitMix64(0x8ec9_6eaf_673a_0e3d);
            let p = FixedFloat::<N>::BITS;
            let one = FixedFloat::<N>::ONE;
            let near = RoundingDirection::Nearest;
            let gaps = [0, 1, 2, 63, 64, 65, 127, 128, 129, p - 1, p, p + 1, p + 2];
            for gap in gaps {
                for i in 0..16 {
                    let mut sample = |exp| {
                        let mut m = std::array::from_fn(|_| rng.next());
                        m[N - 1] |= TOP;
                        FixedFloat::<N>::try_from_parts(m, exp, false).unwrap()
                    };
                    let mut a = sample(1);
                    let mut b = sample(1 - gap as i32);
                    match i {
                        // Powers of two, halfway cases and a distant sticky bit.
                        0..=3 => {
                            a = one;
                            a.m[0] |= i & 1;
                            b.m = one.m;
                            b.m[0] |= i >> 1;
                        }
                        4 => {
                            a = one;
                            b.m.fill(u64::MAX);
                        }
                        5 => {
                            b.m = a.m;
                            b.m[0] ^= 1;
                        }
                        6 => a.m.fill(u64::MAX),
                        _ => {}
                    }
                    let fa = a.to_float();
                    let fb = b.to_float();
                    let sum = fa.add_round(&fb, p, near);
                    let diff = fa.sub_round(&fb, p, near);
                    assert_eq!((a + b).to_float(), sum);
                    assert_eq!((b - -a).to_float(), sum);
                    assert_eq!((a - b).to_float(), diff);
                    assert_eq!((-b + a).to_float(), diff);
                    assert_eq!(b - a, -(a - b));
                }
            }
            assert_eq!(one - one, FixedFloat::ZERO);
            assert_eq!(FixedFloat::ZERO - one, -one);
            assert_eq!(one - FixedFloat::ZERO, one);
            let max = FixedFloat::<N>::MAX;
            assert!(matches!(
                max.try_add(max),
                Err(FixedFloatError::Overflow(_))
            ));
            let min = FixedFloat::<N>::MIN_POSITIVE;
            let mut next = min;
            next.m[0] = 1;
            assert!(matches!(
                min.try_sub(next),
                Err(FixedFloatError::Underflow(_))
            ));
        }
        check::<5>();
        check::<6>();
        check::<7>();
        check::<8>();
        check::<11>();
        check::<12>();
        check::<15>();
        check::<16>();
        check::<32>();
    }

    #[test]
    fn wide_products_near_rounding_boundaries() {
        fn check<const N: usize>() {
            let number = |high, low| {
                let mut m = [0; N];
                m[N - 1] = high;
                m[0] = low;
                FixedFloat::<N>::try_from_parts(m, 1, false).unwrap()
            };
            let verify = |a: FixedFloat<N>, b: FixedFloat<N>| {
                let exact = a.to_float().mul_round(
                    &b.to_float(),
                    FixedFloat::<N>::BITS,
                    RoundingDirection::Nearest,
                );
                assert_eq!((a * b).to_float(), exact);
                assert_eq!((b * a).to_float(), exact);
            };
            // With L=2^(64N-1), (L+1)(3L/2+d) has residue L/2+d
            // modulo L. Exercise both sides of the midpoint, including
            // the low bits that the short product does not compute.
            let mut b = number(TOP | TOP >> 1, 0);
            let mut below = b;
            decrement(&mut below.m);
            for low in [1, 3] {
                let a = number(TOP, low);
                verify(a, below);
                verify(a, b);
                verify(a, number(TOP | TOP >> 1, 1));
            }
            // Products above two use the other normalization and spacing.
            for low in [2, 6] {
                verify(b, number(TOP | TOP >> 1, low));
            }
            b.m.fill(u64::MAX);
            verify(b, b);
        }
        check::<6>();
        check::<8>();
        check::<16>();
        check::<17>();
    }

    #[test]
    fn wide_arithmetic_matches_multiprecision() {
        fn check<const N: usize>() {
            let mut rng = SplitMix64(0x8df9_183c_17a5_467b);
            let p = FixedFloat::<N>::BITS;
            let mut sample = |i| {
                let mut m = std::array::from_fn(|_| rng.next());
                m[N - 1] |= TOP;
                match i {
                    0 => m = FixedFloat::<N>::ONE.m,
                    1 => m.fill(u64::MAX),
                    2 => {
                        m = FixedFloat::<N>::ONE.m;
                        m[0] = 1;
                    }
                    3 => {
                        m = FixedFloat::<N>::ONE.m;
                        m[N - 1] |= TOP >> 3;
                    }
                    _ => {}
                }
                FixedFloat::<N>::try_from_parts(m, 1 + (i % 2), false).unwrap()
            };
            for i in 0..64 {
                let a = sample(i);
                let b = sample(i + 1);
                let fa = a.to_float();
                let fb = b.to_float();
                let near = RoundingDirection::Nearest;
                assert_eq!((a * b).to_float(), fa.mul_round(&fb, p, near));
                assert_eq!((a / b).to_float(), fa.div_round(&fb, p, near));
                assert_eq!(a / a, FixedFloat::<N>::ONE);
                let root = Float::from_raw(
                    crate::domains::backend::float::MultiPrecisionFloat::with_val(
                        2 * p + 32,
                        fa.as_raw().sqrt_ref(),
                    ),
                );
                assert_eq!(a.try_sqrt().unwrap(), FixedFloat::from_float(&root));
            }
        }
        check::<6>();
        check::<16>();
        check::<17>();
        check::<32>();
        check::<33>();
    }

    #[test]
    fn fixed_widths_match_multiprecision() {
        fn check<const N: usize>() {
            let p = FixedFloat::<N>::BITS;
            let near = RoundingDirection::Nearest;
            let one = FixedFloat::<N>::ONE;
            assert_eq!(one.get_precision(), p);
            assert_eq!(one.to_float().prec(), p);
            assert_eq!(one.get_epsilon(), 2.0f64.powi(-(p as i32)));
            let higher = Float::new(p + 96);
            for (x, reference) in [
                (one.pi(), higher.pi()),
                (one.e(), higher.e()),
                (one.phi(), higher.phi()),
                (one.euler(), higher.euler()),
            ] {
                assert_eq!(x, FixedFloat::from_float(&reference));
            }
            let mut rng = SplitMix64(0x1234_abcd_771b_6103);
            let mut sample = |i: usize, exp: i32| {
                let mut m = std::array::from_fn(|_| rng.next());
                m[N - 1] |= TOP;
                match i % 13 {
                    0 => m = [u64::MAX; N],
                    1 => m = one.m,
                    2 => {
                        m = one.m;
                        m[0] |= 1;
                    }
                    _ => {}
                }
                FixedFloat::<N>::try_from_parts(m, exp, rng.next() & 1 != 0).unwrap()
            };
            for i in 0..512 {
                let exp = (i % 31) as i32 - 15;
                let p_i = p as i32;
                let gap = [
                    0,
                    1,
                    2,
                    63,
                    64,
                    65,
                    p_i - 1,
                    p_i,
                    p_i + 1,
                    p_i + 2,
                    (i as i32 * 37) % (p_i + 4),
                ][i % 11];
                let a = sample(i, exp);
                let mut b = sample(i + 5, exp - gap);
                if i % 17 == 0 {
                    // Cancellation down to the last bit, including exact zero.
                    b = a;
                    b.m[0] ^= (i & 1) as u64;
                }
                let fa = a.to_float();
                let fb = b.to_float();
                assert_eq!(a, FixedFloat::from_float(&fa));
                assert_eq!(a, FixedFloat::from_rational(&a.to_rational()));
                assert_eq!((a + b).to_float(), fa.add_round(&fb, p, near));
                assert_eq!((a - b).to_float(), fa.sub_round(&fb, p, near));
                assert_eq!((a * b).to_float(), fa.mul_round(&fb, p, near));
                assert_eq!((a / b).to_float(), fa.div_round(&fb, p, near));
                let root = Float::from_raw(
                    crate::domains::backend::float::MultiPrecisionFloat::with_val(
                        2 * p + 32,
                        a.abs().to_float().as_raw().sqrt_ref(),
                    ),
                );
                assert_eq!(a.abs().try_sqrt().unwrap(), FixedFloat::from_float(&root));
                assert_eq!(a.round_to_nearest_integer(), fa.round_to_nearest_integer());
                assert_eq!(a.to_f64().to_bits(), fa.to_f64().to_bits());
            }
            let above_one =
                one + FixedFloat::try_from_limbs_scaled(&[1], false, i64::from(p) - 1).unwrap();
            let power = FixedFloat::try_from_limbs_scaled(&[1], false, -i64::from(p) + 1).unwrap();
            assert_eq!(
                above_one.try_powf(power).unwrap().to_float(),
                above_one.to_float().powf_round(&power.to_float(), p, near)
            );
            assert_eq!(one.try_powf(-one), Ok(one));
            assert_eq!(
                (-one).try_powf(above_one),
                Err(FixedFloatError::InvalidDomain)
            );
            assert!(matches!(
                FixedFloat::<N>::MAX.try_mul(one + one),
                Err(FixedFloatError::Overflow(_))
            ));
            assert!(matches!(
                FixedFloat::<N>::MIN_POSITIVE.try_div(one + one),
                Err(FixedFloatError::Underflow(_))
            ));
        }
        check::<1>();
        check::<2>();
        check::<3>();
        check::<4>();
        check::<5>();
        check::<8>();
        assert_eq!(Float128::PI, Float128::ONE.pi());
        assert_eq!(Float192::E, Float192::ONE.e());
        assert_eq!(FixedFloat::<16>::ONE.get_epsilon(), f64::MIN_POSITIVE / 4.0);
    }

    #[test]
    fn bit_exact_arithmetic_and_conversions_against_float256() {
        // 3,000 outer iterations × 8+ checked operations = >24,000 deterministic edge/random cases.
        let mut rng = SplitMix64(0x1234_5678_9abc_def0);
        let near = RoundingDirection::Nearest;
        let one_f = Float::with_val(256, 1);

        let mut total_checks = 0usize;
        for c in 0..3_000u64 {
            let er = match c % 3 {
                0 => 8,
                1 => 300,
                _ => 5_000,
            };
            let a = rng.random_float256(er);
            let mut b = rng.random_float256(er);
            match c % 7 {
                0 => b = -a,
                1 => {
                    // Catastrophic near-cancellation in lowest limbs.
                    let mut m = a.significand();
                    m[0] ^= rng.next() & 0xff;
                    m[1] ^= rng.next() & 1;
                    b = Float256 {
                        m,
                        exp: a.exponent(),
                        neg: !a.is_negative(),
                    };
                }
                2 => {
                    // Close exponents exercising d in 0..300 (including 255..=258 boundaries).
                    b = Float256 {
                        m: b.significand(),
                        exp: a.exponent() - (rng.next() % 300) as i32,
                        neg: b.is_negative(),
                    };
                }
                _ => {}
            }
            assert!(a.is_valid() && b.is_valid());

            let fa = a.to_float();
            let fb = b.to_float();
            assert_eq!(Float256::try_from_float(&fa).unwrap(), a);
            assert_eq!(Float256::try_from_float(&fb).unwrap(), b);
            total_checks += 2;

            // add
            let sum = a.try_add(b).unwrap();
            assert!(sum.is_valid());
            assert_eq!(sum.to_float(), fa.add_round(&fb, 256, near));
            total_checks += 1;

            // sub
            let diff = a.try_sub(b).unwrap();
            assert!(diff.is_valid());
            assert_eq!(diff.to_float(), fa.sub_round(&fb, 256, near));
            total_checks += 1;

            // mul
            let prod = a.try_mul(b).unwrap();
            assert!(prod.is_valid());
            assert_eq!(prod.to_float(), fa.mul_round(&fb, 256, near));
            total_checks += 1;

            // div & inv
            if !b.is_zero() {
                let quot = a.try_div(b).unwrap();
                assert!(quot.is_valid());
                assert_eq!(quot.to_float(), fa.div_round(&fb, 256, near));
                let inv = b.try_inv().unwrap();
                assert!(inv.is_valid());
                assert_eq!(inv.to_float(), one_f.div_round(&fb, 256, near));
                total_checks += 2;
            }

            // sqrt: compare against single-rounded 256-bit MPFR sqrt (or 540-bit astro-float sqrt
            // rounded to 256 bits, since astro-float's 256-bit sqrt can be off by 1 ulp at all-ones
            // radicands such as (2^256 - 1) * 2^(2k)).
            let a_pos = a.abs();
            let root = a_pos.try_sqrt().unwrap();
            assert!(root.is_valid());
            let fa_pos = a_pos.to_float();
            #[cfg(feature = "float-mpfr")]
            {
                let expected_sqrt = Float::from_raw(
                    crate::domains::backend::float::MultiPrecisionFloat::with_val(
                        256,
                        fa_pos.as_raw().sqrt_ref(),
                    ),
                );
                assert_eq!(root.to_float(), expected_sqrt);
            }
            #[cfg(feature = "float-astro")]
            {
                let high_sqrt = Float::from_raw(
                    crate::domains::backend::float::MultiPrecisionFloat::with_val(
                        540,
                        fa_pos.as_raw().sqrt_ref(),
                    ),
                );
                assert_eq!(root, Float256::from_float(&high_sqrt));
            }
            total_checks += 1;

            // to_f64 bit-exact check (including normals, subnormals, overflow/underflow).
            assert_eq!(a.to_f64().to_bits(), fa.to_f64().to_bits());
            total_checks += 1;

            // from_integer_scaled (up to ~2000-bit integers + halfway patterns).
            if c % 2 == 0 {
                let bits = 1 + (rng.next() % 2_000) as usize;
                let mut v = Integer::zero();
                let mut done = 0usize;
                while done < bits {
                    let take = (bits - done).min(60);
                    v = &(v << take) + &Integer::from(rng.next() >> (64 - take));
                    done += take;
                }
                if (rng.next() & 1) == 1 {
                    v = -v;
                }
                if c % 6 == 0 {
                    v = &(Integer::one() << (256 + (rng.next() % 4) as usize)) + &Integer::one();
                }
                let shift = (rng.next() % 2_000) as i64 - 500;
                let got = Float256::try_from_integer_scaled(&v, shift).unwrap();
                let expected = if shift >= 0 {
                    Float::from_rational_round(
                        &Rational::new(v.clone(), Integer::one() << (shift as usize)),
                        256,
                        near,
                    )
                } else {
                    Float::from_rational_round(
                        &Rational::from(v.clone() << ((-shift) as usize)),
                        256,
                        near,
                    )
                };
                assert!(got.is_valid());
                assert_eq!(got.to_float(), expected);
                total_checks += 1;
            }

            // from_rational
            if c % 2 == 1 {
                let qn = Integer::from((rng.next() >> 1) as i64)
                    - Integer::from((rng.next() >> 2) as i64);
                let qd = Integer::from(((rng.next() >> 3) | 1) as i64);
                let rat = Rational::new(qn, qd);
                let got = Float256::try_from_rational(&rat).unwrap();
                let expected = Float::from_rational_round(&rat, 256, near);
                assert!(got.is_valid());
                assert_eq!(got.to_float(), expected);
                total_checks += 1;
            }
        }
        assert!(total_checks >= 24_000);
    }

    #[cfg(all(feature = "float-astro", target_pointer_width = "32"))]
    #[test]
    fn multiprecision_astro_subnormal_roundtrip() {
        // Astro's 32-bit exponent range is narrower than Float256's. Exercise
        // both whole zero words and partial leading zeros at the lower bound.
        for shift in [1, 31, 32, 33, 95, 191, 255] {
            let x =
                Float256::try_from_parts([0, 0, 0, TOP], astro_float::EXPONENT_MIN - shift, true)
                    .unwrap();
            assert_eq!(Float256::from_float(&x.to_float()), x);
        }
    }

    #[test]
    fn multiprecision_conversion_across_word_boundaries() {
        let mut rng = SplitMix64(0x62ed_2ac1_c51b_697a);
        for x in [Float256::ZERO, Float256::ONE, -Float256::ONE]
            .into_iter()
            .chain((0..64).map(|_| rng.random_float256(300)))
        {
            let exact =
                Float::from_rational_round(&x.to_rational(), 256, RoundingDirection::Nearest);
            for prec in [
                1, 2, 53, 63, 64, 65, 106, 128, 167, 192, 253, 255, 256, 257, 512,
            ] {
                let mut expected = exact.clone();
                expected.set_prec(prec);
                let result = x.to_float_with_prec(prec);
                assert_eq!(result.prec(), prec);
                assert_eq!(result, expected, "prec={prec}, x={x:?}");
                expected.set_prec(256);
                assert_eq!(Float256::from_float(&result).to_float(), expected);
            }
        }
    }

    #[test]
    fn multiprecision_rounding_uses_distant_sticky_bits() {
        // 1 + 2^-256 is halfway. A nonzero bit several words below the guard
        // must still round the magnitude up, even for a negative input.
        let unit = Integer::one() << 600usize;
        let half = &unit + (Integer::one() << 344usize);
        for offset in [-1, 0, 1] {
            let value = Rational::new(&half + Integer::from(offset), unit.clone());
            let wide = Float::from_rational_round(&value, 601, RoundingDirection::Nearest);
            let rounded =
                Float256::try_from_parts([u64::from(offset > 0), 0, 0, TOP], 1, false).unwrap();
            assert_eq!(Float256::from_float(&wide), rounded);
            assert_eq!(Float256::from_float(&-wide), -rounded);
        }
    }

    #[test]
    fn halfway_ties_to_even_and_carry_propagation() {
        let near = RoundingDirection::Nearest;
        let one = Float256::ONE;
        let half_ulp = Float256 {
            m: [0, 0, 0, TOP],
            exp: -255, // 2^-256 = 1/2 ulp(1.0)
            neg: false,
        };
        let one_plus_ulp = Float256 {
            m: [1, 0, 0, TOP],
            exp: 1,
            neg: false,
        };
        let one_plus_2ulp = Float256 {
            m: [2, 0, 0, TOP],
            exp: 1,
            neg: false,
        };
        let tiny_bump = Float256 {
            m: [1, 0, 0, TOP],
            exp: -255, // 2^-256 * (1 + 2^-255) > 1/2 ulp(1.0)
            neg: false,
        };

        // Even LSB (0) + exact 1/2 ulp -> stays even.
        assert_eq!(one + half_ulp, one);
        // Odd LSB (1) + exact 1/2 ulp -> rounds up to even.
        assert_eq!(one_plus_ulp + half_ulp, one_plus_2ulp);
        // Even LSB (0) + strictly more than 1/2 ulp -> rounds up.
        assert_eq!(one + tiny_bump, one_plus_ulp);

        // Subtraction ties across binade boundary at 1.0 (d == 256, 257, 258).
        for shift in [255, 256, 257, 258, 259] {
            let delta = Float256 {
                m: [0, 0, 0, TOP],
                exp: 1 - shift,
                neg: false,
            };
            let diff = one - delta;
            let expected = one.to_float().sub_round(&delta.to_float(), 256, near);
            assert_eq!(diff.to_float(), expected, "shift={shift}");
            let sum = one + delta;
            let expected_sum = one.to_float().add_round(&delta.to_float(), 256, near);
            assert_eq!(sum.to_float(), expected_sum, "sum shift={shift}");
        }

        // Carry across all 4 limbs: all-ones significand + 1/2 ulp -> power of two at exp+1.
        let all_ones = Float256 {
            m: [u64::MAX; 4],
            exp: 1,
            neg: false,
        };
        assert_eq!(all_ones + half_ulp, Float256::from_i64(2));

        // High-precision Float rounding to 256 bits (ties to even & boundary near EXP_MIN).
        let exact_half_300 = Float::with_val(300, 1)
            + Float::from_rational_round(
                &Rational::new(Integer::one(), Integer::one() << 256usize),
                300,
                near,
            );
        assert_eq!(Float256::try_from_float(&exact_half_300).unwrap(), one);
        let above_half_300 = Float::with_val(300, 1)
            + Float::from_rational_round(
                &Rational::new(
                    (Integer::one() << 20usize) + Integer::one(),
                    Integer::one() << 276usize,
                ),
                300,
                near,
            );
        assert_eq!(
            Float256::try_from_float(&above_half_300).unwrap(),
            one_plus_ulp
        );
    }

    #[test]
    fn f64_roundtrip_and_subnormals() {
        let samples = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -2.25,
            f64::MAX,
            f64::MIN,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::from_bits((1u64 << 52) - 1),
            std::f64::consts::PI,
            -std::f64::consts::E,
            1e-308,
            1e308,
        ];
        for &x in &samples {
            let f = Float256::try_from_f64(x).unwrap();
            assert!(f.is_valid());
            if x == 0.0 {
                assert_eq!(f, Float256::ZERO);
                assert_eq!(f.to_f64().to_bits(), 0.0f64.to_bits());
            } else {
                assert_eq!(f.to_f64().to_bits(), x.to_bits(), "x={x:e}");
                assert_eq!(f.to_float(), Float::with_val(256, x), "x={x:e}");
            }
        }

        // Exact halfway to smallest f64 subnormal (2^-1075) rounds to 0.0; slightly above rounds to 2^-1074.
        let half_sub = Float256 {
            m: [0, 0, 0, TOP],
            exp: -1074, // 2^-1075
            neg: false,
        };
        assert_eq!(half_sub.to_f64(), 0.0);
        let above_half_sub = Float256 {
            m: [1, 0, 0, TOP],
            exp: -1074,
            neg: false,
        };
        assert_eq!(above_half_sub.to_f64().to_bits(), 1u64);

        // Overflowing f64 saturates to ±inf cleanly.
        let huge = Float256 {
            m: [0, 0, 0, TOP],
            exp: 2000,
            neg: false,
        };
        assert_eq!(huge.to_f64(), f64::INFINITY);
        assert_eq!((-huge).to_f64(), f64::NEG_INFINITY);
    }

    #[test]
    fn round_to_nearest_integer_matches_float() {
        let cases = [
            Float256::ZERO,
            Float256::from_f64(0.5),
            Float256::from_f64(-0.5),
            Float256::from_f64(1.5),
            Float256::from_f64(-1.5),
            Float256::from_f64(2.5),
            Float256::from_f64(-2.5),
            Float256::from_f64(0.5)
                + Float256 {
                    m: [0, 0, 0, TOP],
                    exp: -255,
                    neg: false,
                },
            Float256::from_f64(-0.5)
                - Float256 {
                    m: [0, 0, 0, TOP],
                    exp: -255,
                    neg: false,
                },
            Float256::from_f64(0.5)
                - Float256 {
                    m: [0, 0, 0, TOP],
                    exp: -256,
                    neg: false,
                },
            Float256::from_i64(i64::MAX),
            Float256::from_i64(i64::MIN),
            Float256 {
                m: [u64::MAX; 4],
                exp: 255,
                neg: false,
            },
            Float256 {
                m: [u64::MAX; 4],
                exp: 255,
                neg: true,
            },
            Float256 {
                m: [1, 2, 3, TOP | 4],
                exp: 256,
                neg: false,
            },
            Float256 {
                m: [1, 2, 3, TOP | 4],
                exp: 270,
                neg: true,
            },
        ];
        for x in cases {
            assert_eq!(
                x.round_to_nearest_integer(),
                x.to_float().round_to_nearest_integer(),
                "x={x:?}"
            );
        }
    }

    #[test]
    fn powf_rounds_once_at_full_precision() {
        // The correctly rounded result is one ulp below e. Float::powf
        // otherwise estimates just one bit of precision for this exponent.
        let delta = Float256::try_from_limbs_scaled(&[1], false, 255).unwrap();
        let base = Float256::ONE + delta;
        let exponent = delta.inv();
        let mut expected = Float256::E;
        expected.m[0] -= 1;
        assert_eq!(base.powf(&exponent), expected);
        assert_eq!((-base).powf(&exponent), expected);
        assert_eq!(
            (-Float256::ONE).powf(&(exponent + Float256::ONE)),
            -Float256::ONE
        );

        // Inverting before exponentiation introduces an extra rounding.
        assert_eq!(
            Float256::from(-3).powf(&Float256::from(-3)),
            Float256::from_rational(&Rational::new(-1, 27))
        );
        assert_eq!(
            Float256::PI.powf(&Float256::from(31)),
            Float256::from_rational(&Float256::PI.to_rational().pow(31))
        );
        // 3^17.5 = sqrt(3^35), with an exactly representable radicand.
        assert_eq!(
            Float256::from(3).powf(&Float256::from_f64(17.5)),
            Float256::from(3).pow(35).sqrt()
        );
    }

    #[test]
    fn elementary_functions_keep_fixed_precision() {
        // Round a higher-precision reference directly to 256 bits.
        for n in [2, 27, 100] {
            let x = Float256::from(n);
            let high = x.to_float_with_prec(512);
            assert_eq!(x.exp(), Float256::from_float(&high.exp()));
            assert_eq!(x.log(), Float256::from_float(&high.log()));
            assert_eq!(x.tanh(), Float256::from_float(&high.tanh()));
        }
    }

    #[test]
    fn checked_powers_respect_domain_and_exponent_limits() {
        let two = Float256::from(2);
        let min_exp = Float256::from(Float256::EXP_MIN - 1);
        let half = Float256::from_f64(0.5);
        // MPFR rounds a power between half the minimum and the minimum
        // up to MIN_POSITIVE even when its 256-bit exponent is out of range.
        assert!(matches!(
            two.try_powf(min_exp - half),
            Err(Float256Error::Underflow(_))
        ));
        assert_eq!(two.try_powf(min_exp), Ok(Float256::MIN_POSITIVE));
        assert!(matches!(
            two.try_powf(Float256::from(Float256::EXP_MAX)),
            Err(Float256Error::Overflow(_))
        ));
        assert_eq!(
            Float256::ZERO.try_powf(-half),
            Err(Float256Error::DivisionByZero)
        );
        assert_eq!(
            (-two).try_powf(two + half),
            Err(Float256Error::InvalidDomain)
        );
        assert_eq!(
            (-two).try_powf(Float256::MIN_POSITIVE),
            Err(Float256Error::InvalidDomain)
        );
        assert_eq!((-two).try_powf(-Float256::ONE), Ok(-half));
    }

    #[test]
    fn extreme_elementary_arguments() {
        let tiny = Float256::MIN_POSITIVE;
        let huge = Float256::MAX;
        assert_eq!(tiny.exp(), Float256::ONE);
        assert_eq!((-tiny).exp(), Float256::ONE);
        assert_eq!(huge.tanh(), Float256::ONE);
        assert_eq!((-huge).tanh(), -Float256::ONE);
        assert_eq!(huge.powf(&tiny), Float256::ONE);
        assert_eq!(tiny.powf(&-tiny), Float256::ONE);
        assert_eq!(Float256::ZERO.powf(&tiny), Float256::ZERO);
        assert_eq!(Float256::ZERO.powf(&Float256::ZERO), Float256::ONE);
        assert_eq!((-Float256::ONE).powf(&huge), Float256::ONE);
        assert!(matches!(
            tiny.try_powf(huge),
            Err(Float256Error::Underflow(_))
        ));
        assert!(matches!(
            tiny.try_powf(-huge),
            Err(Float256Error::Overflow(_))
        ));
    }

    #[test]
    #[should_panic(expected = "below EXP_MIN")]
    fn fractional_power_cannot_silently_underflow() {
        Float256::from(2).powf(&Float256::from_f64(-1073741825.5));
    }

    #[test]
    #[should_panic(expected = "below EXP_MIN")]
    fn exponential_cannot_silently_underflow() {
        Float256::from(-1_000_000_000).exp();
    }

    #[test]
    fn constants_and_elementary_functions_match_float256() {
        let zero_f = Float::new(256);
        assert_eq!(Float256::PI.to_float(), zero_f.pi());
        assert_eq!(Float256::E.to_float(), zero_f.e());
        assert_eq!(Float256::EULER.to_float(), zero_f.euler());
        // Float::phi uses Float::sqrt (which grows precision to 257 bits), so verify against 300-bit phi rounded to 256 bits.
        assert_eq!(Float256::PHI, Float256::from_float(&Float::new(300).phi()));

        let x = Float256::from_rational(&Rational::new(Integer::from(3), Integer::from(7)));
        let y = Float256::from_rational(&Rational::new(Integer::from(5), Integer::from(11)));
        let fx = x.to_float();
        let fy = y.to_float();

        assert_eq!(x.sqrt(), Float256::from_float(&fx.sqrt()));
        assert_eq!(
            x.exp(),
            Float256::from_float(&x.to_float_with_prec(512).exp())
        );
        assert_eq!(x.expm1(), Float256::from_float(&fx.expm1()));
        assert_eq!(
            x.log(),
            Float256::from_float(&x.to_float_with_prec(512).log())
        );
        assert_eq!(x.log1p(), Float256::from_float(&fx.log1p()));
        assert_eq!(x.sin(), Float256::from_float(&fx.sin()));
        assert_eq!(x.cos(), Float256::from_float(&fx.cos()));
        let (s, c) = x.sin_cos();
        assert_eq!(s, Float256::from_float(&fx.sin()));
        assert_eq!(c, Float256::from_float(&fx.cos()));
        assert_eq!(x.tan(), Float256::from_float(&fx.tan()));
        assert_eq!(x.asin(), Float256::from_float(&fx.asin()));
        assert_eq!(x.acos(), Float256::from_float(&fx.acos()));
        assert_eq!(x.atan2(&y), Float256::from_float(&fx.atan2(&fy)));
        assert_eq!(x.sinh(), Float256::from_float(&fx.sinh()));
        assert_eq!(x.cosh(), Float256::from_float(&fx.cosh()));
        assert_eq!(x.tanh(), Float256::from_float(&fx.tanh()));
        assert_eq!(x.asinh(), Float256::from_float(&fx.asinh()));
        assert_eq!(
            (Float256::from_i64(2) + x).acosh(),
            Float256::from_float(&(Float::with_val(256, 2) + &fx).acosh())
        );
        assert_eq!(x.atanh(), Float256::from_float(&fx.atanh()));
        assert_eq!(
            x.powf(&y),
            Float256::from_float(&fx.powf_round(&fy, 256, RoundingDirection::Nearest))
        );
        assert_eq!(
            Float256::from_i64(-2).powf(&Float256::from_i64(3)),
            Float256::from_i64(-8)
        );
        assert_eq!(Float256::from_i64(-2).pow(5), Float256::from_i64(-32));
        assert_eq!(Float256::from_i64(-1).pow(u64::MAX), Float256::from_i64(-1));
    }

    #[test]
    fn negative_controls_checked_errors_and_guards() {
        let big = Float256 {
            m: [0, 0, 0, TOP],
            exp: Float256::EXP_MAX - 1,
            neg: false,
        };
        let tiny = Float256 {
            m: [0, 0, 0, TOP],
            exp: Float256::EXP_MIN + 1,
            neg: false,
        };

        // Overflow & underflow in mul, div, add, sub.
        assert!(matches!(big.try_mul(big), Err(Float256Error::Overflow(_))));
        assert!(matches!(
            tiny.try_mul(tiny),
            Err(Float256Error::Underflow(_))
        ));
        assert!(matches!(big.try_div(tiny), Err(Float256Error::Overflow(_))));
        assert!(matches!(
            tiny.try_div(big),
            Err(Float256Error::Underflow(_))
        ));
        assert!(matches!(
            Float256::MAX.try_add(Float256::MAX),
            Err(Float256Error::Overflow(_))
        ));
        // Rounding-carry overflow at EXP_MAX.
        let half_ulp_max = Float256 {
            m: [0, 0, 0, TOP],
            exp: Float256::EXP_MAX - 256,
            neg: false,
        };
        assert!(matches!(
            Float256::MAX.try_add(half_ulp_max),
            Err(Float256Error::Overflow(_))
        ));
        // Catastrophic cancellation below EXP_MIN.
        let min_plus_1ulp = Float256 {
            m: [1, 0, 0, TOP],
            exp: Float256::EXP_MIN,
            neg: false,
        };
        assert!(matches!(
            min_plus_1ulp.try_sub(Float256::MIN_POSITIVE),
            Err(Float256Error::Underflow(_))
        ));

        // Division by zero & domain errors.
        assert_eq!(
            Float256::ONE.try_div(Float256::ZERO),
            Err(Float256Error::DivisionByZero)
        );
        assert_eq!(Float256::ZERO.try_inv(), Err(Float256Error::DivisionByZero));
        assert_eq!(
            (-Float256::ONE).try_sqrt(),
            Err(Float256Error::InvalidDomain)
        );

        // Non-finite inputs rejected.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(Float256::try_from_f64(bad), Err(Float256Error::NonFinite));
            assert_eq!(
                Float256::try_from_float(&Float::with_val(256, bad)),
                Err(Float256Error::NonFinite)
            );
        }

        // Integer scaled out-of-window.
        assert!(matches!(
            Float256::try_from_integer_scaled(&Integer::one(), -(i64::from(Float256::EXP_MAX) + 5)),
            Err(Float256Error::Overflow(_))
        ));
        assert!(matches!(
            Float256::try_from_integer_scaled(&Integer::one(), -(i64::from(Float256::EXP_MIN) - 5)),
            Err(Float256Error::Underflow(_))
        ));

        // Invalid raw parts rejected.
        assert!(Float256::try_from_parts([0, 0, 0, 0], 1, false).is_none());
        assert!(Float256::try_from_parts([0, 0, 0, 0], 0, true).is_none());
        assert!(Float256::try_from_parts([1, 0, 0, 0], 1, false).is_none());
        assert!(Float256::try_from_parts([0, 0, 0, TOP], Float256::EXP_MAX + 1, false).is_none());
        assert!(Float256::try_from_parts([0, 0, 0, TOP], Float256::EXP_MIN - 1, false).is_none());

        // Negative control: flipping any limb is detected by Float comparison.
        let sample = Float256::PI;
        for limb in 0..4 {
            let mut m = sample.significand();
            m[limb] ^= 1;
            let corrupted = Float256::try_from_parts(m, sample.exponent(), false).unwrap();
            assert_ne!(corrupted, sample);
            assert_ne!(corrupted.to_float(), sample.to_float());
        }
    }

    #[test]
    fn catch_arithmetic_is_scoped_and_propagates_unrelated_panics() {
        let result = Float256::catch_arithmetic(|| {
            assert_eq!(
                Float256::catch_arithmetic(|| Float256::ONE / Float256::ZERO),
                Err(Float256Error::DivisionByZero)
            );
            (-Float256::ONE).sqrt()
        });
        assert_eq!(result, Err(Float256Error::InvalidDomain));

        let panic = std::panic::catch_unwind(|| {
            Float256::catch_arithmetic(|| std::panic::panic_any(Float256Error::NonFinite))
        })
        .unwrap_err();
        assert_eq!(
            panic.downcast_ref::<Float256Error>(),
            Some(&Float256Error::NonFinite)
        );
        assert!(!CATCH_ARITHMETIC.get());
    }

    #[test]
    #[should_panic(expected = "EXP_MAX")]
    fn operator_overflow_panics_loudly() {
        let _ = Float256::MAX + Float256::MAX;
    }

    #[test]
    #[should_panic(expected = "EXP_MIN")]
    fn operator_underflow_panics_loudly() {
        let _ = Float256::MIN_POSITIVE * Float256::MIN_POSITIVE;
    }

    #[test]
    #[should_panic(expected = "division by zero")]
    fn operator_div_by_zero_panics_loudly() {
        let _ = Float256::ONE / Float256::ZERO;
    }

    #[test]
    fn extreme_exponent_float_roundtrip_and_magnitude() {
        for x in [
            Float256::MIN_POSITIVE,
            -Float256::MIN_POSITIVE,
            Float256::MAX,
            -Float256::MAX,
            Float256::try_from_parts([1, 2, 3, TOP | 0x1234], Float256::EXP_MAX, false).unwrap(),
            Float256::try_from_parts([1, 2, 3, TOP | 0x1234], Float256::EXP_MIN, true).unwrap(),
        ] {
            let f = x.to_float();
            assert_eq!(Float256::try_from_float(&f).unwrap(), x);

            // Magnitude upper bound tightness: upper >= |x| and upper.next_down() < |x|.
            let upper = x.absolute_magnitude();
            assert!(upper.is_finite());
            let exact = x.abs().to_float();
            // Check tightness away from EXP_MIN/EXP_MAX boundaries where next_down/next_up can leave Float256's window.
            let to_float = |mag: Magnitude| -> Float {
                let exp = i64::from(mag.exponent()) - 31;
                Float256::try_from_limbs_scaled(&[u64::from(mag.significand())], false, -exp)
                    .unwrap()
                    .to_float()
            };
            if x.exponent() < Float256::EXP_MAX {
                assert!(to_float(upper) >= exact);
                if x.exponent() > Float256::EXP_MIN || x.significand() != [0, 0, 0, TOP] {
                    assert!(to_float(upper.next_down()) < exact);
                }
            }
        }
    }

    #[test]
    fn ordering_hashing_and_display() {
        let vals = [
            -Float256::from_i64(10),
            -Float256::ONE,
            Float256::ZERO,
            Float256::from_f64(0.5),
            Float256::ONE,
            Float256::PI,
            Float256::from_i64(10),
        ];
        for i in 0..vals.len() {
            assert_eq!(hash_of(&vals[i]), hash_of(&vals[i]));
            for j in 0..vals.len() {
                assert_eq!(vals[i].cmp(&vals[j]), i.cmp(&j));
                assert_eq!(vals[i].internal_cmp(&vals[j]), i.cmp(&j));
            }
        }
        assert_eq!(
            format!("{}", Float256::ONE),
            format!("{}", Float::with_val(256, 1))
        );
        assert_eq!(
            format!("{:e}", Float256::PI),
            format!("{:e}", Float::with_val(256, 0).pi())
        );
    }

    #[test]
    fn matrix_complex_and_pslq_interoperability() {
        // 1. Solve a 6x6 Hilbert linear system over FloatField<Float256>.
        let n = 6usize;
        let field = FloatField::<Float256>::new();
        let mut entries = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                entries.push(Float256::from_rational(&Rational::new(
                    Integer::one(),
                    Integer::from((i + j + 1) as i64),
                )));
            }
        }
        let a = Matrix::from_linear(entries, n as u32, n as u32, field).unwrap();
        let x_true: Vec<Float256> = (1..=n).map(|k| Float256::from_u64(k as u64)).collect();
        let x_vec = Matrix::from_linear(x_true.clone(), n as u32, 1, field).unwrap();
        let b = &a * &x_vec;
        let x_solved = a.solve(&b).unwrap();
        let tol = Float256 {
            m: [0, 0, 0, TOP],
            exp: -220,
            neg: false,
        };
        for (got, expected) in x_solved.into_vec().into_iter().zip(x_true) {
            assert!(
                (got - expected).abs() < tol,
                "got={got}, expected={expected}"
            );
        }

        // 2. Complex<Float256> arithmetic & Euler's identity e^(i*pi) + 1 ≈ 0.
        let z = Complex::new(Float256::ZERO, Float256::PI);
        let euler_err = (z.exp() + Complex::new(Float256::ONE, Float256::ZERO)).norm();
        assert!(
            euler_err.re
                < Float256 {
                    m: [0, 0, 0, TOP],
                    exp: -250,
                    neg: false
                }
        );

        // 3. PSLQ integer relation: phi^2 - phi - 1 = 0 -> [1, 1, -1] (up to sign).
        let phi = Float256::PHI;
        let rel = Integer::solve_integer_relation(
            &[Float256::ONE, phi, phi * phi],
            Float256 {
                m: [0, 0, 0, TOP],
                exp: -200,
                neg: false,
            },
            100,
            None,
            None,
        )
        .unwrap();
        assert_eq!(rel.len(), 3);
        assert!(
            rel == [Integer::from(1), Integer::from(1), Integer::from(-1)]
                || rel == [Integer::from(-1), Integer::from(-1), Integer::from(1)],
            "unexpected PSLQ relation: {rel:?}"
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_roundtrip_and_validation() {
        let x = -Float256::PI;
        let json = serde_json::to_string(&x).unwrap();
        let back: Float256 = serde_json::from_str(&json).unwrap();
        assert_eq!(back, x);
        // Reject unnormalized significand.
        let bad = serde_json::to_string(&([1u64, 0, 0, 0], 1i32, false)).unwrap();
        assert!(serde_json::from_str::<Float256>(&bad).is_err());
    }

    #[cfg(feature = "bincode")]
    #[test]
    fn bincode_roundtrip_and_validation() {
        let cfg = bincode::config::standard();
        let x = -Float256::E;
        let bytes = bincode::encode_to_vec(x, cfg).unwrap();
        let (back, _): (Float256, usize) = bincode::decode_from_slice(&bytes, cfg).unwrap();
        assert_eq!(back, x);
        let bad = bincode::encode_to_vec(([0u64; 4], 0i32, true), cfg).unwrap();
        assert!(bincode::decode_from_slice::<Float256, _>(&bad, cfg).is_err());
    }
}
