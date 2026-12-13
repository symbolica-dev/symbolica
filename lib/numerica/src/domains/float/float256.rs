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

/// Error returned by checked [`Float256`] arithmetic and conversions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Float256Error {
    /// The rounded binary exponent exceeded [`Float256::EXP_MAX`].
    Overflow(i64),
    /// The rounded binary exponent fell below [`Float256::EXP_MIN`].
    Underflow(i64),
    /// Division by zero was attempted.
    DivisionByZero,
    /// A non-finite floating-point value (NaN or infinity) cannot be represented.
    NonFinite,
    /// The input lies outside the real domain of the operation (e.g., `sqrt` of a negative value).
    InvalidDomain,
}

impl Display for Float256Error {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overflow(exp) => write!(
                f,
                "Float256 exponent {exp} exceeds EXP_MAX ({})",
                Float256::EXP_MAX
            ),
            Self::Underflow(exp) => write!(
                f,
                "Float256 exponent {exp} is below EXP_MIN ({})",
                Float256::EXP_MIN
            ),
            Self::DivisionByZero => f.write_str("Float256 division by zero"),
            Self::NonFinite => {
                f.write_str("cannot represent non-finite floating-point value in Float256")
            }
            Self::InvalidDomain => {
                f.write_str("input outside the real domain of Float256 operation")
            }
        }
    }
}

impl std::error::Error for Float256Error {}

#[cold]
#[inline(never)]
fn unwrap_or_panic(err: Float256Error) -> ! {
    panic!("{err}")
}

/// A stack-allocated, `Copy`, correctly-rounded 256-bit binary floating-point number.
///
/// Nonzero values represent `(-1)^neg * m * 2^(exp - 256)`, where `m` is a
/// normalized 256-bit little-endian unsigned significand (`m[3] >> 63 == 1`),
/// placing the magnitude in `[2^(exp - 1), 2^exp)`. Zero has the unique
/// canonical representation `m == [0; 4]`, `exp == 0`, `neg == false`.
///
/// The exponent is guarded to the MPFR default range
/// `[EXP_MIN, EXP_MAX] = [1 - 2^30, 2^30 - 1]`. Every arithmetic operation
/// (`add`, `sub`, `mul`, `div`, `sqrt`) and conversion rounds to nearest with
/// ties broken to even, matching a 256-bit MPFR [`Float`] bit-for-bit inside
/// the exponent window without heap allocations.
///
/// Checked methods (`try_add`, `try_sub`, `try_mul`, `try_div`, `try_inv`,
/// `try_sqrt`, `try_from_f64`, `try_from_integer_scaled`, `try_from_rational`,
/// `try_from_float`) return [`Err(Float256Error)`] on overflow, underflow,
/// division by zero, or non-finite inputs; operator and trait paths panic
/// loudly instead of silently wrapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Float256 {
    m: [u64; 4],
    exp: i32,
    neg: bool,
}

#[cfg(feature = "serde")]
impl serde::Serialize for Float256 {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        (self.m, self.exp, self.neg).serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Float256 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let (m, exp, neg) = <([u64; 4], i32, bool)>::deserialize(deserializer)?;
        let value = Self { m, exp, neg };
        if value.is_valid() {
            Ok(value)
        } else {
            Err(serde::de::Error::custom("invalid Float256 representation"))
        }
    }
}

#[cfg(feature = "bincode")]
impl bincode::Encode for Float256 {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> Result<(), bincode::error::EncodeError> {
        (self.m, self.exp, self.neg).encode(encoder)
    }
}

#[cfg(feature = "bincode")]
bincode::impl_borrow_decode!(Float256);

#[cfg(feature = "bincode")]
impl<Context> bincode::Decode<Context> for Float256 {
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let (m, exp, neg) = <([u64; 4], i32, bool)>::decode(decoder)?;
        let value = Self { m, exp, neg };
        if value.is_valid() {
            Ok(value)
        } else {
            Err(bincode::error::DecodeError::Other(
                "invalid Float256 representation",
            ))
        }
    }
}

impl Float256 {
    /// Exact zero.
    pub const ZERO: Self = Self {
        m: [0; 4],
        exp: 0,
        neg: false,
    };

    /// Exact one.
    pub const ONE: Self = Self {
        m: [0, 0, 0, TOP],
        exp: 1,
        neg: false,
    };

    /// Smallest admissible binary exponent (matches MPFR's default `emin`):
    /// magnitudes are `>= 2^(EXP_MIN - 1)`.
    pub const EXP_MIN: i32 = 1 - (1 << 30);

    /// Largest admissible binary exponent (matches MPFR's default `emax`):
    /// magnitudes are `< 2^EXP_MAX`.
    pub const EXP_MAX: i32 = (1 << 30) - 1;

    /// Smallest positive representable value (`2^(EXP_MIN - 1)`).
    pub const MIN_POSITIVE: Self = Self {
        m: [0, 0, 0, TOP],
        exp: Self::EXP_MIN,
        neg: false,
    };

    /// Largest finite representable value (`(1 - 2^-256) * 2^EXP_MAX`).
    pub const MAX: Self = Self {
        m: [u64::MAX; 4],
        exp: Self::EXP_MAX,
        neg: false,
    };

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

    /// Construct a [`Float256`] from raw parts after validating all representation invariants.
    pub const fn try_from_parts(m: [u64; 4], exp: i32, neg: bool) -> Option<Self> {
        let candidate = Self { m, exp, neg };
        if candidate.is_valid() {
            Some(candidate)
        } else {
            None
        }
    }

    /// Return the normalized 256-bit little-endian significand limbs (`[0; 4]` for zero).
    #[inline(always)]
    pub const fn significand(&self) -> [u64; 4] {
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
        // Canonical invariant: nonzero values have the top bit of m[3] set; zero has m == [0; 4].
        self.m[3] == 0
    }

    /// Return whether all internal invariants hold (normalized significand, guarded exponent,
    /// canonical zero).
    #[inline]
    pub const fn is_valid(&self) -> bool {
        if (self.m[0] | self.m[1] | self.m[2] | self.m[3]) == 0 {
            return self.exp == 0 && !self.neg;
        }
        (self.m[3] & TOP) != 0 && self.exp >= Self::EXP_MIN && self.exp <= Self::EXP_MAX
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
        for i in (0..4).rev() {
            match self.m[i].cmp(&other.m[i]) {
                Ordering::Equal => {}
                ord => return ord,
            }
        }
        Ordering::Equal
    }

    /// Specialized 5-limb round-to-nearest-even exit shared by all arithmetic and conversions.
    /// `w4` must have its top bit set; `w0` holds guard and round bits; `sticky` summarizes all
    /// bits strictly below `w0`.
    #[inline(always)]
    fn try_round5(
        w0: u64,
        w1: u64,
        w2: u64,
        w3: u64,
        w4: u64,
        sticky: bool,
        mut exp: i64,
        neg: bool,
    ) -> Result<Self, Float256Error> {
        debug_assert!(w4 & TOP != 0);
        let mut m0 = w1;
        let mut m1 = w2;
        let mut m2 = w3;
        let mut m3 = w4;
        if (w0 & TOP) != 0 && (sticky || (w0 & !TOP) != 0 || (m0 & 1) != 0) {
            let (s0, c0) = m0.overflowing_add(1);
            m0 = s0;
            if c0 {
                let (s1, c1) = m1.overflowing_add(1);
                m1 = s1;
                if c1 {
                    let (s2, c2) = m2.overflowing_add(1);
                    m2 = s2;
                    if c2 {
                        let (s3, c3) = m3.overflowing_add(1);
                        m3 = s3;
                        if c3 {
                            m0 = 0;
                            m1 = 0;
                            m2 = 0;
                            m3 = TOP;
                            exp += 1;
                        }
                    }
                }
            }
        }
        if exp > Self::EXP_MAX as i64 {
            return Err(Float256Error::Overflow(exp));
        }
        if exp < Self::EXP_MIN as i64 {
            return Err(Float256Error::Underflow(exp));
        }
        Ok(Self {
            m: [m0, m1, m2, m3],
            exp: exp as i32,
            neg,
        })
    }

    /// `|a| + |b|` with sign `neg` (requires `a.exp >= b.exp`, both nonzero).
    #[inline(always)]
    fn try_add_mag(a: &Self, b: &Self, neg: bool) -> Result<Self, Float256Error> {
        let d = (i64::from(a.exp) - i64::from(b.exp)) as u64;
        // If d >= 258, b < 2^(a.exp - 258) = 1/4 ulp(a) strictly -> rounds to a unchanged.
        if d >= 258 {
            return Ok(Self {
                m: a.m,
                exp: a.exp,
                neg,
            });
        }
        let ([y0, y1, y2, y3, y4], sticky) = shr5_from4(b.m, d as u32);
        let t1 = u128::from(a.m[0]) + u128::from(y1);
        let s1 = t1 as u64;
        let t2 = u128::from(a.m[1]) + u128::from(y2) + (t1 >> 64);
        let s2 = t2 as u64;
        let t3 = u128::from(a.m[2]) + u128::from(y3) + (t2 >> 64);
        let s3 = t3 as u64;
        let t4 = u128::from(a.m[3]) + u128::from(y4) + (t3 >> 64);
        let s4 = t4 as u64;
        let carry = (t4 >> 64) as u64;
        if carry != 0 {
            let lost = (y0 & 1) != 0;
            let r0 = (y0 >> 1) | (s1 << 63);
            let r1 = (s1 >> 1) | (s2 << 63);
            let r2 = (s2 >> 1) | (s3 << 63);
            let r3 = (s3 >> 1) | (s4 << 63);
            let r4 = (s4 >> 1) | TOP;
            return Self::try_round5(
                r0,
                r1,
                r2,
                r3,
                r4,
                sticky || lost,
                i64::from(a.exp) + 1,
                neg,
            );
        }
        Self::try_round5(y0, s1, s2, s3, s4, sticky, i64::from(a.exp), neg)
    }

    /// `|a| - |b|` with sign `neg` (requires `|a| >= |b|`, both nonzero).
    #[inline(always)]
    fn try_sub_mag(a: &Self, b: &Self, neg: bool) -> Result<Self, Float256Error> {
        let d = (i64::from(a.exp) - i64::from(b.exp)) as u64;
        // If d >= 258, b < 2^(a.exp - 258) strictly -> even for a = 2^(e-1), b < 1/2 ulp of the lower binade.
        if d >= 258 {
            return Ok(Self {
                m: a.m,
                exp: a.exp,
                neg,
            });
        }
        let ([y0, y1, y2, y3, y4], sticky) = shr5_from4(b.m, d as u32);
        let (r0_a, b0_a) = 0u64.overflowing_sub(y0);
        let (r0, b0_b) = r0_a.overflowing_sub(u64::from(sticky));
        let br0 = u64::from(b0_a) + u64::from(b0_b);

        let (r1_a, b1_a) = a.m[0].overflowing_sub(y1);
        let (r1, b1_b) = r1_a.overflowing_sub(br0);
        let br1 = u64::from(b1_a) + u64::from(b1_b);

        let (r2_a, b2_a) = a.m[1].overflowing_sub(y2);
        let (r2, b2_b) = r2_a.overflowing_sub(br1);
        let br2 = u64::from(b2_a) + u64::from(b2_b);

        let (r3_a, b3_a) = a.m[2].overflowing_sub(y3);
        let (r3, b3_b) = r3_a.overflowing_sub(br2);
        let br3 = u64::from(b3_a) + u64::from(b3_b);

        let (r4_a, _b4_a) = a.m[3].overflowing_sub(y4);
        let (r4, _b4_b) = r4_a.overflowing_sub(br3);

        // Fast path: top bit still set.
        if (r4 & TOP) != 0 {
            return Self::try_round5(r0, r1, r2, r3, r4, sticky, i64::from(a.exp), neg);
        }
        // Fast path: small cancellation within top limb.
        if r4 != 0 {
            let lz = r4.leading_zeros();
            let inv = 64 - lz;
            let mut w0 = r0 << lz;
            let w1 = (r1 << lz) | (r0 >> inv);
            let w2 = (r2 << lz) | (r1 >> inv);
            let w3 = (r3 << lz) | (r2 >> inv);
            let w4 = (r4 << lz) | (r3 >> inv);
            if sticky {
                w0 |= 1;
            }
            return Self::try_round5(
                w0,
                w1,
                w2,
                w3,
                w4,
                sticky,
                i64::from(a.exp) - i64::from(lz),
                neg,
            );
        }
        // Heavy cancellation (r4 == 0).
        let r = [r0, r1, r2, r3, 0];
        let mut lz = 64u32;
        let mut top = 3usize;
        loop {
            if r[top] != 0 {
                lz += r[top].leading_zeros();
                break;
            }
            if top == 0 {
                return Ok(Self::ZERO);
            }
            lz += 64;
            top -= 1;
        }
        let mut r2 = shl5(r, lz);
        if sticky {
            r2[0] |= 1;
        }
        Self::try_round5(
            r2[0],
            r2[1],
            r2[2],
            r2[3],
            r2[4],
            sticky,
            i64::from(a.exp) - i64::from(lz),
            neg,
        )
    }

    /// Correctly rounded checked addition (`self + rhs`).
    #[inline(always)]
    pub fn try_add(self, rhs: Self) -> Result<Self, Float256Error> {
        if rhs.is_zero() {
            return Ok(self);
        }
        if self.is_zero() {
            return Ok(rhs);
        }
        if self.neg == rhs.neg {
            if self.exp >= rhs.exp {
                Self::try_add_mag(&self, &rhs, self.neg)
            } else {
                Self::try_add_mag(&rhs, &self, self.neg)
            }
        } else {
            match self.cmp_abs(&rhs) {
                Ordering::Equal => Ok(Self::ZERO),
                Ordering::Greater => Self::try_sub_mag(&self, &rhs, self.neg),
                Ordering::Less => Self::try_sub_mag(&rhs, &self, rhs.neg),
            }
        }
    }

    /// Correctly rounded checked subtraction (`self - rhs`).
    #[inline(always)]
    pub fn try_sub(self, rhs: Self) -> Result<Self, Float256Error> {
        self.try_add(rhs.neg())
    }

    /// Correctly rounded checked multiplication (`self * rhs`).
    #[inline(always)]
    pub fn try_mul(self, rhs: Self) -> Result<Self, Float256Error> {
        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::ZERO);
        }
        let [p0, p1, p2, p3, p4, p5, p6, p7] = mul_4x4(self.m, rhs.m);
        let neg = self.neg != rhs.neg;
        let exp = i64::from(self.exp) + i64::from(rhs.exp);
        if (p7 & TOP) == 0 {
            let w4 = (p7 << 1) | (p6 >> 63);
            let w3 = (p6 << 1) | (p5 >> 63);
            let w2 = (p5 << 1) | (p4 >> 63);
            let w1 = (p4 << 1) | (p3 >> 63);
            let w0 = (p3 << 1) | (p2 >> 63);
            let sticky = ((p2 & !TOP) | p1 | p0) != 0;
            return Self::try_round5(w0, w1, w2, w3, w4, sticky, exp - 1, neg);
        }
        let sticky = (p0 | p1 | p2) != 0;
        Self::try_round5(p3, p4, p5, p6, p7, sticky, exp, neg)
    }

    /// Correctly rounded checked division (`self / rhs`).
    pub fn try_div(self, rhs: Self) -> Result<Self, Float256Error> {
        if rhs.is_zero() {
            return Err(Float256Error::DivisionByZero);
        }
        if self.is_zero() {
            return Ok(Self::ZERO);
        }
        // N = A * 2^257 (9 limbs), Q = floor(N / B), R = N mod B.
        let a = self.m;
        let mut u = [0u64; 10];
        u[4] = a[0] << 1;
        u[5] = (a[1] << 1) | (a[0] >> 63);
        u[6] = (a[2] << 1) | (a[1] >> 63);
        u[7] = (a[3] << 1) | (a[2] >> 63);
        u[8] = a[3] >> 63;
        let (q, rem_nonzero) = divrem_9_by_4(&mut u, &rhs.m);
        // Q < 2^258: bit length L in {257, 258}.
        let l = if q[4] >> 1 != 0 { 258i64 } else { 257i64 };
        debug_assert!(q[4] != 0 && q[5] == 0);
        let s = (320 - l) as u32;
        let w = shl5([q[0], q[1], q[2], q[3], q[4]], s);
        let exp = i64::from(self.exp) - i64::from(rhs.exp) + 63 - i64::from(s);
        Self::try_round5(
            w[0],
            w[1],
            w[2],
            w[3],
            w[4],
            rem_nonzero,
            exp,
            self.neg != rhs.neg,
        )
    }

    /// Correctly rounded checked multiplicative inverse (`1 / self`).
    #[inline]
    pub fn try_inv(self) -> Result<Self, Float256Error> {
        Self::ONE.try_div(self)
    }

    /// Correctly rounded checked square root (`sqrt(self)`).
    pub fn try_sqrt(self) -> Result<Self, Float256Error> {
        if self.is_zero() {
            return Ok(Self::ZERO);
        }
        if self.neg {
            return Err(Float256Error::InvalidDomain);
        }
        let exp = i64::from(self.exp);
        let out_exp = (exp + 1).div_euclid(2);
        let even = (exp & 1) == 0;

        // Build exact 512-bit radicand N in [2^510, 2^512) so floor(sqrt(N)) lies in [2^255, 2^256).
        let n: [u64; 8] = if even {
            [0, 0, 0, 0, self.m[0], self.m[1], self.m[2], self.m[3]]
        } else {
            [
                0,
                0,
                0,
                self.m[0] << 63,
                (self.m[0] >> 1) | (self.m[1] << 63),
                (self.m[1] >> 1) | (self.m[2] << 63),
                (self.m[2] >> 1) | (self.m[3] << 63),
                self.m[3] >> 1,
            ]
        };

        // Seed r ≈ 1 / sqrt(scaled) from f64 (53 bits) and refine with 3 division-free Newton steps
        // r_{k+1} = r_k * (3 - scaled * r_k^2) / 2 (53 -> 106 -> 212 -> 256 bits), then y = scaled * r.
        let scaled = Self {
            m: self.m,
            exp: if even { 2 } else { 1 },
            neg: false,
        };
        let three = Self::from_u64(3);
        let mut r = Self::from_f64(1.0 / scaled.to_f64().sqrt());
        for _ in 0..3 {
            let r2 = r.try_mul(r)?;
            let sr2 = scaled.try_mul(r2)?;
            let mut factor = three.try_sub(sr2)?;
            factor.exp -= 1;
            r = r.try_mul(factor)?;
        }
        let y = scaled.try_mul(r)?;

        let mut q = if y.exp == 1 {
            y.m
        } else if y.exp >= 2 {
            [u64::MAX; 4]
        } else {
            [0, 0, 0, TOP]
        };

        // Exact 512-bit verification & ±1 ULP correction to find floor(sqrt(N)).
        let mut q2 = mul_4x4(q, q);
        while cmp_8(&q2, &n) == Ordering::Greater {
            dec_4(&mut q);
            q2 = mul_4x4(q, q);
        }
        loop {
            let rem = sub_8(&n, &q2);
            // (q + 1)^2 <= N iff rem >= 2*q + 1.
            let two_q_plus_1 = [
                (q[0] << 1) | 1,
                (q[1] << 1) | (q[0] >> 63),
                (q[2] << 1) | (q[1] >> 63),
                (q[3] << 1) | (q[2] >> 63),
                q[3] >> 63,
            ];
            let rem_ge = rem[5] != 0
                || rem[6] != 0
                || rem[7] != 0
                || cmp_5(&rem[..5], &two_q_plus_1) != Ordering::Less;
            if rem_ge && q != [u64::MAX; 4] {
                inc_4(&mut q);
                q2 = mul_4x4(q, q);
            } else {
                // Round to nearest: since (q + 1/2)^2 = q^2 + q + 1/4 is never an integer,
                // sqrt(N) > q + 1/2 iff rem > q.
                let round_up = rem[4] != 0
                    || rem[5] != 0
                    || rem[6] != 0
                    || rem[7] != 0
                    || cmp_4(&rem[..4], &q) == Ordering::Greater;
                let mut final_exp = out_exp;
                if round_up && inc_4(&mut q) {
                    q = [0, 0, 0, TOP];
                    final_exp += 1;
                }
                return Ok(Self {
                    m: q,
                    exp: final_exp as i32,
                    neg: false,
                });
            }
        }
    }

    /// Correctly rounded `(-1)^neg * mag * 2^-shift` from little-endian 64-bit magnitude limbs.
    pub fn try_from_limbs_scaled(
        mag: &[u64],
        neg: bool,
        shift: i64,
    ) -> Result<Self, Float256Error> {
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
            .ok_or(Float256Error::Overflow(i64::MAX))?;
        let exp = bits.saturating_sub(shift);
        if exp > i64::from(Self::EXP_MAX) {
            return Err(Float256Error::Overflow(exp));
        }
        if exp < i64::from(Self::EXP_MIN) - 1 {
            return Err(Float256Error::Underflow(exp));
        }

        // Extract a normalized 320-bit window with the top bit at bit 319.
        let mut w = [0u64; 5];
        let mut sticky = false;
        if bits <= 320 {
            let up = (320 - bits) as u32;
            let mut src = [0u64; 5];
            src[..n].copy_from_slice(&mag[..n]);
            w = shl5(src, up);
        } else {
            let down = (bits - 320) as u64;
            let q = (down / 64) as usize;
            let r = (down % 64) as u32;
            for &x in &mag[..q] {
                if x != 0 {
                    sticky = true;
                    break;
                }
            }
            if r > 0 && (mag[q] & ((1u64 << r) - 1)) != 0 {
                sticky = true;
            }
            for (i, slot) in w.iter_mut().enumerate() {
                let lo = mag.get(q + i).copied().unwrap_or(0);
                let hi = mag.get(q + i + 1).copied().unwrap_or(0);
                *slot = if r == 0 {
                    lo
                } else {
                    (lo >> r) | (hi << (64 - r))
                };
            }
        }
        Self::try_round5(w[0], w[1], w[2], w[3], w[4], sticky, exp, neg)
    }

    /// Correctly rounded checked conversion of `value * 2^-shift`.
    pub fn try_from_integer_scaled(value: &Integer, shift: i64) -> Result<Self, Float256Error> {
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
            m: [0, 0, 0, mag << lz],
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
            m: [0, 0, 0, value << lz],
            exp: 64 - lz as i32,
            neg: false,
        }
    }

    /// Exact conversion from a finite `f64`. Returns [`Err(Float256Error::NonFinite)`] for NaN or
    /// infinity. Both `+0.0` and `-0.0` map to canonical [`Float256::ZERO`].
    #[inline]
    pub fn try_from_f64(value: f64) -> Result<Self, Float256Error> {
        if !value.is_finite() {
            return Err(Float256Error::NonFinite);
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
                m: [0, 0, 0, frac << lz],
                exp: -1010 - lz as i32,
                neg,
            })
        } else {
            Ok(Self {
                m: [0, 0, 0, TOP | (frac << 11)],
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
        let low_nonzero = (self.m[0] | self.m[1] | self.m[2]) != 0;
        if e >= -1022 {
            let mut sig = self.m[3] >> 11;
            let guard = ((self.m[3] >> 10) & 1) != 0;
            let sticky = low_nonzero || (self.m[3] & ((1u64 << 10) - 1)) != 0;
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
                let sticky = low_nonzero || (self.m[3] & !TOP) != 0;
                u64::from(sticky)
            } else {
                let mut s = self.m[3] >> shift;
                let guard = ((self.m[3] >> (shift - 1)) & 1) != 0;
                let sticky = low_nonzero || (self.m[3] & ((1u64 << (shift - 1)) - 1)) != 0;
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
    pub fn try_from_rational(value: &Rational) -> Result<Self, Float256Error> {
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
            return Err(Float256Error::Overflow(approx_exp));
        }
        if approx_exp < i64::from(Self::EXP_MIN) - 1 {
            return Err(Float256Error::Underflow(approx_exp));
        }
        let f = Float::from_rational_round(value, 256, RoundingDirection::Nearest);
        if !f.is_finite() {
            return Err(Float256Error::Overflow(i64::from(Self::EXP_MAX) + 1));
        }
        if Scalar::is_zero(&f) {
            return Err(Float256Error::Underflow(i64::from(Self::EXP_MIN) - 1));
        }
        Self::try_from_float(&f)
    }

    /// Correctly rounded conversion from a [`Rational`].
    ///
    /// Panics if the rounded exponent falls outside `[EXP_MIN, EXP_MAX]`.
    #[inline]
    pub fn from_rational(value: &Rational) -> Self {
        Self::try_from_rational(value).unwrap_or_else(|e| unwrap_or_panic(e))
    }

    /// Correctly rounded checked conversion from a multi-precision [`Float`] of any precision.
    pub fn try_from_float(value: &Float) -> Result<Self, Float256Error> {
        let mut buf = Vec::with_capacity(48);
        value.serialize_into(&mut buf);
        let Some(&tag) = buf.first() else {
            return Err(Float256Error::NonFinite);
        };
        match tag {
            0 => Ok(Self::ZERO),
            1 | 2 => {
                let neg = tag == 2;
                let mut zigzag = 0u64;
                let mut idx = 1usize;
                for shift in (0..70).step_by(7) {
                    let byte = *buf.get(idx).ok_or(Float256Error::NonFinite)?;
                    idx += 1;
                    zigzag |= u64::from(byte & 0x7f) << shift;
                    if (byte & 0x80) == 0 {
                        break;
                    }
                }
                let exponent = ((zigzag >> 1) as i64) ^ -((zigzag & 1) as i64);
                let sig = &buf[idx..];
                debug_assert!(!sig.is_empty() && (sig[sig.len() - 1] & 0x80) != 0);

                if exponent > i64::from(Self::EXP_MAX) {
                    return Err(Float256Error::Overflow(exponent));
                }
                if exponent < i64::from(Self::EXP_MIN) - 1 {
                    return Err(Float256Error::Underflow(exponent));
                }

                let (w, sticky) = if sig.len() <= 40 {
                    let mut padded = [0u8; 40];
                    padded[40 - sig.len()..].copy_from_slice(sig);
                    let w = [
                        u64::from_le_bytes(padded[0..8].try_into().unwrap()),
                        u64::from_le_bytes(padded[8..16].try_into().unwrap()),
                        u64::from_le_bytes(padded[16..24].try_into().unwrap()),
                        u64::from_le_bytes(padded[24..32].try_into().unwrap()),
                        u64::from_le_bytes(padded[32..40].try_into().unwrap()),
                    ];
                    (w, false)
                } else {
                    let skip = sig.len() - 40;
                    let sticky = sig[..skip].iter().any(|&b| b != 0);
                    let top = &sig[skip..];
                    let w = [
                        u64::from_le_bytes(top[0..8].try_into().unwrap()),
                        u64::from_le_bytes(top[8..16].try_into().unwrap()),
                        u64::from_le_bytes(top[16..24].try_into().unwrap()),
                        u64::from_le_bytes(top[24..32].try_into().unwrap()),
                        u64::from_le_bytes(top[32..40].try_into().unwrap()),
                    ];
                    (w, sticky)
                };

                Self::try_round5(w[0], w[1], w[2], w[3], w[4], sticky, exponent, neg)
            }
            _ => Err(Float256Error::NonFinite),
        }
    }

    /// Correctly rounded conversion from a multi-precision [`Float`].
    ///
    /// Panics if `value` is non-finite or its rounded exponent falls outside `[EXP_MIN, EXP_MAX]`.
    #[inline]
    pub fn from_float(value: &Float) -> Self {
        Self::try_from_float(value).unwrap_or_else(|e| unwrap_or_panic(e))
    }

    /// Exact conversion to a 256-bit multi-precision [`Float`].
    #[inline]
    pub fn to_float(self) -> Float {
        self.to_float_with_prec(256)
    }

    /// Convert to a multi-precision [`Float`] with precision `prec` bits (exact for `prec >= 256`,
    /// rounded to nearest-even for `prec < 256`).
    pub fn to_float_with_prec(self, prec: u32) -> Float {
        if self.is_zero() {
            return Float::new(prec);
        }
        // Encode canonical binary payload matching `serialization.rs`: O(1) time & memory even at EXP_MAX / EXP_MIN.
        let mut payload = [0u8; 48];
        payload[0] = if self.neg { 2 } else { 1 };
        let mut len = 1usize;
        let e = i64::from(self.exp);
        let mut zz = ((e as u64) << 1) ^ ((e >> 63) as u64);
        loop {
            let byte = (zz & 0x7f) as u8;
            zz >>= 7;
            payload[len] = byte | if zz == 0 { 0 } else { 0x80 };
            len += 1;
            if zz == 0 {
                break;
            }
        }
        let mut le = [0u8; 32];
        for i in 0..4 {
            le[i * 8..(i + 1) * 8].copy_from_slice(&self.m[i].to_le_bytes());
        }
        let first = le.iter().position(|&b| b != 0).unwrap();
        let sig_len = 32 - first;
        payload[len..len + sig_len].copy_from_slice(&le[first..]);
        len += sig_len;

        let target_prec = prec.max(256);
        let mut out = Float::try_deserialize(&payload[..len], target_prec)
            .expect("valid Float256 is always representable at >= 256 bits");
        if prec < 256 {
            out.set_prec(prec);
        }
        out
    }

    /// Return the exact signed integer significand and binary exponent `(v, e)` such that
    /// `self == v * 2^e` (`(0, 0)` for zero).
    pub fn to_integer_exp(self) -> (Integer, i64) {
        if self.is_zero() {
            return (Integer::zero(), 0);
        }
        (
            integer_from_u64_limbs_4(self.m, self.neg),
            i64::from(self.exp) - 256,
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

    #[inline]
    fn exact_i64(&self) -> Option<i64> {
        if self.is_zero() {
            return Some(0);
        }
        if self.exp <= 0 || self.exp > 64 {
            return None;
        }
        // Fractional bits must all be zero.
        if (self.m[0] | self.m[1] | self.m[2]) != 0 {
            return None;
        }
        let shift = 64 - self.exp as u32;
        if shift > 0 && (self.m[3] & ((1u64 << shift) - 1)) != 0 {
            return None;
        }
        let mag = self.m[3] >> shift;
        if self.neg {
            if mag == (1u64 << 63) {
                Some(i64::MIN)
            } else if mag < (1u64 << 63) {
                Some(-(mag as i64))
            } else {
                None
            }
        } else {
            i64::try_from(mag).ok()
        }
    }
}

impl Ord for Float256 {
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

impl PartialOrd for Float256 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl InternalOrdering for Float256 {
    #[inline]
    fn internal_cmp(&self, other: &Self) -> Ordering {
        self.cmp(other)
    }
}

impl Display for Float256 {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.to_float(), f)
    }
}

impl LowerExp for Float256 {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        LowerExp::fmt(&self.to_float(), f)
    }
}

impl Neg for Float256 {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self::Output {
        Float256::neg(self)
    }
}

impl Neg for &Float256 {
    type Output = Float256;

    #[inline(always)]
    fn neg(self) -> Self::Output {
        Float256::neg(*self)
    }
}

impl Add for Float256 {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        self.try_add(rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl Add<&Float256> for Float256 {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: &Float256) -> Self::Output {
        self.try_add(*rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl Add<Float256> for &Float256 {
    type Output = Float256;

    #[inline(always)]
    fn add(self, rhs: Float256) -> Self::Output {
        (*self).try_add(rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl Add<&Float256> for &Float256 {
    type Output = Float256;

    #[inline(always)]
    fn add(self, rhs: &Float256) -> Self::Output {
        (*self).try_add(*rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl Sub for Float256 {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self::Output {
        self.try_sub(rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl Sub<&Float256> for Float256 {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: &Float256) -> Self::Output {
        self.try_sub(*rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl Sub<Float256> for &Float256 {
    type Output = Float256;

    #[inline(always)]
    fn sub(self, rhs: Float256) -> Self::Output {
        (*self).try_sub(rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl Sub<&Float256> for &Float256 {
    type Output = Float256;

    #[inline(always)]
    fn sub(self, rhs: &Float256) -> Self::Output {
        (*self).try_sub(*rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl Mul for Float256 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        self.try_mul(rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl Mul<&Float256> for Float256 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: &Float256) -> Self::Output {
        self.try_mul(*rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl Mul<Float256> for &Float256 {
    type Output = Float256;

    #[inline(always)]
    fn mul(self, rhs: Float256) -> Self::Output {
        (*self).try_mul(rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl Mul<&Float256> for &Float256 {
    type Output = Float256;

    #[inline(always)]
    fn mul(self, rhs: &Float256) -> Self::Output {
        (*self).try_mul(*rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl Div for Float256 {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: Self) -> Self::Output {
        self.try_div(rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl Div<&Float256> for Float256 {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: &Float256) -> Self::Output {
        self.try_div(*rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl Div<Float256> for &Float256 {
    type Output = Float256;

    #[inline(always)]
    fn div(self, rhs: Float256) -> Self::Output {
        (*self).try_div(rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl Div<&Float256> for &Float256 {
    type Output = Float256;

    #[inline(always)]
    fn div(self, rhs: &Float256) -> Self::Output {
        (*self).try_div(*rhs).unwrap_or_else(|e| unwrap_or_panic(e))
    }
}

impl AddAssign for Float256 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl AddAssign<&Float256> for Float256 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: &Float256) {
        *self = *self + *rhs;
    }
}

impl SubAssign for Float256 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl SubAssign<&Float256> for Float256 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: &Float256) {
        *self = *self - *rhs;
    }
}

impl MulAssign for Float256 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl MulAssign<&Float256> for Float256 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: &Float256) {
        *self = *self * *rhs;
    }
}

impl DivAssign for Float256 {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl DivAssign<&Float256> for Float256 {
    #[inline(always)]
    fn div_assign(&mut self, rhs: &Float256) {
        *self = *self / *rhs;
    }
}

impl From<i32> for Float256 {
    #[inline(always)]
    fn from(value: i32) -> Self {
        Self::from_i64(i64::from(value))
    }
}

impl From<u32> for Float256 {
    #[inline(always)]
    fn from(value: u32) -> Self {
        Self::from_u64(u64::from(value))
    }
}

impl From<i64> for Float256 {
    #[inline(always)]
    fn from(value: i64) -> Self {
        Self::from_i64(value)
    }
}

impl From<u64> for Float256 {
    #[inline(always)]
    fn from(value: u64) -> Self {
        Self::from_u64(value)
    }
}

impl From<usize> for Float256 {
    #[inline(always)]
    fn from(value: usize) -> Self {
        Self::from_u64(value as u64)
    }
}

impl From<i128> for Float256 {
    #[inline]
    fn from(value: i128) -> Self {
        let a = value.unsigned_abs();
        Self::try_from_limbs_scaled(&[a as u64, (a >> 64) as u64], value < 0, 0).unwrap()
    }
}

impl From<u128> for Float256 {
    #[inline]
    fn from(value: u128) -> Self {
        Self::try_from_limbs_scaled(&[value as u64, (value >> 64) as u64], false, 0).unwrap()
    }
}

impl TryFrom<f64> for Float256 {
    type Error = Float256Error;

    #[inline(always)]
    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::try_from_f64(value)
    }
}

impl TryFrom<&Float> for Float256 {
    type Error = Float256Error;

    #[inline(always)]
    fn try_from(value: &Float) -> Result<Self, Self::Error> {
        Self::try_from_float(value)
    }
}

impl TryFrom<Float> for Float256 {
    type Error = Float256Error;

    #[inline(always)]
    fn try_from(value: Float) -> Result<Self, Self::Error> {
        Self::try_from_float(&value)
    }
}

impl From<Float256> for Float {
    #[inline(always)]
    fn from(value: Float256) -> Self {
        value.to_float()
    }
}

impl From<&Float256> for Float {
    #[inline(always)]
    fn from(value: &Float256) -> Self {
        value.to_float()
    }
}

impl From<&Integer> for Float256 {
    #[inline]
    fn from(value: &Integer) -> Self {
        Self::from_integer_scaled(value, 0)
    }
}

impl From<Integer> for Float256 {
    #[inline]
    fn from(value: Integer) -> Self {
        Self::from_integer_scaled(&value, 0)
    }
}

impl From<&Rational> for Float256 {
    #[inline]
    fn from(value: &Rational) -> Self {
        Self::from_rational(value)
    }
}

impl From<Rational> for Float256 {
    #[inline]
    fn from(value: Rational) -> Self {
        Self::from_rational(&value)
    }
}

impl Numeric for Float256 {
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
        Float256::neg(*self)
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
        if self.m == [0, 0, 0, TOP] && self.exp == 1 {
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
        256
    }

    #[inline(always)]
    fn set_precision(&mut self, _precision: u32) {}

    #[inline(always)]
    fn get_epsilon(&self) -> f64 {
        2.0f64.powi(-256)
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

impl Scalar for Float256 {
    #[inline(always)]
    fn is_zero(&self) -> bool {
        Float256::is_zero(self)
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
        Float256::from_rational(rat)
    }
}

impl RealScalar for Float256 {
    #[inline]
    fn minimum_roundoff(&self) -> Magnitude {
        Magnitude::ONE.scale_pow2(i64::from(Self::EXP_MIN) - 2)
    }

    #[inline]
    fn absolute_magnitude(&self) -> Magnitude {
        if self.is_zero() {
            return Magnitude::ZERO;
        }
        let hi32 = (self.m[3] >> 32) as u32;
        let discarded = (self.m[3] as u32) != 0 || (self.m[2] | self.m[1] | self.m[0]) != 0;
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
        (self.m[3] >> (64 - self.exp as u32)) as usize
    }

    #[inline]
    fn to_f64(&self) -> f64 {
        Float256::to_f64(*self)
    }

    fn round_to_nearest_integer(&self) -> Integer {
        if self.is_zero() || self.exp < 0 {
            return Integer::zero();
        }
        if self.exp == 0 {
            // Magnitude in [1/2, 1): exact ±1/2 ties to even 0.
            if self.m == [0, 0, 0, TOP] {
                return Integer::zero();
            }
            return if self.neg {
                Integer::from(-1)
            } else {
                Integer::from(1)
            };
        }
        if self.exp >= 256 {
            let v = integer_from_u64_limbs_4(self.m, self.neg);
            let shift = (self.exp - 256) as usize;
            return if shift == 0 { v } else { v << shift };
        }

        // 1 <= exp <= 255: shift right by s = 256 - exp (in 1..=255) with round-to-nearest-even.
        let s = (256 - self.exp) as u32;
        let (mut int_m, guard, sticky) = shr4_round_info(self.m, s);
        if guard && (sticky || (int_m[0] & 1) != 0) {
            let _overflow = inc_4(&mut int_m);
            debug_assert!(!_overflow);
        }
        integer_from_u64_limbs_4(int_m, self.neg)
    }
}

impl Constructible for Float256 {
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
        let limbs = [
            rng.random::<u64>(),
            rng.random::<u64>(),
            rng.random::<u64>(),
            rng.random::<u64>(),
        ];
        Self::try_from_limbs_scaled(&limbs, false, 256).unwrap()
    }
}

impl FixedPrecision for Float256 {
    const BINARY_PRECISION: usize = 256;
}

impl ElementaryFunctions for Float256 {
    #[inline(always)]
    fn pi(&self) -> Self {
        Self::PI
    }

    #[inline(always)]
    fn e(&self) -> Self {
        Self::E
    }

    #[inline(always)]
    fn euler(&self) -> Self {
        Self::EULER
    }

    #[inline(always)]
    fn phi(&self) -> Self {
        Self::PHI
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
        Self::from_float(&self.to_float().log())
    }

    #[inline]
    fn log1p(&self) -> Self {
        Self::from_float(&self.to_float().log1p())
    }

    #[inline]
    fn exp(&self) -> Self {
        Self::from_float(&self.to_float().exp())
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
        Self::from_float(&self.to_float().tanh())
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
        if e.is_zero() || *self == Self::ONE {
            return Self::ONE;
        }
        if let Some(ei) = e.exact_i64() {
            return self.pow_signed(ei);
        }
        Self::from_float(&self.to_float().powf(&e.to_float()))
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

/// Shift a 4-limb integer right by `s` (`1 <= s <= 255`), returning `(quotient, guard_bit, sticky)`.
#[inline]
fn shr4_round_info(m: [u64; 4], s: u32) -> ([u64; 4], bool, bool) {
    debug_assert!((1..=255).contains(&s));
    let q = (s / 64) as usize;
    let r = s % 64;
    let mut out = [0u64; 4];
    for i in 0..(4 - q) {
        let lo = m[i + q];
        let hi = if i + q + 1 < 4 { m[i + q + 1] } else { 0 };
        out[i] = if r == 0 {
            lo
        } else {
            (lo >> r) | (hi << (64 - r))
        };
    }
    let guard_bit_idx = s - 1;
    let gq = (guard_bit_idx / 64) as usize;
    let gr = guard_bit_idx % 64;
    let guard = ((m[gq] >> gr) & 1) != 0;
    let mut sticky = false;
    for &limb in &m[..gq] {
        if limb != 0 {
            sticky = true;
            break;
        }
    }
    if !sticky && gr > 0 && (m[gq] & ((1u64 << gr) - 1)) != 0 {
        sticky = true;
    }
    (out, guard, sticky)
}

/// `x << d` for a 320-bit value (`0 <= d < 320`).
#[inline(always)]
fn shl5(x: [u64; 5], d: u32) -> [u64; 5] {
    if d == 0 {
        return x;
    }
    let q = (d / 64) as usize;
    let r = d % 64;
    let mut out = [0u64; 5];
    for i in (q..5).rev() {
        let lo = x[i - q];
        let lower = if i - q >= 1 { x[i - q - 1] } else { 0 };
        out[i] = if r == 0 {
            lo
        } else {
            (lo << r) | (lower >> (64 - r))
        };
    }
    out
}

/// Knuth Algorithm D: 9-limb `u` (with one zero top limb, overwritten by remainder) divided by
/// normalized 4-limb `v`; returns 6 quotient limbs and whether the remainder is nonzero.
#[inline]
fn divrem_9_by_4(u: &mut [u64; 10], v: &[u64; 4]) -> ([u64; 6], bool) {
    const N: usize = 4;
    const M: usize = 5;
    let base: u128 = 1u128 << 64;
    let mut q = [0u64; 6];
    let vt = u128::from(v[N - 1]);
    let vs = u128::from(v[N - 2]);
    for j in (0..=M).rev() {
        let num = (u128::from(u[j + N]) << 64) | u128::from(u[j + N - 1]);
        let mut qhat = num / vt;
        let mut rhat = num % vt;
        while qhat >= base || qhat * vs > ((rhat << 64) | u128::from(u[j + N - 2])) {
            qhat -= 1;
            rhat += vt;
            if rhat >= base {
                break;
            }
        }
        let mut borrow: i128 = 0;
        let mut k: u128 = 0;
        for i in 0..N {
            let p = qhat * u128::from(v[i]) + k;
            k = p >> 64;
            let t = i128::from(u[i + j]) - borrow - i128::from(p as u64);
            u[i + j] = t as u64;
            borrow = i128::from(t < 0);
        }
        let t = i128::from(u[j + N]) - borrow - (k as i128);
        u[j + N] = t as u64;
        let mut qj = qhat as u64;
        if t < 0 {
            qj = qj.wrapping_sub(1);
            let mut c: u128 = 0;
            for i in 0..N {
                let s = u128::from(u[i + j]) + u128::from(v[i]) + c;
                u[i + j] = s as u64;
                c = s >> 64;
            }
            u[j + N] = u[j + N].wrapping_add(c as u64);
        }
        q[j] = qj;
    }
    let rem_nonzero = u[..N].iter().any(|&x| x != 0);
    (q, rem_nonzero)
}

#[inline]
fn cmp_4(a: &[u64], b: &[u64]) -> Ordering {
    for i in (0..4).rev() {
        match a[i].cmp(&b[i]) {
            Ordering::Equal => {}
            ord => return ord,
        }
    }
    Ordering::Equal
}

#[inline]
fn cmp_5(a: &[u64], b: &[u64]) -> Ordering {
    for i in (0..5).rev() {
        match a[i].cmp(&b[i]) {
            Ordering::Equal => {}
            ord => return ord,
        }
    }
    Ordering::Equal
}

#[inline]
fn cmp_8(a: &[u64; 8], b: &[u64; 8]) -> Ordering {
    for i in (0..8).rev() {
        match a[i].cmp(&b[i]) {
            Ordering::Equal => {}
            ord => return ord,
        }
    }
    Ordering::Equal
}

#[inline]
fn sub_8(a: &[u64; 8], b: &[u64; 8]) -> [u64; 8] {
    let mut out = [0u64; 8];
    let mut borrow = 0u64;
    for i in 0..8 {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = u64::from(b1) + u64::from(b2);
    }
    out
}

#[inline]
fn inc_4(a: &mut [u64; 4]) -> bool {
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
fn dec_4(a: &mut [u64; 4]) {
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

fn integer_from_u64_limbs_4(m: [u64; 4], neg: bool) -> Integer {
    if (m[0] | m[1] | m[2] | m[3]) == 0 {
        return Integer::zero();
    }
    let hi = Integer::from((u128::from(m[3]) << 64) | u128::from(m[2]));
    let lo = Integer::from((u128::from(m[1]) << 64) | u128::from(m[0]));
    let v = if hi.is_zero() {
        lo
    } else {
        &(hi << 128usize) + &lo
    };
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
        assert_eq!(x.exp(), Float256::from_float(&fx.exp()));
        assert_eq!(x.expm1(), Float256::from_float(&fx.expm1()));
        assert_eq!(x.log(), Float256::from_float(&fx.log()));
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
        assert_eq!(x.powf(&y), Float256::from_float(&fx.powf(&fy)));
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
