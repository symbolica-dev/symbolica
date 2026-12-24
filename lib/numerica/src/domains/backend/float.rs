use crate::domains::backend::integer::MultiPrecisionInteger;

/// The rounding direction for a `Float` operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoundingDirection {
    /// Round to the nearest representable value, breaking ties toward an even
    /// significand.
    Nearest,
    /// Round toward positive infinity.
    Up,
    /// Round toward negative infinity.
    Down,
}

#[cfg(feature = "float-mpfr")]
pub use rug::{
    Assign, Float as MultiPrecisionFloat, Rational as BackendRational,
    float::Constant,
    ops::{CompleteRound, Pow},
};

/// Evaluate at the result precision, which can differ from the input precision.
pub(crate) trait MultiPrecisionFloatUnary {
    fn sqrt_at_prec(&self, prec: u32) -> Self;
    fn ln_at_prec(&self, prec: u32) -> Self;
    fn exp_at_prec(&self, prec: u32) -> Self;
    fn tanh_at_prec(&self, prec: u32) -> Self;
}

#[cfg(feature = "float-mpfr")]
impl MultiPrecisionFloatUnary for MultiPrecisionFloat {
    fn sqrt_at_prec(&self, prec: u32) -> Self {
        Self::with_val(prec, self.sqrt_ref())
    }

    fn ln_at_prec(&self, prec: u32) -> Self {
        Self::with_val(prec, self.ln_ref())
    }

    fn exp_at_prec(&self, prec: u32) -> Self {
        Self::with_val(prec, self.exp_ref())
    }

    fn tanh_at_prec(&self, prec: u32) -> Self {
        Self::with_val(prec, self.tanh_ref())
    }
}

/// A compact upper estimate of the absolute value, preserving the backend exponent.
pub(crate) trait MultiPrecisionFloatMagnitude {
    fn absolute_magnitude(&self) -> crate::domains::float::Magnitude;

    /// Half the spacing between zero and the smallest positive backend value.
    fn minimum_roundoff(&self) -> crate::domains::float::Magnitude;
}

#[cfg(feature = "float-mpfr")]
impl MultiPrecisionFloatMagnitude for MultiPrecisionFloat {
    #[inline]
    fn absolute_magnitude(&self) -> crate::domains::float::Magnitude {
        // Directed rounding must be away from zero before discarding the sign.
        let rounding = if self.is_sign_negative() {
            rug::float::Round::Down
        } else {
            rug::float::Round::Up
        };
        let (mantissa, exponent) = self.to_f64_exp_round(rounding);
        crate::domains::float::Magnitude::from_f64_exp(mantissa, i64::from(exponent))
    }

    #[inline]
    fn minimum_roundoff(&self) -> crate::domains::float::Magnitude {
        // MPFR has abrupt underflow: the minimum positive value is 2^(emin-1),
        // independent of precision. A result rounded up to that value can have
        // much more error than the usual relative epsilon predicts. Read emin
        // each time because callers may configure MPFR's exponent range.
        crate::domains::float::Magnitude::ONE.scale_pow2(i64::from(rug::float::exp_min()) - 2)
    }
}

pub(crate) trait MultiPrecisionFloatRounding {
    fn add_round(&self, rhs: &Self, prec: u32, direction: RoundingDirection) -> Self;
    fn sub_round(&self, rhs: &Self, prec: u32, direction: RoundingDirection) -> Self;
    fn mul_round(&self, rhs: &Self, prec: u32, direction: RoundingDirection) -> Self;
    fn div_round(&self, rhs: &Self, prec: u32, direction: RoundingDirection) -> Self;
    fn powf_round(&self, exponent: &Self, prec: u32, direction: RoundingDirection) -> Self;
}

/// Integer operations shared by independently selected integer and float backends.
pub(crate) trait MultiPrecisionFloatInteger {
    fn add_integer(self, value: MultiPrecisionInteger) -> Self;
    fn mul_integer(self, value: MultiPrecisionInteger) -> Self;
    fn div_integer(self, value: MultiPrecisionInteger) -> Self;
    fn from_integer(prec: u32, value: MultiPrecisionInteger) -> Self;
    fn to_integer_exact(&self) -> Option<MultiPrecisionInteger>;
}

/// Exact rational operations shared by the independently selected integer and float backends.
pub(crate) trait MultiPrecisionFloatRational {
    fn mul_integer_ratio(self, num: MultiPrecisionInteger, den: MultiPrecisionInteger) -> Self;
    fn div_integer_ratio(self, num: MultiPrecisionInteger, den: MultiPrecisionInteger) -> Self;
    fn from_integer_ratio_round(
        num: MultiPrecisionInteger,
        den: MultiPrecisionInteger,
        prec: u32,
        direction: RoundingDirection,
    ) -> Self;
    fn to_integer_ratio(&self) -> Option<(MultiPrecisionInteger, MultiPrecisionInteger)>;
}

#[cfg(feature = "float-mpfr")]
fn rug_rounding_direction(direction: RoundingDirection) -> rug::float::Round {
    match direction {
        RoundingDirection::Nearest => rug::float::Round::Nearest,
        RoundingDirection::Up => rug::float::Round::Up,
        RoundingDirection::Down => rug::float::Round::Down,
    }
}

#[cfg(feature = "float-mpfr")]
impl MultiPrecisionFloatRounding for MultiPrecisionFloat {
    fn add_round(&self, rhs: &Self, prec: u32, direction: RoundingDirection) -> Self {
        Self::with_val_round(prec, self + rhs, rug_rounding_direction(direction)).0
    }

    fn sub_round(&self, rhs: &Self, prec: u32, direction: RoundingDirection) -> Self {
        Self::with_val_round(prec, self - rhs, rug_rounding_direction(direction)).0
    }

    fn mul_round(&self, rhs: &Self, prec: u32, direction: RoundingDirection) -> Self {
        Self::with_val_round(prec, self * rhs, rug_rounding_direction(direction)).0
    }

    fn div_round(&self, rhs: &Self, prec: u32, direction: RoundingDirection) -> Self {
        Self::with_val_round(prec, self / rhs, rug_rounding_direction(direction)).0
    }

    fn powf_round(&self, exponent: &Self, prec: u32, direction: RoundingDirection) -> Self {
        Self::with_val_round(prec, self.pow(exponent), rug_rounding_direction(direction)).0
    }
}

#[cfg(all(feature = "float-mpfr", feature = "integer-gmp"))]
fn rug_integer_from_backend(value: MultiPrecisionInteger) -> rug::Integer {
    value.into_raw()
}

#[cfg(all(feature = "float-mpfr", feature = "integer-malachite"))]
fn rug_integer_from_backend(value: MultiPrecisionInteger) -> rug::Integer {
    value.to_string().parse().unwrap()
}

#[cfg(all(feature = "float-mpfr", feature = "integer-gmp"))]
fn backend_integer_from_rug(value: rug::Integer) -> MultiPrecisionInteger {
    MultiPrecisionInteger::from_raw(value)
}

#[cfg(all(feature = "float-mpfr", feature = "integer-malachite"))]
fn backend_integer_from_rug(value: rug::Integer) -> MultiPrecisionInteger {
    value.to_string().parse().unwrap()
}

#[cfg(feature = "float-mpfr")]
impl MultiPrecisionFloatInteger for MultiPrecisionFloat {
    fn add_integer(self, value: MultiPrecisionInteger) -> Self {
        self + rug_integer_from_backend(value)
    }

    fn mul_integer(self, value: MultiPrecisionInteger) -> Self {
        self * rug_integer_from_backend(value)
    }

    fn div_integer(self, value: MultiPrecisionInteger) -> Self {
        self / rug_integer_from_backend(value)
    }

    fn from_integer(prec: u32, value: MultiPrecisionInteger) -> Self {
        Self::with_val(prec, rug_integer_from_backend(value))
    }

    fn to_integer_exact(&self) -> Option<MultiPrecisionInteger> {
        self.to_integer().map(backend_integer_from_rug)
    }
}

#[cfg(feature = "float-mpfr")]
impl MultiPrecisionFloatRational for MultiPrecisionFloat {
    fn mul_integer_ratio(self, num: MultiPrecisionInteger, den: MultiPrecisionInteger) -> Self {
        self * rug::Rational::from((rug_integer_from_backend(num), rug_integer_from_backend(den)))
    }

    fn div_integer_ratio(self, num: MultiPrecisionInteger, den: MultiPrecisionInteger) -> Self {
        self / rug::Rational::from((rug_integer_from_backend(num), rug_integer_from_backend(den)))
    }

    fn from_integer_ratio_round(
        num: MultiPrecisionInteger,
        den: MultiPrecisionInteger,
        prec: u32,
        direction: RoundingDirection,
    ) -> Self {
        let value =
            rug::Rational::from((rug_integer_from_backend(num), rug_integer_from_backend(den)));
        Self::with_val_round(prec, value, rug_rounding_direction(direction)).0
    }

    fn to_integer_ratio(&self) -> Option<(MultiPrecisionInteger, MultiPrecisionInteger)> {
        self.to_rational().map(|value| {
            let (num, den) = value.into_numer_denom();
            (backend_integer_from_rug(num), backend_integer_from_rug(den))
        })
    }
}

#[cfg(feature = "float-astro")]
mod astro {
    use std::{
        cell::RefCell,
        cmp::Ordering,
        fmt::{self, Debug, Display, Formatter},
        hash::Hash,
        ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign},
    };

    use astro_float::{BigFloat, Consts, INF_NEG, INF_POS, NAN, Radix, RoundingMode, Sign};
    use malachite_base::{
        num::{arithmetic::traits::ShrRound, conversion::traits::PowerOf2Digits},
        rounding_modes::RoundingMode as MalachiteRoundingMode,
    };
    use malachite_nz::{integer::Integer as MalachiteInteger, natural::Natural};
    use malachite_q::Rational as MalachiteRational;

    use super::RoundingDirection;
    use crate::domains::backend::integer::MultiPrecisionInteger;

    pub type BackendRational = MalachiteRational;

    pub enum Constant {
        Pi,
        Euler,
    }

    pub trait Assign<T> {
        fn assign_into(prec: u32, val: T) -> MultiPrecisionFloat;
    }

    pub trait CompleteRound {
        type Completed;

        fn complete(self, prec: u32) -> Self::Completed;
    }

    pub trait Pow<Rhs> {
        type Output;

        fn pow(self, rhs: Rhs) -> Self::Output;
    }

    pub struct ParseIncomplete {
        text: String,
        radix: u8,
    }

    impl CompleteRound for ParseIncomplete {
        type Completed = MultiPrecisionFloat;

        fn complete(self, prec: u32) -> Self::Completed {
            MultiPrecisionFloat::parse_at_prec_radix(self.text.as_bytes(), self.radix, prec)
                .unwrap()
        }
    }

    #[derive(Clone)]
    pub struct MultiPrecisionFloat {
        value: BigFloat,
        prec: u32,
    }

    impl MultiPrecisionFloat {
        /// Borrow nonzero finite magnitude limbs in least-significant-first order.
        /// The value is `sign * integer(words) * 2^(exponent - words.len()*WORD_BITS)`.
        pub(crate) fn binary_parts(&self) -> Option<(&[astro_float::Word], i64)> {
            let (words, bits, _, exponent, _) = self.value.as_raw_parts()?;
            (bits != 0).then_some((words, i64::from(exponent)))
        }

        pub(crate) fn from_normalized_words(
            words: &[astro_float::Word],
            exp: i32,
            negative: bool,
            prec: u32,
        ) -> Self {
            // On 32-bit targets the backend has a narrower exponent range.
            // Use the exact subnormal import path for values below emin.
            #[cfg(target_pointer_width = "32")]
            if exp < astro_float::EXPONENT_MIN {
                let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let first = bytes.iter().position(|&b| b != 0).unwrap();
                let mut out = Self::from_binary_parts(
                    prec.max((words.len() * 32) as u32),
                    negative,
                    i64::from(exp),
                    &bytes[first..],
                )
                .unwrap();
                if out.prec != prec {
                    out.set_prec(prec);
                }
                return out;
            }
            let bits = words.len() * astro_float::WORD_BIT_SIZE;
            let sign = if negative { Sign::Neg } else { Sign::Pos };
            let mut value = BigFloat::from_raw_parts(words, bits, sign, exp, false);
            assert!(
                !value.is_nan() && !value.is_inf(),
                "Cannot construct exact binary float in Astro"
            );
            if bits != prec as usize {
                value.set_precision(precision(prec), ROUNDING_MODE).unwrap();
            }
            Self { value, prec }
        }

        /// Decode an exact finite value from normalized little-endian bytes.
        /// The value is `sign * integer(significand) * 2^(normalized_exponent - 8*len)`.
        pub(crate) fn from_binary_parts(
            precision: u32,
            negative: bool,
            normalized_exponent: i64,
            significand: &[u8],
        ) -> Result<Self, String> {
            if precision == 0 {
                return Err("Binary float precision must be positive".into());
            }
            let Some((&first, rest)) = significand.split_first() else {
                return Err("Binary float significand is empty".into());
            };
            if first == 0 || rest.last().unwrap_or(&first) & 0x80 == 0 {
                return Err("Binary float significand is not canonical".into());
            }
            if normalized_exponent > i64::from(astro_float::EXPONENT_MAX) {
                return Err("Binary float exponent exceeds the Astro range".into());
            }

            let word_bits = astro_float::WORD_BIT_SIZE;
            let source_bits = significand
                .len()
                .checked_mul(8)
                .ok_or("Binary float significand is too large")?;
            let significant_bits = source_bits - first.trailing_zeros() as usize;
            // Astro arithmetic can retain a full word of value bits beyond its
            // requested precision. Preserve those bits and the requested hint
            // independently rather than silently rounding during import.
            let required_bits = (precision as usize).max(significant_bits);
            let word_count = required_bits
                .checked_add(word_bits - 1)
                .ok_or("Binary float precision is too large")?
                / word_bits;
            let storage_bits = word_count
                .checked_mul(word_bits)
                .ok_or("Binary float precision is too large")?;
            if storage_bits >= (isize::MAX / 2 + astro_float::EXPONENT_MIN as isize) as usize {
                return Err("Binary float precision exceeds the Astro range".into());
            }

            let exponent = normalized_exponent.max(i64::from(astro_float::EXPONENT_MIN));
            let padding_bits = storage_bits
                .checked_sub(source_bits)
                .ok_or("Binary float significand does not fit its storage")?;
            let shift = normalized_exponent
                .checked_sub(exponent)
                .and_then(|shift| shift.checked_add(padding_bits as i64))
                .ok_or("Binary float exponent is out of range")?;
            // Below emin, the exact value must fit Astro's subnormal spacing.
            // Canonical bytes have at most seven low zero bits, so this also
            // rejects extreme negative exponents before allocating a buffer.
            if shift < -i64::from(first.trailing_zeros()) {
                return Err("Binary float value is below the exact Astro range".into());
            }

            let mut words = smallvec::SmallVec::<[astro_float::Word; 4]>::new();
            words
                .try_reserve_exact(word_count)
                .map_err(|_| "Cannot allocate binary float significand")?;
            words.resize(word_count, 0);
            if significand.len() >= std::mem::size_of::<astro_float::Word>()
                && shift >= 0
                && shift % 8 == 0
            {
                // Normal values need only byte padding. Import whole words
                // instead of updating each destination word once per byte.
                const WORD_BYTES: usize = std::mem::size_of::<astro_float::Word>();
                let byte_offset = shift as usize / 8;
                let mut word = byte_offset / WORD_BYTES;
                let offset = byte_offset % WORD_BYTES;
                let mut source = significand;
                if offset != 0 {
                    let count = source.len().min(WORD_BYTES - offset);
                    let mut bytes = [0; WORD_BYTES];
                    bytes[offset..offset + count].copy_from_slice(&source[..count]);
                    words[word] = astro_float::Word::from_le_bytes(bytes);
                    source = &source[count..];
                    word += 1;
                }
                let mut chunks = source.chunks_exact(WORD_BYTES);
                let count = chunks.len();
                for (destination, bytes) in
                    words[word..word + count].iter_mut().zip(chunks.by_ref())
                {
                    *destination = astro_float::Word::from_le_bytes(bytes.try_into().unwrap());
                }
                if !chunks.remainder().is_empty() {
                    let mut bytes = [0; WORD_BYTES];
                    bytes[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
                    words[word + count] = astro_float::Word::from_le_bytes(bytes);
                }
            } else {
                // Short significands avoid chunk setup. Subnormal values may
                // need a non-byte-aligned shift, including dropping up to seven
                // low bits already checked to be zero.
                for (index, &byte) in significand.iter().enumerate() {
                    let bit = index as i64 * 8 + shift;
                    if bit < 0 {
                        words[0] |= (byte >> -bit as u32) as astro_float::Word;
                    } else {
                        let word = bit as usize / word_bits;
                        let offset = bit as usize % word_bits;
                        words[word] |= (byte as astro_float::Word) << offset;
                        if offset > word_bits - 8 {
                            words[word + 1] |= (byte as astro_float::Word) >> (word_bits - offset);
                        }
                    }
                }
            }
            let value = BigFloat::from_raw_parts(
                &words,
                (source_bits as i64 + shift) as usize,
                if negative { Sign::Neg } else { Sign::Pos },
                exponent as i32,
                false,
            );
            if value.is_nan() {
                return Err("Cannot construct exact binary float in Astro".into());
            }
            Ok(Self {
                value,
                prec: precision,
            })
        }
    }

    impl super::MultiPrecisionFloatMagnitude for MultiPrecisionFloat {
        fn absolute_magnitude(&self) -> crate::domains::float::Magnitude {
            use crate::domains::float::Magnitude;

            let Some((words, _, _, exponent, _)) = self.value.as_raw_parts() else {
                return Magnitude::from_f64(if self.is_nan() {
                    f64::NAN
                } else {
                    f64::INFINITY
                });
            };
            let Some(index) = words.iter().rposition(|&word| word != 0) else {
                return Magnitude::ZERO;
            };
            let top = words[index] as u64;
            let significant = u64::BITS - top.leading_zeros();
            let word_bits = astro_float::WORD_BIT_SIZE;
            let (mut significand, discarded) = if significant >= 32 {
                let shift = significant - 32;
                (
                    top >> shift,
                    top & ((1u64 << shift) - 1) != 0 || words[..index].iter().any(|&w| w != 0),
                )
            } else {
                let needed = 32 - significant;
                let mut significand = top << needed;
                let discarded = if index == 0 {
                    false
                } else {
                    let next = words[index - 1] as u64;
                    let shift = word_bits as u32 - needed;
                    significand |= next >> shift;
                    next & ((1u64 << shift) - 1) != 0 || words[..index - 1].iter().any(|&w| w != 0)
                };
                (significand, discarded)
            };
            significand += u64::from(discarded);
            let scale = i64::from(exponent) - (words.len() - index) as i64 * word_bits as i64
                + i64::from(significant)
                - 32;
            // A 33-bit rounded significand is exactly representable as f64.
            // The full exponent stays separate; no logarithms or allocation.
            Magnitude::from_f64_exp(significand as f64, scale)
        }

        #[inline]
        fn minimum_roundoff(&self) -> crate::domains::float::Magnitude {
            // Astro has gradual underflow. Its subnormal spacing is
            // 2^(EXPONENT_MIN-p), where storage precision p is word-aligned.
            // Magnitude saturates upward if this floor exceeds its own range.
            let word_bits = astro_float::WORD_BIT_SIZE as i64;
            let precision = (i64::from(self.prec.max(1)) + word_bits - 1) / word_bits * word_bits;
            crate::domains::float::Magnitude::ONE
                .scale_pow2(i64::from(astro_float::EXPONENT_MIN) - precision - 1)
        }
    }

    impl PartialEq for MultiPrecisionFloat {
        fn eq(&self, other: &Self) -> bool {
            (self.is_nan() && other.is_nan()) || self.value == other.value
        }
    }

    impl Eq for MultiPrecisionFloat {}

    impl Hash for MultiPrecisionFloat {
        fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
            if self.is_nan() {
                state.write_u64(0x7ff8000000000000);
            } else if self.is_zero() {
                state.write_u64(0);
            } else {
                self.is_sign_negative().hash(state);
                self.get_exp().hash(state);
                if let Some((words, _, _, _, _)) = self.value.as_raw_parts() {
                    // Equal values can have extra low zero words at higher precision.
                    let first = words.iter().position(|&word| word != 0).unwrap();
                    words[first..].hash(state);
                }
            }
        }
    }

    /// Serializes as `(prec, text)`. A finite nonzero value is written exactly,
    /// with every stored bit, as `[-]0x0.<hex>p<exp>`: the hexadecimal fraction
    /// (first digit at least 8) times `2^exp`, with `exp` in decimal. Other
    /// values are `0`, `-0`, `inf`, `-inf` and `nan`.
    #[cfg(feature = "serde")]
    impl serde::Serialize for MultiPrecisionFloat {
        fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
        where
            S: serde::Serializer,
        {
            (self.prec, self.exact_text()).serialize(serializer)
        }
    }

    /// Also accepts the earlier `(prec, decimal)` form, rounded to `prec` bits.
    #[cfg(feature = "serde")]
    impl<'de> serde::Deserialize<'de> for MultiPrecisionFloat {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            let (prec, text) = <(u32, String)>::deserialize(deserializer)?;
            Self::from_exact_text(&text, prec).map_err(serde::de::Error::custom)
        }
    }

    #[cfg(feature = "serde")]
    impl MultiPrecisionFloat {
        fn exact_text(&self) -> String {
            use std::fmt::Write;

            let sign = if self.is_sign_negative() { "-" } else { "" };
            let Some((words, exponent)) = self.binary_parts() else {
                return if self.is_nan() {
                    "nan".into()
                } else if self.is_zero() {
                    format!("{sign}0")
                } else {
                    format!("{sign}inf")
                };
            };
            const BITS: usize = astro_float::WORD_BIT_SIZE;
            let bit = |index: usize| (words[index / BITS] >> (index % BITS)) as u32 & 1;
            let last = words.iter().rposition(|&word| word != 0).unwrap();
            let top = last * BITS + BITS - 1 - words[last].leading_zeros() as usize;
            let first = words.iter().position(|&word| word != 0).unwrap();
            let low = first * BITS + words[first].trailing_zeros() as usize;

            let mut text = format!("{sign}0x0.");
            // Nibbles from the leading one down to the last nonzero bit; bits
            // below the least significant limb bit are zero.
            for end in (0..=top - low).step_by(4).map(|offset| top - offset) {
                let nibble = (0..4).fold(0, |nibble, i| {
                    nibble << 1 | end.checked_sub(i).map_or(0, bit)
                });
                text.push(char::from_digit(nibble, 16).unwrap());
            }
            let exponent = exponent - (words.len() * BITS - 1 - top) as i64;
            write!(text, "p{exponent}").unwrap();
            text
        }

        fn from_exact_text(text: &str, prec: u32) -> Result<Self, String> {
            let (negative, unsigned) = text
                .strip_prefix('-')
                .map_or((false, text), |unsigned| (true, unsigned));
            let Some(fraction) = unsigned.strip_prefix("0x0.") else {
                if unsigned.eq_ignore_ascii_case("nan") {
                    return Ok(Self { value: NAN, prec });
                }
                return Self::parse_at_prec(text, prec);
            };
            let (digits, exponent) = fraction
                .split_once('p')
                .ok_or_else(|| format!("missing binary exponent in `{text}`"))?;
            let exponent = exponent
                .parse::<i64>()
                .map_err(|e| format!("invalid binary exponent in `{text}`: {e}"))?;
            let nibbles = digits
                .chars()
                .map(|c| c.to_digit(16).map(|d| d as u8))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| format!("invalid hexadecimal digits in `{text}`"))?;
            // Little-endian bytes without low zero bytes, as from_binary_parts expects.
            let mut bytes: Vec<u8> = nibbles
                .chunks(2)
                .rev()
                .map(|pair| pair[0] << 4 | pair.get(1).copied().unwrap_or(0))
                .collect();
            let zeros = bytes.iter().take_while(|&&byte| byte == 0).count();
            bytes.drain(..zeros);
            let mut value = Self::from_binary_parts(prec.max(1), negative, exponent, &bytes)?;
            value.prec = prec;
            Ok(value)
        }
    }

    /// A parsed literal `±0.d₁d₂…dₙ × radix^exponent` without leading or
    /// trailing zero digits; no digits means zero.
    struct Literal {
        negative: bool,
        digits: Vec<u8>,
        exponent: i64,
    }

    impl Literal {
        /// Scan a number in astro's syntax: a sign, digits with an optional
        /// point, and an exponent (after `e`, or `_e` in radix 16) written in
        /// the same radix. Like astro, ignore any trailing text. Returns `None`
        /// without digits (infinity, NaN or invalid input).
        fn scan(s: &str, radix: u8) -> Option<Self> {
            let digit = |b: u8| (b as char).to_digit(radix.into()).map(|d| d as u8);
            let sign = |b: &u8| matches!(b, b'+' | b'-');
            let mut bytes = s.bytes().map(|b| b.to_ascii_lowercase()).peekable();
            let negative = bytes.next_if(sign) == Some(b'-');

            let (mut digits, mut integer_digits, mut point) = (Vec::new(), 0i64, false);
            while let Some(b) = bytes.next_if(|&b| digit(b).is_some() || b == b'.' && !point) {
                match digit(b) {
                    Some(d) => {
                        digits.push(d);
                        integer_digits += i64::from(!point);
                    }
                    None => point = true,
                }
            }
            if digits.is_empty() {
                return None;
            }

            let marker = if radix == 16 {
                bytes
                    .next_if_eq(&b'_')
                    .and_then(|_| bytes.next_if_eq(&b'e'))
            } else {
                bytes.next_if_eq(&b'e')
            };
            let mut exponent = 0i64;
            if marker.is_some() {
                let negative = bytes.next_if(sign) == Some(b'-');
                while let Some(d) = bytes.peek().and_then(|&b| digit(b)) {
                    bytes.next();
                    exponent = exponent
                        .saturating_mul(radix.into())
                        .saturating_add(d.into());
                }
                if negative {
                    exponent = -exponent;
                }
            }

            let leading = digits.iter().take_while(|&&d| d == 0).count();
            digits.drain(..leading);
            while digits.last() == Some(&0) {
                digits.pop();
            }
            let exponent = exponent.saturating_add(integer_digits - leading as i64);
            Some(Self {
                negative,
                digits,
                exponent,
            })
        }

        /// Round once, to nearest with ties to even, to exactly `prec` bits.
        ///
        /// Astro converts with correct directed rounding, but to whole limbs.
        /// Rounding to odd at `prec + 2` or more bits (the exact value, or else
        /// the odd one of the two directed results), then to nearest at `prec`
        /// bits, is a single correct rounding.
        fn round(self, radix: u8, prec: u32) -> BigFloat {
            let sign = if self.negative { Sign::Neg } else { Sign::Pos };
            let signed = |mut value: BigFloat| {
                value.set_sign(sign);
                value
            };
            let zero = || signed(BigFloat::new(precision(prec)));
            if self.digits.is_empty() {
                return zero();
            }

            // |value| lies in [radix^(exponent-1), radix^exponent). Decide values
            // far outside astro's range here: below it, astro's decimal
            // conversion can run for hours. Under half the smallest value astro
            // stores, 2^(EXPONENT_MIN - storage bits), the nearest value is zero.
            let storage =
                (precision(prec) as u64).next_multiple_of(astro_float::WORD_BIT_SIZE as u64);
            let (_, upper) = log2_bounds(self.exponent, radix);
            let (lower, _) = log2_bounds(self.exponent.saturating_sub(1), radix);
            if upper < i128::from(astro_float::EXPONENT_MIN) - storage as i128 {
                return zero();
            }
            if lower >= i128::from(astro_float::EXPONENT_MAX) {
                return signed(INF_POS);
            }

            // Astro does not normalize binary input with leading zeros, which
            // its rounding then mishandles. Regroup the bits as exact hex digits:
            // 0.b₁b₂… × 2^e = 0.(0…0 b₁b₂…) × 16^((e + s)/4) with s zeros.
            let (radix, digits, exponent) = if radix == 2 {
                let shift = (-self.exponent).rem_euclid(4) as usize;
                let bits: Vec<u8> = std::iter::repeat_n(0, shift).chain(self.digits).collect();
                let hex = bits
                    .chunks(4)
                    .map(|nibble| (0..4).fold(0, |d, i| d << 1 | nibble.get(i).unwrap_or(&0)))
                    .collect();
                (Radix::Hex, hex, (self.exponent + shift as i64) / 4)
            } else {
                (self::radix(radix).unwrap(), self.digits, self.exponent)
            };
            let exponent = match astro_float::Exponent::try_from(exponent) {
                Ok(e) if (astro_float::EXPONENT_MIN..=astro_float::EXPONENT_MAX).contains(&e) => e,
                _ if exponent < 0 => return zero(),
                _ => return signed(INF_POS),
            };

            // usize::MAX asks astro for automatic precision; 32-bit astro cannot
            // store precisions this close to it anyway and yields NaN.
            let p = precision(prec)
                .saturating_add(2)
                .min(usize::MAX - astro_float::WORD_BIT_SIZE);
            let convert = |rm| {
                with_constants(|constants| {
                    BigFloat::convert_from_radix(sign, &digits, exponent, radix, p, rm, constants)
                })
            };
            let mut value = convert(RoundingMode::ToZero);
            if value.inexact() {
                // The flag is sticky, so it can come from an inexact power of
                // the radix. Without one (no decimal point shift, or 5^shift
                // fitting in p bits), or when the value is not dyadic, the exact
                // value lies strictly above `value`, and setting its last bit
                // rounds to odd. Otherwise the odd one of the two directed
                // results is the rounding to odd.
                let shift = i64::from(exponent) - digits.len() as i64;
                let exact_power = radix != Radix::Dec
                    || shift >= 0
                    || shift.unsigned_abs().saturating_mul(233) <= p as u64 * 100 // log2(5) < 2.33
                    || !divisible_by_power_of_5(&digits, shift.unsigned_abs());
                value = match value.as_raw_parts() {
                    Some((words, bits, sign, exponent, _)) if exact_power && bits != 0 => {
                        let mut words = words.to_vec();
                        words[0] |= 1;
                        BigFloat::from_raw_parts(&words, bits, sign, exponent, true)
                    }
                    _ => {
                        let away = convert(RoundingMode::FromZero);
                        let odd = value
                            .as_raw_parts()
                            .is_some_and(|(words, ..)| words[0] & 1 == 1);
                        if value != away && !odd { away } else { value }
                    }
                };
            }
            if let Err(astro_float::Error::ExponentOverflow(_)) =
                value.set_precision(precision(prec), ROUNDING_MODE)
            {
                value = INF_POS;
            }
            signed(value)
        }
    }

    /// Whether `5^min(s, 27)` divides the integer with decimal `digits`, as it
    /// must for `digits × 10^-s` to be dyadic. As `5^k` divides `10^k`, the
    /// last `k` digits decide this, and `10^27 < 2^90` fits in a `u128`.
    fn divisible_by_power_of_5(digits: &[u8], s: u64) -> bool {
        let k = s.min(27) as usize;
        let tail = digits[digits.len().saturating_sub(k)..]
            .iter()
            .fold(0u128, |n, &d| n * 10 + u128::from(d));
        tail % 5u128.pow(k as u32) == 0
    }

    /// Integer bounds `(lower, upper)` on `n * log2(radix)`.
    fn log2_bounds(n: i64, radix: u8) -> (i128, i128) {
        let n = i128::from(n);
        if radix.is_power_of_two() {
            let bits = n * i128::from(radix.trailing_zeros());
            return (bits, bits);
        }
        // 3.32192809 < log2(10) < 3.32192810
        let (low, high) = (n * 332_192_809, n * 332_192_810);
        let (low, high) = if n < 0 { (high, low) } else { (low, high) };
        (
            low.div_euclid(100_000_000),
            -(-high).div_euclid(100_000_000),
        )
    }

    pub trait IntoMultiPrecisionFloat {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat;
    }

    const ROUNDING_MODE: RoundingMode = RoundingMode::ToEven;

    fn rounding_mode(direction: RoundingDirection) -> RoundingMode {
        match direction {
            RoundingDirection::Nearest => RoundingMode::ToEven,
            RoundingDirection::Up => RoundingMode::Up,
            RoundingDirection::Down => RoundingMode::Down,
        }
    }

    fn precision(prec: u32) -> usize {
        prec.max(1) as usize
    }

    fn guard_precision(prec: u32) -> usize {
        precision(prec).saturating_add(64)
    }

    thread_local! {
        static CONSTANTS: RefCell<Consts> =
            RefCell::new(Consts::new().expect("astro-float constants cache initialized"));
    }

    fn with_constants<T>(f: impl FnOnce(&mut Consts) -> T) -> T {
        CONSTANTS.with(|constants| {
            let mut constants = constants.borrow_mut();
            f(&mut constants)
        })
    }

    fn radix(radix: u8) -> Result<Radix, String> {
        match radix {
            2 => Ok(Radix::Bin),
            8 => Ok(Radix::Oct),
            10 => Ok(Radix::Dec),
            16 => Ok(Radix::Hex),
            _ => Err(format!("unsupported radix {radix}")),
        }
    }

    fn format_value(value: &BigFloat, radix: Radix) -> String {
        with_constants(|constants| value.format(radix, ROUNDING_MODE, constants))
            .unwrap_or_else(|_| value.to_string())
    }

    /// The leading `digits` significant decimal digits of the finite nonzero
    /// `value`, rounded once to nearest with ties to even, and the exponent
    /// `e` with `|value| ≈ 0.d₁d₂… × 10^e`.
    ///
    /// Astro converts to floor(p * log10 2) + 1 digits, with p the storage
    /// bits, and strips trailing zeros. Widening the storage (exact) makes it
    /// produce at least `digits + 3` digits; truncating them bounds the value
    /// to `[T, T + ulp)`, so the guard digits decide the rounding (below 5 the
    /// value is below the midpoint), except for a guard of exactly 5, which is
    /// a tie only if the value is exact at that length.
    fn decimal_digits(value: &BigFloat, digits: usize) -> Option<(Vec<u8>, i64)> {
        let last = digits.checked_sub(1)?;
        let bits =
            usize::try_from((digits as u128 + 3) * 3_321_928_095 / 1_000_000_000 + 2).ok()?;
        let widened;
        let value = if value.mantissa_max_bit_len()? < bits {
            let mut value = value.clone();
            value.set_precision(bits, RoundingMode::None).ok()?;
            widened = value;
            &widened
        } else {
            value
        };
        let convert = |rm| {
            with_constants(|constants| value.convert_to_radix(Radix::Dec, rm, constants))
                .ok()
                .map(|(_, digits, exponent)| (digits, exponent))
        };

        let (mut truncated, exponent) = convert(RoundingMode::ToZero)?;
        if truncated.is_empty() {
            return None;
        }
        let round_up = match truncated.get(digits..).unwrap_or_default() {
            [] => false,
            [5] => {
                truncated[last] % 2 == 1 || {
                    let (away, away_exponent) = convert(RoundingMode::FromZero)?;
                    away != truncated || away_exponent != exponent
                }
            }
            [guard, ..] => *guard >= 5,
        };
        let mut exponent = i64::from(exponent);
        truncated.resize(digits, 0);
        if round_up {
            if let Some(last) = truncated.iter().rposition(|&digit| digit != 9) {
                truncated[last] += 1;
                truncated[last + 1..].fill(0);
            } else {
                truncated.fill(0);
                truncated[0] = 1;
                exponent += 1;
            }
        }
        Some((truncated, exponent))
    }

    fn format_decimal_value(value: &BigFloat, digits: usize, scientific: bool) -> String {
        use std::fmt::Write;

        if value.is_nan() {
            return "NaN".to_owned();
        }
        if value.is_zero() {
            return if value.is_negative() { "-0" } else { "0" }.to_owned();
        }
        if value.is_inf() {
            return if value.is_negative() { "-inf" } else { "inf" }.to_owned();
        }

        let digits = digits.max(1);
        let Some((significand, exponent)) = decimal_digits(value, digits) else {
            return format_value(value, Radix::Dec);
        };
        let mut text = String::with_capacity(digits + 24);
        if value.is_negative() {
            text.push('-');
        }
        let start = text.len();
        text.extend(significand.iter().map(|&digit| char::from(b'0' + digit)));

        // Like MPFR, use decimal notation only when the rounded significant
        // digits contain every digit before the point, and the value is >= 1.
        let exponent = exponent - 1;
        if !scientific && (0..digits as i64).contains(&exponent) {
            if exponent as usize + 1 < digits {
                text.insert(start + exponent as usize + 1, '.');
            }
        } else {
            if digits > 1 {
                text.insert(start + 1, '.');
            }
            write!(text, "e{exponent}").unwrap();
        }
        text
    }

    /// The little-endian words of `|value|`.
    fn magnitude_words(value: &MultiPrecisionInteger) -> Vec<astro_float::Word> {
        #[cfg(feature = "integer-malachite")]
        {
            use malachite_base::num::conversion::traits::PowerOf2Digits;
            value
                .as_raw()
                .unsigned_abs_ref()
                .to_power_of_2_digits_asc(astro_float::WORD_BIT_SIZE as u64)
        }
        #[cfg(feature = "integer-gmp")]
        {
            value.as_raw().to_digits(rug::integer::Order::Lsf)
        }
    }

    /// The little-endian words of `value`.
    fn u128_words(value: u128) -> [astro_float::Word; 128 / astro_float::WORD_BIT_SIZE] {
        std::array::from_fn(|i| (value >> (i * astro_float::WORD_BIT_SIZE)) as astro_float::Word)
    }

    /// The `p`-bit result of rounding a value beyond the exponent range in
    /// `rm`, like MPFR: an overflow becomes infinity or the largest finite
    /// value, an underflow the smallest normal value `2^(EXPONENT_MIN - 1)` or
    /// zero. To nearest, an overflow becomes infinity and an underflow becomes
    /// the smallest normal value only if `above_half`, i.e. if its magnitude
    /// exceeds `2^(EXPONENT_MIN - 2)`.
    fn out_of_range(
        negative: bool,
        overflow: bool,
        above_half: bool,
        p: usize,
        rm: RoundingMode,
    ) -> BigFloat {
        let away = match rm {
            RoundingMode::Up => !negative,
            RoundingMode::Down => negative,
            RoundingMode::ToZero => false,
            RoundingMode::FromZero => true,
            _ => overflow || above_half,
        };
        let mut value = match (overflow, away) {
            (true, true) => INF_POS,
            (true, false) => {
                let mut max = BigFloat::max_value(p);
                let _ = max.set_precision(p, RoundingMode::ToZero);
                max
            }
            (false, true) => BigFloat::min_positive_normal(p),
            (false, false) => BigFloat::new(p),
        };
        if negative {
            value.set_sign(Sign::Neg);
        }
        value
    }

    /// Rounds `±words * 2^shift`, with `words` a little-endian magnitude, once
    /// to exactly `p` bits in `rm`. Zero is positive.
    fn round_words(
        words: &[astro_float::Word],
        negative: bool,
        shift: i64,
        p: usize,
        rm: RoundingMode,
    ) -> BigFloat {
        let Some(top) = words.iter().rposition(|&word| word != 0) else {
            return BigFloat::new(p);
        };
        let words = &words[..=top];
        let bits = (top + 1) * astro_float::WORD_BIT_SIZE - words[top].leading_zeros() as usize;
        // The exponent of the normalized significand 0.1...
        let exponent = bits as i64 + shift;
        let range = i64::from(astro_float::EXPONENT_MIN)..=i64::from(astro_float::EXPONENT_MAX);
        if !range.contains(&exponent) {
            // Below the range, the value exceeds half the smallest normal value
            // `2^(EXPONENT_MIN - 1)` unless it is at most that power of two.
            let above_half = exponent == range.start() - 1
                && words.iter().map(|word| word.count_ones()).sum::<u32>() > 1;
            return out_of_range(negative, exponent > 0, above_half, p, rm);
        }
        let sign = if negative { Sign::Neg } else { Sign::Pos };
        // Exact, with the full words as storage; the exponent is set afterwards
        // so that the unnormalized one cannot leave the range.
        let mut value = BigFloat::from_words(words, sign, 0);
        value.set_exponent(exponent as astro_float::Exponent);
        match value.set_precision(p, rm) {
            Err(astro_float::Error::ExponentOverflow(_)) => {
                out_of_range(negative, true, true, p, rm)
            }
            _ => value,
        }
    }

    /// `value` rounded once to exactly `p` bits in `rm`.
    fn integer_to_float(value: &MultiPrecisionInteger, p: usize, rm: RoundingMode) -> BigFloat {
        round_words(&magnitude_words(value), value.is_negative(), 0, p, rm)
    }

    /// `value` rounded once to exactly `p` bits in `rm`.
    fn i128_to_float(value: i128, p: usize, rm: RoundingMode) -> BigFloat {
        round_words(&u128_words(value.unsigned_abs()), value < 0, 0, p, rm)
    }

    /// `value` exactly.
    fn exact_integer(value: &MultiPrecisionInteger) -> BigFloat {
        let bits = value.significant_bits().max(1) as usize;
        integer_to_float(value, bits, ROUNDING_MODE)
    }

    /// `value` exactly.
    fn exact_i128(value: i128) -> BigFloat {
        i128_to_float(value, 128, ROUNDING_MODE)
    }

    /// `value` exactly.
    fn exact_f64(value: f64) -> BigFloat {
        MultiPrecisionFloat::from_f64(f64::MANTISSA_DIGITS, value).value
    }

    fn rounded_value(mut value: BigFloat, prec: u32) -> MultiPrecisionFloat {
        let _ = value.set_precision(precision(prec), ROUNDING_MODE);
        MultiPrecisionFloat { value, prec }
    }

    /// `num / den` rounded once to exactly `p` bits in `rm`.
    fn ratio_to_float(
        num: MultiPrecisionInteger,
        den: MultiPrecisionInteger,
        p: usize,
        rm: RoundingMode,
    ) -> BigFloat {
        if den.is_zero() {
            return match num.signum_ref() {
                0 => NAN,
                1 => INF_POS,
                _ => INF_NEG,
            };
        }
        if num.is_zero() {
            return BigFloat::new(p);
        }
        let negative = num.is_negative() != den.is_negative();
        let (num, den) = (num.abs(), den.abs());
        // Scale so that q = floor(num * 2^shift / den) has p + 2 or p + 3 bits.
        // Rounding boundaries (p-bit values and their midpoints) are then even
        // multiples of 2^-shift-1, so the sticky value 2q + [remainder != 0]
        // rounds like num/den: it is equal when exact, and otherwise both lie
        // strictly between 2q and 2q + 2.
        let shift = (p + 2) as i64 + den.significant_bits() as i64 - num.significant_bits() as i64;
        let (num, den) = if shift >= 0 {
            (num << shift as u64, den)
        } else {
            (num, den << shift.unsigned_abs())
        };
        let (quotient, remainder) = num.div_rem_ref(&den);
        let mut quotient = quotient << 1u64;
        if !remainder.is_zero() {
            quotient += 1i64;
        }
        round_words(&magnitude_words(&quotient), negative, -shift - 1, p, rm)
    }

    impl super::MultiPrecisionFloatUnary for MultiPrecisionFloat {
        fn sqrt_at_prec(&self, prec: u32) -> Self {
            self.unary_at_prec(prec, |x, p, rm, _| x.sqrt(p, rm))
        }

        fn ln_at_prec(&self, prec: u32) -> Self {
            self.unary_at_prec(prec, BigFloat::ln)
        }

        fn exp_at_prec(&self, prec: u32) -> Self {
            self.unary_at_prec(prec, BigFloat::exp)
        }

        fn tanh_at_prec(&self, prec: u32) -> Self {
            self.unary_at_prec(prec, BigFloat::tanh)
        }
    }

    impl super::MultiPrecisionFloatRounding for MultiPrecisionFloat {
        fn add_round(&self, rhs: &Self, prec: u32, direction: RoundingDirection) -> Self {
            MultiPrecisionFloat {
                value: self
                    .value
                    .add(&rhs.value, precision(prec), rounding_mode(direction)),
                prec,
            }
        }

        fn sub_round(&self, rhs: &Self, prec: u32, direction: RoundingDirection) -> Self {
            MultiPrecisionFloat {
                value: self
                    .value
                    .sub(&rhs.value, precision(prec), rounding_mode(direction)),
                prec,
            }
        }

        fn mul_round(&self, rhs: &Self, prec: u32, direction: RoundingDirection) -> Self {
            MultiPrecisionFloat {
                value: self
                    .value
                    .mul(&rhs.value, precision(prec), rounding_mode(direction)),
                prec,
            }
        }

        fn div_round(&self, rhs: &Self, prec: u32, direction: RoundingDirection) -> Self {
            MultiPrecisionFloat {
                value: self
                    .value
                    .div(&rhs.value, precision(prec), rounding_mode(direction)),
                prec,
            }
        }

        fn powf_round(&self, exponent: &Self, prec: u32, direction: RoundingDirection) -> Self {
            let p = precision(prec);
            let rm = rounding_mode(direction);
            if exponent.is_zero() || (exponent.is_nan() && self.value == BigFloat::from(1u8)) {
                return Self::with_val(prec, 1u32);
            }
            if exponent.value.is_inf() && !self.is_nan() {
                let one = Self::with_val(prec, 1u32).value;
                let magnitude = self.clone().abs().value;
                let value = if magnitude == one {
                    one
                } else if (magnitude > one) != exponent.is_sign_negative() {
                    INF_POS
                } else {
                    BigFloat::new(p)
                };
                return Self { value, prec };
            }
            if self.value.is_inf_neg() && exponent.value.is_negative() {
                // Astro loses the sign of zero for negative odd exponents.
                let value = with_constants(|cc| {
                    self.value
                        .pow(&BigFloat::neg(&exponent.value), p, rm, cc)
                        .reciprocal(p, rm)
                });
                return Self { value, prec };
            }

            let dyadic = exponent.small_dyadic();
            let finite_nonzero = self.is_finite() && !self.is_zero() && exponent.is_finite();
            // Astro rounds powers to whole words. Enclose the exact power and
            // refine until both endpoints round identically at the requested
            // bit precision, including for inputs very close to a midpoint.
            let mut work = guard_precision(prec);
            loop {
                let bound = |mode| {
                    let mut value = self.power_bound(exponent, dyadic, work, mode);
                    let negative = value.is_negative();
                    if finite_nonzero && value.is_inf() {
                        return out_of_range(negative, true, true, p, rm);
                    }
                    if finite_nonzero && value.is_zero() {
                        // A nonzero power below the working range still rounds
                        // away from zero in one of the directed modes.
                        value = BigFloat::min_positive(work);
                        if negative {
                            value.set_sign(Sign::Neg);
                        }
                    }
                    match value.set_precision(p, rm) {
                        Ok(()) => value,
                        Err(astro_float::Error::ExponentOverflow(_)) => {
                            out_of_range(negative, true, true, p, rm)
                        }
                        Err(_) => NAN,
                    }
                };
                // For a single directed backend power, rounding again in
                // the same direction is exact. This also avoids refining
                // all the way to |log2(exponent)| bits for tiny exponents.
                if dyadic.is_none() && direction != RoundingDirection::Nearest {
                    return Self {
                        value: bound(rm),
                        prec,
                    };
                }
                let value = bound(RoundingMode::Down);
                if value.is_nan() || value == bound(RoundingMode::Up) {
                    return Self { value, prec };
                }
                work = work.checked_mul(2).expect("power precision overflow");
            }
        }
    }

    impl super::MultiPrecisionFloatInteger for MultiPrecisionFloat {
        fn add_integer(self, value: MultiPrecisionInteger) -> Self {
            self + value
        }

        fn mul_integer(self, value: MultiPrecisionInteger) -> Self {
            self * value
        }

        fn div_integer(self, value: MultiPrecisionInteger) -> Self {
            self / value
        }

        fn from_integer(prec: u32, value: MultiPrecisionInteger) -> Self {
            Self::with_val(prec, value)
        }

        fn to_integer_exact(&self) -> Option<MultiPrecisionInteger> {
            self.to_integer()
        }
    }

    impl super::MultiPrecisionFloatRational for MultiPrecisionFloat {
        fn mul_integer_ratio(self, num: MultiPrecisionInteger, den: MultiPrecisionInteger) -> Self {
            self.mul_div_exact(&exact_integer(&num), &exact_integer(&den))
        }

        fn div_integer_ratio(self, num: MultiPrecisionInteger, den: MultiPrecisionInteger) -> Self {
            self.mul_div_exact(&exact_integer(&den), &exact_integer(&num))
        }

        fn from_integer_ratio_round(
            num: MultiPrecisionInteger,
            den: MultiPrecisionInteger,
            prec: u32,
            direction: RoundingDirection,
        ) -> Self {
            MultiPrecisionFloat {
                value: ratio_to_float(num, den, precision(prec), rounding_mode(direction)),
                prec,
            }
        }

        fn to_integer_ratio(&self) -> Option<(MultiPrecisionInteger, MultiPrecisionInteger)> {
            finite_to_rational(&self.value).map(rational_into_integer_ratio)
        }
    }

    /// Convert between the integer backend and malachite (used by astro's
    /// rationals) through binary limbs.
    #[cfg(feature = "integer-malachite")]
    fn integer_from_malachite(value: MalachiteInteger) -> MultiPrecisionInteger {
        MultiPrecisionInteger::from_raw(value)
    }

    #[cfg(all(test, feature = "integer-malachite"))]
    fn malachite_from_integer(value: MultiPrecisionInteger) -> MalachiteInteger {
        value.into_raw()
    }

    #[cfg(feature = "integer-gmp")]
    fn integer_from_malachite(value: MalachiteInteger) -> MultiPrecisionInteger {
        use malachite_base::num::arithmetic::traits::UnsignedAbs;
        let negative = value < 0u32;
        let digits: Vec<u64> = value.unsigned_abs().to_power_of_2_digits_asc(64);
        let magnitude = rug::Integer::from_digits(&digits, rug::integer::Order::Lsf);
        MultiPrecisionInteger::from_raw(if negative { -magnitude } else { magnitude })
    }

    #[cfg(all(test, feature = "integer-gmp"))]
    fn malachite_from_integer(value: MultiPrecisionInteger) -> MalachiteInteger {
        let value = value.into_raw();
        let digits = value.to_digits::<u64>(rug::integer::Order::Lsf);
        let magnitude = Natural::from_power_of_2_digits_asc(64, digits.into_iter()).unwrap();
        MalachiteInteger::from_sign_and_abs(!value.is_negative(), magnitude)
    }

    #[cfg(test)]
    fn rational_from_integer_ratio(
        num: MultiPrecisionInteger,
        den: MultiPrecisionInteger,
    ) -> MalachiteRational {
        MalachiteRational::from_integers(malachite_from_integer(num), malachite_from_integer(den))
    }

    fn rational_into_integer_ratio(
        value: MalachiteRational,
    ) -> (MultiPrecisionInteger, MultiPrecisionInteger) {
        let positive = value >= 0u32;
        let (num, den) = value.into_numerator_and_denominator();
        (
            integer_from_malachite(MalachiteInteger::from_sign_and_abs(positive, num)),
            integer_from_malachite(MalachiteInteger::from(den)),
        )
    }

    /// Split a finite value into `(negative, significand, shift)` with
    /// `|value| = significand * 2^shift`, read from the limbs. Zero limbs at
    /// the bottom are dropped. The shift is an `i64`: on 64-bit targets
    /// astro's exponent reaches `i32::MIN`, and the lowest limb lies below it.
    fn finite_significand(value: &BigFloat) -> Option<(bool, Natural, i64)> {
        let (words, _, sign, exponent, _) = value.as_raw_parts()?;
        let low = words
            .iter()
            .position(|&word| word != 0)
            .unwrap_or(words.len());
        let words = &words[low..];
        let significand = Natural::from_power_of_2_digits_asc(
            astro_float::WORD_BIT_SIZE as u64,
            words.iter().copied(),
        )
        .unwrap();
        let shift = i64::from(exponent) - (words.len() * astro_float::WORD_BIT_SIZE) as i64;
        Some((sign == Sign::Neg, significand, shift))
    }

    /// The exact value as a rational, or `None` for NaN and infinities.
    ///
    /// The result is exact even when it is enormous: a value near astro's
    /// exponent limits on 64-bit targets (about `2^±2^31`, wider than MPFR's
    /// default range) has a numerator or denominator of about 2^31 bits. With
    /// malachite integers that costs little, but with `integer-gmp` the
    /// conversion to the integer backend copies those limbs (about 256 MiB).
    fn finite_to_rational(value: &BigFloat) -> Option<MalachiteRational> {
        let (negative, significand, shift) = finite_significand(value)?;
        let magnitude = MalachiteRational::from(significand) << shift;
        Some(if negative { -magnitude } else { magnitude })
    }

    fn euler_mascheroni(prec: u32) -> BigFloat {
        let target_precision = precision(prec);
        let work_precision = guard_precision(prec);
        let x_value = (target_precision / 4).max(8);
        let x = BigFloat::from_u64(x_value as u64, work_precision);
        let x_squared = x.mul(&x, work_precision, ROUNDING_MODE);

        let mut term = BigFloat::from_u32(1, work_precision);
        let mut i_sum = term.clone();
        let mut s_sum = BigFloat::new(work_precision);
        let mut harmonic = BigFloat::new(work_precision);

        for k in 1..=(4 * x_value + 64) {
            let k_float = BigFloat::from_u64(k as u64, work_precision);
            harmonic = harmonic.add(
                &k_float.reciprocal(work_precision, ROUNDING_MODE),
                work_precision,
                ROUNDING_MODE,
            );

            let k_squared = k_float.mul(&k_float, work_precision, ROUNDING_MODE);
            term = term.mul(&x_squared, work_precision, ROUNDING_MODE).div(
                &k_squared,
                work_precision,
                ROUNDING_MODE,
            );

            i_sum = i_sum.add(&term, work_precision, ROUNDING_MODE);
            s_sum = s_sum.add(
                &harmonic.mul(&term, work_precision, ROUNDING_MODE),
                work_precision,
                ROUNDING_MODE,
            );
        }

        let quotient = s_sum.div(&i_sum, work_precision, ROUNDING_MODE);
        let log_x = with_constants(|constants| x.ln(work_precision, ROUNDING_MODE, constants));
        quotient.sub(&log_x, target_precision, ROUNDING_MODE)
    }

    /// The number of significant decimal digits that identify a `prec`-bit
    /// value, as MPFR uses by default.
    fn round_trip_digits(prec: u32) -> usize {
        1 + (f64::from(prec) * std::f64::consts::LOG10_2).ceil() as usize
    }

    impl MultiPrecisionFloat {
        fn fmt_decimal(&self, f: &mut Formatter<'_>, scientific: bool) -> fmt::Result {
            // Zero precision, like omitted precision, requests enough digits
            // to reconstruct the binary value, following MPFR's convention.
            let digits = f
                .precision()
                .filter(|&digits| digits != 0)
                .unwrap_or_else(|| round_trip_digits(self.prec));
            let text = format_decimal_value(&self.value, digits, scientific);
            f.pad_integral(
                !text.starts_with('-'),
                "",
                text.strip_prefix('-').unwrap_or(&text),
            )
        }

        pub fn new(prec: u32) -> Self {
            Self {
                value: BigFloat::new(precision(prec)),
                prec,
            }
        }

        pub fn with_val<T>(prec: u32, val: T) -> Self
        where
            Self: Assign<T>,
        {
            <Self as Assign<T>>::assign_into(prec, val)
        }

        pub fn parse(s: &str) -> Result<ParseIncomplete, String> {
            Ok(ParseIncomplete {
                text: s.to_owned(),
                radix: 10,
            })
        }

        pub fn parse_radix(s: impl AsRef<[u8]>, radix: u8) -> Result<ParseIncomplete, String> {
            let text = std::str::from_utf8(s.as_ref())
                .map_err(|e| e.to_string())?
                .to_owned();
            Ok(ParseIncomplete { text, radix })
        }

        pub(crate) fn parse_at_prec(s: &str, prec: u32) -> Result<Self, String> {
            Self::parse_at_prec_radix(s.as_bytes(), 10, prec)
        }

        /// Parse `s` in `radix`, rounded once to nearest (ties to even) to
        /// exactly `prec` bits, like MPFR and independent of the limb size.
        pub(crate) fn parse_at_prec_radix(s: &[u8], radix: u8, prec: u32) -> Result<Self, String> {
            let s = std::str::from_utf8(s).map_err(|e| e.to_string())?;
            let rdx = self::radix(radix)?;
            let value = match Literal::scan(s, radix) {
                Some(literal) => literal.round(radix, prec),
                // Infinity, NaN or invalid input: there are no digits to convert.
                None => with_constants(|constants| {
                    BigFloat::parse(s, rdx, precision(prec), ROUNDING_MODE, constants)
                }),
            };
            if value.is_nan() {
                Err(format!("failed to parse float `{s}`"))
            } else {
                Ok(Self { value, prec })
            }
        }

        pub(crate) fn from_f64(prec: u32, value: f64) -> Self {
            let value = if value.is_nan() {
                NAN
            } else if value == f64::INFINITY {
                INF_POS
            } else if value == f64::NEG_INFINITY {
                INF_NEG
            } else {
                let negative = value.is_sign_negative();
                // Astro 0.9 misinterprets the exponent of subnormal f64s.
                // Normalize exactly before conversion, then restore the exponent.
                let subnormal = value.is_subnormal();
                let normalized = if subnormal {
                    value * 4503599627370496.0
                } else {
                    value
                };
                let mut value = BigFloat::from_f64(
                    normalized,
                    precision(prec).max(f64::MANTISSA_DIGITS as usize),
                );
                if subnormal {
                    value.set_exponent(value.exponent().unwrap() - 52);
                }
                let _ = value.set_precision(precision(prec), ROUNDING_MODE);
                if value.is_zero() && negative {
                    value.set_sign(Sign::Neg);
                }
                value
            };
            Self { value, prec }
        }

        pub(crate) fn from_rational(prec: u32, value: MalachiteRational) -> Self {
            let (num, den) = rational_into_integer_ratio(value);
            let value = ratio_to_float(num, den, precision(prec), ROUNDING_MODE);
            Self { value, prec }
        }

        pub fn prec(&self) -> u32 {
            self.prec
        }

        pub fn set_prec(&mut self, prec: u32) {
            self.prec = prec;
            let _ = self.value.set_precision(precision(prec), ROUNDING_MODE);
        }

        pub fn is_nan(&self) -> bool {
            self.value.is_nan()
        }

        pub fn is_zero(&self) -> bool {
            self.value.is_zero()
        }

        pub fn is_finite(&self) -> bool {
            !self.value.is_inf() && !self.value.is_nan()
        }

        pub fn is_sign_negative(&self) -> bool {
            self.value.sign().is_some_and(|s| s.is_negative())
        }

        /// Convert to the nearest `f64`, with ties to even, like MPFR's
        /// `mpfr_get_d` in round-to-nearest mode.
        ///
        /// The significand is read from the binary limbs. Astro's decimal
        /// output has only as many digits as the limbs hold (10 for a single
        /// 32-bit limb, 20 for 64 bits), so parsing it loses digits of a short
        /// number on 32-bit targets and rounds twice on every target.
        pub fn to_f64(&self) -> f64 {
            if self.value.is_nan() {
                return f64::NAN;
            }
            let sign = if self.is_sign_negative() {
                1u64 << 63
            } else {
                0
            };
            if self.value.is_inf() {
                return f64::from_bits(sign | 0x7ff0_0000_0000_0000);
            }
            // The value is integer(words) * 2^(exponent - words.len() * WORD_BIT_SIZE).
            let Some((words, _, _, exponent, _)) = self.value.as_raw_parts() else {
                return f64::NAN;
            };
            let Some(top) = words.iter().rposition(|&word| word != 0) else {
                return f64::from_bits(sign);
            };

            // Gather the 128 bits below the top of the highest nonzero limb;
            // `sticky` records a nonzero bit further down.
            const WORD_BITS: usize = astro_float::WORD_BIT_SIZE;
            const GATHERED: usize = 128 / WORD_BITS;
            let mut significand = 0u128;
            for offset in 0..GATHERED {
                let word = top.checked_sub(offset).map_or(0, |index| words[index]);
                significand |= u128::from(word) << (128 - WORD_BITS * (offset + 1));
            }
            let sticky = top >= GATHERED && words[..=top - GATHERED].iter().any(|&word| word != 0);
            let leading = significand.leading_zeros();
            let significand = significand << leading;

            // Now |value| = (significand + sticky part) * 2^(e - 128) lies in [2^(e - 1), 2^e).
            let e = i64::from(exponent)
                - ((words.len() - 1 - top) * WORD_BITS) as i64
                - i64::from(leading);
            if e > 1024 {
                return f64::from_bits(sign | 0x7ff0_0000_0000_0000);
            }
            // A normal f64 keeps 53 bits; a subnormal one keeps the bits down to 2^-1074.
            let normal = e > -1022;
            let kept = if normal { 53 } else { e + 1074 };
            if kept < 0 {
                return f64::from_bits(sign);
            }
            let dropped = (128 - kept) as u32;
            let (mut quotient, remainder, half) = if dropped == 128 {
                (0, significand, 1u128 << 127)
            } else {
                (
                    significand >> dropped,
                    significand & ((1u128 << dropped) - 1),
                    1u128 << (dropped - 1),
                )
            };
            if remainder > half || (remainder == half && (sticky || quotient & 1 == 1)) {
                quotient += 1;
            }
            // A normal quotient includes the leading bit, so adding it to the
            // exponent field less one also carries a round-up into the next
            // binade (and into infinity from the largest one). A subnormal
            // quotient is the bit pattern itself, including the carry to the
            // smallest normal number.
            let bits = if normal {
                (((e + 1021) as u64) << 52) + quotient as u64
            } else {
                quotient as u64
            };
            f64::from_bits(sign | bits)
        }

        pub fn abs(self) -> Self {
            Self {
                value: if self.value.is_negative() {
                    self.value.neg()
                } else {
                    self.value
                },
                prec: self.prec,
            }
        }

        pub fn recip(self) -> Self {
            let value = self.value.reciprocal(precision(self.prec), ROUNDING_MODE);
            Self {
                value,
                prec: self.prec,
            }
        }

        pub fn pow_u64(&self, mut exp: u64) -> Self {
            if let Ok(exp) = usize::try_from(exp) {
                return Self {
                    value: self.value.powi(exp, precision(self.prec), ROUNDING_MODE),
                    prec: self.prec,
                };
            }

            let mut base = self.clone();
            let mut result = Self::with_val(self.prec, 1u32);
            while exp != 0 {
                if exp & 1 == 1 {
                    result *= &base;
                }
                exp >>= 1;
                if exp != 0 {
                    let square = base.clone() * &base;
                    base = square;
                }
            }
            result
        }

        // Astro's general power can loop while trying to prove rounding of
        // exact roots (for example 4**0.5). Extract small dyadic exponents
        // as |exponent| = power / 2^roots without expanding huge exponents.
        fn small_dyadic(&self) -> Option<(u64, u32)> {
            if !self.get_exp().is_some_and(|e| (-32..=64).contains(&e)) {
                return None;
            }
            let (num, den) = rational_into_integer_ratio(finite_to_rational(&self.value)?);
            let power = if self.is_sign_negative() { -num } else { num }.to_u64()?;
            let den = den.to_u64()?;
            (den.is_power_of_two() && den.trailing_zeros() <= 32)
                .then_some((power, den.trailing_zeros()))
        }

        fn unsigned_power(
            mut base: BigFloat,
            mut power: u64,
            work: usize,
            mode: RoundingMode,
        ) -> BigFloat {
            let mut value = BigFloat::from_u8(1, work);
            while power != 0 {
                if power & 1 != 0 {
                    value = value.mul(&base, work, mode);
                }
                power >>= 1;
                if power != 0 {
                    base = base.mul(&base, work, mode);
                }
            }
            value
        }

        fn power_bound(
            &self,
            rhs: &Self,
            dyadic: Option<(u64, u32)>,
            work: usize,
            mode: RoundingMode,
        ) -> BigFloat {
            if self.is_finite()
                && !self.is_zero()
                && let Some((power, roots)) = dyadic
                && (!self.is_sign_negative() || roots == 0)
            {
                // All products are nonnegative. Negation and reciprocation
                // each reverse the direction of a bound.
                let reverse = |mode| match mode {
                    RoundingMode::Up => RoundingMode::Down,
                    RoundingMode::Down => RoundingMode::Up,
                    other => other,
                };
                let negative = self.is_sign_negative() && power & 1 != 0;
                let mode = if negative { reverse(mode) } else { mode };
                let root_mode = if rhs.is_sign_negative() {
                    reverse(mode)
                } else {
                    mode
                };
                let mut base = self.clone().abs().value;
                for _ in 0..roots {
                    base = base.sqrt(work, root_mode);
                }
                if rhs.is_sign_negative() {
                    base = base.reciprocal(work, mode);
                }
                let value = Self::unsigned_power(base, power, work, mode);
                return if negative { value.neg() } else { value };
            }
            with_constants(|constants| self.value.pow(&rhs.value, work, mode, constants))
        }

        pub fn pow(&self, rhs: &Self) -> Self {
            let prec = self.prec;
            if !self.is_sign_negative()
                && self.is_finite()
                && let Some((power, roots)) = rhs.small_dyadic()
            {
                let work = guard_precision(prec).saturating_add(64);
                let mut base = self.value.clone();
                let _ = base.set_precision(work, ROUNDING_MODE);
                for _ in 0..roots {
                    base = base.sqrt(work, ROUNDING_MODE);
                }
                let mut value = Self::unsigned_power(base, power, work, ROUNDING_MODE);
                if rhs.is_sign_negative() {
                    value = value.reciprocal(work, ROUNDING_MODE);
                }
                return rounded_value(value, prec);
            }
            let value = with_constants(|constants| {
                self.value
                    .pow(&rhs.value, precision(prec), ROUNDING_MODE, constants)
            });
            Self { value, prec }
        }

        // Astro rounds to whole limbs. Compute with 64 guard bits before
        // rounding to the requested bit count, even when reducing precision.
        fn unary_at_prec(
            &self,
            prec: u32,
            f: impl FnOnce(&BigFloat, usize, RoundingMode, &mut Consts) -> BigFloat,
        ) -> Self {
            let value = with_constants(|constants| {
                f(&self.value, guard_precision(prec), ROUNDING_MODE, constants)
            });
            rounded_value(value, prec)
        }

        fn unary(
            &self,
            f: impl FnOnce(&BigFloat, usize, RoundingMode, &mut Consts) -> BigFloat,
        ) -> Self {
            let value = with_constants(|constants| {
                f(&self.value, precision(self.prec), ROUNDING_MODE, constants)
            });
            Self {
                value,
                prec: self.prec,
            }
        }

        fn cmp_zero(&self) -> Option<Ordering> {
            self.value
                .cmp(&BigFloat::new(precision(self.prec)))
                .map(|c| {
                    if c < 0 {
                        Ordering::Less
                    } else if c > 0 {
                        Ordering::Greater
                    } else {
                        Ordering::Equal
                    }
                })
        }

        pub fn to_rational(&self) -> Option<MalachiteRational> {
            finite_to_rational(&self.value)
        }

        pub fn to_string_radix(&self, radix: i32, _digits: Option<usize>) -> String {
            format_value(
                &self.value,
                self::radix(radix.try_into().unwrap_or(10)).unwrap_or(Radix::Dec),
            )
        }

        pub fn get_exp(&self) -> Option<i32> {
            // Match MPFR: zero has no significant-bit exponent. Treating it as
            // an ordinary exponent discards precision when adding an exact zero.
            if self.is_zero() || !self.is_finite() {
                None
            } else {
                self.value.exponent()
            }
        }

        /// The decimal digits that read back as this value at its precision.
        fn round_trip_text(&self) -> String {
            format_decimal_value(&self.value, round_trip_digits(self.prec), true)
        }

        pub fn get_significand(&self) -> Option<String> {
            if self.is_finite() && !self.is_zero() {
                Some(self.round_trip_text())
            } else {
                None
            }
        }

        /// Round to the nearest integer, with ties to even, like MPFR's
        /// `mpfr_get_z` in round-to-nearest mode. `None` for NaN and infinities.
        pub fn to_integer(&self) -> Option<MultiPrecisionInteger> {
            let (negative, significand, shift) = finite_significand(&self.value)?;
            let magnitude = if shift >= 0 {
                significand << shift as u64
            } else {
                significand
                    .shr_round(shift.unsigned_abs(), MalachiteRoundingMode::Nearest)
                    .0
            };
            Some(integer_from_malachite(MalachiteInteger::from_sign_and_abs(
                !negative, magnitude,
            )))
        }

        /// Compute the square root at the input precision.
        pub fn sqrt_ref(&self) -> Self {
            self.unary(|x, p, rm, _| x.sqrt(p, rm))
        }

        /// Compute the natural logarithm at the input precision.
        pub fn ln_ref(&self) -> Self {
            self.unary(BigFloat::ln)
        }

        /// Compute the exponential at the input precision.
        pub fn exp_ref(&self) -> Self {
            self.unary(BigFloat::exp)
        }

        /// Compute the hyperbolic tangent at the input precision.
        pub fn tanh_ref(&self) -> Self {
            self.unary(BigFloat::tanh)
        }

        pub fn ln(self) -> Self {
            self.unary(BigFloat::ln)
        }

        pub fn exp(self) -> Self {
            self.unary(BigFloat::exp)
        }

        pub fn sin(self) -> Self {
            self.unary(BigFloat::sin)
        }

        pub fn cos(self) -> Self {
            self.unary(BigFloat::cos)
        }

        pub fn tan(self) -> Self {
            self.unary(BigFloat::tan)
        }

        pub fn asin(self) -> Self {
            self.unary(BigFloat::asin)
        }

        pub fn acos(self) -> Self {
            self.unary(BigFloat::acos)
        }

        pub fn atan(self) -> Self {
            self.unary(BigFloat::atan)
        }

        pub fn atan2(self, rhs: &Self) -> Self {
            let prec = self.prec.min(rhs.prec);
            if self.is_nan() || rhs.is_nan() {
                return Self::from_f64(prec, f64::NAN);
            }
            if !self.is_finite() || !rhs.is_finite() {
                let quarters = if !self.is_finite() {
                    if !rhs.is_finite() {
                        if rhs.is_sign_negative() { 3 } else { 1 }
                    } else {
                        2
                    }
                } else if rhs.is_sign_negative() {
                    4
                } else {
                    0
                };
                let angle = if quarters == 0 {
                    Self::new(prec)
                } else {
                    Self::with_val(prec, Constant::Pi) * quarters as i64 / 4i64
                };
                return if self.is_sign_negative() {
                    -angle
                } else {
                    angle
                };
            }
            let x_cmp = rhs.cmp_zero();
            let y_cmp = self.cmp_zero();

            if x_cmp == Some(Ordering::Equal) {
                let pi = Self::with_val(prec, Constant::Pi);
                let half_pi = pi.clone() / 2i64;
                return if y_cmp == Some(Ordering::Less) {
                    -half_pi
                } else if y_cmp == Some(Ordering::Greater) {
                    half_pi
                } else {
                    let angle = if rhs.is_sign_negative() {
                        pi
                    } else {
                        Self::new(prec)
                    };
                    if self.is_sign_negative() {
                        -angle
                    } else {
                        angle
                    }
                };
            }

            if y_cmp == Some(Ordering::Equal) {
                let angle = if x_cmp == Some(Ordering::Less) {
                    Self::with_val(prec, Constant::Pi)
                } else {
                    Self::new(prec)
                };
                return if self.is_sign_negative() {
                    -angle
                } else {
                    angle
                };
            }

            let work_precision = guard_precision(prec);
            let mut y = self.value.clone();
            let mut x = rhs.value.clone();
            let _ = y.set_precision(work_precision, ROUNDING_MODE);
            let _ = x.set_precision(work_precision, ROUNDING_MODE);

            let x_squared = x.mul(&x, work_precision, ROUNDING_MODE);
            let y_squared = y.mul(&y, work_precision, ROUNDING_MODE);
            let radius = x_squared
                .add(&y_squared, work_precision, ROUNDING_MODE)
                .sqrt(work_precision, ROUNDING_MODE);

            let value = with_constants(|constants| {
                let two = BigFloat::from_u32(2, work_precision);
                if x_cmp == Some(Ordering::Greater) {
                    let denominator = radius.add(&x, work_precision, ROUNDING_MODE);
                    let angle = y.div(&denominator, work_precision, ROUNDING_MODE).atan(
                        work_precision,
                        ROUNDING_MODE,
                        constants,
                    );
                    return two.mul(&angle, work_precision, ROUNDING_MODE);
                }

                let denominator = radius.sub(&x, work_precision, ROUNDING_MODE);
                let angle = y.div(&denominator, work_precision, ROUNDING_MODE).atan(
                    work_precision,
                    ROUNDING_MODE,
                    constants,
                );
                let correction = two.mul(&angle, work_precision, ROUNDING_MODE);
                let pi = constants.pi(work_precision, ROUNDING_MODE);
                if y_cmp == Some(Ordering::Less) {
                    pi.neg().sub(&correction, work_precision, ROUNDING_MODE)
                } else {
                    pi.sub(&correction, work_precision, ROUNDING_MODE)
                }
            });

            rounded_value(value, prec)
        }

        pub fn sinh(self) -> Self {
            self.unary(BigFloat::sinh)
        }

        pub fn cosh(self) -> Self {
            self.unary(BigFloat::cosh)
        }

        pub fn tanh(self) -> Self {
            self.unary(BigFloat::tanh)
        }

        pub fn asinh(self) -> Self {
            self.unary(BigFloat::asinh)
        }

        pub fn acosh(self) -> Self {
            self.unary(BigFloat::acosh)
        }

        pub fn atanh(self) -> Self {
            self.unary(BigFloat::atanh)
        }

        pub fn serialize(&self) -> Vec<u8> {
            if self.is_zero() {
                b"0".to_vec()
            } else {
                self.round_trip_text().into_bytes()
            }
        }
    }

    impl MultiPrecisionFloat {
        /// Applies `op` to `self` and an exactly converted operand, rounding
        /// once at `self`'s precision.
        fn op_exact(
            self,
            rhs: &BigFloat,
            op: fn(&BigFloat, &BigFloat, usize, RoundingMode) -> BigFloat,
        ) -> Self {
            let value = op(&self.value, rhs, precision(self.prec), ROUNDING_MODE);
            Self { value, ..self }
        }

        /// `self * num / den` for exact integers `num` and `den`, rounded once at
        /// `self`'s precision. `self` is rescaled to an exponent <= 0 first, so
        /// the exact product cannot overflow when `self` is large. Integers
        /// beyond the exponent range (about 2^29 bits on 32-bit targets, 2^31
        /// on 64-bit) are not supported: they become infinity or NaN before
        /// the product.
        fn mul_div_exact(self, num: &BigFloat, den: &BigFloat) -> Self {
            let p = precision(self.prec);
            let scale = self.value.exponent().filter(|&e| e > 0).unwrap_or(0);
            let mut value = self.value;
            if scale > 0 {
                value.set_exponent(0);
            }
            let exact =
                value.mantissa_max_bit_len().unwrap_or(p) + num.mantissa_max_bit_len().unwrap_or(p);
            let mut value = value
                .mul(num, exact, ROUNDING_MODE)
                .div(den, p, ROUNDING_MODE);
            if scale > 0
                && !value.is_zero()
                && let Some(exponent) = value.exponent()
            {
                let exponent = i64::from(exponent) + i64::from(scale);
                if exponent > i64::from(astro_float::EXPONENT_MAX) {
                    value = out_of_range(value.is_negative(), true, true, p, ROUNDING_MODE);
                } else {
                    value.set_exponent(exponent as astro_float::Exponent);
                }
            }
            Self {
                value,
                prec: self.prec,
            }
        }
    }

    impl IntoMultiPrecisionFloat for MultiPrecisionFloat {
        fn into_float(mut self, prec: u32) -> MultiPrecisionFloat {
            self.set_prec(prec);
            self
        }
    }

    impl IntoMultiPrecisionFloat for &MultiPrecisionFloat {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            self.clone().into_float(prec)
        }
    }

    impl IntoMultiPrecisionFloat for f64 {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            MultiPrecisionFloat::from_f64(prec, self)
        }
    }

    impl IntoMultiPrecisionFloat for &f64 {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            (*self).into_float(prec)
        }
    }

    impl IntoMultiPrecisionFloat for f32 {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            MultiPrecisionFloat::from_f64(prec, self as f64)
        }
    }

    impl IntoMultiPrecisionFloat for i64 {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            i128::from(self).into_float(prec)
        }
    }

    impl IntoMultiPrecisionFloat for &i64 {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            (*self).into_float(prec)
        }
    }

    impl IntoMultiPrecisionFloat for i128 {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            let value = i128_to_float(self, precision(prec), ROUNDING_MODE);
            MultiPrecisionFloat { value, prec }
        }
    }

    impl IntoMultiPrecisionFloat for i32 {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            (self as i64).into_float(prec)
        }
    }

    impl IntoMultiPrecisionFloat for u64 {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            i128::from(self).into_float(prec)
        }
    }

    impl IntoMultiPrecisionFloat for u32 {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            (self as u64).into_float(prec)
        }
    }

    impl IntoMultiPrecisionFloat for usize {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            (self as u64).into_float(prec)
        }
    }

    impl IntoMultiPrecisionFloat for MultiPrecisionInteger {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            (&self).into_float(prec)
        }
    }

    impl IntoMultiPrecisionFloat for &MultiPrecisionInteger {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            let value = integer_to_float(self, precision(prec), ROUNDING_MODE);
            MultiPrecisionFloat { value, prec }
        }
    }

    impl IntoMultiPrecisionFloat for MalachiteRational {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            MultiPrecisionFloat::from_rational(prec, self)
        }
    }

    impl IntoMultiPrecisionFloat for &MalachiteRational {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            self.clone().into_float(prec)
        }
    }

    impl IntoMultiPrecisionFloat for Constant {
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            match self {
                Constant::Pi => {
                    let value =
                        with_constants(|constants| constants.pi(precision(prec), ROUNDING_MODE));
                    MultiPrecisionFloat { value, prec }
                }
                Constant::Euler => MultiPrecisionFloat {
                    value: euler_mascheroni(prec),
                    prec,
                },
            }
        }
    }

    /// `base^exp` evaluated at the precision it is assigned to, like rug's
    /// `PowIncomplete`.
    pub struct PowIncomplete<'a> {
        base: &'a MultiPrecisionFloat,
        exp: &'a MultiPrecisionFloat,
    }

    impl<'a> Pow<&'a MultiPrecisionFloat> for &'a MultiPrecisionFloat {
        type Output = PowIncomplete<'a>;

        fn pow(self, rhs: &'a MultiPrecisionFloat) -> Self::Output {
            PowIncomplete {
                base: self,
                exp: rhs,
            }
        }
    }

    impl IntoMultiPrecisionFloat for PowIncomplete<'_> {
        /// Evaluates with the base at `w = max(prec + 64, min(base.prec, prec +
        /// exp(e) + 64))` bits and then rounds the result to `prec`. As
        /// `|e| < 2^exp(e)`, rounding the base to `w` bits changes `base^e` by
        /// a relative `2^exp(e) 2^-w <= 2^-(prec + 64)`, so the cost follows
        /// `prec` rather than the base's precision. Widening is exact and
        /// gives the final rounding guard bits, as in `unary_at_prec`.
        fn into_float(self, prec: u32) -> MultiPrecisionFloat {
            let guard = prec.saturating_add(64);
            let needed = self
                .exp
                .get_exp()
                .map_or(u32::MAX, |e| guard.saturating_add(e.max(0) as u32));
            let work = self.base.prec.min(needed).max(guard);
            let value = if work == self.base.prec {
                MultiPrecisionFloat::pow(self.base, self.exp)
            } else {
                let mut base = self.base.clone();
                base.set_prec(work);
                MultiPrecisionFloat::pow(&base, self.exp)
            };
            rounded_value(value.value, prec)
        }
    }

    impl<T: IntoMultiPrecisionFloat> Assign<T> for MultiPrecisionFloat {
        fn assign_into(prec: u32, val: T) -> MultiPrecisionFloat {
            val.into_float(prec)
        }
    }

    impl Debug for MultiPrecisionFloat {
        /// Prints the decimal value, like [`Display`] and rug.
        fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
            self.fmt_decimal(f, false)
        }
    }

    impl Display for MultiPrecisionFloat {
        fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
            self.fmt_decimal(f, false)
        }
    }

    impl std::fmt::LowerExp for MultiPrecisionFloat {
        fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
            self.fmt_decimal(f, true)
        }
    }

    impl PartialOrd for MultiPrecisionFloat {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            self.value.partial_cmp(&other.value)
        }
    }

    /// Compares with the exact value of `other`, like MPFR, not with `other`
    /// rounded to `self`'s precision.
    impl PartialEq<f64> for MultiPrecisionFloat {
        fn eq(&self, other: &f64) -> bool {
            self.value == exact_f64(*other)
        }
    }

    impl PartialEq<i32> for MultiPrecisionFloat {
        fn eq(&self, other: &i32) -> bool {
            self.value == exact_i128(i128::from(*other))
        }
    }

    impl PartialEq<u32> for MultiPrecisionFloat {
        fn eq(&self, other: &u32) -> bool {
            self.value == exact_i128(i128::from(*other))
        }
    }

    impl Neg for MultiPrecisionFloat {
        type Output = Self;

        fn neg(self) -> Self::Output {
            Self {
                value: -self.value,
                prec: self.prec,
            }
        }
    }

    impl Pow<u64> for &MultiPrecisionFloat {
        type Output = MultiPrecisionFloat;

        fn pow(self, rhs: u64) -> Self::Output {
            self.pow_u64(rhs)
        }
    }

    impl Pow<u64> for MultiPrecisionFloat {
        type Output = MultiPrecisionFloat;

        fn pow(self, rhs: u64) -> Self::Output {
            self.pow_u64(rhs)
        }
    }

    impl Pow<&MultiPrecisionFloat> for MultiPrecisionFloat {
        type Output = MultiPrecisionFloat;

        fn pow(self, rhs: &MultiPrecisionFloat) -> Self::Output {
            MultiPrecisionFloat::pow(&self, rhs)
        }
    }

    impl Add<&MultiPrecisionFloat> for MultiPrecisionFloat {
        type Output = Self;

        fn add(self, rhs: &Self) -> Self::Output {
            let prec = self.prec.max(rhs.prec).max(1);
            let value = self.value.add(&rhs.value, precision(prec), ROUNDING_MODE);
            Self { value, prec }
        }
    }

    impl Add<MultiPrecisionFloat> for MultiPrecisionFloat {
        type Output = Self;

        fn add(self, rhs: Self) -> Self::Output {
            self + &rhs
        }
    }

    impl Add<f64> for MultiPrecisionFloat {
        type Output = Self;

        fn add(self, rhs: f64) -> Self::Output {
            self.op_exact(&exact_f64(rhs), BigFloat::add)
        }
    }

    impl Add<i64> for MultiPrecisionFloat {
        type Output = Self;

        fn add(self, rhs: i64) -> Self::Output {
            self.op_exact(&exact_i128(rhs.into()), BigFloat::add)
        }
    }

    impl Add<i128> for MultiPrecisionFloat {
        type Output = Self;

        fn add(self, rhs: i128) -> Self::Output {
            self.op_exact(&exact_i128(rhs), BigFloat::add)
        }
    }

    impl Add<&MultiPrecisionInteger> for MultiPrecisionFloat {
        type Output = Self;

        fn add(self, rhs: &MultiPrecisionInteger) -> Self::Output {
            self.op_exact(&exact_integer(rhs), BigFloat::add)
        }
    }

    impl Add<MultiPrecisionInteger> for MultiPrecisionFloat {
        type Output = Self;

        fn add(self, rhs: MultiPrecisionInteger) -> Self::Output {
            self + &rhs
        }
    }

    impl Sub<&MultiPrecisionFloat> for MultiPrecisionFloat {
        type Output = Self;

        fn sub(self, rhs: &Self) -> Self::Output {
            let prec = self.prec.max(rhs.prec).max(1);
            let value = self.value.sub(&rhs.value, precision(prec), ROUNDING_MODE);
            Self { value, prec }
        }
    }

    impl Sub<MultiPrecisionFloat> for MultiPrecisionFloat {
        type Output = Self;

        fn sub(self, rhs: Self) -> Self::Output {
            self - &rhs
        }
    }

    impl Sub<f64> for MultiPrecisionFloat {
        type Output = Self;

        fn sub(self, rhs: f64) -> Self::Output {
            self.op_exact(&exact_f64(rhs), BigFloat::sub)
        }
    }

    impl Mul<&MultiPrecisionFloat> for MultiPrecisionFloat {
        type Output = Self;

        fn mul(self, rhs: &Self) -> Self::Output {
            let prec = self.prec.min(rhs.prec).max(1);
            let value = self.value.mul(&rhs.value, precision(prec), ROUNDING_MODE);
            Self { value, prec }
        }
    }

    impl Mul<MultiPrecisionFloat> for MultiPrecisionFloat {
        type Output = Self;

        fn mul(self, rhs: Self) -> Self::Output {
            self * &rhs
        }
    }

    impl Mul<f64> for MultiPrecisionFloat {
        type Output = Self;

        fn mul(self, rhs: f64) -> Self::Output {
            self.op_exact(&exact_f64(rhs), BigFloat::mul)
        }
    }

    impl Mul<i64> for MultiPrecisionFloat {
        type Output = Self;

        fn mul(self, rhs: i64) -> Self::Output {
            self.op_exact(&exact_i128(rhs.into()), BigFloat::mul)
        }
    }

    impl Mul<i128> for MultiPrecisionFloat {
        type Output = Self;

        fn mul(self, rhs: i128) -> Self::Output {
            self.op_exact(&exact_i128(rhs), BigFloat::mul)
        }
    }

    impl Mul<&MultiPrecisionInteger> for MultiPrecisionFloat {
        type Output = Self;

        fn mul(self, rhs: &MultiPrecisionInteger) -> Self::Output {
            self.op_exact(&exact_integer(rhs), BigFloat::mul)
        }
    }

    impl Mul<MultiPrecisionInteger> for MultiPrecisionFloat {
        type Output = Self;

        fn mul(self, rhs: MultiPrecisionInteger) -> Self::Output {
            self * &rhs
        }
    }

    impl Mul<MalachiteRational> for MultiPrecisionFloat {
        type Output = Self;

        fn mul(self, rhs: MalachiteRational) -> Self::Output {
            let (num, den) = rational_into_integer_ratio(rhs);
            <Self as super::MultiPrecisionFloatRational>::mul_integer_ratio(self, num, den)
        }
    }

    impl Div<&MultiPrecisionFloat> for MultiPrecisionFloat {
        type Output = Self;

        fn div(self, rhs: &Self) -> Self::Output {
            let prec = self.prec.min(rhs.prec).max(1);
            let value = self.value.div(&rhs.value, precision(prec), ROUNDING_MODE);
            Self { value, prec }
        }
    }

    impl Div<MultiPrecisionFloat> for MultiPrecisionFloat {
        type Output = Self;

        fn div(self, rhs: Self) -> Self::Output {
            self / &rhs
        }
    }

    impl Div<f64> for MultiPrecisionFloat {
        type Output = Self;

        fn div(self, rhs: f64) -> Self::Output {
            self.op_exact(&exact_f64(rhs), BigFloat::div)
        }
    }

    impl Div<i64> for MultiPrecisionFloat {
        type Output = Self;

        fn div(self, rhs: i64) -> Self::Output {
            self.op_exact(&exact_i128(rhs.into()), BigFloat::div)
        }
    }

    impl Div<i128> for MultiPrecisionFloat {
        type Output = Self;

        fn div(self, rhs: i128) -> Self::Output {
            self.op_exact(&exact_i128(rhs), BigFloat::div)
        }
    }

    impl Div<&MultiPrecisionInteger> for MultiPrecisionFloat {
        type Output = Self;

        fn div(self, rhs: &MultiPrecisionInteger) -> Self::Output {
            self.op_exact(&exact_integer(rhs), BigFloat::div)
        }
    }

    impl Div<MultiPrecisionInteger> for MultiPrecisionFloat {
        type Output = Self;

        fn div(self, rhs: MultiPrecisionInteger) -> Self::Output {
            self / &rhs
        }
    }

    impl Div<MalachiteRational> for MultiPrecisionFloat {
        type Output = Self;

        fn div(self, rhs: MalachiteRational) -> Self::Output {
            let (num, den) = rational_into_integer_ratio(rhs);
            <Self as super::MultiPrecisionFloatRational>::div_integer_ratio(self, num, den)
        }
    }

    impl AddAssign<&MultiPrecisionFloat> for MultiPrecisionFloat {
        fn add_assign(&mut self, rhs: &MultiPrecisionFloat) {
            *self = self.clone() + rhs;
        }
    }

    impl AddAssign<MultiPrecisionFloat> for MultiPrecisionFloat {
        fn add_assign(&mut self, rhs: MultiPrecisionFloat) {
            *self += &rhs;
        }
    }

    impl AddAssign<f64> for MultiPrecisionFloat {
        fn add_assign(&mut self, rhs: f64) {
            *self = self.clone() + rhs;
        }
    }

    impl SubAssign<&MultiPrecisionFloat> for MultiPrecisionFloat {
        fn sub_assign(&mut self, rhs: &MultiPrecisionFloat) {
            *self = self.clone() - rhs;
        }
    }

    impl SubAssign<MultiPrecisionFloat> for MultiPrecisionFloat {
        fn sub_assign(&mut self, rhs: MultiPrecisionFloat) {
            *self -= &rhs;
        }
    }

    impl SubAssign<f64> for MultiPrecisionFloat {
        fn sub_assign(&mut self, rhs: f64) {
            *self = self.clone() - rhs;
        }
    }

    impl MulAssign<&MultiPrecisionFloat> for MultiPrecisionFloat {
        fn mul_assign(&mut self, rhs: &MultiPrecisionFloat) {
            *self = self.clone() * rhs;
        }
    }

    impl MulAssign<MultiPrecisionFloat> for MultiPrecisionFloat {
        fn mul_assign(&mut self, rhs: MultiPrecisionFloat) {
            *self *= &rhs;
        }
    }

    impl DivAssign<&MultiPrecisionFloat> for MultiPrecisionFloat {
        fn div_assign(&mut self, rhs: &MultiPrecisionFloat) {
            *self = self.clone() / rhs;
        }
    }

    impl DivAssign<MultiPrecisionFloat> for MultiPrecisionFloat {
        fn div_assign(&mut self, rhs: MultiPrecisionFloat) {
            *self /= &rhs;
        }
    }

    impl Add<MultiPrecisionFloat> for i64 {
        type Output = MultiPrecisionFloat;

        fn add(self, rhs: MultiPrecisionFloat) -> Self::Output {
            rhs + self
        }
    }

    impl Sub<MultiPrecisionFloat> for i64 {
        type Output = MultiPrecisionFloat;

        fn sub(self, rhs: MultiPrecisionFloat) -> Self::Output {
            let value = exact_i128(self.into()).sub(&rhs.value, precision(rhs.prec), ROUNDING_MODE);
            MultiPrecisionFloat { value, ..rhs }
        }
    }

    impl Mul<MultiPrecisionFloat> for i64 {
        type Output = MultiPrecisionFloat;

        fn mul(self, rhs: MultiPrecisionFloat) -> Self::Output {
            rhs * self
        }
    }

    impl Div<MultiPrecisionFloat> for i64 {
        type Output = MultiPrecisionFloat;

        fn div(self, rhs: MultiPrecisionFloat) -> Self::Output {
            let value = exact_i128(self.into()).div(&rhs.value, precision(rhs.prec), ROUNDING_MODE);
            MultiPrecisionFloat { value, ..rhs }
        }
    }

    #[cfg(test)]
    mod to_f64_tests {
        use super::*;

        /// The float with the exact value `mantissa * 2^exponent`.
        fn dyadic(prec: u32, negative: bool, mantissa: u128, exponent: i64) -> MultiPrecisionFloat {
            let shift = mantissa.leading_zeros();
            let bytes = (mantissa << shift).to_be_bytes();
            let length = 16 - (mantissa.trailing_zeros() + shift) as usize / 8;
            let mut significand = bytes[..length].to_vec();
            significand.reverse();
            MultiPrecisionFloat::from_binary_parts(
                prec,
                negative,
                exponent + 128 - i64::from(shift),
                &significand,
            )
            .unwrap()
        }

        fn splitmix(state: &mut u64) -> u64 {
            *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        #[test]
        fn to_f64_is_exact_for_short_floats_on_every_word_size() {
            // One 32-bit limb prints as 10 decimal digits; these values need more.
            for (prec, x) in [
                (32, 1234567890.5),
                (32, 1. + 2f64.powi(-31)),
                (32, 1. - 2f64.powi(-32)),
                (25, f64::from_bits(0x3bb0_0000_1000_0000)),
                (24, 0.1f32 as f64),
                (24, 16777215.),
                (3, 0.625 * 2f64.powi(-900)),
                (1, 2f64.powi(-1000)),
            ] {
                for sign in [1., -1.] {
                    let x = sign * x;
                    assert_eq!(
                        MultiPrecisionFloat::with_val(prec, x).to_f64().to_bits(),
                        x.to_bits(),
                        "{x:e} at {prec} bits"
                    );
                }
            }

            // Every double survives a round trip at any precision that holds it.
            let mut state = 0x5eed;
            for _ in 0..20_000 {
                let bits = splitmix(&mut state);
                let x = f64::from_bits(bits);
                if !x.is_finite() {
                    continue;
                }
                // Keep 1..=53 leading bits of the significand.
                let kept = 1 + (splitmix(&mut state) % 53) as u32;
                let x = f64::from_bits(bits & !((1u64 << (53 - kept)) - 1));
                if x.is_subnormal() || x == 0. {
                    continue;
                }
                for prec in [kept, 32, 53, 64, 65, 96, 128, 200] {
                    if prec >= kept {
                        assert_eq!(
                            MultiPrecisionFloat::with_val(prec, x).to_f64().to_bits(),
                            x.to_bits(),
                            "{x:e} at {prec} bits"
                        );
                    }
                }
            }
        }

        #[test]
        fn to_f64_rounds_to_nearest_even() {
            let one = 1u128 << 53;
            for prec in [54, 64, 96, 128, 192] {
                for k in 0..64u128 {
                    // 1 + k * 2^-53 lies halfway between two doubles for odd k.
                    let expected =
                        f64::from_bits(1f64.to_bits() + (k / 2) as u64 + (k % 4 == 3) as u64);
                    for negative in [false, true] {
                        let expected = if negative { -expected } else { expected };
                        let value = dyadic(prec, negative, one + k, -53);
                        assert_eq!(value.to_f64().to_bits(), expected.to_bits(), "k = {k}");
                    }
                }
            }

            // One unit in the last place above or below a tie is not a tie.
            for prec in [64u32, 96, 128, 192, 256] {
                let pad = prec.min(128) - 54;
                for k in [1u128, 3, 5, 7, 9, 11, 0x000f_ffff_ffff_ffff_u128 * 2 + 1] {
                    let tie = (one + k) << pad;
                    let below = f64::from_bits(1f64.to_bits() + (k / 2) as u64);
                    let above = f64::from_bits(below.to_bits() + 1);
                    let exponent = -53 - i64::from(pad);
                    assert_eq!(dyadic(prec, false, tie + 1, exponent).to_f64(), above);
                    assert_eq!(dyadic(prec, false, tie - 1, exponent).to_f64(), below);
                }
            }

            // Bits beyond the gathered limbs still break a tie.
            let tie = dyadic(600, false, one + 3, -53);
            let tiny = MultiPrecisionFloat::with_val(600, 2f64.powi(-550));
            assert_eq!(tie.clone().to_f64(), 1. + 2f64.powi(-51));
            assert_eq!((tie.clone() + &tiny).to_f64(), 1. + 2f64.powi(-51));
            assert_eq!((tie - &tiny).to_f64(), 1. + 2f64.powi(-52));
            let tie = dyadic(600, false, one + 1, -53);
            assert_eq!(tie.clone().to_f64(), 1.);
            assert_eq!((tie.clone() + &tiny).to_f64(), 1. + 2f64.powi(-52));
            assert_eq!((tie - &tiny).to_f64(), 1.);
        }

        #[test]
        fn to_f64_matches_integer_rounding_of_wide_significands() {
            // `u128 as f64` rounds to nearest even; scaling by a power of two is exact here.
            let mut state = 0xf10a7;
            for _ in 0..20_000 {
                let bits = 54 + (splitmix(&mut state) % 75) as u32;
                let raw =
                    (u128::from(splitmix(&mut state)) << 64) | u128::from(splitmix(&mut state));
                let mantissa = (raw >> (128 - bits)) | (1u128 << (bits - 1));
                let exponent = (splitmix(&mut state) % 400) as i64 - 200 - i64::from(bits);
                let expected = mantissa as f64 * 2f64.powi(exponent as i32);
                for prec in [bits, bits + 1, 128, 160, 256] {
                    let value = dyadic(prec, false, mantissa, exponent);
                    assert_eq!(
                        value.to_f64().to_bits(),
                        expected.to_bits(),
                        "{mantissa:#x} * 2^{exponent} at {prec} bits"
                    );
                }
            }
        }

        #[test]
        fn to_f64_handles_the_limits_of_the_double_range() {
            let max = (1u128 << 53) - 1;
            for (mantissa, exponent, expected) in [
                (1u128, -1074i64, f64::from_bits(1)),
                (1, -1075, 0.), // tie, to even
                (3, -1076, f64::from_bits(1)),
                (1, -1076, 0.),
                (3, -1075, f64::from_bits(2)),   // tie, to even
                (5, -1075, f64::from_bits(2)),   // tie, to even
                (max, -1075, f64::MIN_POSITIVE), // rounds up to the smallest normal
                (1, -1022, f64::MIN_POSITIVE),
                (max, -1074, f64::from_bits(max as u64)), // the top of the lowest normal binade
                (max, 971, f64::MAX),
                ((1u128 << 55) - 3, 969, f64::MAX), // a quarter of an ulp above
                ((1u128 << 54) - 1, 970, f64::INFINITY), // tie, away to the even infinity
                (1, 1024, f64::INFINITY),
                (1, 5000, f64::INFINITY),
                (1, -5000, 0.),
            ] {
                for prec in [64u32, 128] {
                    for negative in [false, true] {
                        let expected: f64 = if negative { -expected } else { expected };
                        let value = dyadic(prec, negative, mantissa, exponent);
                        assert_eq!(
                            value.to_f64().to_bits(),
                            expected.to_bits(),
                            "{mantissa} * 2^{exponent}"
                        );
                    }
                }
            }
            for prec in [1, 24, 53, 128] {
                for x in [0., -0., f64::INFINITY, f64::NEG_INFINITY] {
                    assert_eq!(
                        MultiPrecisionFloat::with_val(prec, x).to_f64().to_bits(),
                        x.to_bits()
                    );
                }
                assert!(
                    MultiPrecisionFloat::with_val(prec, f64::NAN)
                        .to_f64()
                        .is_nan()
                );
                // Astro's own subnormals are far below the double range.
                let tiny = MultiPrecisionFloat {
                    value: BigFloat::min_positive(prec as usize),
                    prec,
                };
                assert_eq!(tiny.to_f64().to_bits(), 0f64.to_bits());
                assert_eq!((-tiny).to_f64().to_bits(), (-0f64).to_bits());
            }
        }
    }

    #[cfg(test)]
    mod to_integer_tests {
        use super::*;
        use crate::domains::backend::float::MultiPrecisionFloatRational;
        use astro_float::{EXPONENT_MIN, WORD_BIT_SIZE, Word};

        fn from_words(words: &[Word], negative: bool, exponent: i32) -> MultiPrecisionFloat {
            let sign = if negative { Sign::Neg } else { Sign::Pos };
            MultiPrecisionFloat {
                value: BigFloat::from_words(words, sign, exponent),
                prec: (words.len() * WORD_BIT_SIZE) as u32,
            }
        }

        fn integer(value: i64, shift: u32) -> MultiPrecisionInteger {
            MultiPrecisionInteger::from(value) << shift
        }

        #[test]
        fn to_integer_and_to_rational_reach_the_exponent_limits() {
            // On 64-bit targets the smallest values lie below 2^(i32::MIN), so
            // the scale of their lowest limb does not fit an i32.
            for p in [1, 64, 1000] {
                let tiny = MultiPrecisionFloat {
                    value: BigFloat::min_positive(p),
                    prec: p as u32,
                };
                let (negative, significand, shift) = finite_significand(&tiny.value).unwrap();
                assert!(!negative);
                assert_eq!(significand, 1u32);
                let storage = tiny.value.as_raw_parts().unwrap().0.len() * WORD_BIT_SIZE;
                assert_eq!(shift, i64::from(EXPONENT_MIN) - storage as i64, "{p}");
                assert_eq!(tiny.to_integer(), Some(MultiPrecisionInteger::from(0)));
                assert_eq!((-tiny).to_integer(), Some(MultiPrecisionInteger::from(0)));
            }

            let top = 1 << (WORD_BIT_SIZE - 1);
            let small = from_words(&[0, 0, top], true, -100_000);
            assert_eq!(
                small.to_rational(),
                Some(-(MalachiteRational::from(1u32) >> 100_001u64))
            );
            let large = from_words(&[0, top], false, 300);
            assert_eq!(large.to_integer(), Some(integer(1, 299)));
            assert_eq!(
                large.to_integer_ratio(),
                Some((integer(1, 299), MultiPrecisionInteger::from(1)))
            );
        }

        #[test]
        fn to_integer_rounds_wide_significands_to_nearest_even() {
            // (top * 2^(2W) + low * 2^W) / 2^(W + 2) = 2^(2W - 3) + low / 4,
            // with a zero limb at the bottom.
            let w = WORD_BIT_SIZE as u32;
            let top = 1 << (w - 1);
            for (low, rounded) in [(1, 0), (2, 0), (3, 1), (5, 1), (6, 2), (10, 2), (14, 4)] {
                for negative in [false, true] {
                    let value = from_words(&[0, low, top], negative, 2 * w as i32 - 2);
                    let expected = integer(1, 2 * w - 3) + MultiPrecisionInteger::from(rounded);
                    let expected = if negative { -expected } else { expected };
                    assert_eq!(value.to_integer(), Some(expected), "{low} / 4");
                }
            }
        }

        #[test]
        fn integer_ratios_convert_without_decimal_strings() {
            let large = integer(1, 130);
            for (num, den, reduced_num, reduced_den) in [
                (integer(-6, 0), integer(4, 0), integer(-3, 0), integer(2, 0)),
                (integer(6, 0), integer(-4, 0), integer(-3, 0), integer(2, 0)),
                (integer(0, 0), integer(5, 0), integer(0, 0), integer(1, 0)),
                (
                    large.clone() + integer(2, 0),
                    integer(2, 0),
                    integer(1, 129) + integer(1, 0),
                    integer(1, 0),
                ),
                (-integer(3, 0), large.clone(), -integer(3, 0), large),
            ] {
                assert_eq!(
                    rational_into_integer_ratio(rational_from_integer_ratio(num, den)),
                    (reduced_num, reduced_den)
                );
            }
        }
    }

    #[cfg(test)]
    mod binary_tests {
        use super::*;

        #[test]
        fn binary_parts_borrow_finite_limbs_and_exclude_special_values() {
            let value = MultiPrecisionFloat::with_val(53, -1.25);
            let (words, exponent) = value.binary_parts().unwrap();
            assert_eq!(
                words.as_ptr(),
                value.value.mantissa_digits().unwrap().as_ptr()
            );
            assert_eq!(exponent, 1);
            for value in [0., -0., f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                assert!(
                    MultiPrecisionFloat::with_val(53, value)
                        .binary_parts()
                        .is_none()
                );
            }
            // Astro and the shared wire format both use one unsigned NaN.
            assert!(!MultiPrecisionFloat::with_val(53, -f64::NAN).is_sign_negative());
        }

        #[test]
        fn binary_decode_preserves_extra_astro_bits_at_requested_precision() {
            // Astro division uses 64 storage bits even with a 53-bit precision
            // hint. The final nonzero bits must survive binary decoding.
            let third = MultiPrecisionFloat::with_val(53, 1) / MultiPrecisionFloat::with_val(53, 3);
            let significand = 0xaaaa_aaaa_aaaa_aaabu64.to_le_bytes();
            for negative in [false, true] {
                let decoded =
                    MultiPrecisionFloat::from_binary_parts(53, negative, -1, &significand).unwrap();
                let expected = if negative {
                    -third.clone()
                } else {
                    third.clone()
                };
                assert_eq!(decoded, expected);
                assert_eq!(decoded.prec(), 53);
                assert_eq!(decoded.value.precision(), Some(64));
            }
        }

        #[test]
        fn binary_decode_preserves_dense_byte_boundaries() {
            use crate::domains::float::Float;

            for length in [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 513] {
                let mut bytes: Vec<_> = (0..length).map(|i| (i * 37 + 1) as u8).collect();
                *bytes.last_mut().unwrap() |= 0x80;
                for precision in [length as u32 * 8, length as u32 * 8 + 64] {
                    for negative in [false, true] {
                        let decoded =
                            MultiPrecisionFloat::from_binary_parts(precision, negative, 1, &bytes)
                                .unwrap();
                        let mut expected = vec![if negative { 2 } else { 1 }, 2];
                        expected.extend_from_slice(&bytes);
                        assert_eq!(Float::from_raw(decoded).serialize(), expected);
                    }
                }
            }

            // An exactly byte-aligned subnormal also uses the word-copy path.
            let exponent = i64::from(astro_float::EXPONENT_MIN) - 8;
            let decoded = MultiPrecisionFloat::from_binary_parts(
                128,
                false,
                exponent,
                &[1, 2, 3, 4, 5, 6, 7, 8, 0x80],
            )
            .unwrap();
            let (words, bits, _, raw_exponent, _) = decoded.value.as_raw_parts().unwrap();
            assert_eq!(raw_exponent, astro_float::EXPONENT_MIN);
            assert_eq!(bits, 120);
            let stored: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            let mut expected = vec![0; 16];
            expected[6..15].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 0x80]);
            assert_eq!(stored, expected);
        }

        #[test]
        fn binary_decode_preserves_precision_at_word_boundaries() {
            for precision in [1, 7, 8, 24, 31, 32, 33, 53, 63, 64, 65, 127, 128, 129, 256] {
                for negative in [false, true] {
                    let decoded =
                        MultiPrecisionFloat::from_binary_parts(precision, negative, 1, &[0x80])
                            .unwrap();
                    assert_eq!(decoded.prec(), precision);
                    assert_eq!(decoded.to_f64(), if negative { -1. } else { 1. });
                    let storage_bits = (precision as usize).div_ceil(astro_float::WORD_BIT_SIZE)
                        * astro_float::WORD_BIT_SIZE;
                    assert_eq!(decoded.value.mantissa_max_bit_len(), Some(storage_bits));
                }
            }
        }

        #[test]
        fn binary_decode_preserves_astro_subnormals_and_exponent_endpoints() {
            for precision in [24, 53, 65, 128, 256] {
                let storage_bits = (precision as usize).div_ceil(astro_float::WORD_BIT_SIZE)
                    * astro_float::WORD_BIT_SIZE;
                let minimum_exponent = i64::from(astro_float::EXPONENT_MIN);
                for negative in [false, true] {
                    for (exponent, significand, mut expected) in [
                        (
                            minimum_exponent - storage_bits as i64 + 1,
                            vec![0x80],
                            BigFloat::min_positive(precision as usize),
                        ),
                        (
                            minimum_exponent,
                            vec![0x80],
                            BigFloat::min_positive_normal(precision as usize),
                        ),
                        (
                            i64::from(astro_float::EXPONENT_MAX),
                            vec![0xff; storage_bits / 8],
                            BigFloat::max_value(precision as usize),
                        ),
                    ] {
                        if negative {
                            expected.set_sign(Sign::Neg);
                        }
                        let decoded = MultiPrecisionFloat::from_binary_parts(
                            precision,
                            negative,
                            exponent,
                            &significand,
                        )
                        .unwrap();
                        assert_eq!(decoded.value, expected);
                        assert_eq!(decoded.prec(), precision);
                    }
                }

                // The smallest exact subnormals require discarding only zero
                // padding bits from the canonical byte, not rounding its value.
                for (significand, adjustment, expected_word) in [(0xc0, 2, 3), (0xa0, 3, 5)] {
                    let decoded = MultiPrecisionFloat::from_binary_parts(
                        precision,
                        false,
                        minimum_exponent - storage_bits as i64 + adjustment,
                        &[significand],
                    )
                    .unwrap();
                    let (words, exponent) = decoded.binary_parts().unwrap();
                    assert_eq!(exponent, minimum_exponent);
                    assert_eq!(words[0], expected_word);
                    assert!(words[1..].iter().all(|&word| word == 0));
                }
            }
        }

        #[test]
        fn binary_decode_shifts_subnormal_bytes_across_limb_boundaries() {
            let significand = [1, 2, 3, 4, 5, 6, 7, 8, 0x80];
            let decoded = MultiPrecisionFloat::from_binary_parts(
                128,
                false,
                i64::from(astro_float::EXPONENT_MIN) - 3,
                &significand,
            )
            .unwrap();
            let mut expected = ((0x80u128 << 64) | 0x0807_0605_0403_0201) << 53;
            let (words, exponent) = decoded.binary_parts().unwrap();
            assert_eq!(exponent, i64::from(astro_float::EXPONENT_MIN));
            for &word in words {
                assert_eq!(word, expected as astro_float::Word);
                expected >>= astro_float::WORD_BIT_SIZE;
            }
            assert_eq!(expected, 0);
        }

        #[test]
        fn binary_decode_rejects_invalid_or_inexact_finite_values() {
            for significand in [&[][..], &[0][..], &[1][..], &[0, 0x80][..], &[1, 0x7f][..]] {
                assert!(MultiPrecisionFloat::from_binary_parts(53, false, 0, significand).is_err());
            }
            assert!(MultiPrecisionFloat::from_binary_parts(0, false, 1, &[0x80]).is_err());
            for exponent in [i64::MAX, i64::MIN, i64::from(astro_float::EXPONENT_MAX) + 1] {
                assert!(
                    MultiPrecisionFloat::from_binary_parts(53, false, exponent, &[0x80]).is_err()
                );
            }
            let storage_bits =
                53usize.div_ceil(astro_float::WORD_BIT_SIZE) * astro_float::WORD_BIT_SIZE;
            let minimum_exponent = i64::from(astro_float::EXPONENT_MIN) - storage_bits as i64 + 1;
            assert!(
                MultiPrecisionFloat::from_binary_parts(53, false, minimum_exponent - 1, &[0x80])
                    .is_err()
            );
            assert!(
                MultiPrecisionFloat::from_binary_parts(53, false, minimum_exponent, &[0x81])
                    .is_err()
            );
        }
    }

    #[cfg(test)]
    mod conversion_tests {
        use super::*;

        fn signed(mut value: BigFloat, negative: bool) -> BigFloat {
            if negative {
                value.set_sign(Sign::Neg);
            }
            value
        }

        #[test]
        fn exponent_range_saturates_in_the_rounding_direction() {
            let p = 24;
            let max = i64::from(astro_float::EXPONENT_MAX);
            let min = i64::from(astro_float::EXPONENT_MIN);
            let mut largest = BigFloat::max_value(p);
            largest.set_precision(p, RoundingMode::ToZero).unwrap();
            for negative in [false, true] {
                let (away, toward_zero) = if negative {
                    (RoundingMode::Down, RoundingMode::Up)
                } else {
                    (RoundingMode::Up, RoundingMode::Down)
                };
                // 2^max, and 2^max - 1 whose rounding carries past the largest binade.
                for (words, shift) in [(&[1][..], max), (&[(1 << 25) - 1][..], max - 25)] {
                    let round = |rm| round_words(words, negative, shift, p, rm);
                    let infinity = signed(INF_POS, negative);
                    assert_eq!(round(RoundingMode::ToEven), infinity);
                    assert_eq!(round(away), infinity);
                    assert_eq!(round(toward_zero), signed(largest.clone(), negative));
                }
                let round = |shift, rm| round_words(&[1], negative, shift, p, rm);
                assert_eq!(
                    round(max - 1, RoundingMode::ToEven).exponent(),
                    Some(astro_float::EXPONENT_MAX)
                );
                assert_eq!(
                    round(min - 1, RoundingMode::ToEven),
                    signed(BigFloat::min_positive_normal(p), negative)
                );
                // Below the smallest normal number 2^(min - 1), like MPFR: away
                // from zero gives that number, toward zero gives zero, and to
                // nearest the half 2^(min - 2) and below give zero.
                let smallest = signed(BigFloat::min_positive_normal(p), negative);
                for (words, shift, nearest_is_zero) in [
                    (&[1][..], min - 2, true),
                    (&[1][..], min - 100, true),
                    (&[3][..], min - 3, false),
                    (&[(1 << 20) + 1][..], min - 22, false),
                ] {
                    let round = |rm| round_words(words, negative, shift, p, rm);
                    let nearest = round(RoundingMode::ToEven);
                    if nearest_is_zero {
                        assert!(nearest.is_zero() && nearest.is_negative() == negative);
                    } else {
                        assert_eq!(nearest, smallest);
                    }
                    let zero = round(toward_zero);
                    assert!(zero.is_zero() && zero.is_negative() == negative);
                    assert_eq!(round(away), smallest);
                    assert_eq!(round(RoundingMode::FromZero), smallest);
                }
            }
        }

        #[test]
        fn rational_operands_scale_without_intermediate_overflow() {
            // x = 2^(max - 2): x * 4 overflows, but x * 3 * 2^40 / 2^41 does not.
            let mut value = BigFloat::from_word(1, 64);
            value.set_exponent(astro_float::EXPONENT_MAX - 1);
            let x = MultiPrecisionFloat { value, prec: 64 };
            let mut expected = BigFloat::from_word(3, 64);
            expected.set_exponent(astro_float::EXPONENT_MAX - 1);
            let integer = |value: i64, shift: u32| MultiPrecisionInteger::from(value) << shift;
            use super::super::MultiPrecisionFloatRational;
            for result in [
                x.clone().mul_integer_ratio(integer(3, 40), integer(1, 41)),
                x.clone()
                    .div_integer_ratio(integer(-1, 41), integer(-3, 40)),
                x.clone() * "3/2".parse::<MalachiteRational>().unwrap(),
                x.clone() / "2/3".parse::<MalachiteRational>().unwrap(),
            ] {
                assert_eq!(result.value, expected);
                assert_eq!(result.prec, 64);
            }
            assert!((x.clone() * 4i64).value.is_inf_pos());
            assert!(
                x.mul_integer_ratio(integer(-9, 0), integer(2, 0))
                    .value
                    .is_inf_neg()
            );
        }

        #[test]
        fn rationals_convert_like_from_integer_ratio_round() {
            use super::super::MultiPrecisionFloatRational;
            for prec in [1, 24, 32, 33, 53, 64, 65, 100] {
                for (num, den) in [(1i64, 3i64), (-2, 7), (0, 5), (1 << 62, 3)] {
                    let rational: MalachiteRational = format!("{num}/{den}").parse().unwrap();
                    let expected = MultiPrecisionFloat::from_integer_ratio_round(
                        num.into(),
                        den.into(),
                        prec,
                        RoundingDirection::Nearest,
                    );
                    let result = MultiPrecisionFloat::with_val(prec, rational);
                    assert_eq!(result.value, expected.value);
                    let storage = prec.div_ceil(astro_float::WORD_BIT_SIZE as u32) as usize
                        * astro_float::WORD_BIT_SIZE;
                    if num != 0 {
                        assert_eq!(result.value.mantissa_max_bit_len(), Some(storage));
                    }
                }
            }
        }
    }

    #[cfg(test)]
    mod parse_tests {
        use super::*;

        fn parse(text: &str, radix: u8, prec: u32) -> MultiPrecisionFloat {
            MultiPrecisionFloat::parse_at_prec_radix(text.as_bytes(), radix, prec).unwrap()
        }

        /// The float `2^exponent` (`exponent` may lie in astro's subnormal range).
        fn pow2(prec: u32, exponent: i64) -> MultiPrecisionFloat {
            MultiPrecisionFloat::from_binary_parts(prec, false, exponent + 1, &[0x80]).unwrap()
        }

        /// A radix-2 literal `digits × 2^exponent`, with the exponent in binary.
        fn binary(digits: &str, exponent: i64) -> String {
            let exponent = exponent + digits.len() as i64;
            let sign = if exponent < 0 { "-" } else { "" };
            format!("0.{digits}e{sign}{:b}", exponent.unsigned_abs())
        }

        #[test]
        fn only_dyadic_decimals_are_divisible_by_powers_of_5() {
            let digits = |n: &str| n.bytes().map(|b| b - b'0').collect::<Vec<_>>();
            let pow5 = |e| crate::domains::integer::Integer::from(5).pow(e).to_string();
            // 0.1, 0.15 and 0.75 + 10^-40 are not dyadic.
            assert!(!divisible_by_power_of_5(&digits("1"), 1));
            assert!(!divisible_by_power_of_5(&digits("15"), 2));
            assert!(!divisible_by_power_of_5(
                &digits(&format!("75{}1", "0".repeat(37))),
                40
            ));
            // 0.125 = 2^-3, 5^30 × 10^-30 = 2^-30 and 5^60 × 10^-60 = 2^-60 are.
            assert!(divisible_by_power_of_5(&digits("125"), 3));
            assert!(divisible_by_power_of_5(&digits(&pow5(30)), 30));
            assert!(divisible_by_power_of_5(&digits(&pow5(60)), 60));
        }

        /// 32-bit astro cannot store precisions within a limb of `u32::MAX`;
        /// parsing at them must still return instead of overflowing.
        #[cfg(target_pointer_width = "32")]
        #[test]
        fn precisions_near_the_word_limit_do_not_panic() {
            for prec in [u32::MAX, u32::MAX - 1, u32::MAX - 31] {
                for text in ["1.5", "0", "1e-1000000000"] {
                    let _ = MultiPrecisionFloat::parse_at_prec_radix(text.as_bytes(), 10, prec);
                }
                assert!(!parse("1e1000000000", 10, prec).is_finite());
            }
        }

        #[test]
        fn exponents_are_written_in_the_radix() {
            assert_eq!(parse("1e-1111", 2, 8), pow2(8, -15));
            assert_eq!(parse("-1.1e11", 2, 3), parse("-12", 10, 3));
            assert_eq!(parse("1_e-10", 16, 8), pow2(8, -64));
            assert_eq!(parse("1E5", 16, 12), parse("485", 10, 12));
            assert_eq!(parse("7.4e-1", 8, 3), parse("0.9375", 10, 3));
        }

        #[test]
        fn exponents_beyond_the_range_are_decided_directly() {
            let limit =
                (i64::from(astro_float::EXPONENT_MAX)).max(-i64::from(astro_float::EXPONENT_MIN));
            for (text, radix) in [
                (format!("1e-{}", limit), 10),
                (format!("1e-{:b}", 2 * limit), 2),
                (format!("1e-{:o}", limit), 8),
                (format!("1_e-{:x}", limit), 16),
                (format!("1e-{}", "9".repeat(40)), 10),
            ] {
                for sign in ["", "-"] {
                    let value = parse(&format!("{sign}{text}"), radix, 53);
                    assert!(value.is_zero() && value.is_sign_negative() == !sign.is_empty());
                    let text = text.replacen('-', "", 1);
                    let value = parse(&format!("{sign}{text}"), radix, 53);
                    assert!(!value.is_finite() && value.is_sign_negative() == !sign.is_empty());
                }
            }

            // Astro's smallest value at 53 bits is 2^(EXPONENT_MIN - 53): round
            // to it exactly near the bottom of the range, without flushing.
            let min = i64::from(astro_float::EXPONENT_MIN) - 53;
            assert_eq!(parse(&binary("1", min), 2, 53), pow2(53, min));
            assert!(parse(&binary("1", min - 1), 2, 53).is_zero()); // tie, to even
            assert_eq!(parse(&binary("1000001", min - 7), 2, 53), pow2(53, min));
            assert_eq!(parse(&binary("11", min - 1), 2, 53), pow2(53, min + 1)); // tie, to even
            assert!(parse(&binary("1", min - 100), 2, 53).is_zero());
            // Decimal literals around the bottom of the range finish quickly.
            let bottom = (f64::from(astro_float::EXPONENT_MIN) * std::f64::consts::LOG10_2) as i64;
            let mut previous = parse("1", 10, 53);
            for exponent in (bottom - 40..bottom + 3).rev() {
                let value = parse(&format!("1e{exponent}"), 10, 53);
                assert!(
                    value <= previous && !value.is_sign_negative(),
                    "1e{exponent}"
                );
                previous = value;
            }
            assert!(previous.is_zero());
        }

        #[cfg(feature = "serde")]
        #[test]
        fn serde_is_exact() {
            let round_trip = |value: &MultiPrecisionFloat| {
                let json = serde_json::to_string(value).unwrap();
                let back: MultiPrecisionFloat = serde_json::from_str(&json).unwrap();
                assert_eq!(back.prec(), value.prec(), "{json}");
                assert_eq!(back.is_sign_negative(), value.is_sign_negative(), "{json}");
                assert!(back == *value, "{json}");
                json
            };

            assert_eq!(
                round_trip(&MultiPrecisionFloat::with_val(53, 1.5)),
                r#"[53,"0x0.cp1"]"#
            );
            assert_eq!(
                round_trip(&MultiPrecisionFloat::with_val(8, -0.0)),
                r#"[8,"-0"]"#
            );
            assert_eq!(
                round_trip(&MultiPrecisionFloat::with_val(8, f64::NAN)),
                r#"[8,"nan"]"#
            );
            round_trip(&MultiPrecisionFloat::with_val(8, f64::NEG_INFINITY));
            round_trip(&pow2(53, i64::from(astro_float::EXPONENT_MIN) - 40));
            round_trip(&pow2(53, i64::from(astro_float::EXPONENT_MAX) - 1));
            for prec in [1, 24, 32, 53, 64, 65, 96, 128, 200] {
                for (n, d) in [(1, 3), (-7919, 104729), (2, 1_000_003), (1i64 << 40, 3)] {
                    // Astro quotients can keep bits beyond `prec`.
                    let quotient = MultiPrecisionFloat::with_val(prec, n)
                        / &MultiPrecisionFloat::with_val(prec, d);
                    round_trip(&quotient);
                    round_trip(&parse(&format!("{n}e-{d}"), 10, prec));
                }
            }

            // The earlier `(prec, decimal)` form is still read, rounded to `prec` bits.
            let legacy = |json: &str| serde_json::from_str::<MultiPrecisionFloat>(json).unwrap();
            assert_eq!(
                legacy(r#"[24,"1.000000059604644775390625e+0"]"#),
                parse("1", 10, 24)
            );
            assert_eq!(
                legacy(r#"[53,"-2.5e-1"]"#),
                MultiPrecisionFloat::with_val(53, -0.25)
            );
            assert!(legacy(r#"[53,"NaN"]"#).is_nan());
            assert!(legacy(r#"[53,"-0.0"]"#).is_sign_negative());
            assert!(!legacy(r#"[53,"-Inf"]"#).is_finite());
            assert!(serde_json::from_str::<MultiPrecisionFloat>(r#"[53,"0x0.4p1"]"#).is_err());
        }
    }
}

#[cfg(feature = "float-astro")]
pub use astro::{
    Assign, BackendRational, CompleteRound, Constant, IntoMultiPrecisionFloat, MultiPrecisionFloat,
    Pow,
};
