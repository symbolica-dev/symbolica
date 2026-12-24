//! Direct conversion between backend words and fixed-width significands.
use super::Float;

#[cfg(feature = "float-mpfr")]
pub(super) type Word = gmp_mpfr_sys::gmp::limb_t;
#[cfg(feature = "float-astro")]
pub(super) type Word = astro_float::Word;

const WORDS_PER_LIMB: usize = 64 / Word::BITS as usize;

impl Float {
    /// Borrow the raw significand of a finite, nonzero value, least significant word first.
    /// Its magnitude is integer(words) * 2^(exponent - words.len() * Word::BITS).
    #[inline]
    pub(super) fn with_significand<R>(&self, operation: impl FnOnce(&[Word], i64) -> R) -> R {
        #[cfg(feature = "float-mpfr")]
        {
            let value = self.as_raw();
            let significand = value.get_significand().unwrap();
            // SAFETY: this helper is called only for live, finite nonzero MPFR
            // values. Use exp_t directly to avoid Rug's narrowing to i32.
            let exponent = unsafe { gmp_mpfr_sys::mpfr::get_exp(value.as_raw()) } as i64;
            operation(significand.as_limbs(), exponent)
        }
        #[cfg(feature = "float-astro")]
        {
            let (words, exponent) = self.as_raw().binary_parts().unwrap();
            operation(words, exponent)
        }
    }

    /// Extract the top N limbs of a finite nonzero magnitude, a guard limb,
    /// a sticky bit (only significant on ties), and the normalized exponent.
    #[inline]
    pub(super) fn normalized_limbs<const N: usize>(&self) -> ([u64; N], u64, bool, i64) {
        const {
            assert!(N > 0);
        }
        self.with_significand(|words, exp| {
            // MPFR is always normalized. Astro can have subnormals at emin.
            #[cfg(feature = "float-astro")]
            let (words, exp) = {
                let n = words.iter().rposition(|&w| w != 0).unwrap() + 1;
                (
                    &words[..n],
                    exp - (words.len() - n) as i64 * i64::from(Word::BITS),
                )
            };
            // Start at the most significant end so an odd final 32-bit
            // word is padded on the right (least significant side).
            #[allow(clippy::unnecessary_cast)] // Word is u32 or u64 depending on the backend ABI.
            let mut src = words.rchunks(WORDS_PER_LIMB).map(|chunk| match chunk {
                [hi] => (*hi as u64) << (64 - Word::BITS),
                [lo, hi] => (*hi as u64) << 32 | *lo as u64,
                _ => unreachable!(),
            });
            let mut limbs = [0; N];
            for dst in limbs.iter_mut().rev() {
                *dst = src.next().unwrap_or(0);
            }
            let guard = src.next().unwrap_or(0);
            #[cfg(feature = "float-astro")]
            let (guard, exp) = {
                let shift = limbs[N - 1].leading_zeros();
                if shift == 0 {
                    (guard, exp)
                } else {
                    let mut prev = guard;
                    for limb in &mut limbs {
                        let next = *limb;
                        *limb = (next << shift) | (prev >> (64 - shift));
                        prev = next;
                    }
                    (guard << shift, exp - i64::from(shift))
                }
            };
            // Only an exact halfway guard needs a scan of the remaining words.
            let sticky = guard == 1 << 63 && src.any(|w| w != 0);
            (limbs, guard, sticky, exp)
        })
    }

    /// Copy a normalized fixed-width significand into the backend, rounding
    /// once to the requested precision. Zero is handled by the caller.
    #[inline]
    pub(super) fn from_normalized_limbs<const N: usize>(
        limbs: [u64; N],
        exp: i32,
        negative: bool,
        prec: u32,
    ) -> Self {
        const {
            assert!(N > 0);
        }
        assert!(limbs[N - 1] >> 63 != 0);
        let mut words = [[0 as Word; WORDS_PER_LIMB]; N];
        for (dst, limb) in words.iter_mut().zip(limbs) {
            for (i, word) in dst.iter_mut().enumerate() {
                *word = (limb >> (i as u32 * Word::BITS)) as Word;
            }
        }
        let words = words.as_flattened_mut();
        #[cfg(feature = "float-mpfr")]
        {
            use gmp_mpfr_sys::{gmp, mpfr};
            const {
                assert!(gmp::NAIL_BITS == 0);
            }
            assert!((rug::float::exp_min()..=rug::float::exp_max()).contains(&exp));
            let bits = (N * 64).try_into().unwrap();
            let kind = if negative {
                -mpfr::REGULAR_KIND
            } else {
                mpfr::REGULAR_KIND
            };
            let mut src = std::mem::MaybeUninit::uninit();
            let mut dst = rug::Float::new(prec);
            // SAFETY: the aligned, normalized words hold exactly the declared
            // precision in MPFR limb order. The custom source borrows that storage
            // only for the copy into the independent, initialized destination.
            // A custom MPFR value must never be cleared or reallocated.
            unsafe {
                mpfr::custom_init_set(
                    src.as_mut_ptr(),
                    kind,
                    exp.into(),
                    bits,
                    words.as_mut_ptr().cast(),
                );
                mpfr::set(dst.as_raw_mut(), src.as_ptr(), mpfr::rnd_t::RNDN);
            }
            Self::from_raw(dst)
        }
        #[cfg(feature = "float-astro")]
        Self::from_raw(
            crate::domains::backend::float::MultiPrecisionFloat::from_normalized_words(
                words, exp, negative, prec,
            ),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_significands_at_multiple_widths() {
        fn check<const N: usize>(limbs: [u64; N]) {
            let value = Float::from_normalized_limbs(limbs, -17, true, (N * 64) as u32);
            assert!(value.is_sign_negative());
            assert_eq!(value.normalized_limbs::<N>(), (limbs, 0, false, -17));
        }
        check([1 << 63, u64::MAX]);
        check([3, 2, 1 << 63]);
        check([4, 3, 2, u64::MAX]);
        check([1, 0, 1 << 63, 0, 1 << 63]);
    }
}
